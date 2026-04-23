use anyhow::{bail, Context, Result};
use chrono::Local;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModuleLabel {
    Tl,
    Tr,
    Bl,
    Br,
}

impl ModuleLabel {
    fn parse(token: &str) -> Option<Self> {
        match token.trim().to_ascii_uppercase().as_str() {
            "TL" => Some(Self::Tl),
            "TR" => Some(Self::Tr),
            "BL" => Some(Self::Bl),
            "BR" => Some(Self::Br),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Tl => "TL",
            Self::Tr => "TR",
            Self::Bl => "BL",
            Self::Br => "BR",
        }
    }

    fn logical_index(self) -> usize {
        match self {
            Self::Tl => 0,
            Self::Tr => 1,
            Self::Bl => 2,
            Self::Br => 3,
        }
    }
}

pub fn process_once(
    bridge_in: &Path,
    bridge_out: &Path,
    physical_order_csv: &str,
    health_file: Option<&Path>,
) -> Result<(i32, String)> {
    let physical_order = parse_order_csv(physical_order_csv)?;
    process_once_with_order(bridge_in, bridge_out, &physical_order, health_file)
}

pub fn watch(
    bridge_in: &Path,
    bridge_out: &Path,
    physical_order_csv: &str,
    health_file: Option<&Path>,
    poll_ms: u64,
) -> Result<()> {
    let physical_order = parse_order_csv(physical_order_csv)?;
    println!(
        "[max7219-bridge] watching {} -> {} (order={})",
        bridge_in.display(),
        bridge_out.display(),
        render_order_csv(&physical_order)
    );

    let keep_running = Arc::new(AtomicBool::new(true));
    let shutdown = Arc::clone(&keep_running);
    ctrlc::set_handler(move || {
        shutdown.store(false, Ordering::SeqCst);
    })
    .context("install Ctrl-C handler")?;

    let mut last_signature = None;
    let mut last_bucket = None;
    let poll = Duration::from_millis(poll_ms.max(20));

    while keep_running.load(Ordering::SeqCst) {
        match file_signature(bridge_in) {
            Ok(signature) if last_signature != Some(signature) => {
                match process_once_with_order(bridge_in, bridge_out, &physical_order, health_file) {
                    Ok((bucket, status)) => {
                        if last_bucket != Some(bucket) {
                            let now = Local::now().format("%Y-%m-%d %H:%M:%S");
                            println!(
                                "[{now}] bucket {} -> {} status={status}",
                                last_bucket
                                    .map(|value| value.to_string())
                                    .unwrap_or_else(|| "-".to_string()),
                                bucket
                            );
                            last_bucket = Some(bucket);
                        }
                        last_signature = Some(signature);
                    }
                    Err(err) => {
                        let err_text = err.to_string();
                        if err_text.starts_with("invalid")
                            || err_text.starts_with("payload")
                            || err_text.starts_with("unexpected runtime module_order")
                            || err_text.starts_with("module M")
                        {
                            eprintln!("[max7219-bridge] parse error: {err}");
                        } else {
                            eprintln!("[max7219-bridge] io error: {err}");
                        }
                    }
                }
            }
            Ok(_) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                eprintln!("[max7219-bridge] io error: {err}");
            }
        }
        thread::sleep(poll);
    }

    println!("\n[max7219-bridge] stopped");
    Ok(())
}

#[derive(Debug)]
struct ParsedPayload {
    bucket: i32,
    modules: [[u8; 8]; 4],
}

fn process_once_with_order(
    bridge_in: &Path,
    bridge_out: &Path,
    physical_order: &[ModuleLabel; 4],
    health_file: Option<&Path>,
) -> Result<(i32, String)> {
    let raw = fs::read_to_string(bridge_in)
        .with_context(|| format!("read bridge input {}", bridge_in.display()))?;
    let payload = parse_payload(&raw)?;
    let remapped = remap_modules(&payload.modules, physical_order);
    let rendered = render_payload(payload.bucket, physical_order, &remapped);
    atomic_write(bridge_out, &rendered)?;
    let status = health_file
        .map(read_health_status)
        .transpose()?
        .unwrap_or_else(|| "n/a".to_string());
    Ok((payload.bucket, status))
}

fn parse_order_csv(order_csv: &str) -> Result<[ModuleLabel; 4]> {
    let mut labels = Vec::with_capacity(4);
    for token in order_csv.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let Some(label) = ModuleLabel::parse(token) else {
            bail!("physical order token '{token}' is invalid (expected TL,TR,BL,BR)");
        };
        if labels.contains(&label) {
            bail!("physical order must be a permutation of TL,TR,BL,BR");
        }
        labels.push(label);
    }

    if labels.len() != 4 {
        bail!("physical order must contain exactly 4 labels (TL,TR,BL,BR)");
    }

    Ok([labels[0], labels[1], labels[2], labels[3]])
}

fn parse_payload(raw: &str) -> Result<ParsedPayload> {
    let mut bucket = None;
    let mut module_order = None;
    let mut modules = [None, None, None, None];

    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(value) = line.strip_prefix("bucket=") {
            bucket = Some(
                value
                    .trim()
                    .parse::<i32>()
                    .with_context(|| format!("invalid bucket line: {line}"))?,
            );
            continue;
        }
        if let Some(value) = line.strip_prefix("module_order=") {
            module_order = Some(value.trim().to_string());
            continue;
        }
        if line.starts_with('M') && line.contains(':') {
            let (head, tail) = line
                .split_once(':')
                .with_context(|| format!("invalid module line: {line}"))?;
            let index = head[1..]
                .parse::<usize>()
                .with_context(|| format!("invalid module line: {line}"))?;
            if index >= 4 {
                bail!("payload must include exactly M0..M3");
            }
            let tokens = tail.split_whitespace().collect::<Vec<_>>();
            if tokens.len() != 8 {
                bail!(
                    "module M{index} must contain 8 row bytes, got {}",
                    tokens.len()
                );
            }
            let mut rows = [0u8; 8];
            for (row, token) in rows.iter_mut().zip(tokens.iter()) {
                *row = u8::from_str_radix(token, 16)
                    .with_context(|| format!("invalid hex row in M{index}: {line}"))?;
            }
            modules[index] = Some(rows);
        }
    }

    let bucket = bucket.context("payload missing bucket= line")?;
    if let Some(order) = module_order {
        if order != "TL,TR,BL,BR" {
            bail!("unexpected runtime module_order={order} (expected TL,TR,BL,BR)");
        }
    }
    if modules.iter().any(|module| module.is_none()) {
        bail!("payload must include exactly M0..M3");
    }

    Ok(ParsedPayload {
        bucket,
        modules: [
            modules[0].expect("checked"),
            modules[1].expect("checked"),
            modules[2].expect("checked"),
            modules[3].expect("checked"),
        ],
    })
}

fn remap_modules(
    logical_modules: &[[u8; 8]; 4],
    physical_order: &[ModuleLabel; 4],
) -> [[u8; 8]; 4] {
    let mut remapped = [[0u8; 8]; 4];
    for (dst, label) in remapped.iter_mut().zip(physical_order.iter()) {
        *dst = logical_modules[label.logical_index()];
    }
    remapped
}

fn render_payload(bucket: i32, module_order: &[ModuleLabel; 4], modules: &[[u8; 8]; 4]) -> String {
    let mut out = String::new();
    out.push_str(&format!("bucket={bucket}\n"));
    out.push_str(&format!(
        "module_order={}\n",
        render_order_csv(module_order)
    ));
    for (idx, rows) in modules.iter().enumerate() {
        out.push_str(&format!("M{idx}:"));
        for row in rows {
            out.push_str(&format!(" {row:02X}"));
        }
        out.push('\n');
    }
    out
}

fn render_order_csv(order: &[ModuleLabel; 4]) -> String {
    order
        .iter()
        .map(|label| label.as_str())
        .collect::<Vec<_>>()
        .join(",")
}

fn read_health_status(path: &Path) -> Result<String> {
    let content = match fs::read_to_string(path) {
        Ok(content) => content,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok("unknown".to_string()),
        Err(err) => {
            return Err(err).with_context(|| format!("read health file {}", path.display()))
        }
    };
    for line in content.lines() {
        if let Some(value) = line.strip_prefix("status=") {
            return Ok(value.trim().to_string());
        }
    }
    Ok("unknown".to_string())
}

fn atomic_write(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }

    let parent = path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("max7219_bridge");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let tmp_path = parent.join(format!(".{stem}.tmp.{}.{}", std::process::id(), nanos));
    fs::write(&tmp_path, content)
        .with_context(|| format!("write temp bridge output {}", tmp_path.display()))?;
    match fs::rename(&tmp_path, path) {
        Ok(()) => Ok(()),
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err).with_context(|| {
                format!(
                    "replace bridge output {} with {}",
                    path.display(),
                    tmp_path.display()
                )
            })
        }
    }
}

fn file_signature(path: &Path) -> std::io::Result<(u128, u64)> {
    let meta = fs::metadata(path)?;
    let modified_ns = meta
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    Ok((modified_ns, meta.len()))
}

#[cfg(test)]
mod tests {
    use super::{parse_order_csv, process_once};
    use tempfile::TempDir;

    #[test]
    fn process_once_reorders_modules_and_reads_health() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let bridge_in = temp.path().join("bridge.in");
        let bridge_out = temp.path().join("bridge.out");
        let health = temp.path().join("health.txt");
        std::fs::write(
            &bridge_in,
            "bucket=3\nmodule_order=TL,TR,BL,BR\nM0: 00 00 00 00 00 00 00 A0\nM1: 00 00 00 00 00 00 00 B0\nM2: 00 00 00 00 00 00 00 C0\nM3: 00 00 00 00 00 00 00 D0\n",
        )?;
        std::fs::write(&health, "status=healthy\n")?;

        let (bucket, status) = process_once(&bridge_in, &bridge_out, "BR,BL,TR,TL", Some(&health))?;
        let output = std::fs::read_to_string(&bridge_out)?;

        assert_eq!(bucket, 3);
        assert_eq!(status, "healthy");
        assert!(output.contains("module_order=BR,BL,TR,TL"));
        assert!(output.contains("M0: 00 00 00 00 00 00 00 D0"));
        assert!(output.contains("M3: 00 00 00 00 00 00 00 A0"));
        Ok(())
    }

    #[test]
    fn invalid_physical_order_is_rejected() {
        assert!(parse_order_csv("TL,TR,TL,BR").is_err());
        assert!(parse_order_csv("TL,TR,BR").is_err());
        assert!(parse_order_csv("TL,TR,BL,XX").is_err());
    }
}
