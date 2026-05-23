use std::fs;
use std::io::{Error, ErrorKind, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModuleLabel {
    Tl,
    Tr,
    Bl,
    Br,
}

impl ModuleLabel {
    fn parse(token: &str) -> Option<Self> {
        let upper = token.trim().to_ascii_uppercase();
        match upper.as_str() {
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

const LOGICAL_ORDER: [ModuleLabel; 4] = [
    ModuleLabel::Tl,
    ModuleLabel::Tr,
    ModuleLabel::Bl,
    ModuleLabel::Br,
];

#[derive(Clone, Debug, Default)]
pub struct Max7219Config {
    pub frame_path: Option<String>,
    pub bridge_path: Option<String>,
    pub health_path: Option<String>,
    pub bridge_physical_order: Option<String>,
    pub enable_bridge_remap: bool,
}

pub struct Max7219Scaffold {
    frame_path: Option<PathBuf>,
    bridge_path: Option<PathBuf>,
    health_path: Option<PathBuf>,
    bridge_physical_order: Option<[ModuleLabel; 4]>,
    last_bucket: Option<i32>,
    writer_tx: Option<Sender<Max7219WriteRequest>>,
    writer_handle: Option<thread::JoinHandle<()>>,
    writer_stats: Arc<Max7219WriterStats>,
}

struct Max7219WriteRequest {
    bucket: i32,
    frame_payload: Option<String>,
    bridge_payload: Option<String>,
    enqueued_ms: u128,
}

#[derive(Default)]
struct Max7219WriterStats {
    enqueued: AtomicU64,
    send_failed: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Max7219WriterDiagnostics {
    enqueued: u64,
    processed: u64,
    queue_depth: u64,
    send_failed: u64,
    last_queue_delay_ms: u128,
}

struct Max7219HealthSnapshot<'a> {
    status: &'a str,
    last_error: Option<&'a str>,
    writes_ok: u64,
    writes_failed: u64,
    last_bucket: Option<i32>,
    diagnostics: Max7219WriterDiagnostics,
}

impl Max7219Scaffold {
    pub fn new(config: Max7219Config) -> Result<Self> {
        let Max7219Config {
            frame_path,
            bridge_path,
            health_path,
            bridge_physical_order,
            enable_bridge_remap,
        } = config;
        let frame_path = frame_path.map(PathBuf::from);
        let bridge_path = bridge_path.map(PathBuf::from);
        let health_path = health_path.map(PathBuf::from);
        let bridge_remap = if enable_bridge_remap && bridge_path.is_some() {
            let order_csv = bridge_physical_order.unwrap_or_else(|| "TL,TR,BL,BR".to_string());
            Some(parse_module_order_csv(&order_csv)?)
        } else {
            None
        };

        let mut scaffold = Self {
            frame_path,
            bridge_path,
            health_path,
            bridge_physical_order: bridge_remap,
            last_bucket: None,
            writer_tx: None,
            writer_handle: None,
            writer_stats: Arc::new(Max7219WriterStats::default()),
        };

        if let Some(path) = scaffold.bridge_path.as_ref() {
            validate_bridge_path(path)?;
        }

        scaffold.write_health_snapshot(Max7219HealthSnapshot {
            status: "init",
            last_error: None,
            writes_ok: 0,
            writes_failed: 0,
            last_bucket: None,
            diagnostics: Max7219WriterDiagnostics::default(),
        })?;

        if scaffold.frame_path.is_some() || scaffold.bridge_path.is_some() {
            scaffold.start_writer_thread()?;
        }

        Ok(scaffold)
    }

    pub fn enabled(&self) -> bool {
        self.frame_path.is_some() || self.bridge_path.is_some()
    }

    pub fn update_direction(&mut self, doa_deg: Option<f32>) -> Result<()> {
        if !self.enabled() {
            return Ok(());
        }

        let Some(doa) = doa_deg else {
            return Ok(());
        };

        let bucket = direction_bucket(doa);
        if self.last_bucket == Some(bucket) {
            return Ok(());
        }
        self.last_bucket = Some(bucket);

        let mut canvas = [[0u8; 16]; 16];
        draw_arrow(&mut canvas, bucket);
        let modules = split_2x2_modules(&canvas);
        let frame_payload = render_frame_payload(bucket, &modules);

        let bridge_payload = if let Some(order) = self.bridge_physical_order.as_ref() {
            let remapped = remap_modules(&modules, order);
            render_frame_payload_with_order(bucket, &remapped, order)
        } else {
            frame_payload.clone()
        };

        if let Some(tx) = self.writer_tx.as_ref() {
            let enqueued_ms = epoch_ms();
            self.writer_stats.enqueued.fetch_add(1, Ordering::Relaxed);
            tx.send(Max7219WriteRequest {
                bucket,
                frame_payload: self.frame_path.as_ref().map(|_| frame_payload),
                bridge_payload: self.bridge_path.as_ref().map(|_| bridge_payload),
                enqueued_ms,
            })
            .map_err(|err| {
                self.writer_stats
                    .send_failed
                    .fetch_add(1, Ordering::Relaxed);
                Error::new(
                    ErrorKind::BrokenPipe,
                    format!("MAX7219 writer closed: {err}"),
                )
            })?;
            return Ok(());
        }

        self.write_health_snapshot(Max7219HealthSnapshot {
            status: "healthy",
            last_error: None,
            writes_ok: 1,
            writes_failed: 0,
            last_bucket: Some(bucket),
            diagnostics: Max7219WriterDiagnostics {
                enqueued: 1,
                processed: 1,
                queue_depth: 0,
                send_failed: 0,
                last_queue_delay_ms: 0,
            },
        })
    }

    fn start_writer_thread(&mut self) -> Result<()> {
        let (tx, rx) = mpsc::channel::<Max7219WriteRequest>();
        let frame_path = self.frame_path.clone();
        let bridge_path = self.bridge_path.clone();
        let health_path = self.health_path.clone();
        let writer_stats = Arc::clone(&self.writer_stats);
        let handle = thread::Builder::new()
            .name("max7219-writer".into())
            .spawn(move || {
                let mut writes_ok = 0u64;
                let mut writes_failed = 0u64;
                let mut processed = 0u64;

                while let Ok(msg) = rx.recv() {
                    processed = processed.saturating_add(1);
                    let last_queue_delay_ms = epoch_ms().saturating_sub(msg.enqueued_ms);
                    let enqueued = writer_stats.enqueued.load(Ordering::Relaxed);
                    let diagnostics = Max7219WriterDiagnostics {
                        enqueued,
                        processed,
                        queue_depth: enqueued.saturating_sub(processed),
                        send_failed: writer_stats.send_failed.load(Ordering::Relaxed),
                        last_queue_delay_ms,
                    };
                    let mut errors = Vec::new();

                    if let (Some(path), Some(payload)) = (frame_path.as_ref(), msg.frame_payload) {
                        if let Err(err) = fs::write(path, payload.as_bytes()) {
                            errors.push(format!("frame write failed ({}): {err}", path.display()));
                        }
                    }

                    if let (Some(path), Some(payload)) = (bridge_path.as_ref(), msg.bridge_payload)
                    {
                        if let Err(err) = fs::write(path, payload.as_bytes()) {
                            errors.push(format!("bridge write failed ({}): {err}", path.display()));
                        }
                    }

                    if errors.is_empty() {
                        writes_ok = writes_ok.saturating_add(1);
                        if let Err(err) = write_health_snapshot(
                            health_path.as_ref(),
                            bridge_path.as_ref(),
                            Max7219HealthSnapshot {
                                status: "healthy",
                                last_error: None,
                                writes_ok,
                                writes_failed,
                                last_bucket: Some(msg.bucket),
                                diagnostics,
                            },
                        ) {
                            eprintln!("MAX7219 health write error: {}", err);
                        }
                    } else {
                        writes_failed = writes_failed.saturating_add(1);
                        let error_text = errors.join("; ");
                        if let Err(err) = write_health_snapshot(
                            health_path.as_ref(),
                            bridge_path.as_ref(),
                            Max7219HealthSnapshot {
                                status: "degraded",
                                last_error: Some(&error_text),
                                writes_ok,
                                writes_failed,
                                last_bucket: Some(msg.bucket),
                                diagnostics,
                            },
                        ) {
                            eprintln!("MAX7219 health write error: {}", err);
                        }
                    }
                }
            })
            .map_err(|err| Error::other(format!("failed to spawn MAX7219 writer thread: {err}")))?;

        self.writer_tx = Some(tx);
        self.writer_handle = Some(handle);
        Ok(())
    }

    fn write_health_snapshot(&self, snapshot: Max7219HealthSnapshot<'_>) -> Result<()> {
        write_health_snapshot(
            self.health_path.as_ref(),
            self.bridge_path.as_ref(),
            snapshot,
        )
    }
}

impl Drop for Max7219Scaffold {
    fn drop(&mut self) {
        self.writer_tx.take();
        if let Some(handle) = self.writer_handle.take() {
            let _ = handle.join();
        }
    }
}

fn write_health_snapshot(
    health_path: Option<&PathBuf>,
    bridge_path: Option<&PathBuf>,
    snapshot: Max7219HealthSnapshot<'_>,
) -> Result<()> {
    let Some(path) = health_path else {
        return Ok(());
    };

    let epoch_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();

    let mut out = String::new();
    out.push_str(&format!("timestamp_ms={epoch_ms}\n"));
    out.push_str(&format!("status={}\n", snapshot.status));
    out.push_str(&format!("writes_ok={}\n", snapshot.writes_ok));
    out.push_str(&format!("writes_failed={}\n", snapshot.writes_failed));
    out.push_str(&format!(
        "writer_enqueued={}\n",
        snapshot.diagnostics.enqueued
    ));
    out.push_str(&format!(
        "writer_processed={}\n",
        snapshot.diagnostics.processed
    ));
    out.push_str(&format!(
        "writer_queue_depth={}\n",
        snapshot.diagnostics.queue_depth
    ));
    out.push_str(&format!(
        "writer_send_failed={}\n",
        snapshot.diagnostics.send_failed
    ));
    out.push_str(&format!(
        "writer_last_queue_delay_ms={}\n",
        snapshot.diagnostics.last_queue_delay_ms
    ));
    out.push_str(&format!(
        "last_bucket={}\n",
        snapshot.last_bucket.unwrap_or(-1)
    ));
    if let Some(bridge) = bridge_path {
        out.push_str(&format!("bridge_path={}\n", bridge.display()));
    }
    if let Some(err) = snapshot.last_error {
        out.push_str(&format!("last_error={err}\n"));
    }

    fs::write(path, out)
}

fn epoch_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

fn validate_bridge_path(path: &Path) -> Result<()> {
    let meta = match fs::metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .map_err(|create_err| {
                    Error::new(
                        create_err.kind(),
                        format!(
                            "MAX7219 bridge path '{}' is not available and could not be created: {create_err}",
                            path.display()
                        ),
                    )
                })?;
            fs::metadata(path).map_err(|meta_err| {
                Error::new(
                    meta_err.kind(),
                    format!(
                        "MAX7219 bridge path '{}' was created but metadata lookup failed: {meta_err}",
                        path.display()
                    ),
                )
            })?
        }
        Err(err) => {
            return Err(Error::new(
                err.kind(),
                format!(
                    "MAX7219 bridge path '{}' is not available: {err}",
                    path.display()
                ),
            ))
        }
    };

    if meta.is_dir() {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            format!("MAX7219 bridge path '{}' is a directory", path.display()),
        ));
    }

    if meta.permissions().readonly() {
        return Err(Error::new(
            ErrorKind::PermissionDenied,
            format!("MAX7219 bridge path '{}' is read-only", path.display()),
        ));
    }

    Ok(())
}

fn render_frame_payload(bucket: i32, modules: &[[u8; 8]; 4]) -> String {
    render_frame_payload_with_order(bucket, modules, &LOGICAL_ORDER)
}

fn render_frame_payload_with_order(
    bucket: i32,
    modules: &[[u8; 8]; 4],
    module_order: &[ModuleLabel; 4],
) -> String {
    let mut out = String::new();
    out.push_str(&format!("bucket={bucket}\n"));
    let module_order_line = module_order
        .iter()
        .map(|label| label.as_str())
        .collect::<Vec<_>>()
        .join(",");
    out.push_str(&format!("module_order={module_order_line}\n"));
    for (idx, module) in modules.iter().enumerate() {
        out.push_str(&format!("M{idx}:"));
        for row in module {
            out.push_str(&format!(" {:02X}", row));
        }
        out.push('\n');
    }
    out
}

fn parse_module_order_csv(order_csv: &str) -> Result<[ModuleLabel; 4]> {
    let mut labels = Vec::with_capacity(4);
    for token in order_csv.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        let Some(label) = ModuleLabel::parse(token) else {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "invalid MAX7219 bridge physical order token '{token}' (expected TL,TR,BL,BR)"
                ),
            ));
        };
        if labels.contains(&label) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "duplicate MAX7219 bridge physical order token '{}' in '{}'",
                    label.as_str(),
                    order_csv
                ),
            ));
        }
        labels.push(label);
    }

    if labels.len() != 4 {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            format!(
                "MAX7219 bridge physical order must include exactly 4 labels (TL,TR,BL,BR), got '{}'",
                order_csv
            ),
        ));
    }

    Ok([labels[0], labels[1], labels[2], labels[3]])
}

fn remap_modules(modules: &[[u8; 8]; 4], module_order: &[ModuleLabel; 4]) -> [[u8; 8]; 4] {
    let mut remapped = [[0u8; 8]; 4];
    for (dst_idx, label) in module_order.iter().enumerate() {
        remapped[dst_idx] = modules[label.logical_index()];
    }
    remapped
}

fn direction_bucket(doa_deg: f32) -> i32 {
    // Use rem_euclid for O(1) modular reduction — the previous while-loop
    // could hang indefinitely on extreme-but-finite inputs, and had no
    // NaN/Inf guard at all (unlike normalize_angle_deg).
    let angle = if doa_deg.is_finite() {
        doa_deg.rem_euclid(360.0)
    } else {
        0.0
    };
    ((angle / 45.0).round() as i32) % 8
}

fn draw_arrow(canvas: &mut [[u8; 16]; 16], bucket: i32) {
    let cx = 7.5f32;
    let cy = 7.5f32;
    let dir = match bucket {
        0 => (1.0f32, 0.0f32),
        1 => (0.707f32, -0.707f32),
        2 => (0.0f32, -1.0f32),
        3 => (-0.707f32, -0.707f32),
        4 => (-1.0f32, 0.0f32),
        5 => (-0.707f32, 0.707f32),
        6 => (0.0f32, 1.0f32),
        _ => (0.707f32, 0.707f32),
    };

    // Shaft
    for step in 0..6 {
        let x = (cx + dir.0 * step as f32).round() as i32;
        let y = (cy + dir.1 * step as f32).round() as i32;
        set_px(canvas, x, y);
    }
    // Arrow head
    let tip_x = (cx + dir.0 * 6.5).round() as i32;
    let tip_y = (cy + dir.1 * 6.5).round() as i32;
    set_px(canvas, tip_x, tip_y);
    let left = (-dir.1, dir.0);
    let right = (dir.1, -dir.0);
    set_px(
        canvas,
        (tip_x as f32 - dir.0 * 1.5 + left.0 * 1.5).round() as i32,
        (tip_y as f32 - dir.1 * 1.5 + left.1 * 1.5).round() as i32,
    );
    set_px(
        canvas,
        (tip_x as f32 - dir.0 * 1.5 + right.0 * 1.5).round() as i32,
        (tip_y as f32 - dir.1 * 1.5 + right.1 * 1.5).round() as i32,
    );
    // Center marker
    set_px(canvas, cx.round() as i32, cy.round() as i32);
}

fn set_px(canvas: &mut [[u8; 16]; 16], x: i32, y: i32) {
    if (0..16).contains(&x) && (0..16).contains(&y) {
        canvas[y as usize][x as usize] = 1;
    }
}

fn split_2x2_modules(canvas: &[[u8; 16]; 16]) -> [[u8; 8]; 4] {
    let mut out = [[0u8; 8]; 4];
    for (module_idx, module) in out.iter_mut().enumerate() {
        let module_x = if module_idx % 2 == 0 { 0 } else { 8 };
        let module_y = if module_idx < 2 { 0 } else { 8 };
        for (row, slot) in module.iter_mut().enumerate() {
            let mut row_bits = 0u8;
            for col in 0..8 {
                let x = module_x + col;
                let y = module_y + row;
                if canvas[y][x] != 0 {
                    row_bits |= 1 << (7 - col);
                }
            }
            *slot = row_bits;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{
        draw_arrow, parse_module_order_csv, remap_modules, render_frame_payload, split_2x2_modules,
        Max7219Config, Max7219Scaffold,
    };
    use std::time::{Duration, Instant};

    fn wait_for_file_contains(path: &std::path::Path, needle: &str) -> String {
        let deadline = Instant::now() + Duration::from_millis(250);
        loop {
            if let Ok(contents) = std::fs::read_to_string(path) {
                if contents.contains(needle) {
                    return contents;
                }
            }
            if Instant::now() >= deadline {
                return std::fs::read_to_string(path).expect("expected file to exist");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn arrow_generates_non_empty_frame() {
        let mut canvas = [[0u8; 16]; 16];
        draw_arrow(&mut canvas, 0);
        let modules = split_2x2_modules(&canvas);
        let count = modules
            .iter()
            .flat_map(|m| m.iter())
            .filter(|&&row| row != 0)
            .count();
        assert!(count > 0);
    }

    #[test]
    fn payload_contains_expected_markers() {
        let modules = [[0u8; 8]; 4];
        let payload = render_frame_payload(3, &modules);
        assert!(payload.contains("bucket=3"));
        assert!(payload.contains("module_order=TL,TR,BL,BR"));
        assert!(payload.contains("M0:"));
    }

    #[test]
    fn module_permutation_reorders_expected_slots() {
        let modules = [[0xA0u8; 8], [0xB0u8; 8], [0xC0u8; 8], [0xD0u8; 8]];
        let order = parse_module_order_csv("BR,BL,TR,TL").expect("order should parse");
        let remapped = remap_modules(&modules, &order);
        assert_eq!(remapped[0][0], 0xD0);
        assert_eq!(remapped[1][0], 0xC0);
        assert_eq!(remapped[2][0], 0xB0);
        assert_eq!(remapped[3][0], 0xA0);
    }

    #[test]
    fn invalid_module_permutation_is_rejected() {
        assert!(parse_module_order_csv("TL,TR,TL,BR").is_err());
        assert!(parse_module_order_csv("TL,TR,BR").is_err());
        assert!(parse_module_order_csv("TL,TR,BL,XX").is_err());
    }

    #[test]
    fn health_file_is_written() {
        let tmp = std::env::temp_dir();
        let frame_path = tmp.join(format!(
            "yamnet_max7219_frame_{}_{}.txt",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));
        let health_path = tmp.join(format!(
            "yamnet_max7219_health_{}_{}.txt",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));

        let mut scaffold = Max7219Scaffold::new(Max7219Config {
            frame_path: Some(frame_path.display().to_string()),
            bridge_path: None,
            health_path: Some(health_path.display().to_string()),
            bridge_physical_order: None,
            enable_bridge_remap: false,
        })
        .expect("scaffold should build");

        scaffold
            .update_direction(Some(90.0))
            .expect("update should succeed");

        let health = wait_for_file_contains(&health_path, "status=healthy");
        assert!(health.contains("status=healthy"));
        assert!(health.contains("writer_enqueued=1"));
        assert!(health.contains("writer_processed=1"));
        assert!(health.contains("writer_queue_depth=0"));

        let _ = std::fs::remove_file(frame_path);
        let _ = std::fs::remove_file(health_path);
    }

    #[test]
    fn bridge_path_is_created_if_missing() {
        let tmp = std::env::temp_dir();
        let bridge_path = tmp.join(format!(
            "yamnet_max7219_bridge_{}_{}.in",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));
        let _ = std::fs::remove_file(&bridge_path);

        let scaffold = Max7219Scaffold::new(Max7219Config {
            frame_path: None,
            bridge_path: Some(bridge_path.display().to_string()),
            health_path: None,
            bridge_physical_order: None,
            enable_bridge_remap: false,
        })
        .expect("scaffold should create missing bridge path");
        assert!(scaffold.enabled());
        assert!(bridge_path.exists());

        let _ = std::fs::remove_file(bridge_path);
    }

    #[test]
    fn bridge_remap_applies_only_when_enabled() {
        let tmp = std::env::temp_dir();
        let bridge_disabled = tmp.join(format!(
            "yamnet_max7219_bridge_disabled_{}_{}.in",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));
        let bridge_enabled = tmp.join(format!(
            "yamnet_max7219_bridge_enabled_{}_{}.in",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));

        let mut disabled = Max7219Scaffold::new(Max7219Config {
            frame_path: None,
            bridge_path: Some(bridge_disabled.display().to_string()),
            health_path: None,
            bridge_physical_order: Some("BR,BL,TR,TL".to_string()),
            enable_bridge_remap: false,
        })
        .expect("disabled scaffold should build");
        disabled
            .update_direction(Some(0.0))
            .expect("disabled update should succeed");
        let disabled_payload = wait_for_file_contains(&bridge_disabled, "module_order=TL,TR,BL,BR");
        assert!(disabled_payload.contains("module_order=TL,TR,BL,BR"));

        let mut enabled = Max7219Scaffold::new(Max7219Config {
            frame_path: None,
            bridge_path: Some(bridge_enabled.display().to_string()),
            health_path: None,
            bridge_physical_order: Some("BR,BL,TR,TL".to_string()),
            enable_bridge_remap: true,
        })
        .expect("enabled scaffold should build");
        enabled
            .update_direction(Some(0.0))
            .expect("enabled update should succeed");
        let enabled_payload = wait_for_file_contains(&bridge_enabled, "module_order=BR,BL,TR,TL");
        assert!(enabled_payload.contains("module_order=BR,BL,TR,TL"));

        let _ = std::fs::remove_file(bridge_disabled);
        let _ = std::fs::remove_file(bridge_enabled);
    }
}
