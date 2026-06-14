use anyhow::Context;
use regex::Regex;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const DEFAULT_SOURCES: &[&str] = &[
    "run_uma16_runtime.sh",
    "yamnet-orangepi.env",
    "bootstrap_orangepi_headless.sh",
];

#[derive(Clone, Copy, Debug)]
struct FieldSpec {
    key: &'static str,
    runtime_default: &'static str,
    cli_default: Option<&'static str>,
    sources: &'static [&'static str],
    require_cli: bool,
}

const FIELDS: &[FieldSpec] = &[
    FieldSpec {
        key: "input_device",
        runtime_default: "uma",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "channel_mode",
        runtime_default: "first",
        cli_default: Some("first"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "input_gain",
        runtime_default: "16",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "mic_preset",
        runtime_default: "uma16",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "spatial_channels",
        runtime_default: "16",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "spatial_channel_map",
        runtime_default: "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "num_beams",
        runtime_default: "3",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "hop_sec",
        runtime_default: "0.48",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "startup_silence_sec",
        runtime_default: "0",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "startup_silence_rms",
        runtime_default: "0.0015",
        cli_default: Some("0.0015"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "min_rms",
        runtime_default: "0.0001",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_min_rms",
        runtime_default: "0.0002",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_min_confidence",
        runtime_default: "0.00002",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_min_valid_pairs",
        runtime_default: "1",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_smooth_alpha",
        runtime_default: "0.70",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_hold_frames",
        runtime_default: "2",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_sector",
        runtime_default: "full",
        cli_default: Some("full"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_output_frame",
        runtime_default: "uma16-board",
        cli_default: Some("internal"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_offset_deg",
        runtime_default: "-7",
        cli_default: Some("0.0"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_room_profile",
        runtime_default: "small",
        cli_default: Some("small"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_lag_mode",
        runtime_default: "gcc-phat",
        cli_default: Some("gcc-phat"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_band_voting",
        runtime_default: "off",
        cli_default: Some("on"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_band_count",
        runtime_default: "1",
        cli_default: Some("3"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_beam_scan",
        runtime_default: "off",
        cli_default: Some("on"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_beam_scan_step_deg",
        runtime_default: "5",
        cli_default: Some("5.0"),
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_inlier_threshold_samples",
        runtime_default: "10",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_jump_guard_deg",
        runtime_default: "15",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_jump_confirm_frames",
        runtime_default: "12",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "multi_source",
        runtime_default: "on",
        cli_default: None,
        sources: &["run_uma16_runtime.sh", "yamnet-orangepi.env"],
        require_cli: false,
    },
    FieldSpec {
        key: "max_sources",
        runtime_default: "3",
        cli_default: None,
        sources: &["run_uma16_runtime.sh", "yamnet-orangepi.env"],
        require_cli: false,
    },
    FieldSpec {
        key: "multi_source_log_file",
        runtime_default: "/tmp/yamnet-orangepi-multi-source.jsonl",
        cli_default: None,
        sources: &["run_uma16_runtime.sh", "yamnet-orangepi.env"],
        require_cli: false,
    },
    FieldSpec {
        key: "recognition_log_file",
        runtime_default: "/tmp/yamnet-orangepi-recognition.csv",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
    FieldSpec {
        key: "doa_log_file",
        runtime_default: "/tmp/yamnet-orangepi-doa.csv",
        cli_default: None,
        sources: DEFAULT_SOURCES,
        require_cli: true,
    },
];

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate lives under repo root")
        .to_path_buf()
}

pub fn cli_path() -> PathBuf {
    repo_root().join("yamnet-rust/src/cli.rs")
}

pub fn run_script_path() -> PathBuf {
    repo_root().join("tools/orangepi/run_uma16_runtime.sh")
}

pub fn env_path() -> PathBuf {
    repo_root().join("tools/orangepi/yamnet-orangepi.env")
}

pub fn bootstrap_path() -> PathBuf {
    repo_root().join("tools/orangepi/bootstrap_orangepi_headless.sh")
}

pub fn check_defaults() -> anyhow::Result<Vec<String>> {
    let cli_text = std::fs::read_to_string(cli_path()).context("read cli.rs")?;
    let run_text =
        std::fs::read_to_string(run_script_path()).context("read run_uma16_runtime.sh")?;
    let env_text = std::fs::read_to_string(env_path()).context("read yamnet-orangepi.env")?;
    let bootstrap_text =
        std::fs::read_to_string(bootstrap_path()).context("read bootstrap_orangepi_headless.sh")?;
    Ok(check_defaults_from_text(
        &cli_text,
        &run_text,
        &env_text,
        &bootstrap_text,
    ))
}

pub fn check_defaults_from_text(
    cli_text: &str,
    run_text: &str,
    env_text: &str,
    bootstrap_text: &str,
) -> Vec<String> {
    let cli_fields = parse_cli_fields(cli_text);
    let run_defaults = parse_run_script_defaults(run_text);
    let env_defaults = parse_env_defaults(env_text);
    let bootstrap_defaults = parse_bootstrap_defaults(bootstrap_text);

    let runtime_sources = [
        ("run_uma16_runtime.sh", run_defaults),
        ("yamnet-orangepi.env", env_defaults),
        ("bootstrap_orangepi_headless.sh", bootstrap_defaults),
    ];

    let mut issues = Vec::new();
    for field in FIELDS {
        if field.require_cli && !cli_fields.contains_key(field.key) {
            issues.push(format!("cli.rs is missing field '{}'", field.key));
            continue;
        }

        if field.require_cli {
            if let Some(expected_cli) = field.cli_default {
                let actual = cli_fields.get(field.key).and_then(|value| value.as_deref());
                if actual != Some(expected_cli) {
                    issues.push(format!(
                        "cli.rs default for '{}' changed: expected {:?}, got {:?}",
                        field.key, expected_cli, actual
                    ));
                }
            }
        }

        for source_name in field.sources {
            let actual = runtime_sources
                .iter()
                .find_map(|(name, defaults)| {
                    (*name == *source_name).then_some(defaults.get(field.key))
                })
                .flatten()
                .map(String::as_str);
            if actual != Some(field.runtime_default) {
                issues.push(format!(
                    "{} default for '{}' drifted: expected {:?}, got {:?}",
                    source_name, field.key, field.runtime_default, actual
                ));
            }
        }
    }

    issues
}

pub fn parse_cli_fields(text: &str) -> BTreeMap<String, Option<String>> {
    let pattern = Regex::new(r"#\[arg\((?P<attrs>.*?)\)\]\s+pub\(crate\)\s+(?P<field>\w+):")
        .expect("valid CLI regex");
    let mut fields = BTreeMap::new();
    for caps in pattern.captures_iter(text) {
        let field = caps
            .name("field")
            .expect("field capture")
            .as_str()
            .to_string();
        let attrs = caps.name("attrs").expect("attrs capture").as_str();
        fields.insert(field, extract_attr_default(attrs));
    }
    fields
}

pub fn parse_env_defaults(text: &str) -> BTreeMap<String, String> {
    let mut defaults = BTreeMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !line.starts_with("YAMNET_") {
            continue;
        }
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let key = name.trim_start_matches("YAMNET_").to_ascii_lowercase();
        defaults.insert(key, value.to_string());
    }
    defaults
}

pub fn parse_run_script_defaults(text: &str) -> BTreeMap<String, String> {
    let pattern = Regex::new(
        r#"^(?P<name>[A-Z0-9_]+)="\$\{YAMNET_(?P<env>[A-Z0-9_]+):-?(?P<value>[^"]*)\}"$"#,
    )
    .expect("valid run-script regex");

    let mut defaults = BTreeMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        let Some(caps) = pattern.captures(line) else {
            continue;
        };
        defaults.insert(
            caps.name("env")
                .expect("env capture")
                .as_str()
                .to_ascii_lowercase(),
            caps.name("value")
                .expect("value capture")
                .as_str()
                .to_string(),
        );
    }
    defaults
}

pub fn parse_bootstrap_defaults(text: &str) -> BTreeMap<String, String> {
    let assign_pattern =
        Regex::new(r#"^(?P<name>[A-Z0-9_]+)="\$\{(?P<var>[A-Z0-9_]+):-?(?P<value>[^"]*)\}"$"#)
            .expect("valid bootstrap regex");

    let mut vars_seen = BTreeMap::new();
    let mut defaults = BTreeMap::new();
    let mut in_defaults = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        if !in_defaults {
            if let Some(caps) = assign_pattern.captures(line) {
                let name = caps
                    .name("name")
                    .expect("name capture")
                    .as_str()
                    .to_string();
                let var = caps.name("var").expect("var capture").as_str().to_string();
                let value = caps
                    .name("value")
                    .expect("value capture")
                    .as_str()
                    .to_string();
                vars_seen.insert(name, value.clone());
                vars_seen.insert(var, value);
            }
            if line == "LIVE_ARGS_DEFAULT=(" {
                in_defaults = true;
            }
            continue;
        }

        if line == ")" {
            break;
        }
        if !line.starts_with("--") {
            continue;
        }

        let Ok(parts) = shell_words::split(line) else {
            continue;
        };
        if parts.is_empty() {
            continue;
        }
        if let Some((flag, value)) = parts[0].split_once('=') {
            let key = flag.trim_start_matches("--").replace('-', "_");
            defaults.insert(key, resolve_token(value, &vars_seen));
            continue;
        }
        let key = parts[0].trim_start_matches("--").replace('-', "_");
        if parts.len() > 1 {
            defaults.insert(key, resolve_token(&parts[1], &vars_seen));
        }
    }

    defaults
}

fn extract_attr_default(attrs: &str) -> Option<String> {
    let value_t = Regex::new(r"default_value_t\s*=\s*([^,\]]+)")
        .expect("valid default_value_t regex")
        .captures(attrs)
        .and_then(|caps| caps.get(1))
        .map(|value| normalize_cli_default(value.as_str()));
    if value_t.is_some() {
        return value_t;
    }

    Regex::new(r#"default_value\s*=\s*"([^"]*)""#)
        .expect("valid default_value regex")
        .captures(attrs)
        .and_then(|caps| caps.get(1))
        .map(|value| value.as_str().to_string())
}

fn normalize_cli_default(raw: &str) -> String {
    let value = raw.trim();
    if let Some((_, variant)) = value.split_once("::") {
        if variant == "GccPhat" {
            return "gcc-phat".to_string();
        }
        return variant.replace('_', "-").to_ascii_lowercase();
    }
    if value.starts_with('"') && value.ends_with('"') && value.len() >= 2 {
        return value[1..value.len() - 1].to_string();
    }
    value.to_string()
}

fn resolve_token(token: &str, variables: &BTreeMap<String, String>) -> String {
    if let Some(name) = token
        .strip_prefix("${")
        .and_then(|value| value.strip_suffix('}'))
    {
        return variables
            .get(name)
            .cloned()
            .unwrap_or_else(|| token.to_string());
    }
    token.to_string()
}
