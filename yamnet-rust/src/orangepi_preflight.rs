use crate::orangepi_defaults::{
    check_defaults, env_path, parse_env_defaults, parse_run_script_defaults, repo_root,
    run_script_path,
};
use crate::runtime_log_report::{DEFAULT_DOA, DEFAULT_MULTI, DEFAULT_RECOGNITION};
use anyhow::Context;
use regex::Regex;
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const DEFAULT_TARGET_TRIPLE: &str = "aarch64-unknown-linux-gnu";
pub const EXPECTED_EXEC_START: &str = "/home/orangepi/yamnet/tools/orangepi/run_uma16_runtime.sh";
pub const EXPECTED_EXEC_START_PRE: &str =
    "/home/orangepi/yamnet/tools/orangepi/verify_runtime_bundle_remote.sh";
pub const VALID_MODES: &[&str] = &["runtime", "bootstrap", "deploy-bundle", "service-install"];

pub fn live_view_wrapper_path() -> PathBuf {
    repo_root().join("tools/orangepi/live_recognition_doa_view.sh")
}

pub fn service_path() -> PathBuf {
    repo_root().join("tools/orangepi/yamnet-orangepi.service")
}

pub fn remote_verify_path() -> PathBuf {
    repo_root().join("tools/orangepi/verify_runtime_bundle_remote.sh")
}

pub fn required_paths_for_mode(mode: &str, target_triple: &str) -> Vec<PathBuf> {
    let root = repo_root();
    let runtime_dir = root.join("yamnet-rust");

    let mut paths = match mode {
        "runtime" => vec![
            root.join("tools/orangepi/run_uma16_runtime.sh"),
            root.join("tools/orangepi/yamnet-orangepi.env"),
            root.join("tools/orangepi/live_recognition_doa_view.sh"),
            root.join("tools/orangepi/yamnet-orangepi.service"),
            root.join("tools/orangepi/verify_runtime_bundle_remote.sh"),
            root.join("yamnet_with_embeddings.onnx"),
            root.join("yamnet_class_map.csv"),
            runtime_dir.join("models/rescue_combined_head.json"),
            runtime_dir.join("src/bin/orangepi_live_view.rs"),
            runtime_dir.join("src/bin/runtime_log_report.rs"),
        ],
        "bootstrap" => vec![
            root.join("tools/orangepi/bootstrap_orangepi_headless.sh"),
            root.join("tools/orangepi/run_uma16_runtime.sh"),
            root.join("tools/orangepi/yamnet-orangepi.env"),
            root.join("tools/orangepi/live_recognition_doa_view.sh"),
            root.join("yamnet_with_embeddings.onnx"),
            root.join("yamnet_class_map.csv"),
            runtime_dir.join("models/rescue_combined_head.json"),
            runtime_dir.join("src/bin/orangepi_preflight.rs"),
            runtime_dir.join("src/bin/runtime_log_report.rs"),
        ],
        "deploy-bundle" => vec![
            root.join("tools/orangepi/deploy_direct_link_bundle.sh"),
            root.join("yamnet_with_embeddings.onnx"),
            root.join("yamnet_class_map.csv"),
            runtime_dir.join("models/rescue_combined_head.json"),
            runtime_dir.join(format!("target/{target_triple}/release/yamnet-rust")),
            runtime_dir.join(format!("target/{target_triple}/release/speed_pass")),
            runtime_dir.join(format!("target/{target_triple}/release/orangepi_live_view")),
        ],
        "service-install" => vec![
            root.join("tools/orangepi/install_runtime_service.sh"),
            root.join("tools/orangepi/run_uma16_runtime.sh"),
            root.join("tools/orangepi/yamnet-orangepi.env"),
            root.join("tools/orangepi/yamnet-orangepi.service"),
            root.join("tools/orangepi/verify_runtime_bundle_remote.sh"),
        ],
        _ => unreachable!("mode must be validated before computing required paths"),
    };
    paths.sort();
    paths
}

pub fn check_preflight(mode: &str, target_triple: &str) -> anyhow::Result<Vec<String>> {
    validate_mode(mode)?;

    let mut issues = Vec::new();

    for path in required_paths_for_mode(mode, target_triple) {
        if !path.exists() {
            issues.push(format!("missing required file: {}", path.display()));
        }
    }

    issues.extend(check_defaults()?);

    let env_defaults = parse_env_defaults(
        &std::fs::read_to_string(env_path()).context("read Orange Pi env file")?,
    );
    let run_defaults = parse_run_script_defaults(
        &std::fs::read_to_string(run_script_path()).context("read runtime launcher")?,
    );
    let wrapper_defaults = parse_live_view_wrapper_defaults(
        &std::fs::read_to_string(live_view_wrapper_path()).context("read live view wrapper")?,
    );
    let service_execs = parse_service_execs(
        &std::fs::read_to_string(service_path()).context("read Orange Pi service")?,
    );

    for field in [
        "recognition_log_file",
        "doa_log_file",
        "multi_source_log_file",
    ] {
        let expected = env_defaults.get(field).map(String::as_str);
        let actual = run_defaults.get(field).map(String::as_str);
        if expected != actual {
            issues.push(format!(
                "launcher/env drift for {:?}: env={:?} run_script={:?}",
                field, expected, actual
            ));
        }
    }

    let expected_live_view = [
        ("recognition_csv", Some(DEFAULT_RECOGNITION)),
        ("doa_csv", Some(DEFAULT_DOA)),
        ("multi_source_jsonl", Some(DEFAULT_MULTI)),
    ];
    for (key, actual) in expected_live_view {
        let expected = match key {
            "recognition_csv" => env_defaults.get("recognition_log_file").map(String::as_str),
            "doa_csv" => env_defaults.get("doa_log_file").map(String::as_str),
            "multi_source_jsonl" => env_defaults
                .get("multi_source_log_file")
                .map(String::as_str),
            _ => None,
        };
        if actual != expected {
            issues.push(format!(
                "orangepi_live_view default for {:?} expected {:?}, got {:?}",
                key, expected, actual
            ));
        }
    }

    let wrapper_multi = wrapper_defaults
        .get("multi_source_jsonl")
        .map(String::as_str);
    let expected_multi = env_defaults
        .get("multi_source_log_file")
        .map(String::as_str);
    if wrapper_multi != expected_multi {
        issues.push(format!(
            "live_recognition_doa_view.sh default multi_source_jsonl expected {:?}, got {:?}",
            expected_multi, wrapper_multi
        ));
    }

    if service_execs.get("ExecStart").map(String::as_str) != Some(EXPECTED_EXEC_START) {
        issues.push(format!(
            "yamnet-orangepi.service ExecStart expected {:?}, got {:?}",
            EXPECTED_EXEC_START,
            service_execs.get("ExecStart")
        ));
    }
    if service_execs.get("ExecStartPre").map(String::as_str) != Some(EXPECTED_EXEC_START_PRE) {
        issues.push(format!(
            "yamnet-orangepi.service ExecStartPre expected {:?}, got {:?}",
            EXPECTED_EXEC_START_PRE,
            service_execs.get("ExecStartPre")
        ));
    }

    Ok(issues)
}

pub fn validate_mode(mode: &str) -> anyhow::Result<()> {
    if VALID_MODES.contains(&mode) {
        return Ok(());
    }
    anyhow::bail!(
        "unsupported Orange Pi preflight mode {:?}; expected one of {}",
        mode,
        VALID_MODES.join(", ")
    );
}

pub fn parse_live_view_wrapper_defaults(text: &str) -> BTreeMap<String, String> {
    let multi_pattern =
        Regex::new(r#"^multi_source_jsonl="(?P<value>[^"]*)"$"#).expect("valid multi-source regex");

    let mut defaults = BTreeMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if let Some(caps) = multi_pattern.captures(line) {
            defaults
                .entry("multi_source_jsonl".to_string())
                .or_insert_with(|| {
                    caps.name("value")
                        .expect("multi capture")
                        .as_str()
                        .to_string()
                });
        }
    }
    defaults
}

pub fn parse_service_execs(text: &str) -> BTreeMap<String, String> {
    let mut execs = BTreeMap::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if let Some((key, value)) = line.split_once('=') {
            if key == "ExecStart" || key == "ExecStartPre" {
                execs.insert(key.to_string(), value.trim().to_string());
            }
        }
    }
    execs
}
