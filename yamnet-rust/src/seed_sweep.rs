use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SweepRun {
    pub seed: u64,
    pub artifact_path: String,
    pub eval_report_path: String,
    pub train_balanced_f1: f64,
    pub train_f1_pos: f64,
    pub det_balanced_f1: f64,
    pub det_f1_pos: f64,
    pub det_threshold_on: f64,
    pub det_threshold_off: f64,
    pub det_threshold_sweep: Value,
}

pub fn parse_csv_ints(raw: &str) -> Result<Vec<u64>> {
    let out = raw
        .split(',')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(|token| {
            token
                .parse::<u64>()
                .with_context(|| format!("parse seed {token:?}"))
        })
        .collect::<Result<Vec<_>>>()?;
    if out.is_empty() {
        bail!("no seeds provided");
    }
    Ok(out)
}

pub fn parse_csv_heads(raw: &str) -> Result<Vec<String>> {
    let heads = raw
        .split(',')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(ToOwned::to_owned)
        .collect::<Vec<_>>();
    if heads.is_empty() {
        bail!("no heads provided");
    }
    Ok(heads)
}

pub fn run_cmd(cmd: &[String], cwd: &Path) -> Result<()> {
    if cmd.is_empty() {
        bail!("empty command");
    }
    println!("$ {}", cmd.join(" "));
    let status = Command::new(&cmd[0])
        .args(&cmd[1..])
        .current_dir(cwd)
        .status()
        .with_context(|| format!("run command {}", cmd[0]))?;
    if !status.success() {
        bail!("command failed with status {status}: {}", cmd.join(" "));
    }
    Ok(())
}

pub fn load_json(path: &Path) -> Result<Value> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("parse {}", path.display()))
}

pub fn save_json(path: &Path, payload: &Value) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create parent {}", parent.display()))?;
    }
    std::fs::write(
        path,
        format!("{}\n", serde_json::to_string_pretty(payload)?),
    )
    .with_context(|| format!("write {}", path.display()))
}

pub fn build_train_cmd(args: &SeedSweepArgs, seed: u64, head: &str, out_dir: &Path) -> Vec<String> {
    let mut cmd = vec![
        args.python_bin.clone(),
        "tools/train_custom_heads.py".to_string(),
        "--esc50-root".to_string(),
        args.esc50_root.display().to_string(),
        "--speech-root".to_string(),
        args.speech_root.display().to_string(),
        "--model-onnx".to_string(),
        args.model_onnx.display().to_string(),
        "--output-dir".to_string(),
        out_dir.display().to_string(),
        "--heads".to_string(),
        head.to_string(),
        "--seed".to_string(),
        seed.to_string(),
        "--max-files-per-label".to_string(),
        args.max_files_per_label.to_string(),
        "--max-speech-files".to_string(),
        args.max_speech_files.to_string(),
        "--max-extra-files-per-label".to_string(),
        args.max_extra_files_per_label.to_string(),
        "--augment-copies".to_string(),
        args.augment_copies.to_string(),
        "--negative-ratio".to_string(),
        args.negative_ratio.to_string(),
        "--hard-negative-boost".to_string(),
        args.hard_negative_boost.to_string(),
        "--speech-val-ratio".to_string(),
        args.speech_val_ratio.to_string(),
        "--mix-fire-aug".to_string(),
        args.mix_fire_aug.to_string(),
        "--embed-batch-size".to_string(),
        args.embed_batch_size.to_string(),
        "--progress-every".to_string(),
        args.progress_every.to_string(),
        "--calibration".to_string(),
        args.calibration.clone(),
        "--threshold-grid-points".to_string(),
        args.threshold_grid_points.to_string(),
        "--hysteresis-gap".to_string(),
        args.hysteresis_gap.to_string(),
        "--ensemble-members".to_string(),
        args.ensemble_members.to_string(),
        "--ensemble-seed-stride".to_string(),
        args.ensemble_seed_stride.to_string(),
        "--ensemble-bootstrap-ratio".to_string(),
        args.ensemble_bootstrap_ratio.to_string(),
    ];
    for extra_root in &args.extra_audio_root {
        cmd.push("--extra-audio-root".to_string());
        cmd.push(extra_root.display().to_string());
    }
    if let Some(label_pack_config) = &args.label_pack_config {
        cmd.push("--label-pack-config".to_string());
        cmd.push(label_pack_config.display().to_string());
    }
    cmd
}

pub fn build_eval_cmd(
    args: &SeedSweepArgs,
    head: &str,
    artifact_dir: &Path,
    out_json: &Path,
    out_thresholds: &Path,
) -> Vec<String> {
    let mut cmd = vec![
        args.python_bin.clone(),
        "tools/eval_custom_heads.py".to_string(),
        "--esc50-root".to_string(),
        args.esc50_root.display().to_string(),
        "--speech-root".to_string(),
        args.speech_root.display().to_string(),
        "--model-onnx".to_string(),
        args.model_onnx.display().to_string(),
        "--artifact-dir".to_string(),
        artifact_dir.display().to_string(),
        "--heads".to_string(),
        head.to_string(),
        "--seed".to_string(),
        args.eval_seed.to_string(),
        "--max-files-per-label".to_string(),
        args.max_files_per_label.to_string(),
        "--max-speech-files".to_string(),
        args.max_speech_files.to_string(),
        "--max-extra-files-per-label".to_string(),
        args.max_extra_files_per_label.to_string(),
        "--negative-ratio".to_string(),
        args.negative_ratio.to_string(),
        "--embed-batch-size".to_string(),
        args.embed_batch_size.to_string(),
        "--progress-every".to_string(),
        args.progress_every.to_string(),
        "--speech-val-ratio".to_string(),
        args.speech_val_ratio.to_string(),
        "--threshold-grid-points".to_string(),
        args.threshold_grid_points.to_string(),
        "--output-json".to_string(),
        out_json.display().to_string(),
        "--thresholds-out".to_string(),
        out_thresholds.display().to_string(),
    ];
    for extra_root in &args.extra_audio_root {
        cmd.push("--extra-audio-root".to_string());
        cmd.push(extra_root.display().to_string());
    }
    if let Some(label_pack_config) = &args.label_pack_config {
        cmd.push("--label-pack-config".to_string());
        cmd.push(label_pack_config.display().to_string());
    }
    cmd
}

pub fn choose_best_run(runs: &[SweepRun]) -> Result<&SweepRun> {
    runs.iter()
        .max_by(|left, right| {
            left.det_balanced_f1
                .total_cmp(&right.det_balanced_f1)
                .then_with(|| left.det_f1_pos.total_cmp(&right.det_f1_pos))
        })
        .ok_or_else(|| anyhow::anyhow!("no runs to choose from"))
}

#[derive(Clone, Debug)]
pub struct SeedSweepArgs {
    pub python_bin: String,
    pub eval_seed: u64,
    pub esc50_root: PathBuf,
    pub speech_root: PathBuf,
    pub extra_audio_root: Vec<PathBuf>,
    pub model_onnx: PathBuf,
    pub label_pack_config: Option<PathBuf>,
    pub max_files_per_label: u64,
    pub max_speech_files: u64,
    pub max_extra_files_per_label: u64,
    pub augment_copies: u64,
    pub negative_ratio: f64,
    pub hard_negative_boost: f64,
    pub speech_val_ratio: f64,
    pub mix_fire_aug: u64,
    pub embed_batch_size: u64,
    pub progress_every: u64,
    pub threshold_grid_points: u64,
    pub hysteresis_gap: f64,
    pub calibration: String,
    pub ensemble_members: u64,
    pub ensemble_seed_stride: u64,
    pub ensemble_bootstrap_ratio: f64,
}
