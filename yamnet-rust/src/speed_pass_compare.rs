use anyhow::{anyhow, Context};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SpeedPassEntry {
    pub name: String,
    pub ok: bool,
    pub failures: Vec<String>,
    pub metrics: Value,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SpeedPassReport {
    pub ok: bool,
    pub baseline_dir: Option<String>,
    pub current_dir: String,
    pub entries: Vec<SpeedPassEntry>,
    pub failures: Vec<String>,
}

pub fn load_json(path: &Path) -> anyhow::Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

pub fn percent_regression(baseline: f64, candidate: f64) -> f64 {
    if baseline <= 0.0 {
        if candidate <= 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (candidate - baseline) * 100.0 / baseline
    }
}

pub fn compare_pair(
    name: &str,
    baseline: &Value,
    candidate: &Value,
    max_regression_pct: f64,
    min_regression_ms: f64,
    max_deadline_miss_pct: f64,
) -> anyhow::Result<SpeedPassEntry> {
    let mut failures = Vec::new();

    for key in ["hop_sec", "batch_size", "model"] {
        if baseline.get(key) != candidate.get(key) {
            failures.push(format!(
                "{} mismatch: baseline={:?} candidate={:?}",
                key,
                baseline.get(key),
                candidate.get(key)
            ));
        }
    }

    let mut metrics = Map::new();
    for (metric_name, path) in [
        ("fft", ["timings", "fft"]),
        ("inference", ["timings", "inference"]),
        ("stage", ["timings", "stage"]),
    ] {
        let baseline_stats = resolve_path(baseline, &path)?;
        let candidate_stats = resolve_path(candidate, &path)?;
        let baseline_mean =
            as_f64(resolve_path(baseline_stats, &["mean_ms"])?).context("baseline mean_ms")?;
        let candidate_mean =
            as_f64(resolve_path(candidate_stats, &["mean_ms"])?).context("candidate mean_ms")?;
        let baseline_p95 =
            as_f64(resolve_path(baseline_stats, &["p95_ms"])?).context("baseline p95_ms")?;
        let candidate_p95 =
            as_f64(resolve_path(candidate_stats, &["p95_ms"])?).context("candidate p95_ms")?;
        let regression_pct = percent_regression(baseline_p95, candidate_p95);
        let regression_ms = candidate_p95 - baseline_p95;

        metrics.insert(
            metric_name.to_string(),
            json!({
                "baseline_mean_ms": baseline_mean,
                "baseline_p95_ms": baseline_p95,
                "candidate_mean_ms": candidate_mean,
                "candidate_p95_ms": candidate_p95,
                "regression_pct": regression_pct,
                "regression_ms": regression_ms,
            }),
        );

        if regression_pct > max_regression_pct && regression_ms > min_regression_ms {
            failures.push(format!(
                "{metric_name} p95 regression {regression_pct:.2}% / {regression_ms:.3} ms exceeds thresholds"
            ));
        }
    }

    let deadline_miss_pct = candidate
        .get("deadline_miss_pct")
        .map(as_f64)
        .transpose()?
        .unwrap_or(0.0);
    metrics.insert("deadline_miss_pct".to_string(), json!(deadline_miss_pct));
    if deadline_miss_pct > max_deadline_miss_pct {
        failures.push(format!(
            "deadline_miss_pct {deadline_miss_pct:.2}% exceeds {max_deadline_miss_pct:.2}%"
        ));
    }

    Ok(SpeedPassEntry {
        name: name.to_string(),
        ok: failures.is_empty(),
        failures,
        metrics: Value::Object(metrics),
    })
}

pub fn build_directory_report(
    current_dir: &Path,
    baseline_dir: Option<&Path>,
    max_regression_pct: f64,
    min_regression_ms: f64,
    max_deadline_miss_pct: f64,
) -> anyhow::Result<SpeedPassReport> {
    let mut entries = Vec::new();
    let mut failures = Vec::new();

    for current_path in collect_summary_files(current_dir)? {
        let current = load_json(&current_path)?;
        let entry = if let Some(baseline_dir) = baseline_dir {
            let baseline_path = baseline_dir.join(
                current_path
                    .file_name()
                    .expect("summary file has file name"),
            );
            if !baseline_path.exists() {
                SpeedPassEntry {
                    name: current_path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("summary.json")
                        .to_string(),
                    ok: false,
                    failures: vec![format!(
                        "missing baseline file: {}",
                        baseline_path.display()
                    )],
                    metrics: Value::Object(Map::new()),
                }
            } else {
                compare_pair(
                    current_path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("summary.json"),
                    &load_json(&baseline_path)?,
                    &current,
                    max_regression_pct,
                    min_regression_ms,
                    max_deadline_miss_pct,
                )?
            }
        } else {
            SpeedPassEntry {
                name: current_path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("summary.json")
                    .to_string(),
                ok: true,
                failures: Vec::new(),
                metrics: json!({
                    "fft_p95_ms": resolve_path(&current, &["timings", "fft", "p95_ms"]).and_then(as_f64)?,
                    "inference_p95_ms": resolve_path(&current, &["timings", "inference", "p95_ms"]).and_then(as_f64)?,
                    "stage_p95_ms": resolve_path(&current, &["timings", "stage", "p95_ms"]).and_then(as_f64)?,
                    "deadline_miss_pct": current.get("deadline_miss_pct").map(as_f64).transpose()?.unwrap_or(0.0),
                }),
            }
        };
        failures.extend(
            entry
                .failures
                .iter()
                .map(|message| format!("{}: {message}", entry.name)),
        );
        entries.push(entry);
    }

    Ok(SpeedPassReport {
        ok: failures.is_empty(),
        baseline_dir: baseline_dir.map(|path| path.display().to_string()),
        current_dir: current_dir.display().to_string(),
        entries,
        failures,
    })
}

pub fn build_text_report(report: &SpeedPassReport) -> String {
    let mut lines = vec![
        format!("speed_pass report ok={}", report.ok),
        format!("current_dir={}", report.current_dir),
    ];
    if let Some(baseline_dir) = &report.baseline_dir {
        lines.push(format!("baseline_dir={baseline_dir}"));
    }

    for entry in &report.entries {
        lines.push(format!("[{}] ok={}", entry.name, entry.ok));
        if let Some(metrics) = entry.metrics.as_object() {
            for metric_name in ["fft", "inference", "stage"] {
                if let Some(metric) = metrics.get(metric_name).and_then(Value::as_object) {
                    lines.push(format!(
                        "  - {metric_name} p95 baseline={:.3}ms candidate={:.3}ms delta={:+.3}ms ({:+.2}%)",
                        metric
                            .get("baseline_p95_ms")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        metric
                            .get("candidate_p95_ms")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        metric
                            .get("regression_ms")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        metric
                            .get("regression_pct")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                    ));
                }
            }
            for metric_name in ["fft_p95_ms", "inference_p95_ms", "stage_p95_ms"] {
                if let Some(value) = metrics.get(metric_name).and_then(Value::as_f64) {
                    lines.push(format!("  - {metric_name}={value:.3}ms"));
                }
            }
            if let Some(value) = metrics.get("deadline_miss_pct").and_then(Value::as_f64) {
                lines.push(format!("  - deadline_miss_pct={value:.2}%"));
            }
        }
        for failure in &entry.failures {
            lines.push(format!("  - {failure}"));
        }
    }

    format!("{}\n", lines.join("\n"))
}

fn collect_summary_files(directory: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut children = std::fs::read_dir(directory)?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .collect::<Vec<_>>();
    children.sort();

    for path in children {
        if !path.is_file() {
            continue;
        }
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .map(|name| name.ends_with("_report.json"))
            .unwrap_or(false)
        {
            continue;
        }
        let Ok(payload) = load_json(&path) else {
            continue;
        };
        if resolve_path(&payload, &["timings", "stage"]).is_ok()
            && resolve_path(&payload, &["timings", "inference"]).is_ok()
        {
            files.push(path);
        }
    }

    Ok(files)
}

fn resolve_path<'a>(value: &'a Value, path: &[&str]) -> anyhow::Result<&'a Value> {
    let mut current = value;
    for key in path {
        current = current
            .get(*key)
            .ok_or_else(|| anyhow!("missing key {}", path.join(".")))?;
    }
    Ok(current)
}

fn as_f64(value: &Value) -> anyhow::Result<f64> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| anyhow!("value is not representable as f64")),
        Value::String(text) => text
            .parse::<f64>()
            .with_context(|| format!("parse float from {text:?}")),
        _ => Err(anyhow!("value is not numeric: {value:?}")),
    }
}
