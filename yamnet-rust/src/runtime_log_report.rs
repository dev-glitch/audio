use crate::runtime_log_tools::{
    candidate_texts, json_string, merge_runtime_rows, read_csv_rows, read_jsonl_rows,
};
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

pub const DEFAULT_RECOGNITION: &str = "/tmp/yamnet-orangepi-recognition.csv";
pub const DEFAULT_DOA: &str = "/tmp/yamnet-orangepi-doa.csv";
pub const DEFAULT_MULTI: &str = "/tmp/yamnet-orangepi-multi-source.jsonl";

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RunPaths {
    pub recognition_csv: String,
    pub doa_csv: String,
    pub multi_source_jsonl: String,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct FilesPresent {
    pub recognition_csv: bool,
    pub doa_csv: bool,
    pub multi_source_jsonl: bool,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RowCounts {
    pub recognition: usize,
    pub doa: usize,
    pub multi_source: usize,
    pub merged: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct TimestampOverlap {
    pub recognition_only: usize,
    pub doa_only: usize,
    pub multi_only: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct DoaSummary {
    pub status_counts: BTreeMap<String, usize>,
    pub status_ratios: BTreeMap<String, f64>,
    pub reason_counts: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct SourcesSummary {
    pub count_distribution: BTreeMap<String, usize>,
    pub max_observed_sources: usize,
    pub blank_source_frames: usize,
    pub blank_source_rate: f64,
    pub multi_source_frames: usize,
    pub multi_source_rate: f64,
    pub candidate_churn_events: usize,
    pub candidate_churn_rate: f64,
    pub source_type_distribution: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CustomHeadsSummary {
    pub frames_with_custom_heads: usize,
    pub silence_dominant_activations: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RunSummary {
    pub name: String,
    pub paths: RunPaths,
    pub files_present: FilesPresent,
    pub row_counts: RowCounts,
    pub timestamp_overlap: TimestampOverlap,
    pub doa: DoaSummary,
    pub sources: SourcesSummary,
    pub custom_heads: CustomHeadsSummary,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ReportThresholds {
    pub require_multi_source_log: bool,
    pub max_observed_sources: Option<usize>,
    pub max_silence_custom_head_activations: Option<usize>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ReportTotals {
    pub runs: usize,
    pub merged_frames: usize,
    pub blank_source_frames: usize,
    pub multi_source_frames: usize,
    pub silence_dominant_custom_head_activations: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RuntimeLogReport {
    pub ok: bool,
    pub thresholds: ReportThresholds,
    pub totals: ReportTotals,
    pub runs: Vec<RunSummary>,
    pub failures: Vec<String>,
}

pub fn summarize_run(
    name: &str,
    recognition_csv: &Path,
    doa_csv: &Path,
    multi_source_jsonl: &Path,
) -> anyhow::Result<RunSummary> {
    let recognition_rows = read_csv_rows(recognition_csv)?;
    let doa_rows = read_csv_rows(doa_csv)?;
    let multi_rows = read_jsonl_rows(multi_source_jsonl)?;
    let merged = merge_runtime_rows(&recognition_rows, &doa_rows, &multi_rows);

    let rec_timestamps = recognition_rows
        .iter()
        .filter_map(|row| row.get("timestamp_ms").cloned())
        .collect::<HashSet<_>>();
    let doa_timestamps = doa_rows
        .iter()
        .filter_map(|row| row.get("timestamp_ms").cloned())
        .collect::<HashSet<_>>();
    let multi_timestamps = multi_rows
        .iter()
        .filter_map(|row| row.get("timestamp_ms"))
        .filter_map(value_to_string)
        .collect::<HashSet<_>>();
    let overlap_timestamps = rec_timestamps
        .intersection(&doa_timestamps)
        .cloned()
        .collect::<HashSet<_>>();

    let mut status_counts = HashMap::new();
    let mut reason_counts = HashMap::new();
    let mut source_count_distribution = HashMap::new();
    let mut source_type_distribution = HashMap::new();
    let mut blank_source_frames = 0usize;
    let mut multi_source_frames = 0usize;
    let mut candidate_churn_events = 0usize;
    let mut silence_custom_head_activations = 0usize;
    let mut custom_head_frames = 0usize;
    let mut last_signature: Option<Vec<String>> = None;

    for frame in &merged {
        let rec = &frame.recognition;
        let doa = &frame.doa;
        let multi = frame.multi_source.as_ref();

        let doa_status = doa
            .get("status")
            .map(String::as_str)
            .unwrap_or("missing")
            .trim();
        let doa_status = if doa_status.is_empty() {
            "missing"
        } else {
            doa_status
        };
        bump(&mut status_counts, doa_status.to_string());

        let doa_reason = doa
            .get("reason")
            .map(String::as_str)
            .unwrap_or("missing")
            .trim();
        let doa_reason = if doa_reason.is_empty() {
            "missing"
        } else {
            doa_reason
        };
        bump(&mut reason_counts, doa_reason.to_string());

        let signature = candidate_texts(multi);
        bump(&mut source_count_distribution, signature.len().to_string());
        if signature.is_empty() {
            blank_source_frames += 1;
        }
        if signature.len() >= 2 {
            multi_source_frames += 1;
        }
        if let Some(previous) = &last_signature {
            if previous != &signature {
                candidate_churn_events += 1;
            }
        }
        last_signature = Some(signature);

        if let Some(multi) = multi {
            if let Some(Value::Array(candidates)) = multi.get("candidates") {
                for candidate in candidates {
                    if let Value::Object(candidate) = candidate {
                        let source_type =
                            json_string(candidate, "source_type").unwrap_or("unknown");
                        let source_type = if source_type.trim().is_empty() {
                            "unknown"
                        } else {
                            source_type
                        };
                        bump(&mut source_type_distribution, source_type.to_string());
                    }
                }
            }
        }

        let custom_heads = rec
            .get("custom_heads")
            .map(String::as_str)
            .unwrap_or("")
            .trim();
        if !custom_heads.is_empty() {
            custom_head_frames += 1;
        }

        let top1_label = rec.get("top1_label").map(String::as_str).unwrap_or("");
        let reason = rec.get("reason").map(String::as_str).unwrap_or("");
        if top1_label == "Silence" && (reason == "custom_head_latched" || !custom_heads.is_empty())
        {
            silence_custom_head_activations += 1;
        }
    }

    let merged_frames = merged.len();
    let max_observed_sources = max_numeric_key(&source_count_distribution);
    let count_distribution = sorted_counts(source_count_distribution);
    let status_counts = sorted_counts(status_counts);
    let status_ratios = status_counts
        .iter()
        .map(|(key, value)| {
            (
                key.clone(),
                if merged_frames == 0 {
                    0.0
                } else {
                    *value as f64 / merged_frames as f64
                },
            )
        })
        .collect();

    Ok(RunSummary {
        name: name.to_string(),
        paths: RunPaths {
            recognition_csv: recognition_csv.display().to_string(),
            doa_csv: doa_csv.display().to_string(),
            multi_source_jsonl: multi_source_jsonl.display().to_string(),
        },
        files_present: FilesPresent {
            recognition_csv: recognition_csv.exists(),
            doa_csv: doa_csv.exists(),
            multi_source_jsonl: multi_source_jsonl.exists(),
        },
        row_counts: RowCounts {
            recognition: recognition_rows.len(),
            doa: doa_rows.len(),
            multi_source: multi_rows.len(),
            merged: merged_frames,
        },
        timestamp_overlap: TimestampOverlap {
            recognition_only: rec_timestamps.difference(&doa_timestamps).count(),
            doa_only: doa_timestamps.difference(&rec_timestamps).count(),
            multi_only: multi_timestamps.difference(&overlap_timestamps).count(),
        },
        doa: DoaSummary {
            status_counts,
            status_ratios,
            reason_counts: sorted_counts(reason_counts),
        },
        sources: SourcesSummary {
            count_distribution,
            max_observed_sources,
            blank_source_frames,
            blank_source_rate: ratio(blank_source_frames, merged_frames),
            multi_source_frames,
            multi_source_rate: ratio(multi_source_frames, merged_frames),
            candidate_churn_events,
            candidate_churn_rate: if merged_frames > 1 {
                candidate_churn_events as f64 / (merged_frames - 1) as f64
            } else {
                0.0
            },
            source_type_distribution: sorted_counts(source_type_distribution),
        },
        custom_heads: CustomHeadsSummary {
            frames_with_custom_heads: custom_head_frames,
            silence_dominant_activations: silence_custom_head_activations,
        },
    })
}

pub fn collect_run_summaries(
    run_dir: Option<&Path>,
    scores_dir: Option<&Path>,
    recognition_csv: &Path,
    doa_csv: &Path,
    multi_source_jsonl: &Path,
) -> anyhow::Result<Vec<RunSummary>> {
    if let Some(scores_dir) = scores_dir {
        let mut summaries = Vec::new();
        let mut children = std::fs::read_dir(scores_dir)?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .filter(|path| path.is_dir())
            .collect::<Vec<_>>();
        children.sort();

        for child in children {
            let rec = child.join("recognition.csv");
            let doa = child.join("doa.csv");
            let multi = child.join("multi_source.jsonl");
            if !rec.exists() && !doa.exists() && !multi.exists() {
                continue;
            }
            summaries.push(summarize_run(
                child
                    .file_name()
                    .and_then(|name| name.to_str())
                    .unwrap_or("run"),
                &rec,
                &doa,
                &multi,
            )?);
        }
        return Ok(summaries);
    }

    if let Some(run_dir) = run_dir {
        return Ok(vec![summarize_run(
            run_dir
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("run"),
            &run_dir.join("recognition.csv"),
            &run_dir.join("doa.csv"),
            &run_dir.join("multi_source.jsonl"),
        )?]);
    }

    Ok(vec![summarize_run(
        "runtime_logs",
        recognition_csv,
        doa_csv,
        multi_source_jsonl,
    )?])
}

pub fn evaluate_failures(summaries: &[RunSummary], thresholds: &ReportThresholds) -> Vec<String> {
    let mut failures = Vec::new();
    for summary in summaries {
        let name = &summary.name;
        if !summary.files_present.recognition_csv {
            failures.push(format!("{name}: missing recognition CSV"));
        }
        if !summary.files_present.doa_csv {
            failures.push(format!("{name}: missing DoA CSV"));
        }
        if thresholds.require_multi_source_log && !summary.files_present.multi_source_jsonl {
            failures.push(format!("{name}: missing multi-source JSONL"));
        }
        if let Some(limit) = thresholds.max_observed_sources {
            let observed = summary.sources.max_observed_sources;
            if observed > limit {
                failures.push(format!(
                    "{name}: observed {observed} retained sources, exceeds limit {limit}"
                ));
            }
        }
        if let Some(limit) = thresholds.max_silence_custom_head_activations {
            let activations = summary.custom_heads.silence_dominant_activations;
            if activations > limit {
                failures.push(format!(
                    "{name}: silence-dominant custom-head activations {activations} exceed limit {limit}"
                ));
            }
        }
    }
    failures
}

pub fn build_report(summaries: Vec<RunSummary>, thresholds: ReportThresholds) -> RuntimeLogReport {
    let failures = evaluate_failures(&summaries, &thresholds);
    let totals = ReportTotals {
        runs: summaries.len(),
        merged_frames: summaries.iter().map(|item| item.row_counts.merged).sum(),
        blank_source_frames: summaries
            .iter()
            .map(|item| item.sources.blank_source_frames)
            .sum(),
        multi_source_frames: summaries
            .iter()
            .map(|item| item.sources.multi_source_frames)
            .sum(),
        silence_dominant_custom_head_activations: summaries
            .iter()
            .map(|item| item.custom_heads.silence_dominant_activations)
            .sum(),
    };

    RuntimeLogReport {
        ok: failures.is_empty(),
        thresholds,
        totals,
        runs: summaries,
        failures,
    }
}

pub fn build_text_report(report: &RuntimeLogReport) -> String {
    let mut lines = vec![
        format!("runtime_log_report ok={}", report.ok),
        format!("runs={}", report.totals.runs),
        format!("merged_frames={}", report.totals.merged_frames),
        format!("blank_source_frames={}", report.totals.blank_source_frames),
        format!("multi_source_frames={}", report.totals.multi_source_frames),
        format!(
            "thresholds={}",
            serde_json::to_string(&report.thresholds).expect("serialize thresholds")
        ),
    ];

    for run in &report.runs {
        lines.push(format!("[{}]", run.name));
        lines.push(format!(
            "  rows recognition={} doa={} multi={} merged={}",
            run.row_counts.recognition,
            run.row_counts.doa,
            run.row_counts.multi_source,
            run.row_counts.merged
        ));
        lines.push(format!(
            "  doa status={} reason={}",
            serde_json::to_string(&run.doa.status_counts).expect("serialize status counts"),
            serde_json::to_string(&run.doa.reason_counts).expect("serialize reason counts")
        ));
        lines.push(format!(
            "  sources dist={} max={} blank_rate={:.3} multi_rate={:.3} churn_rate={:.3}",
            serde_json::to_string(&run.sources.count_distribution)
                .expect("serialize source count distribution"),
            run.sources.max_observed_sources,
            run.sources.blank_source_rate,
            run.sources.multi_source_rate,
            run.sources.candidate_churn_rate,
        ));
        lines.push(format!(
            "  custom_heads frames={} silence_dominant={}",
            run.custom_heads.frames_with_custom_heads,
            run.custom_heads.silence_dominant_activations
        ));
    }
    for failure in &report.failures {
        lines.push(format!("FAIL: {failure}"));
    }
    format!("{}\n", lines.join("\n"))
}

fn bump(map: &mut HashMap<String, usize>, key: String) {
    *map.entry(key).or_insert(0) += 1;
}

fn max_numeric_key(map: &HashMap<String, usize>) -> usize {
    map.keys()
        .filter_map(|key| key.parse::<usize>().ok())
        .max()
        .unwrap_or(0)
}

fn ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn sorted_counts(counts: HashMap<String, usize>) -> BTreeMap<String, usize> {
    counts.into_iter().collect()
}

fn value_to_string(value: &Value) -> Option<String> {
    match value {
        Value::String(text) if !text.trim().is_empty() => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

pub fn default_paths() -> (PathBuf, PathBuf, PathBuf) {
    (
        PathBuf::from(DEFAULT_RECOGNITION),
        PathBuf::from(DEFAULT_DOA),
        PathBuf::from(DEFAULT_MULTI),
    )
}
