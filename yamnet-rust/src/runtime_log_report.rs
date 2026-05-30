use crate::runtime_log_tools::{
    candidate_texts, json_f64, json_string, merge_runtime_rows, read_csv_rows, read_jsonl_rows,
    JsonRow,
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
    pub primary_swap_events: usize,
    pub primary_swap_rate: f64,
    pub collapse_events: usize,
    pub collapse_rate: f64,
    pub source_type_distribution: BTreeMap<String, usize>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CustomHeadsSummary {
    pub frames_with_custom_heads: usize,
    pub silence_dominant_activations: usize,
}

#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct DistributionSummary {
    pub samples: usize,
    pub mean: Option<f64>,
    pub p50: Option<f64>,
    pub p90: Option<f64>,
    pub p95: Option<f64>,
    pub max: Option<f64>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct TurnSettleSummary {
    pub raw_turn_threshold_deg: f64,
    pub settle_tolerance_deg: f64,
    pub turn_events: usize,
    pub settled_turns: usize,
    pub unresolved_turns: usize,
    pub settled_rate: f64,
    pub settle_frames: DistributionSummary,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct DoaTuningSummary {
    pub sticky_status_frames: usize,
    pub sticky_status_rate: f64,
    pub lag_threshold_deg: f64,
    pub lagged_output_frames: usize,
    pub lagged_output_rate: f64,
    pub raw_output_lag_deg: DistributionSummary,
    pub output_step_deg: DistributionSummary,
    pub held_streak_frames: DistributionSummary,
    pub stale_streak_frames: DistributionSummary,
    pub turn_settle: TurnSettleSummary,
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
    pub tuning: DoaTuningSummary,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ReportThresholds {
    pub require_multi_source_log: bool,
    pub max_observed_sources: Option<usize>,
    pub max_primary_swap_rate: Option<f64>,
    pub max_collapse_rate: Option<f64>,
    pub max_silence_custom_head_activations: Option<usize>,
    pub max_raw_output_lag_p90_deg: Option<f64>,
    pub max_hold_streak_p95_frames: Option<f64>,
    pub max_settle_p90_frames: Option<f64>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct ReportTotals {
    pub runs: usize,
    pub merged_frames: usize,
    pub sticky_status_frames: usize,
    pub lagged_output_frames: usize,
    pub blank_source_frames: usize,
    pub multi_source_frames: usize,
    pub primary_swap_events: usize,
    pub collapse_events: usize,
    pub silence_dominant_custom_head_activations: usize,
    pub turn_events: usize,
    pub settled_turns: usize,
    pub unresolved_turns: usize,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct RuntimeLogReport {
    pub ok: bool,
    pub thresholds: ReportThresholds,
    pub totals: ReportTotals,
    pub runs: Vec<RunSummary>,
    pub failures: Vec<String>,
}

const LAGGED_OUTPUT_THRESHOLD_DEG: f32 = 20.0;
const RAW_TURN_EVENT_THRESHOLD_DEG: f32 = 30.0;
const TURN_SETTLE_TOLERANCE_DEG: f32 = 12.0;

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
    let mut primary_swap_events = 0usize;
    let mut collapse_events = 0usize;
    let mut silence_custom_head_activations = 0usize;
    let mut custom_head_frames = 0usize;
    let mut last_signature: Option<Vec<String>> = None;
    let mut last_angle_signature: Option<Vec<f32>> = None;
    let mut sticky_status_frames = 0usize;
    let mut lagged_output_frames = 0usize;
    let mut raw_output_lag_values = Vec::new();
    let mut output_step_values = Vec::new();
    let mut held_streaks = Vec::new();
    let mut stale_streaks = Vec::new();
    let mut held_streak_len = 0usize;
    let mut stale_streak_len = 0usize;
    let mut prev_output_deg: Option<f32> = None;
    let mut prev_raw_deg: Option<f32> = None;
    let mut pending_turn: Option<PendingTurn> = None;
    let mut turn_events = 0usize;
    let mut settled_turns = 0usize;
    let mut unresolved_turns = 0usize;
    let mut settle_frames = Vec::new();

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
        if matches!(doa_status, "held" | "stale") {
            sticky_status_frames += 1;
        }
        bump(&mut status_counts, doa_status.to_string());

        match doa_status {
            "held" => held_streak_len += 1,
            _ => flush_streak(&mut held_streaks, &mut held_streak_len),
        }
        match doa_status {
            "stale" => stale_streak_len += 1,
            _ => flush_streak(&mut stale_streaks, &mut stale_streak_len),
        }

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
        let angle_signature = candidate_angles(multi);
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
        if let Some(previous) = &last_angle_signature {
            if source_assignment_swapped(previous, &angle_signature) {
                primary_swap_events += 1;
            }
            if previous.len() >= 2 && angle_signature.len() < 2 {
                collapse_events += 1;
            }
        }
        last_angle_signature = Some(angle_signature);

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

        let raw_deg = parse_csv_f32(doa, "raw_doa_deg");
        let output_deg = parse_output_deg(doa);

        if let (Some(raw_deg), Some(output_deg)) = (raw_deg, output_deg) {
            let lag_deg = angle_distance_deg(raw_deg, output_deg) as f64;
            raw_output_lag_values.push(lag_deg);
            if lag_deg >= LAGGED_OUTPUT_THRESHOLD_DEG as f64 {
                lagged_output_frames += 1;
            }
        }

        if let Some(output_deg) = output_deg {
            if let Some(prev_output_deg) = prev_output_deg {
                output_step_values.push(angle_distance_deg(prev_output_deg, output_deg) as f64);
            }
            prev_output_deg = Some(output_deg);
        }

        if let Some(raw_deg) = raw_deg {
            if let Some(prev_raw_deg) = prev_raw_deg {
                if angle_distance_deg(prev_raw_deg, raw_deg) >= RAW_TURN_EVENT_THRESHOLD_DEG {
                    if pending_turn.is_some() {
                        unresolved_turns += 1;
                    }
                    turn_events += 1;
                    pending_turn = Some(PendingTurn {
                        target_raw_deg: raw_deg,
                        age_frames: 0,
                    });
                }
            }
            prev_raw_deg = Some(raw_deg);
        }

        if let Some(turn) = pending_turn.as_mut() {
            if output_deg
                .map(|output_deg| {
                    angle_distance_deg(output_deg, turn.target_raw_deg) <= TURN_SETTLE_TOLERANCE_DEG
                })
                .unwrap_or(false)
            {
                settled_turns += 1;
                settle_frames.push(turn.age_frames as f64);
                pending_turn = None;
            } else {
                turn.age_frames += 1;
            }
        }
    }
    flush_streak(&mut held_streaks, &mut held_streak_len);
    flush_streak(&mut stale_streaks, &mut stale_streak_len);
    if pending_turn.is_some() {
        unresolved_turns += 1;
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
            primary_swap_events,
            primary_swap_rate: if merged_frames > 1 {
                primary_swap_events as f64 / (merged_frames - 1) as f64
            } else {
                0.0
            },
            collapse_events,
            collapse_rate: if merged_frames > 1 {
                collapse_events as f64 / (merged_frames - 1) as f64
            } else {
                0.0
            },
            source_type_distribution: sorted_counts(source_type_distribution),
        },
        custom_heads: CustomHeadsSummary {
            frames_with_custom_heads: custom_head_frames,
            silence_dominant_activations: silence_custom_head_activations,
        },
        tuning: DoaTuningSummary {
            sticky_status_frames,
            sticky_status_rate: ratio(sticky_status_frames, merged_frames),
            lag_threshold_deg: LAGGED_OUTPUT_THRESHOLD_DEG as f64,
            lagged_output_frames,
            lagged_output_rate: ratio(lagged_output_frames, raw_output_lag_values.len()),
            raw_output_lag_deg: summarize_distribution(raw_output_lag_values),
            output_step_deg: summarize_distribution(output_step_values),
            held_streak_frames: summarize_distribution_usize(held_streaks),
            stale_streak_frames: summarize_distribution_usize(stale_streaks),
            turn_settle: TurnSettleSummary {
                raw_turn_threshold_deg: RAW_TURN_EVENT_THRESHOLD_DEG as f64,
                settle_tolerance_deg: TURN_SETTLE_TOLERANCE_DEG as f64,
                turn_events,
                settled_turns,
                unresolved_turns,
                settled_rate: ratio(settled_turns, turn_events),
                settle_frames: summarize_distribution(settle_frames),
            },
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
        if let Some(limit) = thresholds.max_primary_swap_rate {
            let observed = summary.sources.primary_swap_rate;
            if observed > limit {
                failures.push(format!(
                    "{name}: primary swap rate {:.3} exceeds limit {:.3}",
                    observed, limit
                ));
            }
        }
        if let Some(limit) = thresholds.max_collapse_rate {
            let observed = summary.sources.collapse_rate;
            if observed > limit {
                failures.push(format!(
                    "{name}: collapse rate {:.3} exceeds limit {:.3}",
                    observed, limit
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
        if let Some(limit) = thresholds.max_raw_output_lag_p90_deg {
            if let Some(observed) = summary.tuning.raw_output_lag_deg.p90 {
                if observed > limit {
                    failures.push(format!(
                        "{name}: raw/output lag p90 {:.2} deg exceeds limit {:.2} deg",
                        observed, limit
                    ));
                }
            }
        }
        if let Some(limit) = thresholds.max_hold_streak_p95_frames {
            if let Some(observed) = summary.tuning.held_streak_frames.p95 {
                if observed > limit {
                    failures.push(format!(
                        "{name}: held-streak p95 {:.2} frames exceeds limit {:.2}",
                        observed, limit
                    ));
                }
            }
        }
        if let Some(limit) = thresholds.max_settle_p90_frames {
            if let Some(observed) = summary.tuning.turn_settle.settle_frames.p90 {
                if observed > limit {
                    failures.push(format!(
                        "{name}: settle p90 {:.2} frames exceeds limit {:.2}",
                        observed, limit
                    ));
                }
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
        sticky_status_frames: summaries
            .iter()
            .map(|item| item.tuning.sticky_status_frames)
            .sum(),
        lagged_output_frames: summaries
            .iter()
            .map(|item| item.tuning.lagged_output_frames)
            .sum(),
        blank_source_frames: summaries
            .iter()
            .map(|item| item.sources.blank_source_frames)
            .sum(),
        multi_source_frames: summaries
            .iter()
            .map(|item| item.sources.multi_source_frames)
            .sum(),
        primary_swap_events: summaries
            .iter()
            .map(|item| item.sources.primary_swap_events)
            .sum(),
        collapse_events: summaries
            .iter()
            .map(|item| item.sources.collapse_events)
            .sum(),
        silence_dominant_custom_head_activations: summaries
            .iter()
            .map(|item| item.custom_heads.silence_dominant_activations)
            .sum(),
        turn_events: summaries
            .iter()
            .map(|item| item.tuning.turn_settle.turn_events)
            .sum(),
        settled_turns: summaries
            .iter()
            .map(|item| item.tuning.turn_settle.settled_turns)
            .sum(),
        unresolved_turns: summaries
            .iter()
            .map(|item| item.tuning.turn_settle.unresolved_turns)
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
        format!(
            "sticky_status_frames={}",
            report.totals.sticky_status_frames
        ),
        format!(
            "lagged_output_frames={}",
            report.totals.lagged_output_frames
        ),
        format!("blank_source_frames={}", report.totals.blank_source_frames),
        format!("multi_source_frames={}", report.totals.multi_source_frames),
        format!("primary_swap_events={}", report.totals.primary_swap_events),
        format!("collapse_events={}", report.totals.collapse_events),
        format!(
            "turn_events={} settled_turns={} unresolved_turns={}",
            report.totals.turn_events, report.totals.settled_turns, report.totals.unresolved_turns
        ),
        format!(
            "thresholds={}",
            serde_json::to_string(&report.thresholds).expect("serialize thresholds")
        ),
    ];

    for run in &report.runs {
        let settle_summary = format!(
            "turns={} settled={} unresolved={} settled_rate={:.3} frames={}",
            run.tuning.turn_settle.turn_events,
            run.tuning.turn_settle.settled_turns,
            run.tuning.turn_settle.unresolved_turns,
            run.tuning.turn_settle.settled_rate,
            format_distribution(&run.tuning.turn_settle.settle_frames)
        );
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
            "  sources dist={} max={} blank_rate={:.3} multi_rate={:.3} churn_rate={:.3} swap_rate={:.3} collapse_rate={:.3}",
            serde_json::to_string(&run.sources.count_distribution)
                .expect("serialize source count distribution"),
            run.sources.max_observed_sources,
            run.sources.blank_source_rate,
            run.sources.multi_source_rate,
            run.sources.candidate_churn_rate,
            run.sources.primary_swap_rate,
            run.sources.collapse_rate,
        ));
        lines.push(format!(
            "  custom_heads frames={} silence_dominant={}",
            run.custom_heads.frames_with_custom_heads,
            run.custom_heads.silence_dominant_activations
        ));
        lines.push(format!(
            "  tuning sticky_rate={:.3} lagged_rate={:.3} lag_deg={} held_streak={} stale_streak={} settle={} output_step_deg={}",
            run.tuning.sticky_status_rate,
            run.tuning.lagged_output_rate,
            format_distribution(&run.tuning.raw_output_lag_deg),
            format_distribution(&run.tuning.held_streak_frames),
            format_distribution(&run.tuning.stale_streak_frames),
            settle_summary,
            format_distribution(&run.tuning.output_step_deg),
        ));
    }
    for failure in &report.failures {
        lines.push(format!("FAIL: {failure}"));
    }
    format!("{}\n", lines.join("\n"))
}

fn candidate_angles(entry: Option<&JsonRow>) -> Vec<f32> {
    let Some(entry) = entry else {
        return Vec::new();
    };

    let mut candidates: Vec<&JsonRow> = Vec::new();
    if let Some(Value::Object(primary)) = entry.get("primary") {
        candidates.push(primary);
    }
    if let Some(Value::Array(raw_candidates)) = entry.get("candidates") {
        for candidate in raw_candidates {
            if let Value::Object(candidate) = candidate {
                candidates.push(candidate);
            }
        }
    }
    if candidates.is_empty() {
        if let Some(Value::Array(raw_sources)) = entry.get("sources") {
            for source in raw_sources {
                if let Value::Object(source) = source {
                    candidates.push(source);
                }
            }
        }
    }

    let mut out = Vec::new();
    for candidate in candidates {
        let Some(angle) = json_f64(candidate, "angle_deg") else {
            continue;
        };
        let angle = normalize_angle_360(angle as f32);
        if out
            .iter()
            .any(|kept| angle_distance_deg(*kept, angle) <= 3.0)
        {
            continue;
        }
        out.push(angle);
    }
    out.truncate(4);
    out
}

fn source_assignment_swapped(previous: &[f32], current: &[f32]) -> bool {
    if previous.len() < 2 || current.len() < 2 {
        return false;
    }
    let same =
        angle_distance_deg(previous[0], current[0]) + angle_distance_deg(previous[1], current[1]);
    let swapped =
        angle_distance_deg(previous[0], current[1]) + angle_distance_deg(previous[1], current[0]);
    swapped + 10.0 < same
}

fn normalize_angle_360(value: f32) -> f32 {
    value.rem_euclid(360.0)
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

fn angle_distance_deg(a: f32, b: f32) -> f32 {
    let wrapped = (a - b + 180.0).rem_euclid(360.0) - 180.0;
    wrapped.abs()
}

fn flush_streak(streaks: &mut Vec<usize>, current: &mut usize) {
    if *current > 0 {
        streaks.push(*current);
        *current = 0;
    }
}

fn parse_csv_f32(row: &BTreeMap<String, String>, key: &str) -> Option<f32> {
    row.get(key).and_then(|value| {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            None
        } else {
            trimmed.parse::<f32>().ok()
        }
    })
}

fn parse_output_deg(row: &BTreeMap<String, String>) -> Option<f32> {
    parse_csv_f32(row, "smoothed_doa_deg").or_else(|| parse_csv_f32(row, "raw_doa_deg"))
}

fn summarize_distribution_usize(values: Vec<usize>) -> DistributionSummary {
    summarize_distribution(values.into_iter().map(|value| value as f64).collect())
}

fn summarize_distribution(mut values: Vec<f64>) -> DistributionSummary {
    if values.is_empty() {
        return DistributionSummary::default();
    }

    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    DistributionSummary {
        samples: values.len(),
        mean: Some(values.iter().sum::<f64>() / values.len() as f64),
        p50: percentile_sorted(&values, 0.50),
        p90: percentile_sorted(&values, 0.90),
        p95: percentile_sorted(&values, 0.95),
        max: values.last().copied(),
    }
}

fn percentile_sorted(values: &[f64], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let q = q.clamp(0.0, 1.0);
    let idx = ((values.len() - 1) as f64 * q).round() as usize;
    values.get(idx).copied()
}

fn format_distribution(summary: &DistributionSummary) -> String {
    format!(
        "samples={} mean={} p50={} p90={} p95={} max={}",
        summary.samples,
        format_opt(summary.mean),
        format_opt(summary.p50),
        format_opt(summary.p90),
        format_opt(summary.p95),
        format_opt(summary.max),
    )
}

fn format_opt(value: Option<f64>) -> String {
    value
        .map(|value| format!("{value:.2}"))
        .unwrap_or_else(|| "n/a".to_string())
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

struct PendingTurn {
    target_raw_deg: f32,
    age_frames: usize,
}

#[cfg(test)]
mod tests {
    use super::{build_report, build_text_report, summarize_run, ReportThresholds};
    use serde_json::json;
    use tempfile::TempDir;

    const RECOGNITION_HEADER: &str = "timestamp_ms,rms,status,reason,detection_profile,top1_label,top1_score,shown_labels,suppressed_labels,targets,custom_heads\n";
    const DOA_HEADER: &str = "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,provisional_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector\n";

    #[test]
    fn summarize_run_tracks_stickiness_metrics() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let run_dir = temp.path();
        std::fs::write(
            run_dir.join("recognition.csv"),
            format!(
                "{}{}{}{}{}",
                RECOGNITION_HEADER,
                "100,0.0005,monitoring,custom_head_latched,balanced,Silence,0.9999,\"Silence:1.0\",,,\"rescue_combined:0.51\"\n",
                "200,0.0042,active,targets_latched,balanced,Speech,0.83,\"Speech:0.83\",,Speech,\n",
                "300,0.0041,active,targets_latched,balanced,Speech,0.82,\"Speech:0.82\",,Speech,\n",
                "400,0.0040,active,targets_latched,balanced,Speech,0.84,\"Speech:0.84\",,Speech,\n",
            ),
        )?;
        std::fs::write(
            run_dir.join("doa.csv"),
            format!(
                "{}{}{}{}{}",
                DOA_HEADER,
                "100,0.0005,0.0,0.0,,0.0,0.0,0.200000,0.02,,,,,8,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n",
                "200,0.0042,60.0,60.0,,62.0,0.0,0.250000,0.31,0.0,,0.1,,8,held,jump_guard_pending,60.0,,0,default,gcc-phat,uma16-mirrored,full\n",
                "300,0.0041,60.0,60.0,,60.0,58.0,0.280000,0.33,0.0,,0.1,,8,accepted,accepted,2.0,,0,default,gcc-phat,uma16-mirrored,full\n",
                "400,0.0040,120.0,120.0,,118.0,58.0,0.180000,0.27,0.0,,0.1,,8,stale,weak_confidence,62.0,,1,default,gcc-phat,uma16-mirrored,full\n",
            ),
        )?;
        std::fs::write(
            run_dir.join("multi_source.jsonl"),
            format!(
                "{}\n",
                json!({
                    "timestamp_ms": 300,
                    "rms": 0.0041,
                    "primary": {"rank": 1, "angle_deg": 58.0, "label": "Speech"},
                    "candidates": [{"rank": 1, "angle_deg": 58.0, "label": "Speech", "source_type": "human_vocalization"}],
                })
            ),
        )?;

        let summary = summarize_run(
            "sample",
            &run_dir.join("recognition.csv"),
            &run_dir.join("doa.csv"),
            &run_dir.join("multi_source.jsonl"),
        )?;

        assert_eq!(summary.row_counts.merged, 4);
        assert_eq!(summary.custom_heads.silence_dominant_activations, 1);
        assert_eq!(summary.tuning.sticky_status_frames, 2);
        assert_eq!(summary.tuning.lagged_output_frames, 2);
        assert_eq!(summary.tuning.held_streak_frames.max, Some(1.0));
        assert_eq!(summary.tuning.stale_streak_frames.max, Some(1.0));
        assert_eq!(summary.tuning.turn_settle.turn_events, 2);
        assert_eq!(summary.tuning.turn_settle.settled_turns, 1);
        assert_eq!(summary.tuning.turn_settle.unresolved_turns, 1);
        assert_eq!(summary.tuning.turn_settle.settle_frames.p50, Some(1.0));

        let report = build_report(
            vec![summary],
            ReportThresholds {
                require_multi_source_log: false,
                max_observed_sources: None,
                max_primary_swap_rate: None,
                max_collapse_rate: None,
                max_silence_custom_head_activations: None,
                max_raw_output_lag_p90_deg: None,
                max_hold_streak_p95_frames: None,
                max_settle_p90_frames: None,
            },
        );
        assert!(report.ok);
        let text = build_text_report(&report);
        assert!(text.contains("lag_deg=samples="));
        assert!(text.contains("settled_rate="));
        Ok(())
    }

    #[test]
    fn summarize_run_tracks_multisource_swap_and_collapse_metrics() -> anyhow::Result<()> {
        let temp = TempDir::new()?;
        let run_dir = temp.path();
        std::fs::write(
            run_dir.join("recognition.csv"),
            format!(
                "{}{}{}{}{}",
                RECOGNITION_HEADER,
                "100,0.0040,active,targets_latched,balanced,Speech,0.83,\"Speech:0.83\",,Speech,\n",
                "200,0.0040,active,targets_latched,balanced,Speech,0.83,\"Speech:0.83\",,Speech,\n",
                "300,0.0040,active,targets_latched,balanced,Speech,0.83,\"Speech:0.83\",,Speech,\n",
                "400,0.0040,active,targets_latched,balanced,Speech,0.83,\"Speech:0.83\",,Speech,\n",
            ),
        )?;
        std::fs::write(
            run_dir.join("doa.csv"),
            format!(
                "{}{}{}{}{}",
                DOA_HEADER,
                "100,0.0040,90.0,90.0,180.0,,90.0,0.30,0.40,0.0,,0.1,,8,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n",
                "200,0.0040,92.0,92.0,178.0,,92.0,0.30,0.40,0.0,,0.1,,8,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n",
                "300,0.0040,178.0,178.0,92.0,,178.0,0.30,0.40,0.0,,0.1,,8,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n",
                "400,0.0040,130.0,130.0,,,130.0,0.20,0.25,0.0,,0.1,,4,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n",
            ),
        )?;
        std::fs::write(
            run_dir.join("multi_source.jsonl"),
            [
                json!({
                    "timestamp_ms": 100,
                    "candidates": [
                        {"rank": 1, "angle_deg": 90.0, "label": "Speech", "source_type": "human_vocalization"},
                        {"rank": 2, "angle_deg": 180.0, "label": "Speech", "source_type": "human_vocalization"}
                    ],
                })
                .to_string(),
                json!({
                    "timestamp_ms": 200,
                    "candidates": [
                        {"rank": 1, "angle_deg": 92.0, "label": "Speech", "source_type": "human_vocalization"},
                        {"rank": 2, "angle_deg": 178.0, "label": "Speech", "source_type": "human_vocalization"}
                    ],
                })
                .to_string(),
                json!({
                    "timestamp_ms": 300,
                    "candidates": [
                        {"rank": 1, "angle_deg": 178.0, "label": "Speech", "source_type": "human_vocalization"},
                        {"rank": 2, "angle_deg": 92.0, "label": "Speech", "source_type": "human_vocalization"}
                    ],
                })
                .to_string(),
                json!({
                    "timestamp_ms": 400,
                    "candidates": [
                        {"rank": 1, "angle_deg": 130.0, "label": "Speech", "source_type": "human_vocalization"}
                    ],
                })
                .to_string(),
            ]
            .join("\n")
                + "\n",
        )?;

        let summary = summarize_run(
            "multisource",
            &run_dir.join("recognition.csv"),
            &run_dir.join("doa.csv"),
            &run_dir.join("multi_source.jsonl"),
        )?;
        assert_eq!(summary.sources.max_observed_sources, 2);
        assert_eq!(summary.sources.multi_source_frames, 3);
        assert_eq!(summary.sources.primary_swap_events, 1);
        assert_eq!(summary.sources.collapse_events, 1);

        let report = build_report(
            vec![summary],
            ReportThresholds {
                require_multi_source_log: true,
                max_observed_sources: Some(3),
                max_primary_swap_rate: Some(0.20),
                max_collapse_rate: Some(0.20),
                max_silence_custom_head_activations: None,
                max_raw_output_lag_p90_deg: None,
                max_hold_streak_p95_frames: None,
                max_settle_p90_frames: None,
            },
        );
        assert!(!report.ok);
        assert!(report
            .failures
            .iter()
            .any(|failure| failure.contains("primary swap rate")));
        assert!(report
            .failures
            .iter()
            .any(|failure| failure.contains("collapse rate")));
        let text = build_text_report(&report);
        assert!(text.contains("swap_rate="));
        assert!(text.contains("collapse_rate="));
        Ok(())
    }
}
