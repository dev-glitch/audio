use serde_json::json;
use std::path::Path;
use tempfile::TempDir;
use yamnet_rust::orangepi_defaults;
use yamnet_rust::orangepi_live_view::{anchor_last_seen_ts, render_frame, LiveViewOptions};
use yamnet_rust::orangepi_preflight;
use yamnet_rust::runtime_log_report::{build_report, summarize_run, ReportThresholds, RunSummary};
use yamnet_rust::runtime_log_tools::{format_sources, MergedRuntimeRow};
use yamnet_rust::speed_pass_compare;

const RECOGNITION_HEADER: &str = "timestamp_ms,rms,status,reason,detection_profile,top1_label,top1_score,shown_labels,suppressed_labels,targets,custom_heads\n";
const DOA_HEADER: &str = "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector\n";

#[test]
fn runtime_log_report_tracks_sources_and_silence_custom_heads() -> anyhow::Result<()> {
    let temp = TempDir::new()?;
    let run_dir = temp.path();
    std::fs::write(
        run_dir.join("recognition.csv"),
        format!(
            "{}{}{}",
            RECOGNITION_HEADER,
            "100,0.0005,monitoring,custom_head_latched,balanced,Silence,0.9999,\"Silence:1.0\",,,\"rescue_combined:0.51\"\n",
            "200,0.0042,active,targets_latched,balanced,Speech,0.83,\"Speech:0.83\",,Speech,\n"
        ),
    )?;
    std::fs::write(
        run_dir.join("doa.csv"),
        format!(
            "{}{}{}",
            DOA_HEADER,
            "100,0.0005,,,,,0.000001,0.02,,,,,0,suppressed,low_confidence,,,0,default,gcc-phat,uma16-mirrored,full\n",
            "200,0.0042,90.0,90.0,,90.0,0.250000,0.31,0.0,,0.1,,8,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n"
        ),
    )?;
    std::fs::write(
        run_dir.join("multi_source.jsonl"),
        format!(
            "{}\n",
            json!({
                "timestamp_ms": 200,
                "rms": 0.0042,
                "primary": {"rank": 1, "angle_deg": 90.0, "label": "Speech"},
                "candidates": [{"rank": 1, "angle_deg": 90.0, "label": "Speech", "source_type": "human_vocalization"}],
            })
        ),
    )?;

    let summary = summarize_run(
        "sample",
        &run_dir.join("recognition.csv"),
        &run_dir.join("doa.csv"),
        &run_dir.join("multi_source.jsonl"),
    )?;

    assert_eq!(summary.row_counts.merged, 2);
    assert_eq!(summary.sources.count_distribution.get("0"), Some(&1));
    assert_eq!(summary.sources.count_distribution.get("1"), Some(&1));
    assert_eq!(summary.sources.max_observed_sources, 1);
    assert_eq!(summary.custom_heads.silence_dominant_activations, 1);
    assert_eq!(summary.doa.status_counts.get("accepted"), Some(&1));
    assert_eq!(summary.doa.status_counts.get("suppressed"), Some(&1));
    Ok(())
}

#[test]
fn runtime_log_report_flags_threshold_failures() {
    let summary = RunSummary {
        name: "run_a".to_string(),
        paths: yamnet_rust::runtime_log_report::RunPaths {
            recognition_csv: String::new(),
            doa_csv: String::new(),
            multi_source_jsonl: String::new(),
        },
        files_present: yamnet_rust::runtime_log_report::FilesPresent {
            recognition_csv: true,
            doa_csv: true,
            multi_source_jsonl: false,
        },
        row_counts: yamnet_rust::runtime_log_report::RowCounts {
            recognition: 0,
            doa: 0,
            multi_source: 0,
            merged: 4,
        },
        timestamp_overlap: yamnet_rust::runtime_log_report::TimestampOverlap {
            recognition_only: 0,
            doa_only: 0,
            multi_only: 0,
        },
        doa: yamnet_rust::runtime_log_report::DoaSummary {
            status_counts: Default::default(),
            status_ratios: Default::default(),
            reason_counts: Default::default(),
        },
        sources: yamnet_rust::runtime_log_report::SourcesSummary {
            count_distribution: Default::default(),
            max_observed_sources: 2,
            blank_source_frames: 1,
            blank_source_rate: 0.25,
            multi_source_frames: 3,
            multi_source_rate: 0.75,
            candidate_churn_events: 0,
            candidate_churn_rate: 0.0,
            source_type_distribution: Default::default(),
        },
        custom_heads: yamnet_rust::runtime_log_report::CustomHeadsSummary {
            frames_with_custom_heads: 0,
            silence_dominant_activations: 2,
        },
    };

    let report = build_report(
        vec![summary],
        ReportThresholds {
            require_multi_source_log: true,
            max_observed_sources: Some(1),
            max_silence_custom_head_activations: Some(0),
        },
    );

    assert!(!report.ok);
    assert_eq!(report.failures.len(), 3);
}

#[test]
fn orangepi_defaults_are_aligned() -> anyhow::Result<()> {
    let issues = orangepi_defaults::check_defaults()?;
    assert!(issues.is_empty(), "{issues:?}");
    Ok(())
}

#[test]
fn orangepi_preflight_runtime_passes_for_repo() -> anyhow::Result<()> {
    let issues = orangepi_preflight::check_preflight("runtime", "unused")?;
    assert!(issues.is_empty(), "{issues:?}");
    Ok(())
}

#[test]
fn orangepi_preflight_rejects_unknown_mode() {
    let err = orangepi_preflight::check_preflight("not-a-real-mode", "unused")
        .expect_err("unknown modes must fail");
    assert!(
        err.to_string()
            .contains("unsupported Orange Pi preflight mode"),
        "{err:#}"
    );
}

#[test]
fn parse_service_execs_extracts_start_and_prestart() {
    let parsed = orangepi_preflight::parse_service_execs(
        "ExecStartPre=/home/orangepi/yamnet/tools/orangepi/verify_runtime_bundle_remote.sh\n\
         ExecStart=/home/orangepi/yamnet/tools/orangepi/run_uma16_runtime.sh\n",
    );
    assert_eq!(
        parsed.get("ExecStartPre").map(String::as_str),
        Some("/home/orangepi/yamnet/tools/orangepi/verify_runtime_bundle_remote.sh")
    );
    assert_eq!(
        parsed.get("ExecStart").map(String::as_str),
        Some("/home/orangepi/yamnet/tools/orangepi/run_uma16_runtime.sh")
    );
}

#[test]
fn live_view_format_sources_dedupes_and_keeps_rank_order() {
    let entry = json!({
        "primary": {"rank": 1, "angle_deg": 0.0, "label": "Speech"},
        "candidates": [
            {"rank": 1, "angle_deg": 0.0, "label": "Speech"},
            {"rank": 2, "angle_deg": 90.0, "label": "rescue_combined"},
        ],
    });
    let entry = entry.as_object().expect("object");
    assert_eq!(format_sources(Some(entry)), "↓ Speech | → rescue_combined");
}

#[test]
fn live_view_format_sources_supports_legacy_sources() {
    let entry = json!({
        "sources": [
            {"rank": 2, "angle_deg": -90.0, "label": "Whispering"},
            {"rank": 1, "angle_deg": 180.0, "label": "Speech"},
        ]
    });
    let entry = entry.as_object().expect("object");
    assert_eq!(format_sources(Some(entry)), "↑ Speech | ← Whispering");
}

#[test]
fn live_view_speech_filter_consumes_rows() {
    let options = LiveViewOptions {
        recognition_csv: Path::new("/tmp/rec.csv"),
        doa_csv: Path::new("/tmp/doa.csv"),
        multi_source_jsonl: Path::new("/tmp/multi.jsonl"),
        speech_only: true,
        from_beginning: false,
        poll_sec: 0.1,
        window_rows: 300,
        deg_360: false,
        show_deg: false,
    };
    let frame = MergedRuntimeRow {
        timestamp_ms: "200".to_string(),
        recognition: [
            ("top1_label".to_string(), "Noise".to_string()),
            ("top1_score".to_string(), "0.5".to_string()),
            ("status".to_string(), "monitoring".to_string()),
            ("reason".to_string(), "none".to_string()),
        ]
        .into_iter()
        .collect(),
        doa: [
            ("raw_doa_deg".to_string(), "90.0".to_string()),
            ("confidence".to_string(), "0.2".to_string()),
            ("status".to_string(), "accepted".to_string()),
            ("reason".to_string(), "accepted".to_string()),
        ]
        .into_iter()
        .collect(),
        multi_source: None,
    };
    assert!(render_frame(&frame, &options).is_none());
}

#[test]
fn live_view_anchor_uses_latest_common_timestamp() {
    let rec_rows = vec![
        [("timestamp_ms".to_string(), "100".to_string())]
            .into_iter()
            .collect(),
        [("timestamp_ms".to_string(), "200".to_string())]
            .into_iter()
            .collect(),
    ];
    let doa_rows = vec![
        [("timestamp_ms".to_string(), "200".to_string())]
            .into_iter()
            .collect(),
        [("timestamp_ms".to_string(), "300".to_string())]
            .into_iter()
            .collect(),
    ];
    assert_eq!(anchor_last_seen_ts(&rec_rows, &doa_rows), 200);
}

fn sample_summary(
    stage_mean: f64,
    stage_p95: f64,
    inference_mean: f64,
    miss_pct: f64,
) -> serde_json::Value {
    json!({
        "model": "../yamnet_with_embeddings.onnx",
        "hop_sec": 0.48,
        "batch_size": 3,
        "deadline_miss_pct": miss_pct,
        "timings": {
            "fft": {"mean_ms": 1.0, "p95_ms": 1.0},
            "stage": {"mean_ms": stage_mean, "p95_ms": stage_p95},
            "inference": {"mean_ms": inference_mean, "p95_ms": inference_mean},
        },
    })
}

#[test]
fn speed_pass_compare_accepts_within_thresholds() -> anyhow::Result<()> {
    let result = speed_pass_compare::compare_pair(
        "baseline.json",
        &sample_summary(10.0, 12.0, 8.0, 0.0),
        &sample_summary(10.5, 12.8, 8.3, 0.0),
        10.0,
        0.25,
        0.0,
    )?;
    assert!(result.ok);
    assert!(result.failures.is_empty());
    Ok(())
}

#[test]
fn speed_pass_compare_flags_regressions() -> anyhow::Result<()> {
    let result = speed_pass_compare::compare_pair(
        "baseline.json",
        &sample_summary(10.0, 12.0, 8.0, 0.0),
        &sample_summary(12.5, 14.0, 9.5, 1.0),
        10.0,
        0.25,
        0.0,
    )?;
    assert!(!result.ok);
    assert!(result.failures.len() >= 3);
    Ok(())
}

#[test]
fn speed_pass_directory_report_collects_matching_files() -> anyhow::Result<()> {
    let temp = TempDir::new()?;
    let baseline_dir = temp.path().join("baseline");
    let current_dir = temp.path().join("current");
    std::fs::create_dir_all(&baseline_dir)?;
    std::fs::create_dir_all(&current_dir)?;

    std::fs::write(
        baseline_dir.join("baseline.json"),
        serde_json::to_string(&sample_summary(10.0, 12.0, 8.0, 0.0))?,
    )?;
    std::fs::write(
        current_dir.join("baseline.json"),
        serde_json::to_string(&sample_summary(10.2, 12.1, 8.1, 0.0))?,
    )?;

    let report = speed_pass_compare::build_directory_report(
        &current_dir,
        Some(&baseline_dir),
        10.0,
        0.25,
        0.0,
    )?;

    assert!(report.ok);
    assert_eq!(report.entries.len(), 1);
    assert_eq!(report.entries[0].name, "baseline.json");
    Ok(())
}
