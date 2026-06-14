use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::Command;
use tempfile::TempDir;
use yamnet_rust::orangepi_defaults;
use yamnet_rust::orangepi_live_view::{anchor_last_seen_ts, render_frame, LiveViewOptions};
use yamnet_rust::orangepi_preflight;
use yamnet_rust::runtime_log_report::{build_report, summarize_run, ReportThresholds, RunSummary};
use yamnet_rust::runtime_log_tools::{format_sources, MergedRuntimeRow};
use yamnet_rust::speed_pass_compare;

const RECOGNITION_HEADER: &str = "timestamp_ms,rms,status,reason,detection_profile,top1_label,top1_score,shown_labels,suppressed_labels,targets,custom_heads\n";
const DOA_HEADER: &str = "timestamp_ms,rms,raw_doa_deg,geometry_doa_deg,secondary_doa_deg,provisional_doa_deg,smoothed_doa_deg,confidence,beam_score,geometry_pull_deg,secondary_gap_deg,best_err,second_err,valid_pairs,status,reason,jump_deg,rms_ratio,stale_frames,room_profile,lag_mode,preset,sector\n";

#[test]
fn runtime_log_report_tracks_sources_and_silence_custom_heads() -> anyhow::Result<()> {
    let temp = TempDir::new()?;
    let run_dir = temp.path();
    std::fs::write(
        run_dir.join("recognition.csv"),
        format!(
            "{}{}{}{}{}{}",
            RECOGNITION_HEADER,
            "100,0.0005,monitoring,custom_head_latched,balanced,Silence,0.9999,\"Silence:1.0\",,,\"rescue_combined:0.51\"\n",
            "200,0.0042,active,targets_latched,balanced,Speech,0.83,\"Speech:0.83\",,Speech,\n",
            "300,0.0041,active,targets_latched,balanced,Speech,0.82,\"Speech:0.82\",,Speech,\n",
            "400,0.0040,active,targets_latched,balanced,Speech,0.84,\"Speech:0.84\",,Speech,\n",
            "500,0.0038,active,targets_latched,balanced,Speech,0.81,\"Speech:0.81\",,Speech,\n"
        ),
    )?;
    std::fs::write(
        run_dir.join("doa.csv"),
        format!(
            "{}{}{}{}{}{}",
            DOA_HEADER,
            "100,0.0005,0.0,0.0,,0.0,0.0,0.200000,0.02,,,,,8,accepted,accepted,,,0,default,gcc-phat,uma16-mirrored,full\n",
            "200,0.0042,60.0,60.0,,62.0,0.0,0.250000,0.31,0.0,,0.1,,8,held,jump_guard_pending,60.0,,0,default,gcc-phat,uma16-mirrored,full\n",
            "300,0.0041,60.0,60.0,,61.0,0.0,0.240000,0.30,0.0,,0.1,,8,held,jump_guard_pending,60.0,,0,default,gcc-phat,uma16-mirrored,full\n",
            "400,0.0040,60.0,60.0,,60.0,58.0,0.280000,0.33,0.0,,0.1,,8,accepted,accepted_confirmed_jump,2.0,,0,default,gcc-phat,uma16-mirrored,full\n",
            "500,0.0038,120.0,120.0,,118.0,58.0,0.180000,0.27,0.0,,0.1,,8,stale,weak_confidence,62.0,,1,default,gcc-phat,uma16-mirrored,full\n"
        ),
    )?;
    std::fs::write(
        run_dir.join("multi_source.jsonl"),
        format!(
            "{}\n",
            json!({
                "timestamp_ms": 400,
                "rms": 0.0040,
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

    assert_eq!(summary.row_counts.merged, 5);
    assert_eq!(summary.sources.count_distribution.get("0"), Some(&4));
    assert_eq!(summary.sources.count_distribution.get("1"), Some(&1));
    assert_eq!(summary.sources.max_observed_sources, 1);
    assert_eq!(summary.custom_heads.silence_dominant_activations, 1);
    assert_eq!(summary.doa.status_counts.get("accepted"), Some(&2));
    assert_eq!(summary.doa.status_counts.get("held"), Some(&2));
    assert_eq!(summary.doa.status_counts.get("stale"), Some(&1));
    assert_eq!(
        summary.doa.reason_counts.get("accepted_confirmed_jump"),
        Some(&1)
    );
    assert_eq!(summary.tuning.sticky_status_frames, 3);
    assert_eq!(summary.tuning.lagged_output_frames, 3);
    assert_eq!(summary.tuning.held_streak_frames.samples, 1);
    assert_eq!(summary.tuning.held_streak_frames.mean, Some(2.0));
    assert_eq!(summary.tuning.stale_streak_frames.max, Some(1.0));
    assert_eq!(summary.tuning.turn_settle.turn_events, 2);
    assert_eq!(summary.tuning.turn_settle.settled_turns, 1);
    assert_eq!(summary.tuning.turn_settle.unresolved_turns, 1);
    assert_eq!(summary.tuning.turn_settle.settle_frames.p50, Some(2.0));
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
            primary_swap_events: 0,
            primary_swap_rate: 0.0,
            collapse_events: 0,
            collapse_rate: 0.0,
            source_type_distribution: Default::default(),
        },
        custom_heads: yamnet_rust::runtime_log_report::CustomHeadsSummary {
            frames_with_custom_heads: 0,
            silence_dominant_activations: 2,
        },
        tuning: yamnet_rust::runtime_log_report::DoaTuningSummary {
            sticky_status_frames: 2,
            sticky_status_rate: 0.5,
            lag_threshold_deg: 20.0,
            lagged_output_frames: 2,
            lagged_output_rate: 0.5,
            raw_output_lag_deg: yamnet_rust::runtime_log_report::DistributionSummary {
                samples: 4,
                mean: Some(19.0),
                p50: Some(18.0),
                p90: Some(24.0),
                p95: Some(24.0),
                max: Some(24.0),
            },
            output_step_deg: yamnet_rust::runtime_log_report::DistributionSummary {
                samples: 3,
                mean: Some(12.0),
                p50: Some(10.0),
                p90: Some(20.0),
                p95: Some(20.0),
                max: Some(20.0),
            },
            held_streak_frames: yamnet_rust::runtime_log_report::DistributionSummary {
                samples: 2,
                mean: Some(2.5),
                p50: Some(2.0),
                p90: Some(4.0),
                p95: Some(4.0),
                max: Some(4.0),
            },
            stale_streak_frames: yamnet_rust::runtime_log_report::DistributionSummary {
                samples: 1,
                mean: Some(1.0),
                p50: Some(1.0),
                p90: Some(1.0),
                p95: Some(1.0),
                max: Some(1.0),
            },
            turn_settle: yamnet_rust::runtime_log_report::TurnSettleSummary {
                raw_turn_threshold_deg: 30.0,
                settle_tolerance_deg: 12.0,
                turn_events: 3,
                settled_turns: 2,
                unresolved_turns: 1,
                settled_rate: 2.0 / 3.0,
                settle_frames: yamnet_rust::runtime_log_report::DistributionSummary {
                    samples: 2,
                    mean: Some(4.5),
                    p50: Some(4.0),
                    p90: Some(6.0),
                    p95: Some(6.0),
                    max: Some(6.0),
                },
            },
        },
    };

    let report = build_report(
        vec![summary],
        ReportThresholds {
            require_multi_source_log: true,
            max_observed_sources: Some(1),
            max_primary_swap_rate: None,
            max_collapse_rate: None,
            max_silence_custom_head_activations: Some(0),
            max_raw_output_lag_p90_deg: Some(20.0),
            max_hold_streak_p95_frames: Some(3.0),
            max_settle_p90_frames: Some(5.0),
        },
    );

    assert!(!report.ok);
    assert_eq!(report.failures.len(), 6);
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
fn orangepi_preflight_deploy_bundle_tracks_cross_build_outputs() {
    let paths = orangepi_preflight::required_paths_for_mode(
        "deploy-bundle",
        orangepi_preflight::DEFAULT_TARGET_TRIPLE,
    );
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate dir has repo parent")
        .to_path_buf();

    for expected in [
        repo_root.join("tools/orangepi/deploy_direct_link_bundle.sh"),
        repo_root.join("yamnet-rust/target/aarch64-unknown-linux-gnu/release/yamnet-rust"),
        repo_root.join("yamnet-rust/target/aarch64-unknown-linux-gnu/release/speed_pass"),
        repo_root.join("yamnet-rust/target/aarch64-unknown-linux-gnu/release/orangepi_live_view"),
    ] {
        assert!(
            paths.contains(&expected),
            "missing required path: {expected:?}"
        );
    }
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
fn parse_live_view_wrapper_defaults_extracts_all_log_paths() {
    let parsed = orangepi_preflight::parse_live_view_wrapper_defaults(
        "RECOGNITION_LOG_FILE=\"${RECOGNITION_LOG_FILE:-/tmp/yamnet-orangepi-recognition.csv}\"\n\
         DOA_LOG_FILE=\"${DOA_LOG_FILE:-/tmp/yamnet-orangepi-doa.csv}\"\n\
         MULTI_SOURCE_LOG_FILE=\"${MULTI_SOURCE_LOG_FILE:-/tmp/yamnet-orangepi-multi-source.jsonl}\"\n",
    );
    assert_eq!(
        parsed.get("recognition_log_file").map(String::as_str),
        Some("/tmp/yamnet-orangepi-recognition.csv")
    );
    assert_eq!(
        parsed.get("doa_log_file").map(String::as_str),
        Some("/tmp/yamnet-orangepi-doa.csv")
    );
    assert_eq!(
        parsed.get("multi_source_log_file").map(String::as_str),
        Some("/tmp/yamnet-orangepi-multi-source.jsonl")
    );
}

#[test]
fn live_view_wrapper_reports_ssh_reachability_failure_before_python_probe() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crate dir has repo parent")
        .to_path_buf();
    let output = Command::new("bash")
        .arg(repo_root.join("tools/orangepi/live_recognition_doa_view.sh"))
        .args(["--host", "127.0.0.1", "--port", "9", "--key", "/dev/null"])
        .output()
        .expect("run live view wrapper");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("remote live view unavailable: ssh to orangepi@127.0.0.1:9 failed"),
        "{stderr}"
    );
    assert!(
        stderr.contains("check the direct ethernet link"),
        "{stderr}"
    );
    assert!(!stderr.contains("python3 is required"), "{stderr}");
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
fn live_view_prefers_provisional_doa_when_present() {
    let options = LiveViewOptions {
        recognition_csv: Path::new("/tmp/rec.csv"),
        doa_csv: Path::new("/tmp/doa.csv"),
        multi_source_jsonl: Path::new("/tmp/multi.jsonl"),
        speech_only: false,
        from_beginning: false,
        poll_sec: 0.1,
        window_rows: 300,
        deg_360: false,
        show_deg: true,
    };
    let frame = MergedRuntimeRow {
        timestamp_ms: "200".to_string(),
        recognition: [
            ("top1_label".to_string(), "Speech".to_string()),
            ("top1_score".to_string(), "0.5".to_string()),
            ("status".to_string(), "monitoring".to_string()),
            ("reason".to_string(), "monitoring_only".to_string()),
        ]
        .into_iter()
        .collect(),
        doa: [
            ("raw_doa_deg".to_string(), "150.0".to_string()),
            ("provisional_doa_deg".to_string(), "148.0".to_string()),
            ("smoothed_doa_deg".to_string(), "12.0".to_string()),
            ("confidence".to_string(), "0.2".to_string()),
            ("status".to_string(), "held".to_string()),
            ("reason".to_string(), "jump_guard_pending".to_string()),
        ]
        .into_iter()
        .collect(),
        multi_source: None,
    };

    let rendered = render_frame(&frame, &options).expect("line");
    assert!(rendered.contains(" | 148.0 | 12.0 | 150.0 | "));
    assert!(rendered.ends_with("monitoring/monitoring_only | pending->held/jump_guard_pending"));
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
