use clap::Parser;
use std::path::PathBuf;
use yamnet_rust::runtime_log_report::{
    build_report, build_text_report, collect_run_summaries, default_paths, ReportThresholds,
};

#[derive(Debug, Parser)]
struct Args {
    #[arg(long)]
    run_dir: Option<PathBuf>,
    #[arg(long)]
    scores_dir: Option<PathBuf>,
    #[arg(long)]
    recognition_csv: Option<PathBuf>,
    #[arg(long)]
    doa_csv: Option<PathBuf>,
    #[arg(long)]
    multi_source_jsonl: Option<PathBuf>,
    #[arg(long)]
    report_json: Option<PathBuf>,
    #[arg(long)]
    report_text: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    require_multi_source_log: bool,
    #[arg(long)]
    max_observed_sources: Option<usize>,
    #[arg(long)]
    max_primary_swap_rate: Option<f64>,
    #[arg(long)]
    max_collapse_rate: Option<f64>,
    #[arg(long)]
    max_silence_custom_head_activations: Option<usize>,
    #[arg(long)]
    max_raw_output_lag_p90_deg: Option<f64>,
    #[arg(long)]
    max_hold_streak_p95_frames: Option<f64>,
    #[arg(long)]
    max_settle_p90_frames: Option<f64>,
    #[arg(long, default_value_t = false)]
    fail_on_thresholds: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    if args.run_dir.is_some() && args.scores_dir.is_some() {
        anyhow::bail!("pass either --run-dir or --scores-dir, not both");
    }

    let (default_recognition, default_doa, default_multi) = default_paths();
    let recognition_csv = args.recognition_csv.unwrap_or(default_recognition);
    let doa_csv = args.doa_csv.unwrap_or(default_doa);
    let multi_source_jsonl = args.multi_source_jsonl.unwrap_or(default_multi);

    let summaries = collect_run_summaries(
        args.run_dir.as_deref(),
        args.scores_dir.as_deref(),
        &recognition_csv,
        &doa_csv,
        &multi_source_jsonl,
    )?;
    if summaries.is_empty() {
        anyhow::bail!("no runtime log sets found");
    }

    let report = build_report(
        summaries,
        ReportThresholds {
            require_multi_source_log: args.require_multi_source_log,
            max_observed_sources: args.max_observed_sources,
            max_primary_swap_rate: args.max_primary_swap_rate,
            max_collapse_rate: args.max_collapse_rate,
            max_silence_custom_head_activations: args.max_silence_custom_head_activations,
            max_raw_output_lag_p90_deg: args.max_raw_output_lag_p90_deg,
            max_hold_streak_p95_frames: args.max_hold_streak_p95_frames,
            max_settle_p90_frames: args.max_settle_p90_frames,
        },
    );

    if let Some(report_json) = args.report_json {
        if let Some(parent) = report_json.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(
            report_json,
            format!("{}\n", serde_json::to_string_pretty(&report)?),
        )?;
    }
    if let Some(report_text) = args.report_text {
        if let Some(parent) = report_text.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(report_text, build_text_report(&report))?;
    }

    println!(
        "{}",
        if report.ok {
            "runtime log report OK"
        } else {
            "runtime log report FAILED"
        }
    );
    for failure in &report.failures {
        println!("  - {failure}");
    }
    if args.fail_on_thresholds && !report.ok {
        std::process::exit(1);
    }
    Ok(())
}
