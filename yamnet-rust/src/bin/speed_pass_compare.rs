use clap::Parser;
use std::path::PathBuf;
use yamnet_rust::speed_pass_compare::{
    build_directory_report, build_text_report, compare_pair, load_json, SpeedPassReport,
};

#[derive(Debug, Parser)]
struct Args {
    #[arg(long)]
    baseline: Option<PathBuf>,
    #[arg(long)]
    candidate: Option<PathBuf>,
    #[arg(long)]
    current_dir: Option<PathBuf>,
    #[arg(long)]
    baseline_dir: Option<PathBuf>,
    #[arg(long)]
    report_json: Option<PathBuf>,
    #[arg(long)]
    report_text: Option<PathBuf>,
    #[arg(long, default_value_t = 10.0)]
    max_regression_pct: f64,
    #[arg(long, default_value_t = 0.25)]
    min_regression_ms: f64,
    #[arg(long, default_value_t = 0.0)]
    max_deadline_miss_pct: f64,
    #[arg(long, default_value_t = false)]
    fail_on_regression: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();

    let report = if let Some(current_dir) = args.current_dir.as_deref() {
        build_directory_report(
            current_dir,
            args.baseline_dir.as_deref(),
            args.max_regression_pct,
            args.min_regression_ms,
            args.max_deadline_miss_pct,
        )?
    } else if let (Some(baseline), Some(candidate)) =
        (args.baseline.as_deref(), args.candidate.as_deref())
    {
        let pair = compare_pair(
            candidate
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("candidate.json"),
            &load_json(baseline)?,
            &load_json(candidate)?,
            args.max_regression_pct,
            args.min_regression_ms,
            args.max_deadline_miss_pct,
        )?;
        SpeedPassReport {
            ok: pair.ok,
            baseline_dir: baseline.parent().map(|path| path.display().to_string()),
            current_dir: candidate
                .parent()
                .map(|path| path.display().to_string())
                .unwrap_or_else(|| ".".to_string()),
            failures: pair
                .failures
                .iter()
                .map(|message| format!("{}: {message}", pair.name))
                .collect(),
            entries: vec![pair],
        }
    } else {
        anyhow::bail!("pass either --current-dir [--baseline-dir] or --baseline/--candidate");
    };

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
            "speed_pass regression gate OK"
        } else {
            "speed_pass regression gate FAILED"
        }
    );
    for failure in &report.failures {
        println!("  - {failure}");
    }
    if args.fail_on_regression && !report.ok {
        std::process::exit(1);
    }
    Ok(())
}
