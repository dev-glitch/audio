use clap::Parser;
use std::path::PathBuf;
use yamnet_rust::orangepi_live_view::{run_live_view, LiveViewOptions};
use yamnet_rust::runtime_log_report::{DEFAULT_DOA, DEFAULT_MULTI, DEFAULT_RECOGNITION};

#[derive(Debug, Parser)]
struct Args {
    #[arg(long, default_value = DEFAULT_RECOGNITION)]
    recognition_csv: PathBuf,
    #[arg(long, default_value = DEFAULT_DOA)]
    doa_csv: PathBuf,
    #[arg(long, default_value = DEFAULT_MULTI)]
    multi_source_jsonl: PathBuf,
    #[arg(long, default_value_t = false)]
    speech_only: bool,
    #[arg(long, default_value_t = false)]
    from_beginning: bool,
    #[arg(long, default_value_t = 0.10)]
    poll_sec: f64,
    #[arg(long, default_value_t = 300)]
    window_rows: usize,
    #[arg(long, default_value_t = false)]
    deg_360: bool,
    #[arg(long, default_value_t = false)]
    show_deg: bool,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    run_live_view(&LiveViewOptions {
        recognition_csv: &args.recognition_csv,
        doa_csv: &args.doa_csv,
        multi_source_jsonl: &args.multi_source_jsonl,
        speech_only: args.speech_only,
        from_beginning: args.from_beginning,
        poll_sec: args.poll_sec,
        window_rows: args.window_rows,
        deg_360: args.deg_360,
        show_deg: args.show_deg,
    })
}
