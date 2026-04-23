use anyhow::{Context, Result};
use clap::Parser;
use std::fs;
use std::path::PathBuf;
use yamnet_rust::custom_head_merge::merge_heads;

#[derive(Debug, Parser)]
#[command(about = "Merge binary logistic custom heads by averaging raw logits")]
struct Args {
    #[arg(long, required = true, num_args = 1..)]
    inputs: Vec<PathBuf>,
    #[arg(long, required = true)]
    output: PathBuf,
    #[arg(long, default_value = "rescue_combined")]
    head_name: String,
    #[arg(
        long,
        default_value = "",
        help = "Comma-separated extra positive labels to include in metadata."
    )]
    add_labels: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let add_labels = args
        .add_labels
        .split(',')
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .map(str::to_string)
        .collect::<Vec<_>>();

    let artifact = merge_heads(&args.inputs, &args.head_name, &add_labels)?;
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }
    let bytes = serde_json::to_vec(&artifact).context("serialize merged head")?;
    fs::write(&args.output, bytes)
        .with_context(|| format!("write merged head {}", args.output.display()))?;
    println!("saved merged head: {}", args.output.display());
    Ok(())
}
