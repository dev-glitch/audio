use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;
use yamnet_rust::max7219_bridge_tool;

#[derive(Debug, Parser)]
#[command(about = "Apply physical-chain permutation to a MAX7219 bridge payload")]
struct Args {
    #[arg(long, default_value = "/tmp/max7219_bridge.in")]
    bridge_in: PathBuf,
    #[arg(long, default_value = "/tmp/max7219_bridge.out")]
    bridge_out: PathBuf,
    #[arg(
        long,
        default_value = "TL,TR,BL,BR",
        help = "Physical module order in chain order (controller DIN -> ...)"
    )]
    physical_order: String,
    #[arg(
        long,
        default_value = "/tmp/max7219_health.txt",
        help = "Optional health file to annotate status in transition logs; pass an empty string to disable."
    )]
    health_file: String,
    #[arg(long, default_value_t = 120)]
    poll_ms: u64,
    #[arg(long)]
    once: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let health_file = if args.health_file.trim().is_empty() {
        None
    } else {
        Some(PathBuf::from(args.health_file.trim()))
    };

    if args.once {
        let (bucket, status) = max7219_bridge_tool::process_once(
            &args.bridge_in,
            &args.bridge_out,
            &args.physical_order,
            health_file.as_deref(),
        )?;
        println!(
            "[max7219-bridge] bucket={} status={} order={}",
            bucket, status, args.physical_order
        );
        return Ok(());
    }

    max7219_bridge_tool::watch(
        &args.bridge_in,
        &args.bridge_out,
        &args.physical_order,
        health_file.as_deref(),
        args.poll_ms,
    )
}
