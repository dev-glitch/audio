use clap::Parser;

#[derive(Debug, Parser)]
struct Args {
    #[arg(
        long,
        default_value = "runtime",
        value_parser = clap::builder::PossibleValuesParser::new(
            yamnet_rust::orangepi_preflight::VALID_MODES
        )
    )]
    mode: String,
    #[arg(long, default_value = yamnet_rust::orangepi_preflight::DEFAULT_TARGET_TRIPLE)]
    target_triple: String,
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let issues = yamnet_rust::orangepi_preflight::check_preflight(&args.mode, &args.target_triple)?;
    if issues.is_empty() {
        println!("Orange Pi preflight OK ({})", args.mode);
        return Ok(());
    }

    println!("Orange Pi preflight failed:");
    for issue in issues {
        println!("- {issue}");
    }
    std::process::exit(1);
}
