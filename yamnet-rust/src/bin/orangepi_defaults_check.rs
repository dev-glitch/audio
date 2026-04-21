use clap::Parser;

#[derive(Debug, Parser)]
struct Args {}

fn main() -> anyhow::Result<()> {
    let _args = Args::parse();
    let issues = yamnet_rust::orangepi_defaults::check_defaults()?;
    if issues.is_empty() {
        println!("Orange Pi defaults are aligned.");
        return Ok(());
    }

    println!("Orange Pi defaults drift detected:");
    for issue in issues {
        println!("- {issue}");
    }
    std::process::exit(1);
}
