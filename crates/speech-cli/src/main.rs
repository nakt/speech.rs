use clap::Parser;

/// Pure-Rust speech recognition.
#[derive(Parser)]
#[command(name = "speech", version, about)]
struct Cli {}

fn main() {
    let _cli = Cli::parse();
}
