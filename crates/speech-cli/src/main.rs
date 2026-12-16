use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use speech_cli::transcribe::{self, TranscribeArgs};
use speech_cohere_transcribe2::{Precision, convert_to_gguf};

/// Pure-Rust speech recognition.
#[derive(Parser)]
#[command(name = "speech", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Convert the official safetensors files of a model to a GGUF file.
    Convert {
        /// Directory with the official files (model.safetensors, config.json, ...).
        model_dir: PathBuf,
        /// Output GGUF file.
        #[arg(short, long)]
        output: PathBuf,
        /// Precision of the weights in the output file.
        #[arg(long, value_enum, default_value_t = PrecisionArg::F32)]
        precision: PrecisionArg,
    },
    /// Transcribe audio files with a GGUF model.
    #[command(long_about = transcribe::LONG_ABOUT)]
    Transcribe(TranscribeArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum PrecisionArg {
    F32,
    Q8,
}

impl From<PrecisionArg> for Precision {
    fn from(value: PrecisionArg) -> Self {
        match value {
            PrecisionArg::F32 => Precision::F32,
            PrecisionArg::Q8 => Precision::Q8_0,
        }
    }
}

fn main() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.command {
        Command::Convert {
            model_dir,
            output,
            precision,
        } => {
            let count = convert_to_gguf(&model_dir, &output, precision.into())
                .with_context(|| format!("failed to convert {}", model_dir.display()))?;
            println!("wrote {count} tensors to {}", output.display());
        }
        Command::Transcribe(args) => return transcribe::run(&args),
    }
    Ok(ExitCode::SUCCESS)
}
