//! The `speech transcribe` subcommand.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};
use speech_cohere_transcribe2::{Language, TranscribeOptions, Transcriber, TranscriptMode};

use crate::audio::{AudioInput, load_audio};

/// Output format of `speech transcribe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum FormatArg {
    /// The text of each file (with a `==> path <==` line before it for two or more files).
    Text,
    /// One JSON object per line.
    Json,
}

/// Transcript mode of `speech transcribe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum ModeArg {
    /// Keep fillers and repetitions.
    Verbatim,
    /// Remove fillers and repetitions.
    Clean,
}

impl From<ModeArg> for TranscriptMode {
    fn from(value: ModeArg) -> Self {
        match value {
            ModeArg::Verbatim => TranscriptMode::Verbatim,
            ModeArg::Clean => TranscriptMode::Clean,
        }
    }
}

fn parse_language(code: &str) -> Result<Language, String> {
    Language::from_code(code).map_err(|_| {
        format!("unsupported language `{code}` (use one of ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh)")
    })
}

/// Long help of `speech transcribe`.
pub const LONG_ABOUT: &str = "Transcribe audio files with a GGUF model.\n\n\
        Accepted inputs are wav, mp3 and m4a (AAC and ALAC) files. The library takes 16 kHz mono \
        audio, so every input except a 16 kHz mono 16-bit wav file is converted to 16 kHz mono \
        before it is passed to the model. The model is loaded once and the files are processed \
        in order; a failing file is reported on stderr and the exit code becomes 1.";

/// Arguments of `speech transcribe`.
#[derive(Args, Debug)]
pub struct TranscribeArgs {
    /// GGUF model file made by `speech convert`.
    #[arg(short, long)]
    pub model: PathBuf,
    /// Language of the audio (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh).
    /// The model detects it when omitted.
    #[arg(long, value_parser = parse_language)]
    pub language: Option<Language>,
    /// Transcript mode.
    #[arg(long, value_enum, default_value_t = ModeArg::Verbatim)]
    pub mode: ModeArg,
    /// Output format.
    #[arg(long, value_enum, default_value_t = FormatArg::Text)]
    pub format: FormatArg,
    /// Audio files (wav, mp3, m4a). Wildcards are not expanded.
    #[arg(required = true)]
    pub inputs: Vec<PathBuf>,
}

/// Runs `speech transcribe`. The exit code is 1 when any input failed.
pub fn run(args: &TranscribeArgs) -> Result<ExitCode> {
    let transcriber = Transcriber::load(&args.model)
        .with_context(|| format!("failed to load the model {}", args.model.display()))?;
    let options = TranscribeOptions {
        language: args.language,
        mode: args.mode.into(),
    };
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut failed = false;
    for input in &args.inputs {
        let result = transcribe_file(&transcriber, input, &options);
        if let Err(error) = &result {
            eprintln!("error: {}: {error:#}", input.display());
            failed = true;
        }
        write_result(&mut out, args, input, &result)?;
        out.flush()?;
    }
    Ok(if failed {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

fn transcribe_file(
    transcriber: &Transcriber,
    path: &Path,
    options: &TranscribeOptions,
) -> Result<String> {
    let transcription = match load_audio(path)? {
        AudioInput::Wav16kMono => transcriber.transcribe_wav(path, options)?,
        AudioInput::Samples(samples) => transcriber.transcribe_samples(&samples, options)?,
    };
    Ok(transcription.text)
}

fn write_result(
    out: &mut impl Write,
    args: &TranscribeArgs,
    input: &Path,
    result: &Result<String>,
) -> Result<()> {
    match args.format {
        FormatArg::Json => {
            let path = input.to_string_lossy();
            let value = match result {
                Ok(text) => serde_json::json!({ "path": path, "text": text }),
                Err(error) => serde_json::json!({ "path": path, "error": format!("{error:#}") }),
            };
            writeln!(out, "{value}")?;
        }
        FormatArg::Text => {
            if let Ok(text) = result {
                if args.inputs.len() >= 2 {
                    writeln!(out, "==> {} <==", input.display())?;
                }
                writeln!(out, "{text}")?;
            }
        }
    }
    Ok(())
}
