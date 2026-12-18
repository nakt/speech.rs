# speech.rs

A pure-Rust, CPU-only inference implementation of [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), built on [candle](https://github.com/huggingface/candle).

> [!NOTE]
> This is a hobby project, still in early development.
> `speech` converts the official model weights to a GGUF file and transcribes wav, mp3 and m4a files with it.

## Motivation

Inspired by [speech.cpp](https://github.com/nyosegawa/speech.cpp), which runs speech models as a single self-contained binary plus a GGUF model file, with no Python or CUDA required. This project is an experiment, driven by curiosity, to see how far the same idea goes in Rust.

## Goals

- Run Cohere Transcribe 2 (starting with the Nano model) on CPU only
- Pure Rust: no FFI to ggml or ONNX Runtime
- Ship as a single executable, with model weights kept as separate files
- Match the reference implementation (Hugging Face transformers) at the intermediate-tensor level

## Tech Stack

- Rust 1.100.1 (pinned in `rust-toolchain.toml`), edition 2024
- [candle](https://github.com/huggingface/candle) (`candle-core`) for tensors and GGUF files
- [clap](https://github.com/clap-rs/clap) for the command line
- [symphonia](https://github.com/pdeljanov/Symphonia) and [rubato](https://github.com/HEnquist/rubato) for decoding and resampling the input of the command line
- Python with [uv](https://docs.astral.sh/uv/), only for generating reference data from the official implementation

## Directory Structure

| Path | Contents |
| --- | --- |
| `crates/speech-core` | Model-independent parts: reading of 16 kHz mono 16-bit wav files, splitting of long audio at the same samples as the official processor, and joining of per-chunk texts |
| `crates/speech-cohere-transcribe2` | Cohere Transcribe 2: conversion to GGUF, reading of GGUF files, mel feature computation, the encoder (subsampling, 24 conformer blocks, final norm and encoder bridge), the decoder with greedy generation, and decoding of tokens to text |
| `crates/speech-cli` | The `speech` command: `convert`, and `transcribe` with the conversion of wav, mp3 and m4a input to 16 kHz mono |
| `docs/models/` | Specifications of the supported models |
| `tools/reference/` | Script that dumps reference data from the official implementation |
| `fixtures/` | Small reference data and test audio used by the tests |

## Setup

Build the `speech` command from source:

```bash
cargo build --release -p speech-cli
```

The binary is `target/release/speech` (`speech.exe` on Windows).
Windows builds are also attached to [GitHub Releases](https://github.com/nakt/speech.rs/releases) for tagged versions.
The Windows `.exe` is built for the default x86-64 target, and no x86-64-v3 `.exe` is distributed because it was at most 3.1 % faster in two measurements.

## Usage

### Download the model

Download the official Nano model files from Hugging Face with the [`hf`](https://huggingface.co/docs/huggingface_hub/guides/cli) command:

```bash
hf download CohereLabs/cohere-transcribe-2.0-nano \
  model.safetensors config.json processor_config.json generation_config.json tokenizer.json \
  --revision 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8 \
  --local-dir models/cohere-transcribe-2.0-nano
```

### Convert the model to GGUF

```bash
speech convert models/cohere-transcribe-2.0-nano -o models/cohere-transcribe-2.0-nano-f32.gguf
speech convert models/cohere-transcribe-2.0-nano -o models/cohere-transcribe-2.0-nano-q8_0.gguf --precision q8
```

The GGUF file holds the weights together with the model configuration and the tokenizer, so the model is a single file.
The output for Nano is about 1.8 GB.
With `--precision q8`, the weights of the linear layers and the token embedding are stored as 8-bit blocks (`Q8_0`) and the rest stays float32; the output for Nano is about 0.65 GB.
`--precision` selects the weight type: `f32` (the default) or `q8`.
The layout of the file is described in [docs/models/cohere-transcribe2.md](docs/models/cohere-transcribe2.md).

### Transcribe audio

```bash
speech transcribe -m models/cohere-transcribe-2.0-nano-f32.gguf audio.wav
```

`--model` (`-m`) is required.
The model is loaded once, and the input files are transcribed in the order given.
Wildcards are not expanded by `speech`, so a Unix shell expands them but the Windows `cmd.exe` does not.
In PowerShell, pass the files from `Get-ChildItem`:

```powershell
speech transcribe -m model-f32.gguf (Get-ChildItem *.wav)
```

- `--language <code>`: language of the audio, one of `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`. When omitted, the model detects the language.
- `--mode verbatim|clean`: `verbatim` (default) keeps fillers and repetitions, `clean` removes them.
- `--format text|json`: `text` (default) prints the transcript of each file.
  With two or more files, a `==> <path> <==` line is printed before each transcript.
  `json` prints one JSON object per line: `path` and `text` for a file that succeeded, `path` and `error` for a file that failed.

Accepted inputs are wav, mp3 and m4a (AAC and ALAC) files.
A 16 kHz mono 16-bit wav file is passed to the model as it is.
Any other input is decoded, averaged to mono and resampled to 16 kHz first.
Long audio is split into chunks automatically, as the official processor does.
If a file fails, the error is printed to stderr, the remaining files are still processed, and the exit code is 1.

### Use as a library

`speech-cohere-transcribe2` provides `Transcriber`, which is loaded once from a GGUF file and can transcribe any number of audios (it is `Send` and `Sync`).
It takes a 16 kHz mono 16-bit wav file, or 16 kHz mono samples in the range -1.0 to 1.0.

```rust
use speech_cohere_transcribe2::{Language, TranscribeOptions, Transcriber, TranscriptMode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let transcriber = Transcriber::load("models/cohere-transcribe-2.0-nano-f32.gguf")?;
    let options = TranscribeOptions {
        language: Some(Language::En),
        mode: TranscriptMode::Verbatim,
    };
    let result = transcriber.transcribe_wav("audio.wav", &options)?;
    println!("{}", result.text);
    for chunk in &result.chunks {
        println!("{:?}: {}", chunk.samples(), chunk.text);
    }
    Ok(())
}
```

`transcribe_samples(&[f32], &options)` takes samples already in memory.
Decoding mp3 and m4a and resampling are done in `speech-cli`, not in the library.

## Performance

Measured on an Apple M3 (macOS, CPU only, 4 threads) with 31 audios (28 FLEURS clips and three longer reference audios) in verbatim mode.
RTFx is the audio seconds divided by the transcription seconds (larger is faster), and the peak RSS is the maximum resident set size of the whole process.
The two tables below were measured in different time windows, so their values differ (for example speech.rs q8 is 22.0 in the first and 29.1 in the second) and must not be compared with each other.

Five implementations, measured in the same time window (speech.rs at commit `455ac20`, before pull request 10):

| Implementation | RTFx | Peak RSS (GiB) |
| --- | ---: | ---: |
| official transformers float32 | 18.18 | 4.76 |
| speech.cpp F32 | 10.01 | 2.00 |
| speech.cpp Q8_0 | 22.51 | 0.76 |
| speech.rs f32 | 12.90 | 3.04 |
| speech.rs q8_0 | 21.96 | 3.07 |

speech.rs before and after pull request 13 (the subsampling change, which lowers the memory of the encoder), measured one after the other:

| Implementation | Build | RTFx | Peak RSS (GiB) |
| --- | --- | ---: | ---: |
| f32 | before (`da268d1`) | 14.78 | 3.53 |
| f32 | after (`a004118`) | 14.89 | 1.94 |
| q8_0 | before (`da268d1`) | 29.05 | 2.96 |
| q8_0 | after (`a004118`) | 29.79 | 1.36 |

Before pull request 13, the peak RSS of f32 varied from 3.03 to 3.54 GiB between launches of the same code; each row of the table above is one measurement.
The procedure is in [tools/bench/README.md](tools/bench/README.md), and the conditions, versions and details are in the Performance section of [docs/models/cohere-transcribe2.md](docs/models/cohere-transcribe2.md).

### Accuracy of q8

The q8 model is accepted by `tests/q8.rs` with a criterion that depends on the CPU.
On macOS aarch64, the generated tokens for the six reference audios must equal the official ones exactly, and the character error rate on the FLEURS transcriptions must be at most 0.25 %.
On x86_64, a token that differs from the official one is allowed only when the gap between the official top two logits is below 0.05 and the Rust token is the official second choice; the FLEURS character error rate must be at most the same 0.25 %.

## Development

Run the same checks as CI:

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

The tests do not need the model weights.
Most use only the small data in `fixtures/`.
A few tests compare against large reference data (created by following [tools/reference/README.md](tools/reference/README.md)) and only do the comparison when that data exists; without it they pass and print the reason.
The tests of the encoder, the GGUF reading and the model configuration also need the converted GGUF file: create it with `speech convert` and put it at `${SPEECH_RS_DATA_DIR:-~/.cache/speech-rs}/models/cohere-transcribe-2.0-nano/<revision>/gguf/model-f32.gguf`.
The q8 tests (`--test q8`) use `.../gguf/model-q8_0.gguf` in the same way, and also read the audio and `samples.json` in the `tests/` directory of the model directory (`.../models/cohere-transcribe-2.0-nano/<revision>/tests/`).
Without the file these tests pass without comparing anything.
With `SPEECH_RS_REQUIRE_DATA=1` they fail instead when the data is missing, which tells a wrong data location apart from a skipped test.
CI does not run these comparisons on every push.

```bash
SPEECH_RS_REQUIRE_DATA=1 cargo test -p speech-cohere-transcribe2 --test encoder -- --nocapture --test-threads=1
```

The `model-check` workflow (`.github/workflows/model-check.yml`) runs the checks that need the real Nano weights on Windows and macOS.
It downloads the weights at a pinned revision (about 0.9 GB), verifies their SHA-256, converts them to a GGUF (f32 and q8), checks that the final texts of the six reference recordings equal the official ones, runs the q8 checks of `tests/q8.rs` (on Windows with the default and the forced AVX2 matrix product paths, and on macOS; the default path is the 256-element one only when the runner CPU has VNNI; on a runner without VNNI the run shows a warning but still passes, and the job summary shows the level the default step ran with), and runs `speech transcribe` on an mp3 and a wav file.
It starts in three ways:

- adding the `model-check` label to a pull request,
- a manual run (`workflow_dispatch`, which works only for the workflow on the default branch), and
- pushing a `v*` tag.

The downloaded files are cached with `actions/cache` under the key `model-files-<revision>`.
A run hits a cache saved on its own ref and a cache saved on the default branch.
A cache saved by a pull request is hit only by a re-run of the same pull request.
The cache is saved only when the job succeeds.

To regenerate the reference data from the official implementation, see [tools/reference/README.md](tools/reference/README.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

The `speech` executable (including the `speech.exe` attached to GitHub Releases) contains [symphonia](https://github.com/pdeljanov/Symphonia), which is licensed under MPL-2.0.
Its source code is available on [crates.io](https://crates.io/crates/symphonia).

The Cohere Transcribe 2 model weights are distributed separately by Cohere under the Apache License 2.0 and are not included in this repository.
