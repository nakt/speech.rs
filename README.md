# speech.rs

A pure-Rust, CPU-only inference implementation of [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), built on [candle](https://github.com/huggingface/candle).

> [!NOTE]
> This is a hobby project, still in early development.
> Transcription does not work yet: for now, `speech` can only convert the official model weights to a GGUF file.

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
- Python with [uv](https://docs.astral.sh/uv/), only for generating reference data from the official implementation

## Directory Structure

| Path | Contents |
| --- | --- |
| `crates/speech-core` | Model-independent parts: reading of 16 kHz mono 16-bit wav files, splitting of long audio at the same samples as the official processor, and joining of per-chunk texts |
| `crates/speech-cohere-transcribe2` | Cohere Transcribe 2: conversion to GGUF, reading of GGUF files, mel feature computation, the encoder (subsampling, 24 conformer blocks, final norm and encoder bridge), the decoder with greedy generation, and decoding of tokens to text |
| `crates/speech-cli` | The `speech` command |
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
```

The GGUF file holds the weights in float32 together with the model configuration and the tokenizer, so the model is a single file.
The output for Nano is about 1.8 GB.
`--precision` selects the weight type; only `f32` is available for now.
The layout of the file is described in [docs/models/cohere-transcribe2.md](docs/models/cohere-transcribe2.md).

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
Without the file these tests pass without comparing anything.
With `SPEECH_RS_REQUIRE_DATA=1` they fail instead when the data is missing, which tells a wrong data location apart from a skipped test.
CI does not run these comparisons.

```bash
SPEECH_RS_REQUIRE_DATA=1 cargo test -p speech-cohere-transcribe2 --test encoder -- --nocapture --test-threads=1
```

To regenerate the reference data from the official implementation, see [tools/reference/README.md](tools/reference/README.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

The Cohere Transcribe 2 model weights are distributed separately by Cohere under the Apache License 2.0 and are not included in this repository.
