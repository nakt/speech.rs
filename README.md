# speech.rs

A pure-Rust, CPU-only inference implementation of [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), built on [candle](https://github.com/huggingface/candle).

> [!NOTE]
> This is a hobby project, still in early development. Nothing works yet.

## Motivation

Inspired by [speech.cpp](https://github.com/nyosegawa/speech.cpp), which runs speech models as a single self-contained binary plus a GGUF model file, with no Python or CUDA required. This project is an experiment, driven by curiosity, to see how far the same idea goes in Rust.

## Goals

- Run Cohere Transcribe 2 (starting with the Nano model) on CPU only
- Pure Rust: no FFI to ggml or ONNX Runtime
- Ship as a single executable, with model weights kept as separate files
- Match the reference implementation (Hugging Face transformers) at the intermediate-tensor level

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

The Cohere Transcribe 2 model weights are distributed separately by Cohere under the Apache License 2.0 and are not included in this repository.
