# Benchmark tooling

These scripts compare the speed and the memory use of Cohere Transcribe 2 Nano in speech.rs (f32 and q8), the official transformers implementation (CPU, float32) and speech.cpp (F32 and Q8_0).
This directory holds the list of audios (the manifest), the run of the official implementation and the summary.
The speech.rs and speech.cpp runs write the same JSON form (see "Result JSON") and are described in their own sections of this file.

Values measured while developing these tools are for checking the tools only.
Do not quote them as results.

## Environment

- [uv](https://docs.astral.sh/uv/) is the only prerequisite.
  `uv sync --project tools/bench` creates `tools/bench/.venv` from `uv.lock`.
- transformers is pinned to the commit `c354f11433419623ffe961c10ff62c0293430883` as a git dependency, the same commit as `tools/reference/`.
- Python 3.11 to 3.13 is used (`requires-python` in `pyproject.toml`), limited by the PyTorch wheels.
- The model repository (revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`) must be in `${SPEECH_RS_DATA_DIR:-~/.cache/speech-rs}/models/cohere-transcribe-2.0-nano/<revision>/`, with `model.safetensors` and `tests/`.
  `tools/reference/dump_reference.py` downloads the weights; the `tests/` directory (the FLEURS audios and `samples.json`) comes from the same repository.

## Conditions

These are the conditions that every implementation follows.

- Audios: the 28 FLEURS clips of the model repository (9.96 to 25.8 s) and three reference audios of `fixtures/cohere-transcribe2/` that are split into several chunks (`ja_verbatim_long`, `en_verbatim_long`, `zh_verbatim_over35`), 31 in total.
  The mode is verbatim.
  The language comes from `samples.json` (FLEURS) or from the json of the fixture (reference audios).
- Threads: 4.
  speech.rs uses `RAYON_NUM_THREADS=4`, the official implementation uses `torch.set_num_threads(4)` and `torch.set_num_interop_threads(1)`, and speech.cpp uses `--threads 4`.
- Warmup: after the model is loaded, the first audio of the manifest is transcribed once in each process.
  The result is not recorded.
- Passes: one pass transcribes all the audios of the manifest in order.
  The default is 3 passes (`--passes`).
- Measured values:
  - RTFx: the audio seconds of one pass divided by the transcription seconds of the pass (larger is faster).
    The table shows the median of the passes.
  - p50 and p90 of the transcription seconds of each audio, over the FLEURS audios of all passes.
  - Load seconds: `from_pretrained` of the model and the processor, measured after the weights were read once to fill the OS cache.
  - Peak memory: the maximum resident set size of the whole process, from `/usr/bin/time -l` on macOS.
  - Matches: the number of audios whose text equals the official text (`samples.json` for FLEURS, the json of the fixture for the reference audios) after trimming white space.
    It is a check that the implementations did the same work, not a pass or fail.
- The transcription seconds start when the audio samples are given and end when the final text is returned.
  Loading the model is not included.
  For the official implementation, the processor, `generate` and the decoding of the text are included, and long audios take the route a user takes (the processor splits the audio and `generate` gets all the chunks together).
- `/usr/bin/time -l` must wrap the built executable directly (`.venv/bin/python`, `target/release/examples/bench`, speech.cpp `build/speech`), not `uv run` or `cargo run`, because those would be the measured process.

## Manifest

```bash
uv run --project tools/bench python tools/bench/manifest.py -o manifest.json
uv run --project tools/bench python tools/bench/manifest.py -o manifest2.json --limit 2
```

`--limit N` keeps the first N audios.
The manifest is a JSON with `model_revision` and `entries`.
Each entry has:

| Key | Meaning |
| --- | --- |
| `name` | The sample id (FLEURS) or the fixture name |
| `group` | `fleurs` or `reference` |
| `wav` | Absolute path of the 16 kHz mono 16 bit wav |
| `audio_seconds` | Length of the audio |
| `language` | Language code to give to the model |
| `mode` | `verbatim` |
| `expected_text` | The official text |

## Official implementation

```bash
uv sync --project tools/bench
/usr/bin/time -l tools/bench/.venv/bin/python tools/bench/bench_official.py \
    --manifest manifest.json -o official.json --passes 3 2> official.time
```

The default is 4 threads (`--threads`) and 3 passes.
The time output goes to a file by the redirect of the standard error (the script prints its progress to the standard output).
It records the versions of torch and transformers and what `torch` reports about the matrix multiplication (the BLAS in the build settings; on macOS it is Accelerate).
A float32 run on the CPU is slow, so use `--limit 2` and `--passes 1` for a check of the tool.

## Result JSON

All implementations write this form.
A process of one implementation writes one file; speech.cpp writes one file for each language.

| Key | Meaning |
| --- | --- |
| `implementation` | Name of the implementation, for example `official transformers` |
| `precision` | `float32`, `q8`, `F32` or `Q8_0` |
| `threads` | Number of threads |
| `load_seconds` | Load time of the model |
| `warmup` | Number of warmup transcriptions |
| `passes` | Number of passes |
| `runs` | List of `{pass, name, audio_seconds, seconds, text}`, one for each pass and audio |
| `machine` | `chip`, `os_version`, `platform`, `machine` of the measured machine |
| `files` | List of `{role, path}` of the files that were used (weights, GGUF, executable, manifest) |
| `versions` | Versions and commits, for example `torch`, `transformers_commit` |
| `matmul` | The matrix multiplication implementation and its version |

Two keys are optional and are written only by the speech.rs example in a separate run (not for the table):

| Key | Meaning |
| --- | --- |
| `stages` | List of `{name, mel_seconds, encoder_seconds, decoder_seconds, decoder_tokens}` for one chunk of audio |
| `memory_points` | `{after_load_rss_bytes, after_warmup_rss_bytes, after_passes_rss_bytes}` |

## Summary

```bash
python3 tools/bench/summarize.py --manifest manifest.json \
    --run official.json official.time \
    --run rust_q8.json rust_q8.time \
    --output-md summary.md --output-json summary.json
```

Each `--run` takes a result JSON and the output of `/usr/bin/time -l` of the process that wrote it.
Results with the same `implementation` and `precision` are merged into one row: the peak memory is the maximum and the load time is the median of the processes.
The script writes a Markdown table with one row for each implementation and the same values as JSON.
It adds the SHA-256 of every file in `files`, the commits and the versions.
The texts that differ from the official text are listed with the expected and the actual text.
When a result has `stages` or `memory_points`, they are shown in separate tables.
The script uses only the standard library and `manifest.py`, so `python3` is enough.
