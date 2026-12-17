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

## speech.cpp

speech.cpp is only a comparison partner.
The source, the build and the GGUF files live outside the repository, under `${SPEECH_RS_DATA_DIR:-~/.cache/speech-rs}`.
Fetch with `git` and `hf` (not `curl` or `wget`), and clone into an empty directory.
Do not run scripts of this repository inside the cloned directory.

### Get and build

```bash
D=${SPEECH_RS_DATA_DIR:-~/.cache/speech-rs}
SRC=$D/third_party/speech.cpp/c659394d7bcd912fd7e0c8721c42e3c39e428670
mkdir -p "$SRC" && cd "$SRC"
git clone --recurse-submodules https://github.com/nyosegawa/speech.cpp .
git checkout c659394d7bcd912fd7e0c8721c42e3c39e428670
git submodule update --init --recursive
cmake -B build
cmake --build build --config Release -j
SPEECH_NO_UPDATE_CHECK=1 build/speech --version   # speech.cpp 0.19.0, C API 4.7
```

CMake 3.20 or later and a C++17 compiler are needed.
On macOS the build enables Metal and Accelerate; the benchmark runs on the CPU with `--device cpu`.
`bench_speechcpp.py` reads `GGML_ACCELERATE`, `GGML_BLAS` and the related settings from `build/CMakeCache.txt` and writes them to `matmul` in the result.

### GGUF files

Both files go to `$D/models/speech.cpp/cohere-transcribe-2.0-nano/`.

```bash
M=$D/models/speech.cpp/cohere-transcribe-2.0-nano
# Q8_0: revision 4155e4a616703c5ca9c62e75b3fb73c12abaaecf of the GGUF repository
hf download sakasegawa/cohere-transcribe-2.0-nano-GGUF cohere-transcribe-456M-v2.0-Q8_0.gguf \
    --revision 4155e4a616703c5ca9c62e75b3fb73c12abaaecf --local-dir "$M"
# F32: converted from the official weights (revision 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8)
cd "$SRC/reference/cohere-transcribe"
uv run python convert.py cohere-transcribe-2.0-nano "$M"   # cohere-transcribe-456M-v2.0-F32.gguf
```

The converter downloads the pinned checkpoint through `huggingface_hub` (about 15 minutes the first time) and needs Python 3.12, which `uv` fetches.
If the conversion does not work, use `cohere-transcribe-456M-v2.0-F16.gguf` of the same repository revision with `--precision F16` and say so in the results.

### Run

```bash
python3 tools/bench/bench_speechcpp.py --manifest manifest.json \
    --gguf "$M/cohere-transcribe-456M-v2.0-Q8_0.gguf" --precision Q8_0 \
    --output-prefix out/speechcpp_q8 --passes 3
```

speech.cpp takes one language for each run, so the script starts one `/usr/bin/time -l build/speech asr <GGUF> --device cpu --threads 4 --language <language> --transcript-mode verbatim --format json` process for each language, with `SPEECH_NO_UPDATE_CHECK=1`.
Each process gets the first audio of its language as the warmup, then the audios of the language for every pass.
The GGUF is read once before each process to fill the OS cache.
The script reads the texts from the standard output (JSON) and the load seconds and the seconds of each audio from the standard error.
It writes `<prefix>_<language>.json` (the result JSON) and `<prefix>_<language>.time` (the output of `/usr/bin/time -l`) for each language, and prints the `--run` arguments for `summarize.py`.
The summary takes the maximum of the peak memory and the median of the load seconds over the processes.
If a recognition stops at the most the model writes, `speech asr` exits with 3; the script warns and keeps the result (the `stop` of each run is in the JSON).

## speech.rs

The speech.rs run is the example `bench` of `speech-cohere-transcribe2`.
It is not part of the distributed CLI.

```bash
cargo build --release -p speech-cohere-transcribe2 --example bench
```

The run for the table (no `--stages`, no pause):

```bash
RAYON_NUM_THREADS=4 /usr/bin/time -l target/release/examples/bench \
    --model model-f32.gguf --manifest manifest.json -o rust_f32.json --passes 3 2> rust_f32.time
```

- It reads the precision from `speech.precision` of the GGUF and writes it as `precision`.
- It reads the GGUF once before the load, so that the load seconds do not include the disk read, and measures `Transcriber::load`.
- The threads come from `RAYON_NUM_THREADS`.
  If it is not set, `threads` in the JSON says so.
- It also writes `memory_points`: the resident set size in use and the maximum so far, after the load, after the warmup and after the passes.
  The maximum so far (`getrusage`) never goes down, so the memory in use shows what each step holds.
- On Windows the memory points are not measured, and `memory_points` says so.

The run for the stages (separate from the table, because the parts are loaded separately and the peak memory and the seconds differ):

```bash
RAYON_NUM_THREADS=4 target/release/examples/bench \
    --model model-f32.gguf --manifest manifest.json -o rust_f32_stages.json --stages
```

It measures the mel, the encoder and the decoder (with the number of generated tokens) of one chunk of audio, the first FLEURS audio of the manifest, once for each pass.
It writes `stages` and `memory_points`.

The run for the memory breakdown:

```bash
RAYON_NUM_THREADS=4 target/release/examples/bench \
    --model model-f32.gguf --manifest manifest.json -o rust_f32_pause.json --pause-after-warmup
```

After the warmup it prints the process id to the standard error and waits for a line on the standard input.
While it waits, run `vmmap --summary <pid>` from another terminal, then press Enter in the first one.
`--pause-after-warmup` also works with `--stages`.

## Windows: default build and x86-64-v3 build

`.github/workflows/bench-windows.yml` measures two builds of the `bench` example on the same `windows-latest` runner.
It runs when the `bench` label is added to a pull request and on a manual run.
The conditions differ from the table above, because the runner has its own CPU and its own number of cores:

- Threads: the default.
  `RAYON_NUM_THREADS` is not set.
- One launch is the warmup and one measured pass (`--passes 1`) of the 31 audios of the manifest.
- The default build and the x86-64-v3 build (`-C target-feature=+crt-static -C target-cpu=x86-64-v3`, built in `target-v3`) alternate for 3 launches each, for f32 and then for q8.
  The runner CPU differs between runs, so both builds are measured in the same job.
- `dumpbin /dependents` of both executables is printed, and the job fails if one needs `VCRUNTIME*` or `MSVCP*`.
- With the x86-64-v3 build, the job also runs the test `transcribe_reference` and `tests/q8.rs` (default path, report only).
  A failure of `transcribe_reference` does not stop the job; the job prints whether it passed.
- The result JSON files, the output of `compare_builds.py`, the `dumpbin` output and the test outputs are uploaded as the artifact `bench-windows-<run attempt>`.

The job only measures.
Whether the x86-64-v3 build is used is decided from the results of more than one run.

## Compare two builds

```bash
python3 tools/bench/compare_builds.py --manifest manifest.json --baseline default \
    --run default f32 default_f32_1.json --run x86-64-v3 f32 v3_f32_1.json \
    --run default q8 default_q8_1.json --run x86-64-v3 q8 v3_q8_1.json \
    --output-json compare.json
```

Each `--run BUILD PRECISION RESULT` is the result JSON of one launch.
Repeat it for every launch; the launches of the same build and precision are grouped.
The script prints a table and writes the same values as JSON.
For each build and precision it shows the RTFx of every launch, their median, the median divided by the median of the baseline build (`--baseline`, the first build by default), and the number of audios whose text equals the official text in each launch.
The script uses only the standard library and `manifest.py`.

## Result JSON

All implementations write this form.
A process of one implementation writes one file; speech.cpp writes one file for each language.

| Key | Meaning |
| --- | --- |
| `implementation` | Name of the implementation, for example `official transformers` |
| `precision` | `float32`, `q8`, `F32` or `Q8_0` |
| `threads` | Number of threads (speech.rs writes a text instead of a number if `RAYON_NUM_THREADS` is not set) |
| `load_seconds` | Load time of the model |
| `warmup` | Number of warmup transcriptions |
| `passes` | Number of passes |
| `runs` | List of `{pass, name, audio_seconds, seconds, text}`, one for each pass and audio |
| `machine` | `chip`, `os_version`, `platform`, `machine` of the measured machine |
| `files` | List of `{role, path}` of the files that were used (weights, GGUF, executable, manifest) |
| `versions` | Versions and commits, for example `torch`, `transformers_commit` |
| `matmul` | The matrix multiplication implementation and its version |
| `run_kind` | speech.rs only: `table`, `stages` or `paused`; only `table` runs go into the main table |

Two keys are optional and are written only by the speech.rs example:

| Key | Meaning |
| --- | --- |
| `stages` | List of `{name, mel_seconds, encoder_seconds, decoder_seconds, decoder_tokens}` for one chunk of audio |
| `memory_points` | `{after_load_rss_bytes, after_warmup_rss_bytes, after_passes_rss_bytes}` (in use) and the same keys with `max_rss_bytes` (maximum so far) |

## Summary

```bash
python3 tools/bench/summarize.py --manifest manifest.json \
    --run official.json official.time \
    --run rust_q8.json rust_q8.time \
    --output-md summary.md --output-json summary.json
```

Each `--run` takes a result JSON and the output of `/usr/bin/time -l` of the process that wrote it, or `-` for a run without it (the speech.rs `--stages` and paused runs).
A result whose `run_kind` is not `table` gets a row of its own, such as `speech.rs f32 (stages)`, which is left out of the main table and shown only with the stages and memory points.
Results with the same `implementation` and `precision` are merged into one row: the peak memory is the maximum and the load time is the median of the processes.
The script writes a Markdown table with one row for each implementation and the same values as JSON.
It adds the SHA-256 of every file in `files`, the commits and the versions.
The texts that differ from the official text are listed with the expected and the actual text.
When a result has `stages` or `memory_points`, they are shown in separate tables.
The script uses only the standard library and `manifest.py`, so `python3` is enough.

## Run time of the whole manifest

These are the elapsed times of a dry run of the 31 audios with `--passes 1`, one implementation at a time, on the development machine while other work was running on it.
Use them to plan a measurement, and expect them to change.
The values of the dry run are not results and are not written here.

| Implementation | One pass, wall clock | Estimate for 3 passes |
| --- | --- | --- |
| Official transformers | 12 min | 13 min |
| speech.rs f32 | 16.5 min | 18.5 min |
| speech.cpp F32 | 22.5 min | 25 min |
| speech.cpp Q8_0 | 2 min | 5 min |

- The estimate is the one-pass time plus two more passes of the transcription seconds (about 0.6 to 1.6 min each).
- Except for speech.cpp Q8_0, the processes spent most of the wall clock outside the timed sections: the user CPU time of the official run and the speech.rs run was a small part of the wall clock, and two speech.cpp F32 processes waited for minutes, one in the load and one in a transcription.
  The cause was not identified (other work on the machine is the likely one).
  Without the two waits, the speech.cpp F32 run took about 1.5 min.
  Plan for the longer times above, and compare the wall clock with the user CPU time in each `.time` file before you trust a run.
- Run the implementations one at a time, and keep other heavy work off the machine during a measurement.
