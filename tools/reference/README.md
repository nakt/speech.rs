# Reference data tooling

`dump_reference.py` runs the official implementation of Cohere Transcribe 2 Nano (transformers) on CPU in float32 and saves intermediate values.
The Rust implementation is compared against these values one stage at a time.

## Environment

- [uv](https://docs.astral.sh/uv/) is the only prerequisite.
  `uv run` creates the virtual environment from `uv.lock`.
- transformers is pinned to the commit `c354f11433419623ffe961c10ff62c0293430883` as a git dependency, because the `cohere_asr_v2` model is not in a release yet.
- Python 3.11 to 3.13 is used (`requires-python` in `pyproject.toml`), limited by the PyTorch wheels.
- About 1 GB of disk for the model weights and about 270 MB for the large reference data.

## Run

```bash
uv run --project tools/reference --python 3.12 python tools/reference/dump_reference.py
```

Python 3.12 is used because the table of letters (`crates/speech-core/src/unicode_letters.rs`) is generated from `unicodedata` of Unicode 15.0.
The script stops with a non-zero exit code, before writing the table, when `unicodedata.unidata_version` is not `15.0.0`.

To write only the data that needs no model weights, add `--cases-only`:

```bash
uv run --project tools/reference --python 3.12 python tools/reference/dump_reference.py --cases-only
```

This loads only the tokenizer and the processor settings (not the model weights), and writes only `split_cases.json`, `audio/split_cases.wav` and `join_cases.json` in `fixtures/cohere-transcribe2/` and `crates/speech-core/src/unicode_letters.rs`.
The audios, the mel features, `dither_check.json` and the large reference data are not written.

To write only the audios in other formats, add `--audio-formats-only`:

```bash
uv run --project tools/reference python tools/reference/dump_reference.py --audio-formats-only
```

This makes `en_clean_short.mp3`, `en_clean_short.m4a` and `en_clean_short_22k_stereo.wav` in `fixtures/cohere-transcribe2/audio/` from `audio/en_clean_short.wav`, to check the audio conversion of the CLI.
The model weights are not loaded, and no other file in `fixtures/` and no large reference data is written.
The encoding uses PyAV (`av`), which bundles ffmpeg.

To write only the tokenizer data (`fixtures/cohere-transcribe2/tokenizer.json` and `tokenizer_reference.json`), run:

```bash
uv run --project tools/reference python tools/reference/dump_reference.py --tokenizer-only
```

This mode does not load the model weights and does not rewrite the audio, the mel features or the large reference data outside the repository.
The full run (without the option) also writes these two files.

The script downloads the model at the revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` (`CohereLabs/cohere-transcribe-2.0-nano`) if it is not present yet, and the test clips from the model repository.

Locations:

- The data directory is `$SPEECH_RS_DATA_DIR`, or `~/.cache/speech-rs` when the variable is not set.
- Weights: `<data dir>/models/cohere-transcribe-2.0-nano/<model revision>/`.
- Large reference data: `<data dir>/reference/cohere-transcribe2/<model revision>-<first 12 characters of the transformers commit>/`.
- Small reference data and audio: `fixtures/cohere-transcribe2/` in the repository.
  See the README there for the file layout.

The script is deterministic: running it again with the same environment leaves the files in `fixtures/` unchanged.

The large reference data may be read by other work in progress, so the script never overwrites an existing file there.
Each file is written to a temporary file in the same directory first.
If the destination does not exist, the temporary file is moved to it.
If the destination has the same content, it is left as it is.
If the content differs, the script removes the temporary file, prints the name of the file that differs and exits with a non-zero code without replacing it.
Remove the old file by hand if a change is intended.

## Add an audio

Add one entry to the `AUDIOS` list in `dump_reference.py` (name, language, mode and the clips of `tests/audio/` in the model repository to concatenate) and run the script again.

The optional item `mel_in_fixtures` decides where the mel features are written.
When it is absent (or `True`), they go to `fixtures/cohere-transcribe2/<name>.mel.safetensors`.
When it is `False`, no mel file is written to `fixtures/`, and the mel of each chunk is stored as `chunk<c>.mel` in the large reference data instead, to keep `fixtures/` small.

## Lint

```bash
uv run --project tools/reference ruff check tools/reference/dump_reference.py
uv run --project tools/reference ruff format --check tools/reference/dump_reference.py
```
