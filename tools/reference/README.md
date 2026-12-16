# Reference data tooling

`dump_reference.py` runs the official implementation of Cohere Transcribe 2 Nano (transformers) on CPU in float32 and saves intermediate values.
The Rust implementation is compared against these values one stage at a time.

## Environment

- [uv](https://docs.astral.sh/uv/) is the only prerequisite.
  `uv run` creates the virtual environment from `uv.lock`.
- transformers is pinned to the commit `c354f11433419623ffe961c10ff62c0293430883` as a git dependency, because the `cohere_asr_v2` model is not in a release yet.
- Python 3.11 to 3.13 is used (`requires-python` in `pyproject.toml`), limited by the PyTorch wheels.
- About 1 GB of disk for the model weights and about 90 MB for the large reference data.

## Run

```bash
uv run --project tools/reference python tools/reference/dump_reference.py
```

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

## Add an audio

Add one entry to the `AUDIOS` list in `dump_reference.py` (name, language, mode and the clips of `tests/audio/` in the model repository to concatenate) and run the script again.

## Lint

```bash
uv run --project tools/reference ruff check tools/reference/dump_reference.py
uv run --project tools/reference ruff format --check tools/reference/dump_reference.py
```
