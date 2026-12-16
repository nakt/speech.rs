"""Dump reference data from the official Cohere Transcribe 2 Nano implementation.

The official implementation (transformers, pinned in pyproject.toml) is run on CPU in float32.
Small data that the CI can use without weights goes to `fixtures/cohere-transcribe2/` in the
repository.
Large data (encoder and decoder intermediate tensors, dither noise) goes to
`${SPEECH_RS_DATA_DIR:-~/.cache/speech-rs}/reference/cohere-transcribe2/<revision>-<commit12>/`.

Usage: `uv run --project tools/reference --python 3.12 python tools/reference/dump_reference.py`
(Python 3.12 is needed for the Unicode 15.0 data, see `check_unidata_version`).

`--cases-only` writes only the data that needs no model weights (the split cases, the join cases and
the table of letters) and leaves the audios, the mel features and the large data untouched.

`--audio-formats-only` writes only the audios in other formats (mp3, m4a and a 22.05 kHz stereo wav)
made from `audio/en_clean_short.wav`, to check the audio conversion of the CLI. Neither the model
nor the large data is touched.

With `--tokenizer-only`, only `tokenizer.json` and `tokenizer_reference.json` are written to the
fixtures. The model weights are not loaded and the large reference data is not rewritten.

To add an audio, add one entry to `AUDIOS` and run the script again.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import shutil
import sys
import types
import unicodedata
import wave
from importlib import metadata
from pathlib import Path

import av
import numpy as np
import torch
import torchaudio
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import save_file
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
from transformers.models.cohere_asr.feature_extraction_cohere_asr import CohereAsrFeatureExtractor
from transformers.models.cohere_asr_v2 import processing_cohere_asr_v2 as official_processing

MODEL_REPO = "CohereLabs/cohere-transcribe-2.0-nano"
MODEL_REVISION = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
# Must match the commit pinned in pyproject.toml (checked at start-up).
TRANSFORMERS_COMMIT = "c354f11433419623ffe961c10ff62c0293430883"

SAMPLE_RATE = 16000

# Lengths of the `torch.randn` outputs stored in `frontend_reference.safetensors`.
# 16 has no tail redraw, 17 and 31 have a partial block, 1000 and 16001 have several blocks and a
# partial block. Lengths below 16 use another procedure in PyTorch and are not covered.
RANDN_LENGTHS = [16, 17, 31, 1000, 16001]

# The list of audios.
# `sources` are the files in `tests/audio/` of the model repository, concatenated in this order.
# `language` is a language code and `mode` is `verbatim` or `clean`.
# `mel_in_fixtures` (default True) is False for the audios whose mel features are not stored in
# `fixtures/` (to keep it small); their mel goes to the large data as `chunk<c>.mel`.
AUDIOS = [
    {
        "name": "ja_verbatim_short",
        "language": "ja",
        "mode": "verbatim",
        "sources": ["ja_jp-1744__row_000641.wav"],
    },
    {
        "name": "en_clean_short",
        "language": "en",
        "mode": "clean",
        "sources": ["en_us-1671__row_000110.wav"],
    },
    {
        # Longer than 35 s, so that the official processor splits it into 2 chunks.
        "name": "ja_verbatim_long",
        "language": "ja",
        "mode": "verbatim",
        "sources": [
            "ja_jp-1961__row_000592.wav",
            "ja_jp-1744__row_000641.wav",
            "ja_jp-1744__row_000641.wav",
        ],
    },
    {
        # Longer than 30 s and at most 35 s, so that it is not split.
        "name": "es_clean_unsplit",
        "language": "es",
        "mode": "clean",
        "sources": ["es_419-1664__row_000265.wav", "es_419-1729__row_000047.wav"],
        "mel_in_fixtures": False,
    },
    {
        # 320 samples over 35 s, so that it is split into 2 chunks; Chinese is joined without spaces.
        "name": "zh_verbatim_over35",
        "language": "zh",
        "mode": "verbatim",
        "sources": ["cmn_hans_cn-1759__row_000709.wav", "cmn_hans_cn-1972__row_000562.wav"],
        "mel_in_fixtures": False,
    },
    {
        # 71.4 s, split into 3 chunks.
        "name": "en_verbatim_long",
        "language": "en",
        "mode": "verbatim",
        "sources": [
            "en_us-1852__row_000300.wav",
            "en_us-1671__row_000110.wav",
            "en_us-1852__row_000300.wav",
            "en_us-1671__row_000110.wav",
        ],
        "mel_in_fixtures": False,
    },
]

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "cohere-transcribe2"
UNICODE_LETTERS_PATH = REPO_ROOT / "crates" / "speech-core" / "src" / "unicode_letters.rs"

# The Unicode version of `unicodedata` that the table of letters is generated from.
UNICODE_VERSION = "15.0.0"


def data_dir() -> Path:
    base = os.environ.get("SPEECH_RS_DATA_DIR")
    return Path(base).expanduser() if base else Path.home() / ".cache" / "speech-rs"


def check_transformers_commit() -> None:
    dist = metadata.distribution("transformers")
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    if commit != TRANSFORMERS_COMMIT:
        sys.exit(f"transformers commit is {commit}, expected {TRANSFORMERS_COMMIT}")


def model_dir(with_weights: bool = True) -> Path:
    path = data_dir() / "models" / "cohere-transcribe-2.0-nano" / MODEL_REVISION
    snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=path,
        allow_patterns=["*.json", "*.jinja"] + (["model.safetensors"] if with_weights else []),
    )
    return path


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            sys.exit(f"{path} is not 16 kHz mono 16 bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(samples.astype("<i2").tobytes())


# Audios in other formats, all made from `audio/en_clean_short.wav` by `write_audio_formats`.
# `rate` is the sampling rate of the output, `encoder` is the PyAV codec name (None for a wav).
# The two channels hold the same values.
AUDIO_FORMATS_SOURCE = "en_clean_short"
AUDIO_FORMATS = [
    {"file": "en_clean_short.mp3", "rate": 44100, "encoder": "libmp3lame", "bit_rate": 128_000},
    {"file": "en_clean_short.m4a", "rate": 48000, "encoder": "aac", "bit_rate": 128_000},
    {"file": "en_clean_short_22k_stereo.wav", "rate": 22050, "encoder": None},
]


def resample_stereo(samples: np.ndarray, rate: int) -> np.ndarray:
    """Resample 16 kHz int16 mono to `rate` as float32 in [-1, 1) and duplicate it to 2 channels."""
    mono = torch.from_numpy(samples.astype(np.float32) / 32768.0)
    out = torchaudio.functional.resample(mono, SAMPLE_RATE, rate).numpy()
    return np.stack([out, out])


def write_stereo_wav(path: Path, stereo: np.ndarray, rate: int) -> None:
    ints = np.clip(np.round(stereo * 32768.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(ints.T.tobytes())


def write_encoded(path: Path, stereo: np.ndarray, rate: int, encoder: str, bit_rate: int) -> None:
    """Encode planar float stereo to mp3 or m4a (AAC-LC in MP4), without any time-dependent tag."""
    # `+bitexact` keeps the encoders and the muxers from writing the version of the library and
    # the current time.
    with av.open(
        str(path),
        "w",
        format="mp4" if encoder == "aac" else None,
        container_options={"fflags": "+bitexact"},
    ) as container:
        stream = container.add_stream(encoder, rate=rate, layout="stereo")
        stream.bit_rate = bit_rate
        stream.codec_context.flags |= av.codec.context.Flags.bitexact
        stream.codec_context.format = "fltp"
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(stereo, dtype=np.float32), format="fltp", layout="stereo"
        )
        frame.sample_rate = rate
        frame.pts = 0
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def write_audio_formats() -> None:
    """The mp3, the m4a and the 22.05 kHz stereo wav, made from one 16 kHz mono wav."""
    audio_dir = FIXTURES_DIR / "audio"
    samples = read_wav(audio_dir / f"{AUDIO_FORMATS_SOURCE}.wav")
    for fmt in AUDIO_FORMATS:
        path = audio_dir / fmt["file"]
        stereo = resample_stereo(samples, fmt["rate"])
        if fmt["encoder"] is None:
            write_stereo_wav(path, stereo, fmt["rate"])
        else:
            write_encoded(path, stereo, fmt["rate"], fmt["encoder"], fmt["bit_rate"])
        print(f"  wrote {path.name}: {path.stat().st_size} bytes")


def build_audio(entry: dict) -> np.ndarray:
    clips = []
    for name in entry["sources"]:
        src = hf_hub_download(
            MODEL_REPO,
            f"tests/audio/{name}",
            revision=MODEL_REVISION,
            local_dir=data_dir() / "models" / "cohere-transcribe-2.0-nano" / MODEL_REVISION,
        )
        clips.append(read_wav(Path(src)))
    # The wav is written by `main` after the large data is checked, so that a stop in `save_big`
    # leaves the fixtures of the audio untouched.
    return np.concatenate(clips)


@contextlib.contextmanager
def record_randn(store: list):
    """Record every tensor returned by `torch.randn` while the official code runs."""
    original = torch.randn

    def wrapper(*args, **kwargs):
        out = original(*args, **kwargs)
        store.append(out.clone())
        return out

    torch.randn = wrapper
    try:
        yield
    finally:
        torch.randn = original


def mt19937_randn(seed: int, n: int) -> np.ndarray:
    """Re-implementation of `torch.randn(n)` (float32, CPU, n >= 16) from a seed.

    This is the procedure written in docs/models/cohere-transcribe2.md (taken from speech.cpp).
    """
    f32 = np.float32

    def uniform(count: int, rng: np.random.RandomState) -> np.ndarray:
        raw = rng.randint(0, 2**32, size=count, dtype=np.uint64).astype(np.uint32)
        return (raw & np.uint32(2**24 - 1)).astype(f32) * f32(2.0**-24)

    def box_muller(block: np.ndarray) -> None:
        for start in range(0, len(block) - 15, 16):
            d = block[start : start + 16]
            u1 = f32(1.0) - d[:8]
            u2 = d[8:]
            radius = np.sqrt(f32(-2.0) * np.log(u1))
            theta = f32(2.0 * np.pi) * u2
            d[:8] = radius * np.cos(theta)
            d[8:] = radius * np.sin(theta)

    rng = np.random.RandomState(seed)
    data = uniform(n, rng)
    box_muller(data)
    if n % 16 != 0:
        tail = uniform(16, rng)
        box_muller(tail)
        data[n - 16 :] = tail
    return data


def check_mt19937() -> None:
    # First output of mt19937 seeded with 5489 is 3499211612 (reference value).
    first = np.random.RandomState(5489).randint(0, 2**32, size=1, dtype=np.uint64)[0]
    if first != 3499211612:
        sys.exit("numpy RandomState does not behave as mt19937 with init_genrand")


def tensors_close_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    diff = (a - b).abs()
    return {
        "length": int(a.numel()),
        "max_abs_diff": float(diff.max()),
        "bit_exact": bool(torch.equal(a, b)),
        "fraction_equal": float((a == b).float().mean()),
    }


def dump_frontend_reference(extractor) -> None:
    """Write the small data for the Rust mel front end: `torch.randn` outputs, filters and window."""
    tensors: dict[str, torch.Tensor] = {}
    for length in RANDN_LENGTHS:
        gen = torch.Generator()
        gen.manual_seed(length)
        tensors[f"randn.{length}"] = torch.randn(length, dtype=torch.float32, generator=gen)
    tensors["mel_filters"] = extractor.mel_filters.to(torch.float32).contiguous().clone()
    tensors["window"] = torch.hann_window(400, periodic=False, dtype=torch.float32).contiguous()
    save_file(tensors, str(FIXTURES_DIR / "frontend_reference.safetensors"))


def save_big(tensors: dict[str, torch.Tensor], dest: Path) -> None:
    """Write large reference data without touching an existing file.

    The data is written to a temporary file in the same directory first.
    - `dest` does not exist: the temporary file is moved to `dest` with `os.replace`.
    - `dest` exists with the same bytes: `dest` is left as it is and the temporary file is removed.
    - `dest` exists with different bytes: `dest` is left as it is, the temporary file is removed,
      the file name is printed and the script stops with a non-zero exit code.
    Other processes may be reading `dest`, so it is never overwritten.
    """
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        save_file(tensors, str(tmp))
        if not dest.exists():
            os.replace(tmp, dest)
            print(f"  wrote {dest.name}")
        elif dest.read_bytes() == tmp.read_bytes():
            print(f"  unchanged {dest.name}")
        else:
            print(f"ERROR: {dest} differs from the newly generated data; not replaced")
            sys.exit(1)
    finally:
        tmp.unlink(missing_ok=True)


# Token id sequences decoded by the official tokenizer into `tokenizer_reference.json`.
# Each item is a list of token strings; the ids are looked up in the tokenizer.
TOKENIZER_CASES = [
    # Valid UTF-8 (3 bytes), and the same bytes cut short.
    ["<0xE3>", "<0x81>", "<0x82>"],
    ["<0xE3>", "<0x81>"],
    ["<0xE3>", "<0x81>", "\u2581", "<0x41>"],
    # Invalid byte on its own, and valid and invalid bytes in the same run.
    ["<0xFF>"],
    ["<0xE3>", "<0x81>", "<0x82>", "<0xFF>"],
    ["<0xFF>", "<0xE3>", "<0x81>", "<0x82>"],
    # A special token between the bytes of one character.
    ["<0xE3>", "<|endoftext|>", "<0x81>", "<0x82>"],
    # Ordinary words with special tokens.
    ["<|startoftranscript|>", "\u2581Hello", "\u2581world", "<|endoftext|>"],
    ["\u2581Hello", "<|endoftext|>"],
    # Leading spaces.
    ["\u2581"],
    ["\u2581", "\u2581", "\u2581Hello"],
    ["\u2581", "\u2581", "\u2581", "\u2581Hello"],
    # Several ordinary words.
    ["\u2581Hello", "\u2581world", "\u2581the", "\u2581is"],
]


def dump_tokenizer_reference(mdir: Path, tokenizer) -> None:
    """Copy the official `tokenizer.json` and write decoded text of the test id sequences."""
    shutil.copyfile(mdir / "tokenizer.json", FIXTURES_DIR / "tokenizer.json")
    cases = []
    for tokens in TOKENIZER_CASES:
        ids = tokenizer.convert_tokens_to_ids(tokens)
        if tokenizer.unk_token_id in ids:
            sys.exit(f"unknown token in {tokens}")
        cases.append(
            {
                "ids": ids,
                "tokens": tokens,
                "text": tokenizer.decode(ids, skip_special_tokens=True),
            }
        )
    record = {
        "model_revision": MODEL_REVISION,
        "transformers_commit": TRANSFORMERS_COMMIT,
        "cases": cases,
    }
    (FIXTURES_DIR / "tokenizer_reference.json").write_text(sort_json(record), encoding="utf-8")


def sort_json(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def chunk_spans(splitter, audio: torch.Tensor) -> list[list[int]]:
    """Chunk spans (`[start, end]` in samples, end exclusive) as the official `__call__` makes them.

    `splitter` is anything with the attributes `max_audio_clip_s`, `overlap_chunk_second`,
    `sampling_rate` and the method `_split_audio_chunks_energy`: the official feature extractor or
    the object made by `make_splitter`.
    An audio of at most `max(0, max_audio_clip_s - overlap_chunk_second)` seconds is one chunk.
    """
    threshold_s = max(0.0, splitter.max_audio_clip_s - splitter.overlap_chunk_second)
    if len(audio) / splitter.sampling_rate <= threshold_s:
        pieces = [audio]
    else:
        pieces = splitter._split_audio_chunks_energy(audio)
    spans, start = [], 0
    for piece in pieces:
        spans.append([start, start + len(piece)])
        start += len(piece)
    return spans


def make_splitter(config: dict, calls: list):
    """An object that runs the official splitting functions with the settings of `config`.

    The official functions use only four attributes of the instance, so the class functions are
    bound to a namespace (the constructor of the official class also builds the mel filter bank,
    which fails for some sampling rates).
    Every call of `_find_split_point_energy` is appended to `calls` as `(start, end, result)`.
    """
    ns = types.SimpleNamespace(
        sampling_rate=config["sampling_rate"],
        max_audio_clip_s=config["max_audio_clip_s"],
        overlap_chunk_second=config["overlap_chunk_second"],
        min_energy_window_samples=config["min_energy_window_samples"],
    )
    find = types.MethodType(CohereAsrFeatureExtractor._find_split_point_energy, ns)

    def recording_find(waveform, start_idx, end_idx):
        result = find(waveform, start_idx, end_idx)
        calls.append((start_idx, end_idx, result))
        return result

    ns._find_split_point_energy = recording_find
    ns._split_audio_chunks_energy = types.MethodType(
        CohereAsrFeatureExtractor._split_audio_chunks_energy, ns
    )
    return ns


def split_config(max_s: float, overlap_s: float, window: int, rate: int = SAMPLE_RATE) -> dict:
    return {
        "sampling_rate": rate,
        "max_audio_clip_s": max_s,
        "overlap_chunk_second": overlap_s,
        "min_energy_window_samples": window,
    }


def synth_wave(
    seed: int, length: int, valleys: tuple = (), zeros: tuple = (), base: int = 3000
) -> np.ndarray:
    """A 16 bit noise (random signs) whose amplitude is `base` except at the valleys.

    `valleys` is a list of `(center, floor)`: around the center the amplitude is `floor` plus
    1 per sample to the left and 3 per sample to the right, so that one window is clearly the
    quietest (the slopes differ so that the two windows next to the center are not alike).
    `zeros` is a list of `(start, end)` ranges set to 0 (exactly 0 energy).
    """
    t = np.arange(length)
    amp = np.full(length, float(base))
    for center, floor in valleys:
        d = t - center
        amp = np.minimum(amp, floor + np.where(d < 0, 1.0, 3.0) * np.abs(d))
    signs = np.random.RandomState(seed).randint(0, 2, size=length) * 2 - 1
    wave_ = np.rint(amp).astype(np.int64) * signs
    for a, b in zeros:
        wave_[a:b] = 0
    return wave_.astype("<i2")


def split_case_definitions() -> list[dict]:
    """The synthetic audios and settings for the split cases (see the README of the fixtures).

    Valleys are listed from the first split to the last, with decreasing floors, so that an
    earlier valley that falls into a later search range is not quieter than the later one.
    """
    d = split_config
    return [
        {  # 3 or more chunks; the chunk size is 8000 and the search range is 4000 samples.
            "name": "three_chunks_valleys",
            "config": d(0.5, 0.25, 160),
            "length": 22000,
            "valleys": ((6000, 300), (12000, 200), (18000, 100)),
        },
        {  # several windows with the energy 0: the first of them is the split point.
            "name": "zero_windows_first",
            "config": d(0.5, 0.25, 160),
            "length": 12000,
            "zeros": ((4000 + 2 * 160 + 1, 4000 + 8 * 160),),
        },
        {  # the search range (1000) is not longer than the window (1600): the midpoint.
            "name": "range_shorter_than_window",
            "config": d(0.5, 0.0625, 1600),
            "length": 20000,
        },
        {  # the overlap equals the chunk length: the search range starts at the chunk start.
            "name": "overlap_equals_max",
            "config": d(0.5, 0.5, 160),
            "length": 22000,
            "valleys": ((5000, 300), (12000, 200), (19000, 100)),
        },
        {  # the overlap is larger than the chunk length.
            "name": "overlap_larger_than_max",
            "config": d(0.5, 0.75, 160),
            "length": 22000,
            "valleys": ((5000, 300), (12000, 200), (19000, 100)),
        },
        {  # the overlap is 0: the search range is 1 sample (the context is at least 1).
            "name": "overlap_zero",
            "config": d(0.5, 0.0, 160),
            "length": 20000,
        },
        {  # negative overlap: longer than the chunk, not longer than the early-path threshold.
            "name": "overlap_negative_one_chunk",
            "config": d(0.5, -0.5, 160),
            "length": 12000,
        },
        {  # exactly the early-path threshold (1.0 s): one chunk without the splitting function.
            "name": "overlap_negative_threshold",
            "config": d(0.5, -0.5, 160),
            "length": 16000,
        },
        {  # 1 sample over the threshold: the splitting function runs.
            "name": "overlap_negative_threshold_plus_one",
            "config": d(0.5, -0.5, 160),
            "length": 16001,
        },
        {  # exactly the chunk size: one chunk.
            "name": "length_equals_chunk_size",
            "config": d(0.5, 0.25, 160),
            "length": 8000,
            "valleys": ((6000, 200),),
        },
        {  # 1 sample over the chunk size: 2 chunks.
            "name": "length_chunk_size_plus_one",
            "config": d(0.5, 0.25, 160),
            "length": 8001,
            "valleys": ((6000, 200),),
        },
        {  # exactly max - overlap (0.25 s): not split.
            "name": "length_equals_threshold",
            "config": d(0.5, 0.25, 160),
            "length": 4000,
        },
        {  # 1 sample over max - overlap: the splitting function runs, still one chunk.
            "name": "length_threshold_plus_one",
            "config": d(0.5, 0.25, 160),
            "length": 4001,
        },
        {  # only the last window of the search range (not examined by the official code) is 0.
            "name": "last_window_zero",
            "config": d(0.5, 0.25, 160),
            "length": 12000,
            "valleys": ((5500, 200),),
            "zeros": ((4000 + 24 * 160, 8000),),
        },
        {  # chunk size 4062.5 and context 2062.5 samples: Python `round` gives 4062 and 2062.
            "name": "round_half_to_even_down",
            "config": d(0.25390625, 0.12890625, 160),
            "length": 12000,
            "valleys": ((3000, 300), (6000, 200), (9000, 100)),
            "rounding": [4062.5, 4062, 2062.5, 2062],
        },
        {  # chunk size 4187.5: Python `round` gives 4188 (up, to the even number).
            "name": "round_half_to_even_up",
            "config": d(0.26171875, 0.12890625, 160),
            "length": 12000,
            "valleys": ((3000, 300), (6000, 200), (9000, 100)),
            "rounding": [4187.5, 4188, 2062.5, 2062],
        },
        {  # a larger window, as in the real settings (the sizes are scaled down).
            "name": "window_1600",
            "config": d(2.0, 1.0, 1600),
            "length": 70000,
            "valleys": ((24000, 300), (46000, 200)),
        },
    ]


def check_split_search(waveform: np.ndarray, calls: list, window: int, name: str) -> None:
    """Check the energy search of the official code, in float64, for the calls that it made.

    - The result equals the first quietest window of float64 (the official code uses `<`).
    - Where the result is decided by the energy (not the midpoint, not a tie at 0) the smallest
      and the second smallest mean squares differ by 1e-3 or more in relative terms, so that the
      different summation order of the Rust implementation cannot change the result.
    """
    for start, end, got in calls:
        if end - start <= window:
            assert got == (start + end) // 2, (name, start, end, got)
            continue
        energies = []
        for i in range(0, end - start - window, window):
            x = waveform[start + i : start + i + window].astype(np.float64)
            energies.append(float(np.mean(x * x)))
        best = int(np.argmin(energies))
        assert got == start + best * window, (name, start, end, got, start + best * window)
        ordered = sorted(energies)
        if len(ordered) > 1 and ordered[0] == ordered[1]:
            assert ordered[0] == 0.0, (name, "tie at a non-zero energy")
        elif len(ordered) > 1:
            gap = (ordered[1] - ordered[0]) / ordered[1]
            assert gap >= 1e-3, (name, start, end, "relative gap", gap)


def check_exact_float(value: float) -> None:
    """The value survives a JSON round trip and is a short binary fraction."""
    assert json.loads(json.dumps(value)) == value
    assert (value * 1024).is_integer(), value


def build_split_cases() -> tuple[np.ndarray, list[dict]]:
    waves, cases, offset = [], [], 0
    for index, definition in enumerate(split_case_definitions()):
        config = definition["config"]
        for key in ("max_audio_clip_s", "overlap_chunk_second"):
            check_exact_float(config[key])
        samples = synth_wave(
            index + 1,
            definition["length"],
            definition.get("valleys", ()),
            definition.get("zeros", ()),
        )
        if "rounding" in definition:
            chunk_product, chunk_size, context_product, context = definition["rounding"]
            assert config["max_audio_clip_s"] * config["sampling_rate"] == chunk_product
            assert chunk_product % 1 == 0.5 and round(chunk_product) == chunk_size
            assert chunk_size % 2 == 0
            assert config["overlap_chunk_second"] * config["sampling_rate"] == context_product
            assert context_product % 1 == 0.5 and round(context_product) == context
            assert context % 2 == 0
        audio = torch.from_numpy(samples.astype(np.float32) / np.float32(32768.0))
        calls: list = []
        spans = chunk_spans(make_splitter(config, calls), audio)
        assert spans[0][0] == 0 and spans[-1][1] == len(samples)
        assert all(a[1] == b[0] for a, b in itertools.pairwise(spans))
        check_split_search(samples, calls, config["min_energy_window_samples"], definition["name"])
        waves.append(samples)
        cases.append(
            {
                "name": definition["name"],
                "start_sample": offset,
                "num_samples": len(samples),
                **config,
                "spans": spans,
            }
        )
        print(f"  split case {definition['name']}: {len(spans)} chunks")
        offset += len(samples)
    by_name = {c["name"]: c for c in cases}
    assert len(by_name["three_chunks_valleys"]["spans"]) >= 3
    assert len(by_name["overlap_equals_max"]["spans"]) >= 3
    assert len(by_name["overlap_negative_one_chunk"]["spans"]) == 1
    assert len(by_name["overlap_negative_threshold"]["spans"]) == 1
    assert len(by_name["overlap_negative_threshold_plus_one"]["spans"]) > 1
    assert len(by_name["length_equals_chunk_size"]["spans"]) == 1
    assert len(by_name["length_chunk_size_plus_one"]["spans"]) == 2
    zero_first = by_name["zero_windows_first"]["spans"]
    assert zero_first[0][1] == 4000 + 3 * 160, zero_first
    return np.concatenate(waves), cases


def write_split_cases() -> None:
    samples, cases = build_split_cases()
    write_wav(FIXTURES_DIR / "audio" / "split_cases.wav", samples)
    record = {
        "audio_file": "audio/split_cases.wav",
        "num_samples": len(samples),
        "cases": cases,
        "transformers_commit": TRANSFORMERS_COMMIT,
    }
    (FIXTURES_DIR / "split_cases.json").write_text(sort_json(record), encoding="utf-8")


# Texts of the join cases that go through the official `processor.decode`: the language and the
# texts of the chunks (they are encoded, so that the text is changed by the round trip at most).
DECODE_CASES = [
    ("decode_ja", "ja", ["こんにちは、世界。", "今日はいい天気です。", "よろしくお願いします。"]),
    ("decode_zh", "zh", ["你好，世界。", "今天天气很好。"]),
    ("decode_en", "en", ["Hello world.", "This is a test.", "Third chunk."]),
    ("decode_ko", "ko", ["안녕하세요 여러분.", "오늘은 날씨가 좋습니다."]),
    ("decode_ja_empty_chunk", "ja", ["こんにちは", "", "さようなら"]),
    ("decode_en_empty_chunk", "en", ["Hello.", "", "World."]),
    ("decode_en_one_chunk", "en", ["Only one chunk."]),
    ("decode_none_kana", None, ["こんにちは世界", "ありがとう hello"]),
    ("decode_none_latin", None, ["Hello there.", "How are you?"]),
    ("decode_none_empty_chunk", None, ["今日は", "", "晴れです"]),
    ("decode_none_all_empty", None, ["", ""]),
]

# Cases that call the official helpers directly: `(name, language, texts)`.
HELPER_CASES = [
    ("helpers_half_and_half", None, ["漢字かな", "abcd"]),
    ("helpers_no_letters", None, ["123", "!?#"]),
    ("helpers_hangul", None, ["안녕하세요", "여러분"]),
    ("helpers_prolonged_sound_mark_is_letter", None, ["ーーー", "ab"]),
    ("helpers_middle_dot_is_not_letter", None, ["ー・・・", "ab"]),
    ("helpers_halfwidth_katakana", None, ["ｱｲｳｴｵ", "ab"]),
    ("helpers_supplementary_plane_han", None, ["\U00020000\U00020001\U00020002", "ab"]),
    ("helpers_arabic_marks_are_not_letters", None, ["漢字", "َََ"]),
    ("helpers_all_empty", None, ["", "  ", "　"]),
    ("helpers_whitespace_edges_none", None, ["\x1c\x1d漢字\x1e\x1f", "　かな ", "  abc "]),
    ("helpers_whitespace_edges_ja", "ja", ["\x1c\x1d漢字\x1e\x1f", "　かな ", "  abc "]),
    ("helpers_whitespace_edges_en", "en", ["\x1c\x1d漢字\x1e\x1f", "　かな ", "  abc "]),
    ("helpers_control_only_chunk_en", "en", ["abc", "\x1c", "def"]),
    ("helpers_empty_middle_ja", "ja", ["abc", "", "def"]),
    ("helpers_one_chunk_with_spaces", "en", ["  only  "]),
]


def decode_join_case(processor, name: str, language, chunk_texts: list[str]) -> dict:
    """Run the official `processor.decode` on token rows `prompt + text + <|endoftext|>`."""
    tokenizer = processor.tokenizer
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    prompt = processor.apply_transcription_request(
        silence, language=language, transcript_mode="verbatim"
    )["decoder_input_ids"][0].tolist()
    eos = tokenizer.eos_token_id
    assert tokenizer.convert_ids_to_tokens(eos) == "<|endoftext|>"
    rows = [prompt + tokenizer.encode(t, add_special_tokens=False) + [eos] for t in chunk_texts]
    padded = torch.full((len(rows), max(len(r) for r in rows)), tokenizer.pad_token_id)
    for i, row in enumerate(rows):
        padded[i, : len(row)] = torch.tensor(row)
    index = [(0, i) for i in range(len(rows))]
    expected = processor.decode(padded, skip_special_tokens=True, audio_chunk_index=index)
    assert len(expected) == 1
    texts = [tokenizer.decode(row, skip_special_tokens=True) for row in padded.tolist()]
    return {
        "name": name,
        "method": "decode",
        "language": language,
        "texts": texts,
        "text": expected[0],
    }


def helper_join_case(name: str, language, texts: list[str]) -> dict:
    """Join with the official helpers by the rule of the last expression of `processor.decode`."""
    stripped = [t.strip() for t in texts]
    index = [(0, i) for i in range(len(stripped))]
    reassemble = official_processing.CohereAsrV2Processor._reassemble_chunk_texts
    spaced = reassemble(stripped, index, " ")[0]
    unspaced = reassemble(stripped, index, "")[0]
    no_space = language in official_processing._NO_SPACE_LANGS or (
        language is None and official_processing._is_chinese_or_japanese_script(unspaced)
    )
    return {
        "name": name,
        "method": "helpers",
        "language": language,
        "texts": texts,
        "text": unspaced if no_space else spaced,
    }


def write_join_cases(processor) -> None:
    cases = [decode_join_case(processor, *c) for c in DECODE_CASES]
    cases += [helper_join_case(*c) for c in HELPER_CASES]
    by_name = {c["name"]: c for c in cases}
    # Spot checks that the cases exercise both ways of joining.
    assert by_name["decode_ja"]["text"].count(" ") == 0
    assert " " in by_name["decode_en"]["text"]
    assert by_name["decode_none_kana"]["text"].startswith("こんにちは世界ありがとう")
    assert " " in by_name["decode_none_latin"]["text"]
    assert by_name["helpers_half_and_half"]["text"] == "漢字かな abcd"
    assert any(not t.strip() for c in cases for t in c["texts"])
    record = {"cases": cases, "transformers_commit": TRANSFORMERS_COMMIT}
    (FIXTURES_DIR / "join_cases.json").write_text(sort_json(record), encoding="utf-8")
    for case in cases:
        print(f"  join case {case['name']}: {case['text']!r}")


def check_unidata_version() -> None:
    if unicodedata.unidata_version != UNICODE_VERSION:
        sys.exit(
            f"unicodedata is Unicode {unicodedata.unidata_version}, expected {UNICODE_VERSION}; "
            "run with `uv run --project tools/reference --python 3.12`"
        )


def letter_ranges() -> list[tuple[int, int]]:
    """Ranges (both ends included) of the code points whose general category starts with `L`."""
    ranges: list[tuple[int, int]] = []
    for cp in range(0x110000):
        if not unicodedata.category(chr(cp)).startswith("L"):
            continue
        if ranges and ranges[-1][1] == cp - 1:
            ranges[-1] = (ranges[-1][0], cp)
        else:
            ranges.append((cp, cp))
    return ranges


def write_unicode_letters() -> None:
    check_unidata_version()
    ranges = letter_ranges()
    lines = [
        "//! Ranges of the code points whose Unicode general category starts with `L` (letters).",
        "//!",
        "//! Generated by `tools/reference/dump_reference.py`; do not edit by hand.",
        f"//! Unicode version: {unicodedata.unidata_version} (`unicodedata.unidata_version` of the",
        "//! Python used by the script).",
        "//!",
        "//! Each range is `(first, last)` with both ends included, in ascending order.",
        "",
        "#[rustfmt::skip]",
        "pub(crate) const LETTER_RANGES: &[(u32, u32)] = &[",
    ]
    per_line = 4
    for i in range(0, len(ranges), per_line):
        items = " ".join(f"(0x{a:04X}, 0x{b:04X})," for a, b in ranges[i : i + per_line])
        lines.append(f"    {items}")
    lines.append("];")
    UNICODE_LETTERS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  wrote {UNICODE_LETTERS_PATH.name}: {len(ranges)} ranges")


def write_cases(processor) -> None:
    """The reference data that needs no weights: split cases, join cases, table of letters."""
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    write_split_cases()
    write_join_cases(processor)
    write_unicode_letters()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tokenizer-only",
        action="store_true",
        help="write only the tokenizer data in fixtures, without loading the model",
    )
    parser.add_argument(
        "--cases-only",
        action="store_true",
        help="write only the data that needs no weights (split cases, join cases, table of "
        "letters); the model is not loaded and no other file is written",
    )
    parser.add_argument(
        "--audio-formats-only",
        action="store_true",
        help="write only the mp3, m4a and 22.05 kHz stereo wav made from en_clean_short.wav; the "
        "model is not loaded and no other file is written",
    )
    args = parser.parse_args()

    if args.audio_formats_only:
        write_audio_formats()
        print(f"fixtures: {FIXTURES_DIR}")
        return
    check_transformers_commit()
    if args.tokenizer_only:
        FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
        mdir = model_dir(with_weights=False)
        dump_tokenizer_reference(mdir, AutoProcessor.from_pretrained(mdir).tokenizer)
        print(f"fixtures: {FIXTURES_DIR}")
        return
    check_unidata_version()
    check_mt19937()
    torch.set_grad_enabled(False)

    if args.cases_only:
        write_cases(AutoProcessor.from_pretrained(model_dir(with_weights=False)))
        print(f"fixtures: {FIXTURES_DIR}")
        return

    mdir = model_dir()
    out_dir = (
        data_dir()
        / "reference"
        / "cohere-transcribe2"
        / f"{MODEL_REVISION}-{TRANSFORMERS_COMMIT[:12]}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(mdir)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        mdir, dtype=torch.float32, device_map="cpu"
    ).eval()
    extractor = processor.feature_extractor
    dump_frontend_reference(extractor)
    tokenizer = processor.tokenizer
    dump_tokenizer_reference(mdir, tokenizer)
    pad_id = tokenizer.pad_token_id

    # Hooks that capture the intermediate tensors of the encoder and the bridge.
    captured: dict[str, torch.Tensor] = {}

    def save_hook(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            captured[name] = tensor.detach().squeeze(0).contiguous().clone()

        return hook

    encoder = model.model.encoder
    encoder.subsampler.register_forward_hook(save_hook("encoder.subsampler"))
    for i, layer in enumerate(encoder.layers):
        layer.register_forward_hook(save_hook(f"encoder.layers.{i}"))
    encoder.out_norm.register_forward_hook(save_hook("encoder.out_norm"))
    model.model.multi_modal_projector.register_forward_hook(save_hook("encoder_bridge"))

    def encoder_hook(_module, _inputs, output):
        captured["encoder.attention_mask"] = output.attention_mask.detach().squeeze(0).clone()

    encoder.register_forward_hook(encoder_hook)

    dither_checks = {}
    write_cases(processor)

    for entry in AUDIOS:
        name, language, mode = entry["name"], entry["language"], entry["mode"]
        print(f"== {name} ({language}, {mode})")
        samples = build_audio(entry)
        audio = samples.astype(np.float32) / 32768.0

        # Official chunking of the whole audio.
        full = processor.apply_transcription_request(audio, language=language, transcript_mode=mode)
        chunk_index = full["audio_chunk_index"]
        lengths = full["attention_mask"].sum(dim=1).tolist()
        n_chunks = len(chunk_index)
        # Chunk spans in samples, from the splitting function of the official feature extractor.
        spans = chunk_spans(extractor, torch.from_numpy(audio))
        if len(spans) != n_chunks:
            sys.exit(f"{name}: span count {len(spans)} != chunk count {n_chunks}")
        for (a, b), frames in zip(spans, lengths):
            if (b - a) // 160 != frames:
                sys.exit(f"{name}: chunk length mismatch")

        mel_tensors: dict[str, torch.Tensor] = {}
        big_tensors: dict[str, torch.Tensor] = {}
        chunk_records = []
        sequences = []

        for c, (a, b) in enumerate(spans):
            pre = f"chunk{c}."
            chunk_audio = audio[a:b]
            captured.clear()
            noises: list[torch.Tensor] = []
            with record_randn(noises):
                inputs = processor.apply_transcription_request(
                    chunk_audio, language=language, transcript_mode=mode
                )
            if len(inputs["audio_chunk_index"]) != 1:
                sys.exit(f"{name} chunk {c}: unexpectedly split again")
            if len(noises) != 1:
                sys.exit(f"{name} chunk {c}: expected one dither draw, got {len(noises)}")
            noise = noises[0]
            seed = len(chunk_audio)

            # Check the documented dither procedure.
            gen = torch.Generator()
            gen.manual_seed(seed)
            regenerated = torch.randn(seed, dtype=torch.float32, generator=gen)
            emulated = torch.from_numpy(mt19937_randn(seed, seed))
            dither_checks[f"{name}.chunk{c}"] = {
                "seed": seed,
                "noise_equals_manual_seed_length_randn": bool(torch.equal(noise, regenerated)),
                "official_vs_emulated_mt19937": tensors_close_stats(noise, emulated),
            }

            mel = inputs["input_features"][0].contiguous()
            if entry.get("mel_in_fixtures", True):
                mel_tensors[pre + "mel"] = mel
            else:
                big_tensors[pre + "mel"] = mel
            big_tensors[pre + "dither.noise"] = noise.contiguous()
            big_tensors[pre + "dither.seed"] = torch.tensor([seed], dtype=torch.int64)

            gen_inputs = {
                "input_features": inputs["input_features"],
                "attention_mask": inputs["attention_mask"],
                "decoder_input_ids": inputs["decoder_input_ids"],
            }
            out = model.generate(
                **gen_inputs,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=True,
                output_logits=True,
            )
            seq = out.sequences[0]
            prompt_len = inputs["decoder_input_ids"].shape[1]
            logits = torch.stack([step[0] for step in out.logits]).contiguous()
            if logits.shape[0] != len(seq) - prompt_len:
                sys.exit(f"{name} chunk {c}: logits steps {logits.shape[0]} vs tokens")
            for key, tensor in captured.items():
                big_tensors[pre + key] = tensor
            big_tensors[pre + "decoder.logits"] = logits
            big_tensors[pre + "decoder.prompt_ids"] = inputs["decoder_input_ids"][0].clone()
            big_tensors[pre + "decoder.generated_ids"] = seq[prompt_len:].clone()
            sequences.append(seq)

            chunk_records.append(
                {
                    "start_sample": a,
                    "end_sample": b,
                    "seed": seed,
                    "mel_frames": int(mel.shape[0]),
                    "prompt_ids": inputs["decoder_input_ids"][0].tolist(),
                    "generated_ids": seq[prompt_len:].tolist(),
                    "text": tokenizer.decode(seq, skip_special_tokens=True).strip(),
                }
            )
            print(f"  chunk {c}: {b - a} samples, {len(seq) - prompt_len} tokens")

        # Final text: join the per-chunk sequences as the official processor does.
        width = max(len(s) for s in sequences)
        padded = torch.full((len(sequences), width), pad_id, dtype=torch.long)
        for i, s in enumerate(sequences):
            padded[i, : len(s)] = s
        text = processor.decode(padded, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]

        # The same text from the official batch path (all chunks padded together).
        batch_inputs = dict(full)
        batch_index = batch_inputs.pop("audio_chunk_index")
        batch_out = model.generate(**batch_inputs, do_sample=False, num_beams=1)
        batch_text = processor.decode(
            batch_out, skip_special_tokens=True, audio_chunk_index=batch_index
        )[0]
        print(f"  text: {text}")
        if batch_text != text:
            print(f"  NOTE: batch path text differs: {batch_text}")

        # Check the large data first: when it differs, `save_big` stops before any fixture of this
        # audio is written, so the fixtures and the large data stay consistent.
        save_big(big_tensors, out_dir / f"{name}.safetensors")
        write_wav(FIXTURES_DIR / "audio" / f"{name}.wav", samples)
        if mel_tensors:
            save_file(mel_tensors, str(FIXTURES_DIR / f"{name}.mel.safetensors"))
        record = {
            "name": name,
            "audio_file": f"audio/{name}.wav",
            "language": language,
            "mode": mode,
            "sources": entry["sources"],
            "num_samples": len(samples),
            "audio_chunk_index": [list(x) for x in chunk_index],
            "chunks": chunk_records,
            "text": text,
            "batch_path_text": batch_text,
            "model_revision": MODEL_REVISION,
            "transformers_commit": TRANSFORMERS_COMMIT,
        }
        (FIXTURES_DIR / f"{name}.json").write_text(sort_json(record), encoding="utf-8")

    (FIXTURES_DIR / "dither_check.json").write_text(sort_json(dither_checks), encoding="utf-8")
    print(f"fixtures: {FIXTURES_DIR}")
    print(f"large data: {out_dir}")


if __name__ == "__main__":
    main()
