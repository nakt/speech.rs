"""Dump reference data from the official Cohere Transcribe 2 Nano implementation.

The official implementation (transformers, pinned in pyproject.toml) is run on CPU in float32.
Small data that the CI can use without weights goes to `fixtures/cohere-transcribe2/` in the
repository.
Large data (encoder and decoder intermediate tensors, dither noise) goes to
`${SPEECH_RS_DATA_DIR:-~/.cache/speech-rs}/reference/cohere-transcribe2/<revision>-<commit12>/`.

Usage: `uv run --project tools/reference python tools/reference/dump_reference.py`

To add an audio, add one entry to `AUDIOS` and run the script again.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import wave
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import save_file
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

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


def data_dir() -> Path:
    base = os.environ.get("SPEECH_RS_DATA_DIR")
    return Path(base).expanduser() if base else Path.home() / ".cache" / "speech-rs"


def check_transformers_commit() -> None:
    dist = metadata.distribution("transformers")
    direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    if commit != TRANSFORMERS_COMMIT:
        sys.exit(f"transformers commit is {commit}, expected {TRANSFORMERS_COMMIT}")


def model_dir() -> Path:
    path = data_dir() / "models" / "cohere-transcribe-2.0-nano" / MODEL_REVISION
    snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=path,
        allow_patterns=["*.json", "*.jinja", "model.safetensors"],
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
    samples = np.concatenate(clips)
    write_wav(FIXTURES_DIR / "audio" / f"{entry['name']}.wav", samples)
    return samples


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


def sort_json(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def main() -> None:
    check_transformers_commit()
    check_mt19937()
    torch.set_grad_enabled(False)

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
        pieces = extractor._split_audio_chunks_energy(torch.from_numpy(audio))
        duration_s = len(audio) / SAMPLE_RATE
        if duration_s <= extractor.max_audio_clip_s - extractor.overlap_chunk_second:
            pieces = [torch.from_numpy(audio)]
        spans, start = [], 0
        for piece in pieces:
            spans.append([start, start + len(piece)])
            start += len(piece)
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
        save_big(big_tensors, out_dir / f"{name}.safetensors")

    (FIXTURES_DIR / "dither_check.json").write_text(sort_json(dither_checks), encoding="utf-8")
    print(f"fixtures: {FIXTURES_DIR}")
    print(f"large data: {out_dir}")


if __name__ == "__main__":
    main()
