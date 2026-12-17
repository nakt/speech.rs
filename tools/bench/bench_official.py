"""Run the official transformers implementation (CPU, float32) over the manifest.

The result is written as the common JSON of the benchmark (see README.md).
For the peak memory, run this script (the `python` of the virtual environment, not `uv run`) under
`/usr/bin/time -l` and pass the output to `summarize.py`.

Usage:
  .venv/bin/python tools/bench/bench_official.py --manifest manifest.json -o official.json \
      [--passes 3] [--threads 4]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration

from manifest import MODEL_REVISION, load_manifest, machine_info, model_dir

TRANSFORMERS_COMMIT = "c354f11433419623ffe961c10ff62c0293430883"
SAMPLE_RATE = 16_000


def read_audio(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0


def matmul_info() -> dict:
    """What `torch` reports about the matrix multiplication backends."""
    config = torch.__config__.show()
    build = {}
    for key in ("BLAS_INFO", "LAPACK_INFO", "USE_MKL", "USE_MKLDNN", "USE_OPENMP"):
        m = re.search(rf"\b{key}=([^,\s]*)", config)
        if m:
            build[key] = m.group(1)
    return {
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
        "mkl_available": bool(torch.backends.mkl.is_available()),
        "openmp_available": bool(torch.backends.openmp.is_available()),
        "build": build,
    }


def warm_file_cache(path: Path) -> None:
    """Read the file once so that the load time does not include the disk read."""
    with open(path, "rb") as f:
        while f.read(64 << 20):
            pass


def transcribe(model, processor, audio: np.ndarray, language: str, mode: str) -> str:
    """The route of a user: the processor splits the audio and `generate` gets all the chunks."""
    inputs = processor.apply_transcription_request(audio, language=language, transcript_mode=mode)
    chunk_index = inputs.pop("audio_chunk_index")
    out = model.generate(**inputs, do_sample=False, num_beams=1)
    return processor.decode(out, skip_special_tokens=True, audio_chunk_index=chunk_index)[0].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)

    entries = load_manifest(args.manifest)
    audios = {e["name"]: read_audio(e["wav"]) for e in entries}

    mdir = model_dir()
    weights = mdir / "model.safetensors"
    if not weights.exists():
        sys.exit(f"{weights} not found")
    warm_file_cache(weights)

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(mdir)
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        mdir, dtype=torch.float32, device_map="cpu"
    ).eval()
    load_seconds = time.perf_counter() - t0
    print(f"load: {load_seconds:.2f} s", flush=True)

    first = entries[0]
    transcribe(model, processor, audios[first["name"]], first["language"], first["mode"])
    print("warmup done", flush=True)

    runs = []
    for p in range(args.passes):
        for e in entries:
            t = time.perf_counter()
            text = transcribe(model, processor, audios[e["name"]], e["language"], e["mode"])
            seconds = time.perf_counter() - t
            runs.append(
                {
                    "pass": p,
                    "name": e["name"],
                    "audio_seconds": e["audio_seconds"],
                    "seconds": seconds,
                    "text": text,
                }
            )
            print(f"pass {p} {e['name']}: {seconds:.2f} s", flush=True)

    result = {
        "implementation": "official transformers",
        "precision": "float32",
        "threads": args.threads,
        "interop_threads": 1,
        "load_seconds": load_seconds,
        "warmup": 1,
        "passes": args.passes,
        "runs": runs,
        "machine": machine_info(),
        "versions": {
            "torch": torch.__version__,
            "transformers_commit": TRANSFORMERS_COMMIT,
            "model_revision": MODEL_REVISION,
        },
        "matmul": matmul_info(),
        "files": [
            {"role": "weights", "path": str(weights)},
            {"role": "manifest", "path": str(args.manifest.resolve())},
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
