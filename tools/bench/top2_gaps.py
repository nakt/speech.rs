"""Write the top-two logit gaps of the official decoder for the six reference audios.

For every chunk of every reference audio and every generation step, the output holds the gap between
the largest and the second largest logit (computed in float32), and the token ids of the two.
CI has no large reference data, so `tests/q8.rs` reads this small file to tell whether a step where
the q8 model differs from the official ids is one where the official top two were nearly tied.

Usage: `uv run --project tools/bench python tools/bench/top2_gaps.py -o fixtures/cohere-transcribe2/decoder_top2.json`

Ties are resolved by the smaller token id (first occurrence of the maximum).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

MODEL_REVISION = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
TRANSFORMERS_COMMIT = "c354f11433419623ffe961c10ff62c0293430883"
REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "cohere-transcribe2"
REFERENCE_AUDIOS = [
    "ja_verbatim_short",
    "en_clean_short",
    "ja_verbatim_long",
    "es_clean_unsplit",
    "zh_verbatim_over35",
    "en_verbatim_long",
]


def data_dir() -> Path:
    base = os.environ.get("SPEECH_RS_DATA_DIR")
    return Path(base).expanduser() if base else Path.home() / ".cache" / "speech-rs"


def reference_dir() -> Path:
    name = f"{MODEL_REVISION}-{TRANSFORMERS_COMMIT[:12]}"
    return data_dir() / "reference" / "cohere-transcribe2" / name


def top_two(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gap (float32), top-1 id and top-2 id of every row of a float32 `[steps, vocab]` array."""
    rows = np.arange(logits.shape[0])
    top1 = np.argmax(logits, axis=1)
    masked = logits.copy()
    masked[rows, top1] = -np.inf
    top2 = np.argmax(masked, axis=1)
    gap = logits[rows, top1] - logits[rows, top2]
    return gap.astype(np.float32), top1, top2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()

    audios: dict[str, list[dict[str, list]]] = {}
    for audio in REFERENCE_AUDIOS:
        meta = json.loads((FIXTURES_DIR / f"{audio}.json").read_text())
        tensors = load_file(reference_dir() / f"{audio}.safetensors")
        chunks = []
        for c, chunk in enumerate(meta["chunks"]):
            logits = tensors[f"chunk{c}.decoder.logits"]
            assert logits.dtype == np.float32, logits.dtype
            gap, top1, top2 = top_two(logits)
            assert top1.tolist() == chunk["generated_ids"], f"{audio} chunk {c}: top1 != generated"
            # float(np.float32) widens to float64 exactly; json writes the shortest repr of it.
            chunks.append(
                {
                    "gap": [float(g) for g in gap],
                    "top1": top1.tolist(),
                    "top2": top2.tolist(),
                }
            )
        audios[audio] = chunks

    out = {
        "model_revision": MODEL_REVISION,
        "transformers_commit": TRANSFORMERS_COMMIT,
        "audios": audios,
    }
    args.output.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    steps = sum(len(c["top1"]) for chunks in audios.values() for c in chunks)
    print(f"wrote {args.output}: {sum(len(v) for v in audios.values())} chunks, {steps} steps")


if __name__ == "__main__":
    main()
