"""Write the manifest of the benchmark audios.

The manifest is the single list of audios that the three implementations (speech.rs, the official
transformers implementation and speech.cpp) transcribe.
It holds the 28 FLEURS clips of the model repository (`tests/samples.json`) and the three reference
audios that are split into several chunks.

Usage: `uv run --project tools/bench python tools/bench/manifest.py -o manifest.json [--limit N]`

Only the standard library is used, so the script also runs with a plain `python3`.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import wave
from pathlib import Path

MODEL_REVISION = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
SAMPLE_RATE = 16_000
REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "fixtures" / "cohere-transcribe2"
MODE = "verbatim"
# Reference audios that the official processor splits into several chunks.
REFERENCE_AUDIOS = ["ja_verbatim_long", "en_verbatim_long", "zh_verbatim_over35"]


def data_dir() -> Path:
    base = os.environ.get("SPEECH_RS_DATA_DIR")
    return Path(base).expanduser() if base else Path.home() / ".cache" / "speech-rs"


def model_dir() -> Path:
    return data_dir() / "models" / "cohere-transcribe-2.0-nano" / MODEL_REVISION


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            sys.exit(f"{path} is not 16 kHz mono 16 bit")
        return w.getnframes() / SAMPLE_RATE


def machine_info() -> dict[str, str]:
    """The chip and the OS version of the machine, for the results."""
    info = {"platform": platform.platform(), "machine": platform.machine()}
    if sys.platform == "darwin":
        for key, cmd in [
            ("chip", ["sysctl", "-n", "machdep.cpu.brand_string"]),
            ("os_version", ["sw_vers", "-productVersion"]),
        ]:
            try:
                info[key] = subprocess.check_output(cmd, text=True).strip()
            except (OSError, subprocess.CalledProcessError):
                pass
    return info


def build_entries() -> list[dict]:
    entries = []
    tests = model_dir() / "tests"
    samples_path = tests / "samples.json"
    if not samples_path.exists():
        sys.exit(f"{samples_path} not found; download the model repository first")
    for s in json.loads(samples_path.read_text(encoding="utf-8"))["samples"]:
        wav = tests / s["audio"]
        entries.append(
            {
                "name": s["sample_id"],
                "group": "fleurs",
                "wav": str(wav.resolve()),
                "audio_seconds": wav_seconds(wav),
                "language": s["language"],
                "mode": MODE,
                "expected_text": s["outputs"][MODE]["transcript"],
            }
        )
    for name in REFERENCE_AUDIOS:
        meta = json.loads((FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))
        wav = FIXTURES_DIR / meta["audio_file"]
        entries.append(
            {
                "name": name,
                "group": "reference",
                "wav": str(wav.resolve()),
                "audio_seconds": wav_seconds(wav),
                "language": meta["language"],
                "mode": MODE,
                "expected_text": meta["text"],
            }
        )
    return entries


def load_manifest(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["entries"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="keep only the first N audios")
    args = parser.parse_args()
    entries = build_entries()
    if args.limit is not None:
        entries = entries[: args.limit]
    manifest = {"model_revision": MODEL_REVISION, "entries": entries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(entries)} audios to {args.output}")


if __name__ == "__main__":
    main()
