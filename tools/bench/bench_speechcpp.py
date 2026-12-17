"""Run speech.cpp (CPU) over the manifest and write the results in the common JSON of the benchmark.

speech.cpp takes one language for each run, so the audios of the manifest are split by language and
one `speech asr` process runs for each language.
Each process transcribes the first audio of its language once as the warmup, then the audios of
the language for every pass, and is wrapped by `/usr/bin/time -l`.
For each language the script writes `<prefix>_<language>.json` (the common form, see README.md) and
`<prefix>_<language>.time` (the output of `/usr/bin/time -l`), and prints the `--run` arguments for
`summarize.py`.

Usage:
  python3 tools/bench/bench_speechcpp.py --manifest manifest.json --gguf <model.gguf> \
      --precision Q8_0 --output-prefix out/speechcpp_q8 [--passes 3] [--threads 4]

Only the standard library and `manifest.py` are used, so `python3` is enough.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from manifest import data_dir, load_manifest, machine_info

SPEECH_CPP_COMMIT = "c659394d7bcd912fd7e0c8721c42e3c39e428670"
TIME_BIN = "/usr/bin/time"
# stderr of `speech asr`: "Loaded <model> on CPU in 5.27 s" and, for each file in order,
# "<file>: 10.02 s of audio in 0.446 s, RTFx 22.5".
LOAD_PATTERN = re.compile(r"^Loaded .* in ([0-9.]+) s\s*$", re.MULTILINE)
FILE_PATTERN = re.compile(r"^(.*): ([0-9.]+) s of audio in ([0-9.]+) s, RTFx [0-9.]+\s*$")
# Exit status of `speech asr` when a recognition stopped at the most the model writes. The texts
# of all the files are still written.
EXIT_STOPPED_AT_MAX = 3


def default_source_dir() -> Path:
    return data_dir() / "third_party" / "speech.cpp" / SPEECH_CPP_COMMIT


def warm_file_cache(path: Path) -> None:
    """Read the file once so that the load time does not include the disk read."""
    with open(path, "rb") as f:
        while f.read(64 << 20):
            pass


def read_cmake_cache(build_dir: Path) -> dict[str, str]:
    cache = {}
    path = build_dir / "CMakeCache.txt"
    if not path.exists():
        return cache
    for line in path.read_text(errors="replace").splitlines():
        m = re.match(r"^([A-Za-z0-9_]+):[A-Z]+=(.*)$", line)
        if m:
            cache[m.group(1)] = m.group(2)
    return cache


def matmul_info(build_dir: Path) -> dict:
    """Whether the build uses Accelerate (the BLAS of macOS), from the CMake settings."""
    cache = read_cmake_cache(build_dir)
    keys = ["GGML_BLAS", "GGML_ACCELERATE", "GGML_BLAS_VENDOR", "GGML_METAL", "GGML_NATIVE"]
    settings = {k: cache[k] for k in keys if k in cache}
    return {
        "accelerate": cache.get("GGML_ACCELERATE") == "ON" and cache.get("GGML_BLAS") == "ON",
        "cmake": settings,
        "blas_library": cache.get("BLAS_Accelerate_LIBRARY"),
    }


def git_output(source_dir: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(source_dir), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_language(
    speech: Path, gguf: Path, language: str, wavs: list[str], threads: int, time_path: Path
) -> tuple[list[dict], float]:
    """Run one process; return the transcriptions in order and the load seconds."""
    cmd = [
        TIME_BIN,
        "-l",
        "-o",
        str(time_path),
        str(speech),
        "asr",
        str(gguf),
        "--device",
        "cpu",
        "--threads",
        str(threads),
        "--language",
        language,
        "--transcript-mode",
        "verbatim",
        "--format",
        "json",
        *wavs,
    ]
    env = {**os.environ, "SPEECH_NO_UPDATE_CHECK": "1"}
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
    if proc.returncode not in (0, EXIT_STOPPED_AT_MAX):
        sys.exit(f"speech asr failed for {language} (exit {proc.returncode}):\n{proc.stderr}")
    if proc.returncode == EXIT_STOPPED_AT_MAX:
        print(f"warning: {language}: a recognition stopped at the most the model writes")

    texts = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    load = LOAD_PATTERN.search(proc.stderr)
    timings = [m for line in proc.stderr.splitlines() if (m := FILE_PATTERN.match(line))]
    if load is None or len(timings) != len(wavs) or len(texts) != len(wavs):
        sys.exit(
            f"cannot read the output of speech asr for {language}: expected {len(wavs)} files, "
            f"got {len(texts)} texts and {len(timings)} timings; load line found: "
            f"{load is not None}\n{proc.stderr}"
        )
    items = []
    for wav, text, timing in zip(wavs, texts, timings, strict=True):
        if text["file"] != wav or timing.group(1) != wav:
            sys.exit(f"the files of speech asr are out of order for {language}: {text['file']}")
        items.append(
            {"seconds": float(timing.group(3)), "text": text["text"].strip(), "stop": text["stop"]}
        )
    return items, float(load.group(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--precision", required=True, help="F32, Q8_0 or F16 (the fallback)")
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=default_source_dir())
    parser.add_argument("--passes", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    speech = args.source_dir / "build" / "speech"
    if not speech.exists():
        sys.exit(f"{speech} not found; build speech.cpp first (see README.md)")
    if not args.gguf.exists():
        sys.exit(f"{args.gguf} not found")
    version = subprocess.check_output(
        [str(speech), "--version"], text=True, env={**os.environ, "SPEECH_NO_UPDATE_CHECK": "1"}
    ).strip()

    by_language: dict[str, list[dict]] = defaultdict(list)
    for e in load_manifest(args.manifest):
        by_language[e["language"]].append(e)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    commit = git_output(args.source_dir, "rev-parse", "HEAD")
    versions = {
        "speech_cpp": version,
        "speech_cpp_commit": commit,
        "ggml_commit": git_output(args.source_dir / "ggml", "rev-parse", "HEAD"),
    }
    matmul = matmul_info(args.source_dir / "build")
    machine = machine_info()
    run_args = []
    for language, entries in sorted(by_language.items()):
        # The cache is warmed in every process so that the load time is measured the same way.
        warm_file_cache(args.gguf)
        wavs = [entries[0]["wav"]] + [e["wav"] for _ in range(args.passes) for e in entries]
        stem = f"{args.output_prefix.name}_{language}"
        time_path = args.output_prefix.with_name(f"{stem}.time")
        items, load_seconds = run_language(
            speech, args.gguf, language, wavs, args.threads, time_path
        )
        runs = []
        for i, (item, e) in enumerate(
            zip(items[1:], [e for _ in range(args.passes) for e in entries])
        ):
            runs.append(
                {
                    "pass": i // len(entries),
                    "name": e["name"],
                    "audio_seconds": e["audio_seconds"],
                    "seconds": item["seconds"],
                    "text": item["text"],
                    "stop": item["stop"],
                }
            )
        result = {
            "implementation": "speech.cpp",
            "precision": args.precision,
            "threads": args.threads,
            "language": language,
            "load_seconds": load_seconds,
            "warmup": 1,
            "passes": args.passes,
            "runs": runs,
            "machine": machine,
            "versions": versions,
            "matmul": matmul,
            "files": [
                {"role": "gguf", "path": str(args.gguf.resolve())},
                {"role": "executable", "path": str(speech.resolve())},
                {"role": "manifest", "path": str(args.manifest.resolve())},
            ],
        }
        result_path = args.output_prefix.with_name(f"{stem}.json")
        result_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{language}: load {load_seconds:.2f} s, {len(runs)} runs -> {result_path}")
        run_args.append(f"--run {result_path} {time_path}")
    print("summarize.py arguments:")
    print(" \\\n".join(run_args))


if __name__ == "__main__":
    main()
