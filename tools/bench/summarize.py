"""Summarize the benchmark results into a Markdown table and a JSON.

Each result is a JSON of the common form (see README.md) with the output of `/usr/bin/time -l` of
the process that wrote it.
Results with the same `implementation` and `precision` are merged into one row (speech.cpp runs
one process for each language).

Usage:
  python tools/bench/summarize.py --manifest manifest.json \
      --run official.json official.time --run rust_q8.json rust_q8.time \
      --output-md summary.md --output-json summary.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from manifest import load_manifest

HEADER = (
    "| Implementation | Threads | RTFx (median) | p50 (s) | p90 (s) | Load (s) "
    "| Peak RSS (GiB) | Matches |"
)
RSS_PATTERN = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.MULTILINE)


def peak_rss_bytes(time_output: str) -> int | None:
    """The maximum resident set size in bytes from the output of `/usr/bin/time -l` on macOS."""
    m = RSS_PATTERN.search(time_output)
    return int(m.group(1)) if m else None


def percentile(values: list[float], q: float) -> float:
    """The percentile with linear interpolation between the closest ranks."""
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_runs(run_args: list[list[str]]) -> dict[str, list[dict]]:
    """Groups the results by implementation and precision.

    A result whose `run_kind` is not "table" (the speech.rs `--stages` and paused runs) gets a
    group of its own, so that its load time and peak memory do not mix with the table run.
    Its time output may be "-" (none).
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for result_path, time_path in run_args:
        result = json.loads(Path(result_path).read_text(encoding="utf-8"))
        result["_peak_rss_bytes"] = (
            None
            if time_path == "-"
            else peak_rss_bytes(Path(time_path).read_text(errors="replace"))
        )
        result["_result_path"] = result_path
        label = f"{result['implementation']} {result['precision']}"
        kind = result.get("run_kind", "table")
        if kind != "table":
            label += f" ({kind})"
        groups[label].append(result)
    return groups


def summarize_group(
    label: str, results: list[dict], groups_by_name: dict[str, str], expected: dict[str, str]
) -> dict:
    runs = [r for res in results for r in res["runs"]]
    passes = sorted({r["pass"] for r in runs})
    rtfx = []
    for p in passes:
        in_pass = [r for r in runs if r["pass"] == p]
        rtfx.append(sum(r["audio_seconds"] for r in in_pass) / sum(r["seconds"] for r in in_pass))
    fleurs = [r["seconds"] for r in runs if groups_by_name.get(r["name"]) == "fleurs"]
    peaks = [r["_peak_rss_bytes"] for r in results if r["_peak_rss_bytes"] is not None]

    mismatches = []
    names = []
    for r in runs:
        if r["name"] not in names:
            names.append(r["name"])
    for name in names:
        bad = next(
            (r for r in runs if r["name"] == name and r["text"].strip() != expected[name].strip()),
            None,
        )
        if bad is not None:
            mismatches.append({"name": name, "expected": expected[name], "actual": bad["text"]})

    # speech.cpp runs one process per language, so the same files repeat across results.
    files = []
    seen: set[tuple[str, str]] = set()
    for res in results:
        for f in res.get("files", []):
            if (f["role"], f["path"]) in seen:
                continue
            seen.add((f["role"], f["path"]))
            path = Path(f["path"])
            files.append(
                {
                    "role": f["role"],
                    "path": f["path"],
                    "sha256": sha256(path) if path.is_file() else None,
                }
            )
    commits = sorted(
        {v for res in results for k, v in res.get("versions", {}).items() if "commit" in k}
    )
    return {
        "label": label,
        "run_kind": results[0].get("run_kind", "table"),
        "threads": results[0].get("threads"),
        "passes": len(passes),
        "rtfx_median": statistics.median(rtfx) if rtfx else None,
        "rtfx_per_pass": rtfx,
        "p50_seconds": percentile(fleurs, 0.5) if fleurs else None,
        "p90_seconds": percentile(fleurs, 0.9) if fleurs else None,
        "load_seconds": statistics.median(res["load_seconds"] for res in results),
        "peak_rss_bytes": max(peaks) if peaks else None,
        "matched": len(names) - len(mismatches),
        "total": len(names),
        "mismatches": mismatches,
        "machine": results[0].get("machine"),
        "versions": results[0].get("versions"),
        "matmul": results[0].get("matmul"),
        "commits": commits,
        "files": files,
        "stages": [s for res in results for s in res.get("stages", [])],
        "memory_points": [res["memory_points"] for res in results if "memory_points" in res],
    }


def fmt(value: float | None, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def gib(b: int | None) -> str:
    return "n/a" if b is None else f"{b / 2**30:.2f}"


def render(rows: list[dict]) -> str:
    out = ["# Benchmark summary", ""]
    machine = rows[0]["machine"] or {}
    out += [f"Machine: {machine.get('chip', '?')}, macOS {machine.get('os_version', '?')}", ""]
    out += [
        HEADER,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in (r for r in rows if r["run_kind"] == "table"):
        out.append(
            f"| {r['label']} | {r['threads']} | {fmt(r['rtfx_median'], '.2f')} "
            f"| {fmt(r['p50_seconds'], '.2f')} | {fmt(r['p90_seconds'], '.2f')} "
            f"| {fmt(r['load_seconds'], '.2f')} | {gib(r['peak_rss_bytes'])} "
            f"| {r['matched']}/{r['total']} |"
        )
    out += [
        "",
        "RTFx is the audio seconds divided by the transcription seconds (larger is faster).",
        "p50 and p90 are over the FLEURS audios of all passes.",
        "",
    ]
    out += ["## Mismatches with the official text", ""]
    any_mismatch = False
    for r in rows:
        for m in r["mismatches"]:
            any_mismatch = True
            out += [
                f"- {r['label']}: `{m['name']}`",
                f"  - expected: {m['expected']}",
                f"  - actual: {m['actual']}",
            ]
    if not any_mismatch:
        out.append("None.")
    out.append("")

    staged = [r for r in rows if r["stages"] or r["memory_points"]]
    if staged:
        out += ["## Stages and memory points (not for the table above)", ""]
        for r in staged:
            out.append(f"### {r['label']}")
            out.append("")
            if r["stages"]:
                out += [
                    "| Audio | mel (s) | encoder (s) | decoder (s) | tokens |",
                    "| --- | ---: | ---: | ---: | ---: |",
                ]
                for s in r["stages"]:
                    out.append(
                        f"| {s.get('name', '?')} | {fmt(s.get('mel_seconds'), '.3f')} "
                        f"| {fmt(s.get('encoder_seconds'), '.3f')} "
                        f"| {fmt(s.get('decoder_seconds'), '.3f')} | {s.get('decoder_tokens', 'n/a')} |"
                    )
                out.append("")
            if r["memory_points"]:
                out += [
                    "| RSS (GiB) | After load | After warmup | After passes |",
                    "| --- | ---: | ---: | ---: |",
                ]
                for m in r["memory_points"]:
                    for title, suffix in (("in use", "rss_bytes"), ("max so far", "max_rss_bytes")):
                        out.append(
                            f"| {title} | {gib(m.get(f'after_load_{suffix}'))} "
                            f"| {gib(m.get(f'after_warmup_{suffix}'))} "
                            f"| {gib(m.get(f'after_passes_{suffix}'))} |"
                        )
                out.append("")

    out += ["## Files (SHA-256) and versions", ""]
    for r in rows:
        out.append(f"### {r['label']}")
        out.append("")
        if r["commits"]:
            out.append(f"- commits: {', '.join(r['commits'])}")
        if r["versions"]:
            out.append(f"- versions: {json.dumps(r['versions'], ensure_ascii=False)}")
        if r["matmul"]:
            out.append(f"- matmul: {json.dumps(r['matmul'], ensure_ascii=False)}")
        for f in r["files"]:
            out.append(f"- {f['role']}: `{f['path']}` {f['sha256'] or '(missing)'}")
        out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--run", nargs=2, action="append", required=True, metavar=("RESULT", "TIME_OUTPUT")
    )
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    entries = load_manifest(args.manifest)
    groups_by_name = {e["name"]: e["group"] for e in entries}
    expected = {e["name"]: e["expected_text"] for e in entries}
    rows = [
        summarize_group(label, results, groups_by_name, expected)
        for label, results in load_runs(args.run).items()
    ]
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(render(rows), encoding="utf-8")
    args.output_json.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output_md} and {args.output_json}")


if __name__ == "__main__":
    main()
