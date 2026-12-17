"""Compare the real-time ratio of two builds of the speech.rs bench example.

Each result is a JSON of the common form (see README.md) written by one launch of the bench
example.
Results are grouped by build and precision.
For every launch the script computes the real-time ratio (the audio seconds of the measured pass
divided by its transcription seconds) and the number of audios whose text equals the official text.
For every build and precision it reports the median of the launches, and for the second build it
also reports the ratio of its median to the median of the first build (the baseline).

Usage:
  python tools/bench/compare_builds.py --manifest manifest.json \
      --run default f32 default_f32_1.json --run x86-64-v3 f32 v3_f32_1.json \
      --baseline default --output-json compare.json

Only the standard library is used.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from manifest import load_manifest


def load_launch(path: Path, expected: dict[str, str]) -> dict:
    """The real-time ratio and the matches of one launch (one result JSON)."""
    result = json.loads(path.read_text(encoding="utf-8"))
    runs = result["runs"]
    audio = sum(r["audio_seconds"] for r in runs)
    seconds = sum(r["seconds"] for r in runs)
    names = list(dict.fromkeys(r["name"] for r in runs))
    matched = sum(
        all(r["text"].strip() == expected[name].strip() for r in runs if r["name"] == name)
        for name in names
    )
    return {
        "path": str(path),
        "audio_seconds": audio,
        "seconds": seconds,
        "rtfx": audio / seconds,
        "matched": matched,
        "total": len(names),
        "load_seconds": result.get("load_seconds"),
        "threads": result.get("threads"),
        "machine": result.get("machine"),
    }


def compare(
    runs: list[tuple[str, str, Path]], expected: dict[str, str], baseline: str | None
) -> dict:
    """Groups the launches by precision and build (in the order given) and compares the builds."""
    builds = list(dict.fromkeys(b for b, _, _ in runs))
    precisions = list(dict.fromkeys(p for _, p, _ in runs))
    baseline = baseline or builds[0]
    groups: dict[str, dict[str, dict]] = {}
    for precision in precisions:
        groups[precision] = {}
        for build in builds:
            launches = [
                load_launch(p, expected) for b, pr, p in runs if (b, pr) == (build, precision)
            ]
            if not launches:
                continue
            groups[precision][build] = {
                "launches": launches,
                "rtfx_median": statistics.median(x["rtfx"] for x in launches),
            }
        base = groups[precision].get(baseline)
        for build, group in groups[precision].items():
            group["ratio_to_baseline"] = (
                group["rtfx_median"] / base["rtfx_median"] if base is not None else None
            )
    return {"baseline": baseline, "builds": builds, "precisions": precisions, "groups": groups}


def render(summary: dict) -> str:
    baseline = summary["baseline"]
    out = [
        f"| Precision | Build | Launches (RTFx) | Median RTFx | Median / {baseline} | Matches |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]
    for precision in summary["precisions"]:
        for build, group in summary["groups"][precision].items():
            launches = group["launches"]
            ratio = group["ratio_to_baseline"]
            rtfx = ", ".join(f"{x['rtfx']:.3f}" for x in launches)
            matches = ", ".join(f"{x['matched']}/{x['total']}" for x in launches)
            ratio_text = "n/a" if ratio is None else f"{ratio:.3f}"
            out.append(
                f"| {precision} | {build} | {rtfx} | {group['rtfx_median']:.3f} "
                f"| {ratio_text} | {matches} |"
            )
    out += [
        "",
        "RTFx is the audio seconds divided by the transcription seconds (larger is faster).",
        f"Median / {baseline} is the median of the build divided by the median of {baseline}.",
        "Matches is the number of audios whose text equals the official text, for each launch.",
    ]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--run",
        nargs=3,
        action="append",
        required=True,
        metavar=("BUILD", "PRECISION", "RESULT"),
        help="a result JSON of one launch; repeat it for every launch",
    )
    parser.add_argument(
        "--baseline", help="the build the others are compared with (default: first)"
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    expected = {e["name"]: e["expected_text"] for e in load_manifest(args.manifest)}
    runs = [(build, precision, Path(path)) for build, precision, path in args.run]
    summary = compare(runs, expected, args.baseline)
    print(render(summary))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
