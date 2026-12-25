"""Audit the fixed-budget CSRT comparison from saved frame scores. Needs only NumPy."""

import json
import math
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def compare():
    summary = json.loads((RESULTS / "summary.json").read_text())["annotation"]["CSRT"]
    rule = summary["rule"]
    if rule["long_gap"] != 0:
        raise ValueError("This comparison assumes no fallback to interpolation")

    rows = []
    with (np.load(RESULTS / "benchmark_ious.npz") as benchmark,
          np.load(RESULTS / "annotation_CSRT.npz") as scores):
        names = sorted(k.split("/")[-1] for k in scores if k.startswith("even/0.05/"))
        for i, name in enumerate(names):
            if i % 4 == 0:  # every fourth sequence is reserved for tuning
                continue
            frames = len(benchmark[f"corrected/CSRT/{name}"]) + 1
            labels = max(2, math.ceil(0.05 * frames))
            data = scores[f"even/0.05/{name}"]
            if len(data) != frames - labels:
                raise ValueError(f"Unexpected number of scored frames for {name}")
            # Columns from run_annotation.measure. Select between already scored outlines.
            forward, backward, average, line, agreement, position, _ = data.T
            nearest = np.where(position <= 0.5, forward, backward)
            both = np.where(agreement >= rule["agree"], average, nearest)
            rows.append((name, frames, labels, line.mean(dtype=float), both.mean(dtype=float)))

    weights = [frames - labels for _, frames, labels, _, _ in rows]
    for col, method in [(3, "interpolation"), (4, "both ways")]:
        pooled = np.average([r[col] for r in rows], weights=weights)
        if not np.isclose(pooled, summary["scores"][method]["0.05"]["mean"]):
            raise ValueError(f"Results disagree with summary.json for {method}")
    return rows


def main():
    rows = compare()
    wins = sum(both > line for _, _, _, line, both in rows)
    print("# Where does tracking improve on interpolation?\n")
    print(f"With a 5% label budget, bidirectional CSRT beats interpolation on "
          f"**{wins} of {len(rows)} test videos**. Each video counts once here. "
          "The [benchmark average](tables.md) weights each unlabeled frame equally.\n")
    print("Both methods get the same evenly spaced labels, including both ends. "
          "The budget rounds up per video, with a minimum of two labels. "
          "Only the remaining frames contribute to mean IoU. "
          "Rows run from the largest gain to the largest loss.\n")
    print("| Video | Frames | Labels | Interpolation | CSRT | Difference |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, frames, labels, line, both in sorted(rows, key=lambda r: r[3] - r[4]):
        print(f"| {name} | {frames} | {labels} | {line:.3f} | {both:.3f} | {both-line:+.3f} |")
    print("\nDifferences use unrounded values. Labels come from the VOT2018 ground truth.\n")
    print("[Project](../README.md) | [Selection rule](../aoi_tracking/annotate.py) | "
          "[Rebuild this table](../scripts/compare_videos.py)")


if __name__ == "__main__":
    main()
