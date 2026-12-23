"""Measure annotation quality against the number of labels, on every video.

    python scripts/run_annotation.py [--tracker CSRT]

The person is simulated by the ground truth of the frames that a method asks for.
Each video is saved as it finishes, so the run can be stopped and started again.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from aoi_tracking import annotate
from aoi_tracking.data import load_sequence, sequence_names
from aoi_tracking.geometry import polygon_iou
from aoi_tracking.trackers import CORRECTED

SHARES = (0.01, 0.02, 0.05, 0.10, 0.20)


def run_video(root, name, tracker, cache):
    path = cache / f"{name}.npz"
    if path.exists():
        return name, dict(np.load(path))
    cv2.setNumThreads(1)
    seq = load_sequence(root, name)
    truth, n = seq.ground_truth, len(seq)
    make, labels = CORRECTED[tracker], truth.__getitem__
    budgets = {s: max(2, math.ceil(s * n)) for s in SHARES}
    adaptive = annotate.ask_where_unsure(make, seq.frames, sorted(set(budgets.values())), labels)
    out = {}
    for share, budget in budgets.items():
        keys = annotate.uniform_keys(n, budget)
        akeys, apolygons = adaptive[budget]
        for method, k, polygons in (
            ("interpolate", keys, annotate.interpolate(keys, labels, n)),
            ("forward", keys, annotate.track_forward(make, seq.frames, keys, labels)),
            ("both ways", keys, annotate.track_both_ways(make, seq.frames, keys, labels)),
            ("ask where unsure", akeys, apolygons),
        ):
            iou = polygon_iou(polygons, truth)
            assert np.allclose(iou[k], 1, atol=1e-6)
            iou[k] = np.nan  # labelled by hand: marked so that it can be counted either way
            out[f"{method}/{share}"] = iou.astype(np.float32)
    np.savez_compressed(path, **out)
    return name, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/vot2018")
    p.add_argument("--out", default="results")
    p.add_argument("--tracker", default="CSRT", choices=list(CORRECTED))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cache = Path("cache") / args.tracker
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_video, args.data, n, args.tracker, cache) for n in sequence_names(args.data)]
        for job in as_completed(jobs):
            name, ious = job.result()
            results |= {f"{key}/{name}": v for key, v in ious.items()}
            print(f"{name}: done", flush=True)
    np.savez_compressed(Path(args.out) / f"annotation_{args.tracker}.npz", **dict(sorted(results.items())))


if __name__ == "__main__":
    main()
