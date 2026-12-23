"""Run every tracker once through every video, from the first label only.

    python scripts/run_benchmark.py              accuracy, videos in parallel
    python scripts/run_benchmark.py --speed      frames per second, one thread

Per-frame IoU goes to results/benchmark_ious.npz and speed to results/speed.json.
"""

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from aoi_tracking import annotate
from aoi_tracking.data import load_sequence, sequence_names
from aoi_tracking.geometry import equal_area_box, box_to_polygon, polygon_iou, polygon_to_box
from aoi_tracking.trackers import CORRECTED, NOTEBOOK

TRACKERS = {f"notebook/{k}": v for k, v in NOTEBOOK.items()} | {f"corrected/{k}": v for k, v in CORRECTED.items()}


def notebook_interpolation(truth, k=5):
    """As in the notebook: corners in the order given, and real labels after the last keyframe."""
    out = truth.copy()
    for a in range(0, len(truth) - k, k):
        for i in range(1, k):
            out[a + i] = (1 - i / k) * truth[a] + i / k * truth[a + k]
    return out


def run_video(root, name, trackers):
    cv2.setNumThreads(1)
    seq = load_sequence(root, name)
    truth = seq.ground_truth
    out = {}
    for key in trackers:
        tracker = TRACKERS[key]()
        tracker.initialize(seq.frames[0], truth[0])
        predicted = np.array([tracker.track(f) for f in seq.frames[1:]], float)
        out[key] = polygon_iou(predicted, truth[1:])
    every5 = annotate.every_kth(len(truth), 5)
    out["notebook/Interpolation"] = polygon_iou(notebook_interpolation(truth)[1:], truth[1:])
    out["corrected/Interpolation"] = polygon_iou(
        annotate.interpolate(every5, truth.__getitem__, len(truth))[1:], truth[1:])
    # The best that an upright box can do, given the right answer.
    out["limit/Upright bounding box"] = polygon_iou(
        np.array([box_to_polygon(polygon_to_box(p)) for p in truth[1:]]), truth[1:])
    out["limit/Upright equal-area box"] = polygon_iou(
        np.array([box_to_polygon(equal_area_box(p)) for p in truth[1:]]), truth[1:])
    return name, out


def measure_speed(root, names, frames=100):
    cv2.setNumThreads(1)
    seconds, count = dict.fromkeys(TRACKERS, 0.0), 0
    for name in names:
        seq = load_sequence(root, name)
        clip = [cv2.imread(str(p)) for p in seq.frame_paths[:frames + 1]]
        count += len(clip) - 1
        for key, make in TRACKERS.items():
            tracker = make()
            tracker.initialize(clip[0], seq.ground_truth[0])
            start = time.perf_counter()
            for f in clip[1:]:
                tracker.track(f)
            seconds[key] += time.perf_counter() - start
    return {"frames": count, "opencv": cv2.__version__, "machine": platform.machine(), "threads": 1,
            "fps": {k: round(count / s, 1) for k, s in seconds.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/vot2018")
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--speed", action="store_true")
    args = p.parse_args()
    names, out = sequence_names(args.data), Path(args.out)
    out.mkdir(exist_ok=True)
    if args.speed:
        (out / "speed.json").write_text(json.dumps(measure_speed(args.data, names), indent=2) + "\n")
        return
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(run_video, args.data, n, list(TRACKERS)) for n in names]
        for job in as_completed(jobs):
            name, ious = job.result()
            results |= {f"{key}/{name}": v.astype(np.float32) for key, v in ious.items()}
            print(f"{name}: done", flush=True)
    np.savez_compressed(out / "benchmark_ious.npz", **dict(sorted(results.items())))


if __name__ == "__main__":
    main()
