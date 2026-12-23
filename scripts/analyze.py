"""Turn results/*.npz into results/summary.json, results/tables.md and figures/*.png.

Uncertainty is a 95% bootstrap interval over videos, because frames of one video are
not independent. The rule that picks between candidate outlines is chosen on every
fourth video ("dev") and all annotation scores are reported on the other videos.
"""

import itertools
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from aoi_tracking.annotate import choose
from aoi_tracking.data import dev_names

RESULTS, FIGURES = Path("results"), Path("figures")
SHARES = (0.01, 0.02, 0.05, 0.10, 0.20)
THRESHOLDS = np.linspace(0, 1, 21)
AGREE = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 2.0)
LONG_GAP = (0, 5, 10, 15, 20, 30, 50, 100)
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#b4b4b4"


def pooled(per_video, rounds=4000, seed=0):
    """Mean over all frames, with an interval from resampling whole videos."""
    sums = np.array([v.sum(dtype=float) for v in per_video])
    counts = np.array([len(v) for v in per_video])
    pick = np.random.default_rng(seed).integers(0, len(sums), (rounds, len(sums)))
    draws = sums[pick].sum(1) / counts[pick].sum(1)
    return {"mean": sums.sum() / counts.sum(), "low": np.quantile(draws, 0.025), "high": np.quantile(draws, 0.975)}


def paired(a, b, rounds=4000, seed=0):
    """Difference of pooled means a - b, resampling the same videos for both."""
    sa, sb = (np.array([v.sum(dtype=float) for v in x]) for x in (a, b))
    na, nb = (np.array([len(v) for v in x]) for x in (a, b))
    pick = np.random.default_rng(seed).integers(0, len(sa), (rounds, len(sa)))
    draws = sa[pick].sum(1) / na[pick].sum(1) - sb[pick].sum(1) / nb[pick].sum(1)
    return {"mean": sa.sum() / na.sum() - sb.sum() / nb.sum(),
            "low": np.quantile(draws, 0.025), "high": np.quantile(draws, 0.975)}


def load(path):
    """{method: {video: array}}; the video name is what follows the last slash."""
    out = {}
    with np.load(path) as f:
        for key in f.files:
            method, video = key.rsplit("/", 1)
            out.setdefault(method, {})[video] = f[key]
    return out


def benchmark():
    data = load(RESULTS / "benchmark_ious.npz")
    speed = json.loads((RESULTS / "speed.json").read_text())["fps"]
    out = {}
    for method, videos in data.items():
        ious = np.concatenate(list(videos.values()))
        success = [(ious >= t).mean() for t in THRESHOLDS]
        out[method] = {**pooled(list(videos.values())), "auc": np.trapezoid(success, THRESHOLDS),
                       "over_half": (ious >= 0.5).mean(), "fps": speed.get(method)}
    fixes = {}
    for method in data:
        group, _, name = method.partition("/")
        if group == "corrected" and f"notebook/{name}" in data:
            videos = sorted(data[method])
            fixes[name] = paired([data[method][v] for v in videos], [data[f"notebook/{name}"][v] for v in videos])
    return out, fixes


def pick(rows, **rule):
    f, b, avg, line, agreement, position, gap = rows.T
    return choose(f, b, avg, line, agreement, position, gap, **rule)


def annotation(tracker):
    data = load(RESULTS / f"annotation_{tracker}.npz")
    names = sorted(data["even/0.01"])
    dev = set(dev_names(names))
    test = [n for n in names if n not in dev]

    def score(videos, **rule):
        return np.mean([np.concatenate([pick(data[f"even/{s}"][n], **rule) for n in videos]).mean() for s in SHARES])

    grid = {(a, g): score(dev, agree=a, long_gap=g) for a, g in itertools.product(AGREE, LONG_GAP)}
    agree, gap = max(grid, key=grid.get)
    rule = {"agree": agree, "long_gap": gap}
    methods = {
        "interpolation": lambda s: [data[f"even/{s}"][n][:, 3] for n in test],
        "forward only": lambda s: [data[f"even/{s}"][n][:, 0] for n in test],
        "both ways": lambda s: [pick(data[f"even/{s}"][n], **rule) for n in test],
        "ask where unsure": lambda s: [pick(data[f"unsure/{s}"][n], **rule) for n in test],
    }
    scores = {m: {str(s): pooled(f(s)) for s in SHARES} for m, f in methods.items()}
    gains = {
        f"{a} - {b}": {str(s): paired(methods[a](s), methods[b](s)) for s in SHARES}
        for a, b in (("both ways", "interpolation"), ("both ways", "forward only"),
                     ("ask where unsure", "both ways"))}
    return {"rule": rule, "dev_videos": len(dev), "test_videos": len(test), "scores": scores, "gains": gains}


def style(ax, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c8c8c8")
    ax.tick_params(length=0, colors=MUTED, labelsize=10)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, head, sub):
    fig.text(0.02, 0.965, head, fontsize=14, weight="bold", color=INK, va="top")
    fig.text(0.02, 0.895, sub, fontsize=10.5, color=MUTED, va="top")


def plot_trackers(scores):
    names = ["NanoTrack", "CSRT", "CamShift", "Kalman", "Optical flow", "Binarized"]
    names.sort(key=lambda n: scores[f"corrected/{n}"]["mean"])
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    fig.subplots_adjust(left=0.22, right=0.97, top=0.74, bottom=0.13)
    for i, n in enumerate(names):
        new = scores[f"corrected/{n}"]
        old = scores.get(f"notebook/{n}")
        ax.plot([new["low"], new["high"]], [i, i], color=BLUE, alpha=0.25, lw=7, solid_capstyle="round", zorder=2)
        if old:
            ax.annotate("", (new["mean"], i), (old["mean"], i), zorder=3,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=1.2, shrinkA=5, shrinkB=5))
            ax.plot(old["mean"], i, "o", ms=9, mfc="white", mec=MUTED, mew=1.8, zorder=4)
            ax.text(old["mean"] + 0.005, i + 0.24, f"{old['mean']:.2f}", ha="right", color=MUTED, fontsize=9.5)
        ax.plot(new["mean"], i, "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=5)
        ax.text(new["mean"] + 0.001, i + 0.24, f"{new['mean']:.2f}", ha="left", color=INK, fontsize=9.5, weight="bold")
    static = scores["corrected/Static box"]["mean"]
    ax.axvline(static, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.text(static + 0.005, len(names) - 0.38, f"box that never moves, {static:.2f}", color=MUTED, fontsize=9.5)
    ax.set_yticks(range(len(names)), [n + (" (pretrained)" if n == "NanoTrack" else "") for n in names])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_ylim(-0.5, len(names) - 0.1)
    ax.set_xlim(0, 0.55)
    ax.set_xlabel("Mean IoU over all frames", color=MUTED)
    style(ax, "x")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=MUTED, mew=1.8, label="Notebook"),
               plt.Line2D([], [], marker="o", ls="", ms=9, color=BLUE, label="Corrected, with 95% interval")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.855), ncols=2, frameon=False,
               fontsize=10, handletextpad=0.3, columnspacing=1.4)
    title(fig, "The fixes matter most for CamShift, optical flow and binarization", "VOT2018, 60 videos. Each tracker sees only the first label.")
    fig.savefig(FIGURES / "trackers.png", dpi=170)
    plt.close(fig)


def plot_annotation(results):
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.13)
    x = np.arange(len(SHARES))
    lines = [("Interpolation only", GRAY, next(iter(results.values()))["scores"]["interpolation"])]
    lines += [(f"{t}, both ways", c, results[t]["scores"]["both ways"])
              for t, c in (("CSRT", BLUE), ("NanoTrack", ORANGE)) if t in results]
    for label, colour, s in lines:
        mean, low, high = (np.array([s[str(k)][q] for k in SHARES]) for q in ("mean", "low", "high"))
        ax.fill_between(x, low, high, color=colour, alpha=0.10, lw=0)
        ax.plot(x, mean, color=colour, lw=2, marker="o", ms=8, mec="white", mew=1.5)
        ax.text(x[0] - 0.07, mean[0], f"{mean[0]:.2f}", ha="right", va="center", fontsize=9.5, color=INK)
    handles = [plt.Line2D([], [], color=c, lw=2, marker="o", ms=7, label=n) for n, c, _ in lines[::-1]]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=10)
    ax.set_xticks(x, [f"{s:.0%}" for s in SHARES])
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.35, len(SHARES) - 0.85)
    ax.set_xlabel("Share of frames labelled by hand", color=MUTED)
    style(ax)
    title(fig, "A tracker helps most when labels are few",
          "Mean IoU on frames nobody labelled, 45 test videos, with 95% intervals")
    fig.savefig(FIGURES / "labels.png", dpi=170)
    plt.close(fig)


def tables(bench, fixes, notes):
    f = lambda s: f"{s['mean']:.3f} ({s['low']:.3f} to {s['high']:.3f})"
    out = ["## Trackers\n", "| Method | Mean IoU (95% interval) | AUC | Frames with IoU over 0.5 | FPS, one thread |", "|---|---|---|---|---|"]
    for m, s in sorted(bench.items(), key=lambda kv: -kv[1]["mean"]):
        fps = f"{s['fps']:,.0f}" if s["fps"] and "Static" not in m else ""
        out.append(f"| {m} | {f(s)} | {s['auc']:.4f} | {s['over_half']:.1%} | {fps} |")
    out += ["\n## Change from notebook to corrected\n", "| Method | Change in mean IoU (95% interval) |", "|---|---|"]
    out += [f"| {m} | {f(s)} |" for m, s in fixes.items()]
    for t, r in notes.items():
        out += [f"\n## Annotation with {t}\n", f"Rule chosen on {r['dev_videos']} dev videos: {r['rule']}\n",
                "| Method | " + " | ".join(f"{s:.0%}" for s in SHARES) + " |", "|---" * (len(SHARES) + 1) + "|"]
        for part in ("scores", "gains"):
            for m, s in r[part].items():
                out.append(f"| {m} | " + " | ".join(f(s[str(k)]) for k in SHARES) + " |")
    return "\n".join(out) + "\n"


def main():
    FIGURES.mkdir(exist_ok=True)
    bench, fixes = benchmark()
    notes = {t: annotation(t) for t in ("CSRT", "NanoTrack") if (RESULTS / f"annotation_{t}.npz").exists()}
    (RESULTS / "summary.json").write_text(
        json.dumps({"benchmark": bench, "fixes": fixes, "annotation": notes}, indent=2, default=lambda v: round(float(v), 5)) + "\n")
    (RESULTS / "tables.md").write_text(tables(bench, fixes, notes))
    plot_trackers(bench)
    if notes:
        plot_annotation(notes)


if __name__ == "__main__":
    main()
