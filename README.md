# Tracking moving areas of interest in video

Eye-tracking researchers need an outline of a moving target in every frame. How many frames would someone have to label if a tracker filled in the gaps?

On 45 VOT2018 test videos, **bidirectional CSRT with a 5% label budget reached 0.700 mean IoU**. Linear interpolation reached **0.681 with a 10% budget**. Labels came from ground truth, so the experiment measures annotation quality at different label counts. Human labor time remains unmeasured.

[Compare scores by video](results/videos.md) · [Compare methods and intervals](results/tables.md) · [Read the technical report](REPORT.md)

[![At a fixed 5% label budget, bidirectional CSRT beat interpolation on 42 videos and lost on three.](figures/overlap.png)](results/videos.md)

## What made the difference

With both methods given the same 5% budget, tracking from **both ends** of a gap improved mean intersection over union (IoU) by **0.132** over interpolation, from 0.568 to 0.700. The paired 95% bootstrap interval was **+0.088 to +0.187**. IoU measures how much two outlines overlap, with 1 indicating a perfect match. Only unlabeled frames count.

| Method at 5% | Mean IoU |
|---|---:|
| Interpolate between labels | 0.568 |
| Track forward from each label | 0.626 |
| Track in both directions | **0.700** |
| Also choose labels based on disagreement | 0.706 |

The [Python and OpenCV pipeline](aoi_tracking/annotate.py) aligns the corners of the two predictions and blends them when they agree. When they diverge, it trusts the prediction from the nearer label. Choosing the next label adaptively added only 0.006, so evenly spaced labels make a useful starting point.

## Benchmark and scope

The [standalone benchmark](REPORT.md#trackers-on-their-own) compares five training-free trackers and a pretrained NanoTrack reference across all 60 videos. For the annotation experiment, 15 videos were used to tune the rule and 45 for scoring. An earlier design was discarded after looking at all 60. VOT2018 contains general video, so performance on clinical or eye-tracking recordings remains an open question.

## Inspect the results

Run `python scripts/compare_videos.py` with Python 3.10+ and NumPy. It reads the saved frame scores, checks the pooled means and prints the comparison without downloading video. [Setup and tests](REPORT.md#run-it) cover the full benchmark.

Junji Qu · MIT 6.S058. The December 2026 rebuild turns the [course notebook](notebooks/original_notebook.ipynb) into a tested package and evaluates the annotation pipeline proposed in the original report.
