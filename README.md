# Tracking moving areas of interest without training

Eye-tracking studies need to know where an object of interest is in every frame of a video. Drawing its outline by hand takes hours, and training a detector needs labeled data and often a GPU. This project asks how far trackers that need no training can go on [VOT2018](https://www.votchallenge.net/vot2018/) (60 videos, 21,356 frames), and how a person and a tracker can best share the work.

**Findings**

- **On its own, no training-free tracker is good enough.** CSRT is the best of them, at 0.29 mean IoU. A 1.8 MB pretrained network, NanoTrack, reaches 0.42 and runs four times as fast on the same CPU.
- **With a person in the loop, a tracker saves about half the labels.** CSRT with 5% of frames labeled scores 0.70, against 0.68 for interpolating between labels on 10% of frames. The person is simulated here.
- **Choosing labels cleverly adds little.** Asking for the next label where the tracker looks lost gains about 0.01 at most over spacing the labels evenly.

It began as my final project for MIT 6.S058. This repository is a version rebuilt in December 2026: the original notebook became a tested package, several bugs were fixed, and the human-in-the-loop pipeline that the report only proposed was built and measured.

## Trackers on their own

Each tracker sees the true outline in the first frame and nothing after that. IoU is the overlap between the predicted and true outlines, from 0 to 1.

![Mean IoU of each tracker before and after the fixes](figures/trackers.png)

| Method | Notebook IoU | Corrected IoU | Change (95% interval) | Corrected FPS |
|---|---|---|---|---|
| NanoTrack (pretrained) | – | 0.422 | – | 128 |
| CSRT | 0.271 | 0.292 | +0.020 (−0.026 to 0.080) | 31 |
| CamShift | 0.054 | 0.201 | +0.147 (0.106 to 0.192) | 1,090 |
| Kalman filter with template matching | 0.141 | 0.164 | +0.023 (0.001 to 0.044) | 502 |
| Optical flow | 0.050 | 0.149 | +0.099 (0.068 to 0.134) | 97 |
| Binarized contour matching | 0.021 | 0.105 | +0.084 (0.059 to 0.115) | 538 |
| Box that never moves | – | 0.102 | – | – |

- The change for CSRT is within the noise. The other changes are not, though Kalman's is small.
- Even when fixed, binarized matching is no better than a box that never moves. That supports the report's conclusion that this idea, which works on printed markers, does not carry over to natural video.
- An upright box cannot score 1 here, because the true outlines are tilted. The best possible upright bounding box scores 0.739.

Speed is for one thread of an Intel Core i9-14900K. AUC and the share of frames above 0.5 IoU are in [`results/tables.md`](results/tables.md).

## The annotation pipeline

[`annotate.py`](aoi_tracking/annotate.py) puts a person in the loop:

1. The person labels a few frames.
2. Between two labels, one tracker runs forward from the first and another runs backward from the second.
3. Where the two agree, their average becomes the annotation.
4. Where they disagree, the track that started from the nearer label is used.

![Quality against the share of labeled frames](figures/labels.png)

Mean IoU on the frames that nobody labeled:

| Frames labeled | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|
| Interpolation | 0.269 | 0.401 | 0.568 | 0.681 | 0.767 |
| CSRT, forward only | 0.436 | 0.518 | 0.626 | 0.690 | 0.749 |
| CSRT, both ways | 0.526 | 0.605 | 0.700 | 0.757 | 0.799 |
| CSRT, both ways, asking where unsure | 0.537 | 0.614 | 0.706 | 0.763 | 0.806 |
| NanoTrack, both ways | 0.587 | 0.636 | 0.699 | 0.739 | 0.772 |
| NanoTrack, both ways, asking where unsure | 0.574 | 0.635 | 0.701 | 0.744 | 0.778 |

"Asking where unsure" places each new label where the forward and backward tracks disagree most. It needs no ground truth, but its gain is small, and with NanoTrack it does not help below 5%.

How this was measured: the ground truth stands in for the person. The rule for combining the two tracks was tuned on 15 videos, and the scores come from the other 45. One caveat is that an earlier rule, which used the straight line wherever the tracks disagreed, was dropped after seeing its scores on all 60 videos.

## What was wrong in the notebook

| Part | Problem | Now |
|---|---|---|
| Optical flow | The position was rounded down on every frame, so the box crept up and to the left | Position kept in floats; shift, rotation and scale fitted with RANSAC; points checked forward and backward |
| Binarized matching | The reference shape was the *largest* contour touching the target, often background, and only bright objects could be found | Uses the contour that best covers the target, searches near it, and handles dark and bright objects |
| Kalman filter | Every template match was trusted equally, however poor | Weak matches count for less, and very weak ones are skipped |
| CamShift | The color model ignored the background, and the window could grow without limit | Colors shared with the background are discounted, and size changes are bounded |
| CSRT | Started from the full bounding box of a tilted target and returned an upright box | Starts from an equal-area box and keeps the target's tilt |
| Interpolation | Frames after the last labeled one were given their true outline for free | The last frame counts as a label, and corners are matched before averaging |

The notebook's trackers are kept unchanged in [`trackers/notebook.py`](aoi_tracking/trackers/notebook.py). Run again here, they give the report's accuracy to four decimals, except CSRT, which scores 0.2713 where the report has 0.2667. The report's interpolation baseline, with every 5th frame labeled, scores 0.810, or 0.815 with the fix. Both count the labeled frames too.

## Run it

```bash
pip install -e ".[test]"
pytest                             # synthetic video, no download

python scripts/download_data.py    # VOT2018, about 2 GB
python scripts/run_benchmark.py    # notebook and corrected trackers
python scripts/run_benchmark.py --speed
python scripts/run_annotation.py   # quality against number of labels, with CSRT
python scripts/run_annotation.py --tracker NanoTrack
python scripts/analyze.py          # tables and figures, from results/
```

The results are in the repository, so `analyze.py` works without the videos. On the machine above, the download took a minute and the experiments under an hour. If the download stops at a certificate error, install `certifi` and set `SSL_CERT_FILE` to the path that `python -m certifi` prints.

## Layout

```
aoi_tracking/geometry.py    outlines, boxes and IoU
aoi_tracking/data.py        VOT2018 download and loading
aoi_tracking/trackers/      corrected trackers, and notebook.py with the originals
aoi_tracking/annotate.py    annotation pipeline
scripts/                    download, experiments and analysis
results/                    scores for every frame, and the tables made from them
results/report/             a run saved in May 2026, before the binarized tracker's last change
notebooks/                  the original course notebook, outputs removed
```

## Limits

- One benchmark of general video. Nothing here has been tested on eye-tracking or clinical recordings.
- A simulated person labels perfectly and instantly, so label counts are not working hours.
- The intervals come from resampling videos. With 60 varied videos they are wide, so small differences between trackers should not be read as a ranking.

## Main references

- A. Lukežič et al., *Discriminative correlation filter with channel and spatial reliability*, CVPR 2017 (CSRT)
- V. Nagy et al., *Binarized area of interest tracking*, Applied Sciences 14(9):3838, 2024 (BAIT)
- M. Kristan et al., *The sixth visual object tracking VOT2018 challenge results*, ECCV Workshops 2018
