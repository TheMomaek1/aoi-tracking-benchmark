# Tracking moving areas of interest without training

Eye-tracking studies need to know where an object of interest is in every frame of a video. Drawing its outline by hand takes hours, and training a detector needs labelled data and often a GPU. This project asks how far trackers that need no training can go on [VOT2018](https://www.votchallenge.net/vot2018/) (60 videos, 21,356 frames), and how a person and a tracker can best share the work.

It began as my final project for MIT 6.S058. This repository is a rebuilt version: the original notebook became a tested package, several bugs were fixed, and the human-in-the-loop pipeline that the report only proposed now exists.

> **Status:** the results below are the report's, from the original notebook. The corrected trackers and the annotation pipeline pass their tests on synthetic video, but **have not been run on VOT2018 yet**, so there are no new benchmark numbers here.

## Results from the report

Each tracker sees the true outline in the first frame and then runs on its own. IoU is the overlap between the predicted and true outlines, from 0 to 1.

| Method | Mean IoU | AUC | Frames per second |
|---|---|---|---|
| Labelling every 5th frame, interpolating between | 0.8097 | 0.8098 | n/a |
| CSRT | 0.2667 | 0.2781 | 35.0 |
| Kalman filter with template matching | 0.1415 | 0.1582 | 247.1 |
| CamShift | 0.0535 | 0.0656 | 401.4 |
| Optical flow | 0.0501 | 0.0705 | 247.2 |
| Binarized contour matching | 0.0210 | 0.0302 | 141.1 |

[`results/report/benchmark_results.json`](results/report/benchmark_results.json) is a saved run of the notebook. It matches the accuracy figures above for interpolation, Kalman, CamShift and optical flow. It has no CSRT run, and it gives 0.0138 for binarized matching, so those two rows rest on the report alone.

## What was wrong in the notebook

These bugs mean that the low scores above partly measure the code, not the methods.

| Part | Problem | Now |
|---|---|---|
| Optical flow | The position was rounded down on every frame, so the box crept up and to the left | Position kept in floats; shift, rotation and scale fitted with RANSAC; points checked forward and backward |
| Binarized matching | The reference shape was the *largest* contour touching the target, often background, and only bright objects could be found | Uses the contour that best covers the target, searches near it, and handles dark and bright objects |
| Kalman filter | Every template match was trusted equally, however poor | Weak matches count for less, and very weak ones are skipped |
| CamShift | The colour model ignored the background, and the window could grow without limit | Colours shared with the background are discounted, and size changes are bounded |
| CSRT | Started from the full bounding box of a tilted target and returned an upright box | Starts from an equal-area box and keeps the target's tilt |
| Interpolation | Frames after the last labelled one were given their true outline for free | The last frame counts as a label, and corners are matched before averaging |

The notebook's trackers are kept unchanged in [`trackers/notebook.py`](aoi_tracking/trackers/notebook.py), so both versions can run side by side.

Two references are new: a box that never moves, which any useful tracker should beat, and [NanoTrack](https://github.com/HonglinChu/SiamTrackers), a 1.8 MB pretrained network that runs on a CPU. The report cited deep-learning scores from papers without running any.

## The annotation pipeline

[`annotate.py`](aoi_tracking/annotate.py) puts a person in the loop:

1. The person labels a few frames.
2. Between two labels, one tracker runs forward from the first and another runs backward from the second.
3. Where the two agree, their average becomes the annotation.
4. Where they disagree, at least one is wrong, so the next label is requested there.

No ground truth is needed to tell where the tracker is lost. `run_annotation.py` compares this with interpolation at the same number of labels, from 1% to 20% of frames, with the ground truth standing in for the person.

## Run it

```bash
pip install -e ".[test]"
pytest                             # synthetic video, no download

python scripts/download_data.py    # VOT2018, about 2 GB
python scripts/run_benchmark.py    # notebook and corrected trackers
python scripts/run_benchmark.py --speed
python scripts/run_annotation.py   # quality against number of labels
```

## Layout

```
aoi_tracking/geometry.py    outlines, boxes and IoU
aoi_tracking/data.py        VOT2018 download and loading
aoi_tracking/trackers/      corrected trackers, and notebook.py with the originals
aoi_tracking/annotate.py    annotation pipeline
scripts/                    download and experiments
notebooks/                  the original course notebook, outputs removed
```

## Limits

- One benchmark of general video. Nothing here has been tested on eye-tracking or clinical recordings.
- A simulated person labels perfectly and instantly, so label counts are not working hours.
- VOT2018 outlines are noisy from frame to frame, which caps the IoU that any smooth track can reach.

## Main references

- A. Lukežič et al., *Discriminative correlation filter with channel and spatial reliability*, CVPR 2017 (CSRT)
- V. Nagy et al., *Binarized area of interest tracking*, Applied Sciences 14(9):3838, 2024 (BAIT)
- M. Kristan et al., *The sixth visual object tracking VOT2018 challenge results*, ECCV Workshops 2018
