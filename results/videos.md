# Where does tracking improve on interpolation?

With a 5% label budget, bidirectional CSRT beats interpolation on **42 of 45 test videos**. Each video counts once here. The [benchmark average](tables.md) weights each unlabeled frame equally.

Both methods get the same evenly spaced labels, including both ends. The budget rounds up per video, with a minimum of two labels. Only the remaining frames contribute to mean IoU. Rows run from the largest gain to the largest loss.

| Video | Frames | Labels | Interpolation | CSRT | Difference |
|---|---:|---:|---:|---:|---:|
| ball1 | 105 | 6 | 0.216 | 0.787 | +0.571 |
| pedestrian1 | 140 | 7 | 0.220 | 0.779 | +0.559 |
| drone_across | 147 | 8 | 0.204 | 0.752 | +0.548 |
| drone1 | 355 | 18 | 0.169 | 0.668 | +0.499 |
| soccer2 | 129 | 7 | 0.126 | 0.600 | +0.475 |
| car1 | 742 | 38 | 0.398 | 0.858 | +0.461 |
| frisbee | 248 | 13 | 0.145 | 0.493 | +0.347 |
| hand | 267 | 14 | 0.261 | 0.584 | +0.323 |
| bag | 196 | 10 | 0.493 | 0.786 | +0.293 |
| helicopter | 708 | 36 | 0.605 | 0.880 | +0.276 |
| ants3 | 579 | 29 | 0.208 | 0.465 | +0.257 |
| bolt2 | 293 | 15 | 0.475 | 0.727 | +0.252 |
| book | 175 | 9 | 0.219 | 0.446 | +0.227 |
| zebrafish1 | 400 | 20 | 0.165 | 0.389 | +0.224 |
| matrix | 100 | 5 | 0.311 | 0.527 | +0.216 |
| crabs1 | 160 | 8 | 0.365 | 0.580 | +0.215 |
| conduction1 | 345 | 18 | 0.560 | 0.770 | +0.209 |
| shaking | 365 | 19 | 0.591 | 0.747 | +0.156 |
| birds1 | 339 | 17 | 0.240 | 0.364 | +0.124 |
| soccer1 | 392 | 20 | 0.573 | 0.691 | +0.117 |
| dinosaur | 326 | 17 | 0.694 | 0.792 | +0.098 |
| bolt1 | 350 | 18 | 0.617 | 0.714 | +0.097 |
| wiper | 341 | 18 | 0.667 | 0.763 | +0.096 |
| racing | 156 | 8 | 0.764 | 0.854 | +0.091 |
| traffic | 191 | 10 | 0.684 | 0.769 | +0.085 |
| godfather | 366 | 19 | 0.671 | 0.755 | +0.084 |
| motocross1 | 164 | 9 | 0.513 | 0.576 | +0.063 |
| gymnastics1 | 567 | 29 | 0.594 | 0.645 | +0.051 |
| basketball | 725 | 37 | 0.702 | 0.753 | +0.050 |
| iceskater1 | 661 | 34 | 0.643 | 0.685 | +0.042 |
| blanket | 225 | 12 | 0.707 | 0.748 | +0.041 |
| girl | 1500 | 75 | 0.805 | 0.842 | +0.037 |
| flamingo1 | 1377 | 69 | 0.662 | 0.698 | +0.036 |
| handball1 | 377 | 19 | 0.539 | 0.570 | +0.031 |
| fish1 | 366 | 19 | 0.675 | 0.700 | +0.025 |
| soldier | 138 | 7 | 0.649 | 0.672 | +0.023 |
| graduate | 844 | 43 | 0.670 | 0.693 | +0.022 |
| gymnastics3 | 118 | 6 | 0.408 | 0.428 | +0.020 |
| fernando | 292 | 15 | 0.671 | 0.683 | +0.012 |
| iceskater2 | 707 | 36 | 0.694 | 0.701 | +0.006 |
| fish2 | 310 | 16 | 0.662 | 0.665 | +0.003 |
| singer2 | 366 | 19 | 0.814 | 0.815 | +0.001 |
| sheep | 251 | 13 | 0.839 | 0.827 | -0.012 |
| rabbit | 158 | 8 | 0.555 | 0.473 | -0.082 |
| motocross2 | 61 | 4 | 0.507 | 0.421 | -0.085 |

Differences use unrounded values. Labels come from the VOT2018 ground truth.

[Project](../README.md) | [Selection rule](../aoi_tracking/annotate.py) | [Rebuild this table](../scripts/compare_videos.py)
