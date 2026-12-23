## Trackers

| Method | Mean IoU (95% interval) | AUC | Frames with IoU over 0.5 | FPS, one thread |
|---|---|---|---|---|
| corrected/Interpolation | 0.815 (0.784 to 0.842) | 0.8154 | 92.7% |  |
| notebook/Interpolation | 0.810 (0.777 to 0.837) | 0.8098 | 92.2% |  |
| limit/Upright equal-area box | 0.801 (0.765 to 0.835) | 0.7995 | 95.2% |  |
| limit/Upright bounding box | 0.739 (0.695 to 0.781) | 0.7383 | 81.6% |  |
| corrected/NanoTrack | 0.422 (0.348 to 0.494) | 0.4273 | 48.4% | 128 |
| corrected/CSRT | 0.292 (0.231 to 0.353) | 0.3009 | 28.9% | 31 |
| notebook/CSRT | 0.271 (0.205 to 0.344) | 0.2821 | 27.6% | 31 |
| corrected/CamShift | 0.201 (0.158 to 0.247) | 0.2122 | 17.9% | 1,090 |
| corrected/Kalman | 0.164 (0.120 to 0.213) | 0.1803 | 16.5% | 502 |
| corrected/Optical flow | 0.149 (0.111 to 0.192) | 0.1638 | 10.6% | 97 |
| notebook/Kalman | 0.141 (0.102 to 0.183) | 0.1582 | 15.0% | 613 |
| corrected/Binarized | 0.105 (0.078 to 0.137) | 0.1212 | 8.3% | 538 |
| corrected/Static box | 0.102 (0.075 to 0.131) | 0.1181 | 6.2% |  |
| notebook/CamShift | 0.054 (0.031 to 0.085) | 0.0656 | 2.8% | 380 |
| notebook/Optical flow | 0.050 (0.039 to 0.064) | 0.0705 | 3.5% | 184 |
| notebook/Binarized | 0.021 (0.016 to 0.027) | 0.0329 | 0.1% | 166 |

## Change from notebook to corrected

| Method | Change in mean IoU (95% interval) |
|---|---|
| Binarized | 0.084 (0.059 to 0.115) |
| CSRT | 0.020 (-0.026 to 0.080) |
| CamShift | 0.147 (0.106 to 0.192) |
| Interpolation | 0.006 (0.004 to 0.008) |
| Kalman | 0.023 (0.001 to 0.044) |
| Optical flow | 0.099 (0.068 to 0.134) |

## Annotation with CSRT

Rule chosen on 15 dev videos: {'agree': 0.3, 'long_gap': 0}

| Method | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|
| interpolation | 0.269 (0.213 to 0.315) | 0.401 (0.336 to 0.460) | 0.568 (0.496 to 0.631) | 0.681 (0.621 to 0.733) | 0.767 (0.724 to 0.804) |
| forward only | 0.436 (0.370 to 0.494) | 0.518 (0.456 to 0.573) | 0.626 (0.572 to 0.672) | 0.690 (0.646 to 0.728) | 0.749 (0.711 to 0.781) |
| both ways | 0.526 (0.465 to 0.579) | 0.605 (0.548 to 0.657) | 0.700 (0.654 to 0.740) | 0.757 (0.719 to 0.789) | 0.799 (0.766 to 0.826) |
| ask where unsure | 0.537 (0.467 to 0.597) | 0.614 (0.556 to 0.665) | 0.706 (0.662 to 0.746) | 0.763 (0.725 to 0.794) | 0.806 (0.771 to 0.833) |
| both ways - interpolation | 0.257 (0.213 to 0.305) | 0.204 (0.160 to 0.256) | 0.132 (0.088 to 0.187) | 0.075 (0.040 to 0.122) | 0.032 (0.010 to 0.061) |
| both ways - forward only | 0.091 (0.070 to 0.115) | 0.087 (0.076 to 0.101) | 0.074 (0.064 to 0.086) | 0.066 (0.058 to 0.076) | 0.050 (0.044 to 0.058) |
| ask where unsure - both ways | 0.010 (-0.007 to 0.025) | 0.009 (-0.003 to 0.022) | 0.006 (0.000 to 0.013) | 0.006 (0.002 to 0.010) | 0.007 (0.003 to 0.011) |

## Annotation with NanoTrack

Rule chosen on 15 dev videos: {'agree': 0.3, 'long_gap': 0}

| Method | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|
| interpolation | 0.269 (0.213 to 0.315) | 0.401 (0.336 to 0.460) | 0.568 (0.496 to 0.631) | 0.681 (0.621 to 0.733) | 0.767 (0.724 to 0.804) |
| forward only | 0.538 (0.481 to 0.588) | 0.577 (0.526 to 0.622) | 0.645 (0.602 to 0.683) | 0.693 (0.657 to 0.723) | 0.732 (0.701 to 0.759) |
| both ways | 0.587 (0.535 to 0.633) | 0.636 (0.592 to 0.677) | 0.699 (0.663 to 0.730) | 0.739 (0.709 to 0.765) | 0.772 (0.746 to 0.795) |
| ask where unsure | 0.574 (0.515 to 0.627) | 0.635 (0.588 to 0.677) | 0.701 (0.665 to 0.733) | 0.744 (0.714 to 0.769) | 0.778 (0.752 to 0.800) |
| both ways - interpolation | 0.318 (0.276 to 0.366) | 0.235 (0.190 to 0.288) | 0.131 (0.080 to 0.191) | 0.058 (0.017 to 0.110) | 0.005 (-0.022 to 0.040) |
| both ways - forward only | 0.049 (0.038 to 0.063) | 0.059 (0.049 to 0.072) | 0.054 (0.044 to 0.064) | 0.047 (0.040 to 0.054) | 0.040 (0.033 to 0.047) |
| ask where unsure - both ways | -0.013 (-0.027 to 0.001) | -0.001 (-0.014 to 0.009) | 0.003 (-0.003 to 0.008) | 0.005 (0.002 to 0.008) | 0.006 (0.004 to 0.009) |
