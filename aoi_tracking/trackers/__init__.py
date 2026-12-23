from . import notebook
from .base import Static, Tracker
from .binarized import Binarized
from .camshift import CamShift
from .csrt import CSRT
from .kalman import KalmanTemplate
from .nano import NanoTrack
from .optical_flow import OpticalFlow

# As the report ran them.
NOTEBOOK = {
    "CamShift": notebook.NotebookCamShift,
    "Optical flow": notebook.NotebookOpticalFlow,
    "Kalman": notebook.NotebookKalman,
    "Binarized": notebook.NotebookBinarized,
    "CSRT": notebook.NotebookCSRT,
}

# Corrected, plus the two references that the report did not have.
CORRECTED = {
    "Static box": Static,
    "CamShift": CamShift,
    "Optical flow": OpticalFlow,
    "Kalman": KalmanTemplate,
    "Binarized": Binarized,
    "CSRT": CSRT,
    "NanoTrack": NanoTrack,
}
