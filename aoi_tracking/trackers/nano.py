import hashlib
import os
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from ..geometry import clip_box
from .base import BoxTracker

URL = ("https://raw.githubusercontent.com/HonglinChu/SiamTrackers/master/"
       "NanoTrack/models/nanotrackv2/")
FILES = {
    "nanotrack_backbone_sim.onnx": "530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4",
    "nanotrack_head_sim.onnx": "0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9",
}


def model_files():
    folder = Path(os.environ.get("AOI_MODELS", "models"))
    folder.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists():
            urllib.request.urlretrieve(URL + name, path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise OSError(f"{path} is not the expected file; delete it and try again")
    return [str(folder / name) for name in FILES]


class NanoTrack(BoxTracker):
    """NanoTrack v2, a 1.8 MB pretrained Siamese network, run on the CPU.

    Not training-free: it is the deep-learning reference that the report cited from
    papers but did not run.
    """

    def start(self, frame, box):
        params = cv2.TrackerNano_Params()
        params.backbone, params.neckhead = model_files()
        self.tracker = cv2.TrackerNano_create(params)
        self.box = box
        self.tracker.init(frame, clip_box(box, frame.shape))

    def step(self, frame):
        ok, found = self.tracker.update(frame)
        if ok and found[2] > 0 and found[3] > 0:
            self.box = np.array(found, float)
        return self.box
