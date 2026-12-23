import cv2
import numpy as np

from ..geometry import clip_box
from .base import BoxTracker


class CSRT(BoxTracker):
    """OpenCV's channel and spatial reliability correlation filter.

    Against the notebook version, only the wrapping differs: it starts from an
    equal-area box and carries the labelled shape along. The notebook started from the
    full bounding box and returned an upright box.
    """

    def start(self, frame, box):
        self.tracker = cv2.TrackerCSRT_create()
        self.cv_box0 = np.array(clip_box(box, frame.shape), float)
        self.start_box = self.box = box
        self.tracker.init(frame, tuple(int(v) for v in self.cv_box0))

    def step(self, frame):
        ok, found = self.tracker.update(frame)
        if ok:
            found = np.array(found, float)
            scale = found[2:] / self.cv_box0[2:]
            centre = found[:2] + found[2:] / 2
            offset = self.start_box[:2] + self.start_box[2:] / 2 - self.cv_box0[:2] - self.cv_box0[2:] / 2
            size = self.start_box[2:] * scale
            self.box = np.array([*(centre + offset * scale - size / 2), *size])
        return self.box
