import cv2
import numpy as np

from ..geometry import clip_box
from .base import BoxTracker


class CamShift(BoxTracker):
    """Mean shift on a colour model that knows the background.

    Against the notebook version:
    * The histogram has 16 x 16 x 16 bins instead of 180 x 64, so it is not almost empty.
    * Back-projection gives P(target | colour) from target and surrounding pixels, so
      colours shared with the background no longer attract the window.
    * Size changes are damped and bounded, so the window cannot swallow the frame.
    """

    bins = 16

    def _codes(self, image):
        q = (image >> 4).astype(np.int32)
        return q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]

    def start(self, frame, box):
        self.box, self.size0 = box.copy(), box[2:].copy()
        x, y, w, h = clip_box(box, frame.shape)
        ox, oy, ow, oh = clip_box([box[0] - box[2] / 2, box[1] - box[3] / 2, *(2 * box[2:])], frame.shape)
        n = self.bins**3
        target = np.bincount(self._codes(frame[y:y + h, x:x + w]).ravel(), minlength=n)
        around = np.bincount(self._codes(frame[oy:oy + oh, ox:ox + ow]).ravel(), minlength=n)
        self.lut = (255 * (target + 0.0) / (around + 1.0)).astype(np.float32)

    def step(self, frame):
        # Only the neighbourhood of the last window matters.
        pad = self.box[2:]
        ox, oy, ow, oh = clip_box([*(self.box[:2] - pad), *(3 * self.box[2:])], frame.shape)
        prob = self.lut[self._codes(frame[oy:oy + oh, ox:ox + ow])]
        x, y, w, h = clip_box(self.box - [ox, oy, 0, 0], prob.shape)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.5)
        _, (x, y, w, h) = cv2.meanShift(prob, (x, y, w, h), criteria)
        centre = np.array([ox + x + w / 2, oy + y + h / 2])

        # Scale: compare the target's mass in windows slightly smaller and larger.
        best, best_score = 1.0, -np.inf
        for s in (0.95, 1.0, 1.05):
            size = self.box[2:] * s
            bx, by, bw, bh = clip_box([*(centre - size / 2 - [ox, oy]), *size], prob.shape)
            score = prob[by:by + bh, bx:bx + bw].mean() * np.sqrt(bw * bh)
            if score > best_score:
                best, best_score = s, score
        size = np.clip(self.box[2:] * (1 + 0.3 * (best - 1)), self.size0 / 2, self.size0 * 2)
        self.box = np.array([*(centre - size / 2), *size])
        return self.box
