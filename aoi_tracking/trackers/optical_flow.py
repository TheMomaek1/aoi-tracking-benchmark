import cv2
import numpy as np

from .base import Tracker


class OpticalFlow(Tracker):
    """Sparse Lucas-Kanade flow, moving the polygon itself.

    Against the notebook version:
    * Position is kept in floats. The notebook applied int() to the box on every frame,
      which rounds down and pushed it up and to the left on every frame.
    * Points must survive a forward-backward check.
    * RANSAC fits shift, rotation and scale, where the notebook had only a median shift.
    """

    lk = dict(winSize=(21, 21), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def _detect(self, gray):
        mask = np.zeros_like(gray)
        centre = self.polygon.mean(0)
        inner = centre + 0.9 * (self.polygon - centre)
        cv2.fillConvexPoly(mask, np.int32(np.round(inner)), 255)
        pts = cv2.goodFeaturesToTrack(gray, 200, 0.01, 3, mask=mask)
        return np.empty((0, 1, 2), np.float32) if pts is None else pts.reshape(-1, 1, 2)

    def initialize(self, frame, polygon):
        self.polygon = np.asarray(polygon, float).copy()
        self.scale = 1.0
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def track(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        old = self._detect(self.gray)
        if len(old) >= 1:
            new, ok1, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, old, None, **self.lk)
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, **self.lk)
            good = (ok1.ravel() == 1) & (ok2.ravel() == 1)
            good &= np.linalg.norm((back - old).reshape(-1, 2), axis=1) < 1.0
            self._move(old.reshape(-1, 2)[good], new.reshape(-1, 2)[good])
        self.gray = gray
        return self.polygon

    def _move(self, old, new):
        if len(old) == 0:
            return
        if len(old) >= 6:
            m, _ = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if m is not None:
                step = np.hypot(m[0, 0], m[1, 0])
                if 0.9 < step < 1.1 and 0.3 < self.scale * step < 3:
                    self.scale *= step
                    self.polygon = self.polygon @ m[:, :2].T + m[:, 2]
                    return
        self.polygon = self.polygon + np.median(new - old, axis=0)
