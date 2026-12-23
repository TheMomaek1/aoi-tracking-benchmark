import cv2
import numpy as np

from ..geometry import clip_box
from .base import BoxTracker


class KalmanTemplate(BoxTracker):
    """Template matching, smoothed by a constant-velocity Kalman filter.

    Against the notebook version:
    * The search is centered on the filter's prediction, not on the last box.
    * A poor match counts for less, and a very poor one is ignored, so the box coasts
      through an occlusion. The notebook trusted every match equally.
    * The template is matched at three scales and the state is kept in floats.
    """

    min_score = 0.35

    def start(self, frame, box):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x, y, w, h = clip_box(box, gray.shape)
        self.shrink = min(1.0, 64 / max(w, h))  # match on at most 64 px
        self.template = gray[y:y + h, x:x + w]
        self.offset = np.array([x + w / 2, y + h / 2]) - (box[:2] + box[2:] / 2)
        self.size0, self.scale = box[2:].copy(), 1.0
        self.state = np.array([*(box[:2] + box[2:] / 2), 0, 0])  # cx, cy, vx, vy
        unit = np.sqrt(box[2] * box[3])
        self.P = np.diag([1, 1, 100, 100]) * (0.05 * unit) ** 2
        self.Q = np.diag([1, 1, 0.25, 0.25]) * (0.03 * unit) ** 2
        self.r = (0.02 * unit) ** 2

    def _match(self, gray, center):
        best = (-1.0, center, self.scale)
        reach = np.maximum(self.size0 * self.scale, 24)
        for s in (0.97, 1.0, 1.03):
            s = float(np.clip(self.scale * s, 0.4, 2.5))
            size = np.array(self.template.shape[::-1]) * s
            box = [*(center + self.offset * s - size / 2 - reach), *(size + 2 * reach)]
            x, y, w, h = clip_box(box, gray.shape)
            # Resize to the exact template size so that the peak maps back precisely.
            tw, th = np.maximum(np.round(np.array(self.template.shape[::-1]) * self.shrink), 4).astype(int)
            fx, fy = tw / size[0], th / size[1]
            rw, rh = int(round(w * fx)), int(round(h * fy))
            if rw < tw or rh < th:
                continue
            region = cv2.resize(gray[y:y + h, x:x + w], (rw, rh), interpolation=cv2.INTER_AREA)
            template = cv2.resize(self.template, (int(tw), int(th)), interpolation=cv2.INTER_AREA)
            _, score, _, (px, py) = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))
            if np.isfinite(score) and score > best[0]:
                hit = np.array([x + (px + tw / 2) * w / rw, y + (py + th / 2) * h / rh])
                best = (score, hit - self.offset * s, s)
        return best

    def step(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        F = np.eye(4)
        F[0, 2] = F[1, 3] = 1
        H = np.eye(2, 4)
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + self.Q
        score, seen, scale = self._match(gray, self.state[:2])
        if score > self.min_score:
            R = np.eye(2) * self.r / score**4
            K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
            self.state = self.state + K @ (seen - self.state[:2])
            self.P = (np.eye(4) - K @ H) @ self.P
            self.scale += 0.3 * (scale - self.scale)
        else:
            self.state[2:] *= 0.8  # nothing to follow: slow down
        self.state[:2] = np.clip(self.state[:2], 0, [gray.shape[1], gray.shape[0]])
        size = self.size0 * self.scale
        return np.array([*(self.state[:2] - size / 2), *size])
