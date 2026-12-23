import cv2
import numpy as np

from ..geometry import clip_box, polygon_iou, box_to_polygon
from .base import BoxTracker


class Binarized(BoxTracker):
    """Iterative binarization with contour matching, after BAIT (Nagy et al., 2024).

    Against the notebook version:
    * The reference contour is the one that best covers the label. The notebook took the
      largest contour touching it, which is usually background.
    * Thresholds are set on the area around the target, not on the whole frame.
    * Both polarities are searched. The notebook could only see bright targets.
    * Candidates are scored on shape, position and size together, not on shape alone.
    """

    levels = (0.2, 0.35, 0.5, 0.65, 0.8)
    max_cost = 1.0

    def _contours(self, gray, box):
        pad = np.maximum(box[2:] * 0.75, 12)
        x, y, w, h = clip_box([*(box[:2] - pad), *(box[2:] + 2 * pad)], gray.shape)
        patch = cv2.GaussianBlur(gray[y:y + h, x:x + w], (5, 5), 0)
        otsu, _ = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        span = float(patch.max()) - float(patch.min())
        for level in self.levels:
            t = float(np.clip(otsu + (level - 0.5) * span, 1, 254))
            for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
                binary = cv2.threshold(patch, t, 255, mode)[1]
                for c in cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
                    if len(c) >= 5 and cv2.contourArea(c) >= 10:
                        bx, by, bw, bh = cv2.boundingRect(c)
                        yield mode, c, np.array([bx + x, by + y, bw, bh], float)

    def start(self, frame, box):
        self.box, self.velocity = box.copy(), np.zeros(2)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = [(polygon_iou(box_to_polygon(b), box_to_polygon(box)), i, m, c, b)
                 for i, (m, c, b) in enumerate(self._contours(gray, box))]
        overlap, _, self.mode, self.contour, self.contour_box = max(found, default=(0, 0, 0, None, None))
        self.usable = overlap > 0.3
        if self.usable:
            # Where the AOI sits relative to its contour.
            self.rel = np.array([*((box[:2] - self.contour_box[:2]) / self.contour_box[2:]),
                                 *(box[2:] / self.contour_box[2:])])

    def step(self, frame):
        guess = self.box.copy()
        guess[:2] += self.velocity
        best, best_cost = None, self.max_cost
        if self.usable:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for mode, contour, b in self._contours(gray, guess):
                if mode != self.mode:
                    continue
                cand = np.array([*(b[:2] + self.rel[:2] * b[2:]), *(self.rel[2:] * b[2:])])
                size = np.abs(np.log(cand[2:] / self.box[2:])).sum()
                shift = np.linalg.norm((cand[:2] + cand[2:] / 2 - guess[:2] - guess[2:] / 2) / self.box[2:])
                if size + shift >= best_cost:
                    continue
                cost = size + shift + cv2.matchShapes(self.contour, contour, cv2.CONTOURS_MATCH_I1, 0)
                if cost < best_cost:
                    best, best_cost = cand, cost
        if best is None:
            self.velocity *= 0.5
            self.box = guess
        else:
            self.velocity = 0.5 * self.velocity + 0.5 * (best[:2] + best[2:] / 2 - self.box[:2] - self.box[2:] / 2)
            self.box = best
        return self.box
