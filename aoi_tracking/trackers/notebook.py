"""The trackers exactly as the course notebook ran them, bugs included.

Only the imports and class names differ. They exist to reproduce the report, so do
not fix them here: the corrected versions are in the other modules.
"""

import cv2
import numpy as np


def bbox_to_polygon(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float64)


def rotated_rect_to_polygon(center, size, angle):
    return cv2.boxPoints((center, size, angle)).astype(np.float64)


class BaseTracker:
    @staticmethod
    def polygon_to_bbox(polygon):
        x_min, y_min = polygon[:, 0].min(), polygon[:, 1].min()
        x_max, y_max = polygon[:, 0].max(), polygon[:, 1].max()
        return (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))


class NotebookCamShift(BaseTracker):

    def __init__(self, h_bins: int = 180, s_bins: int = 64):
        """
        Args:
            h_bins: Number of hue histogram bins
            s_bins: Number of saturation histogram bins
        """
        self.h_bins = h_bins
        self.s_bins = s_bins
        self.roi_hist = None
        self.track_window = None
        # CamShift termination criteria: max 10 iterations or shift < 1 pixel
        self.term_criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 1
        )

    def initialize(self, frame: np.ndarray, polygon: np.ndarray) -> None:
        """Set up the color histogram model from the initial target region."""
        # Convert polygon to axis-aligned bbox for the initial ROI
        x, y, w, h = self.polygon_to_bbox(polygon)

        # Clamp to frame boundaries
        fh, fw = frame.shape[:2]
        x = max(0, x)
        y = max(0, y)
        w = min(w, fw - x)
        h = min(h, fh - y)

        self.track_window = (x, y, w, h)

        # 1: Extract the target region and convert to HSV
        roi = frame[y:y+h, x:x+w]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        # 2: Compute and normalize the hue-saturation histogram
        self.roi_hist = cv2.calcHist([hsv_roi], [0, 1], None, [self.h_bins, self.s_bins], [0, 180, 0, 256])
        cv2.normalize(self.roi_hist, self.roi_hist, 0, 255, cv2.NORM_MINMAX)

    def track(self, frame: np.ndarray) -> np.ndarray:
        """Track the target in the new frame using CamShift."""

        # 3: Back-project the histogram and run CamShift
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        dst = cv2.calcBackProject([hsv], [0, 1], self.roi_hist, [0, 180, 0, 256], 1)

        ret, self.track_window = cv2.CamShift(dst, self.track_window, self.term_criteria)

        # Check if tracking lost
        if ret[1][0] == 0 or ret[1][1] == 0:
            x, y, w, h = self.track_window
            return bbox_to_polygon(x, y, w, h)

        return rotated_rect_to_polygon(ret[0], ret[1], ret[2])


class NotebookOpticalFlow(BaseTracker):

    def __init__(self, max_corners: int = 200, quality_level: float = 0.01,
                 min_distance: int = 7, redetect_threshold: int = 30):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.redetect_threshold = redetect_threshold

        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )

        self.prev_gray = None
        self.prev_points = None
        self.init_polygon = None
        self.current_bbox = None

    def _detect_features(self, gray: np.ndarray, bbox) -> np.ndarray:
        x, y, w, h = bbox
        fh, fw = gray.shape[:2]
        x, y = max(0, x), max(0, y)
        w = min(w, fw - x)
        h = min(h, fh - y)

        mask = np.zeros_like(gray)
        mask[y:y+h, x:x+w] = 255

        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_corners, qualityLevel=self.quality_level,
            minDistance=self.min_distance, mask=mask
        )
        return points if points is not None else np.empty((0, 1, 2), dtype=np.float32)

    def initialize(self, frame: np.ndarray, polygon: np.ndarray) -> None:
        self.init_polygon = polygon.copy()
        self.current_bbox = self.polygon_to_bbox(polygon)
        self.prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.prev_points = self._detect_features(self.prev_gray, self.current_bbox)

    def track(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_points is not None and len(self.prev_points) > 0:
            next_points, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_points, None, **self.lk_params
            )
            good_new = next_points[status == 1]
            good_old = self.prev_points[status == 1]

            if len(good_new) > 0:
                dx = np.median(good_new[:, 0] - good_old[:, 0])
                dy = np.median(good_new[:, 1] - good_old[:, 1])
                x, y, w, h = self.current_bbox
                self.current_bbox = (int(x + dx), int(y + dy), w, h)
                self.prev_points = good_new.reshape(-1, 1, 2)
            else:
                self.prev_points = np.empty((0, 1, 2), dtype=np.float32)

        if len(self.prev_points) < self.redetect_threshold:
            new_points = self._detect_features(gray, self.current_bbox)
            if new_points is not None and len(new_points) > 0:
                self.prev_points = new_points

        self.prev_gray = gray.copy()
        x, y, w, h = self.current_bbox
        return bbox_to_polygon(x, y, w, h)


class NotebookKalman(BaseTracker):

    def __init__(self, process_noise: float = 1e-2, measurement_noise: float = 1e-1):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.kf = None
        self.current_bbox = None
        self.template = None
        self.search_margin = 50

    def _init_kalman(self, bbox):
        self.kf = cv2.KalmanFilter(8, 4)
        self.kf.transitionMatrix = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = 1.0
        self.kf.measurementMatrix = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.kf.measurementMatrix[i, i] = 1.0
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * self.process_noise
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * self.measurement_noise

        x, y, w, h = bbox
        self.kf.statePost = np.array([x, y, w, h, 0, 0, 0, 0], dtype=np.float32).reshape(8, 1)

    def _measure_bbox(self, frame: np.ndarray) -> np.ndarray:
        x, y, w, h = self.current_bbox
        fh, fw = frame.shape[:2]
        sx = max(0, x - self.search_margin)
        sy = max(0, y - self.search_margin)
        sw = min(fw - sx, w + 2 * self.search_margin)
        sh = min(fh - sy, h + 2 * self.search_margin)

        search_region = frame[sy:sy+sh, sx:sx+sw]
        if search_region.shape[0] < self.template.shape[0] or search_region.shape[1] < self.template.shape[1]:
            return np.array([x, y, w, h], dtype=np.float32).reshape(4, 1)

        res = cv2.matchTemplate(search_region, self.template, cv2.TM_CCOEFF_NORMED)
        _, _, _, max_loc = cv2.minMaxLoc(res)
        meas_x = sx + max_loc[0]
        meas_y = sy + max_loc[1]
        return np.array([meas_x, meas_y, w, h], dtype=np.float32).reshape(4, 1)

    def initialize(self, frame: np.ndarray, polygon: np.ndarray) -> None:
        self.current_bbox = self.polygon_to_bbox(polygon)
        self._init_kalman(self.current_bbox)

        x, y, w, h = self.current_bbox
        self.template = frame[y:y+h, x:x+w].copy()

    def track(self, frame: np.ndarray) -> np.ndarray:
        predicted = self.kf.predict()
        measurement = self._measure_bbox(frame)
        corrected = self.kf.correct(measurement)

        self.current_bbox = (
            int(corrected[0, 0]), int(corrected[1, 0]),
            int(corrected[2, 0]), int(corrected[3, 0])
        )
        return bbox_to_polygon(*self.current_bbox)


class NotebookBinarized(BaseTracker):

    def __init__(self,
                 search_expansion: float = 1.5,
                 match_threshold: float = 0.4,
                 size_tolerance: float = 3.0,
                 sensitivities: tuple = (0.2, 0.4, 0.6, 0.8)):
        """
        Args:
            search_expansion: Padding factor on each side of bbox for search
                              region (1.5 -> 50% of bbox dim padded each side)
            match_threshold:  Maximum matchShapes distance to accept a match
            size_tolerance:   Candidate contour area must be within
                              [target_area / size_tolerance, target_area * size_tolerance]
            sensitivities:    Threshold offsets (as fractions of dynamic range)
                              for the iterative-binarization sweep.
        """
        self.search_expansion = search_expansion
        self.match_threshold = match_threshold
        self.size_tolerance = size_tolerance
        self.sensitivities = sensitivities

        # State set during initialize()
        self.target_contour = None
        self.target_area = None
        self.current_bbox = None
        self.velocity = np.array([0.0, 0.0])
        self.prev_center = None

    # ------------------------------------------------------------------
    # Binarization at a given sensitivity
    # ------------------------------------------------------------------
    def _binarize(self, gray: np.ndarray, sensitivity: float) -> np.ndarray:
        """
        Binarize a grayscale image at a given sensitivity in [0, 1].

        We blend Otsu's automatic threshold with the image dynamic range:
          T = T_otsu + (sensitivity - 0.5) * range
        so sensitivity = 0.5 reproduces Otsu, while lower/higher values bias
        the threshold toward darker/brighter pixels respectively.
        """
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        otsu_t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        offset = (sensitivity - 0.5) * (gray.max() - gray.min())
        thresh = int(np.clip(otsu_t + offset, 1, 254))
        _, binary = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
        return binary

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _bbox_overlaps(a, b):
        """AABB overlap test. a, b are (x, y, w, h)."""
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        return not (ax > bx + bw or ax + aw < bx or
                    ay > by + bh or ay + ah < by)

    def _candidate_contours(self, binary, search_region):
        """All contours overlapping the search region, with size filter."""
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        sx, sy, sw, sh = search_region
        out = []
        lo = self.target_area / self.size_tolerance
        hi = self.target_area * self.size_tolerance

        for cnt in contours:
            if len(cnt) < 5:
                continue
            cb = cv2.boundingRect(cnt)        # (cx, cy, cw, ch)
            if not self._bbox_overlaps(cb, (sx, sy, sw, sh)):
                continue
            area = cv2.contourArea(cnt)
            if area < lo or area > hi:
                continue
            out.append(cnt)
        return out

    # ------------------------------------------------------------------
    # Initialize on frame 0
    # ------------------------------------------------------------------
    def initialize(self, frame: np.ndarray, polygon: np.ndarray) -> None:
        self.current_bbox = self.polygon_to_bbox(polygon)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        best_cnt, best_area = None, 0
        for s in self.sensitivities:
            binary = self._binarize(gray, s)
            contours, _ = cv2.findContours(
                binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            for cnt in contours:
                if len(cnt) < 5:
                    continue
                cb = cv2.boundingRect(cnt)
                if not self._bbox_overlaps(cb, self.current_bbox):
                    continue
                area = cv2.contourArea(cnt)
                if area > best_area:
                    best_area = area
                    best_cnt = cnt

        if best_cnt is None or best_area < 10:
            x, y, w, h = self.current_bbox
            best_cnt = np.array(
                [[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]],
                dtype=np.int32
            )
            best_area = float(w * h)

        self.target_contour = best_cnt
        self.target_area = float(best_area)

        # Motion prior
        x, y, w, h = self.current_bbox
        self.prev_center = (x + w / 2.0, y + h / 2.0)
        self.velocity = np.array([0.0, 0.0])

    # ------------------------------------------------------------------
    # Track on a new frame
    # ------------------------------------------------------------------
    def track(self, frame: np.ndarray) -> np.ndarray:
        x, y, w, h = self.current_bbox
        # Predicted top-left from velocity prior
        px = int(x + self.velocity[0])
        py = int(y + self.velocity[1])

        # Search region = bbox padded by (search_expansion - 1) * dim each side
        pad_w = int(w * (self.search_expansion - 1.0))
        pad_h = int(h * (self.search_expansion - 1.0))
        fh, fw = frame.shape[:2]
        sx = max(0, px - pad_w)
        sy = max(0, py - pad_h)
        sw = min(fw - sx, w + 2 * pad_w)
        sh = min(fh - sy, h + 2 * pad_h)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        best_score = self.match_threshold
        best_cnt = None
        for s in self.sensitivities:
            binary = self._binarize(gray, s)
            for cnt in self._candidate_contours(binary, (sx, sy, sw, sh)):
                dist = cv2.matchShapes(
                    self.target_contour, cnt, cv2.CONTOURS_MATCH_I1, 0.0
                )
                if dist < best_score:
                    best_score = dist
                    best_cnt = cnt

        if best_cnt is None:
            self.current_bbox = (px, py, w, h)
            new_center = (px + w / 2.0, py + h / 2.0)
            self.prev_center = new_center
            return bbox_to_polygon(*self.current_bbox)

        rect = cv2.minAreaRect(best_cnt)        # ((cx, cy), (w, h), angle)
        matched_poly = rotated_rect_to_polygon(rect[0], rect[1], rect[2])

        # Update internal state
        self.current_bbox = self.polygon_to_bbox(matched_poly)
        cx, cy = rect[0]
        self.velocity = np.array([cx - self.prev_center[0],
                                  cy - self.prev_center[1]])
        self.prev_center = (cx, cy)

        return matched_poly


class NotebookCSRT(BaseTracker):

    def __init__(self):
        self.tracker = None

    def initialize(self, frame: np.ndarray, polygon: np.ndarray) -> None:
        x, y, w, h = self.polygon_to_bbox(polygon)

        # Clamp to frame just in case
        fh, fw = frame.shape[:2]
        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = max(1, min(w, fw - x))
        h = max(1, min(h, fh - y))

        # OpenCV API moved between versions
        if hasattr(cv2, "TrackerCSRT_create"):
            self.tracker = cv2.TrackerCSRT_create()
        elif hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerCSRT_create"):
            self.tracker = cv2.legacy.TrackerCSRT_create()
        else:
            raise RuntimeError(
                "CSRT not available — install opencv-contrib-python "
                "(`pip install opencv-contrib-python`)"
            )

        self.tracker.init(frame, (int(x), int(y), int(w), int(h)))
        self._last_bbox = (x, y, w, h)

    def track(self, frame: np.ndarray) -> np.ndarray:
        ok, bbox = self.tracker.update(frame)

        if ok:
            x, y, w, h = [int(v) for v in bbox]
            self._last_bbox = (x, y, w, h)
        else:
            # Tracking lost — return last known position
            x, y, w, h = self._last_bbox

        return bbox_to_polygon(x, y, w, h)
