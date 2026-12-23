"""Polygons are float arrays of shape (4, 2); boxes are (x, y, w, h) floats."""

import numpy as np
import shapely


def polygon_iou(a, b):
    """IoU of two polygons, or of two equally long stacks of polygons."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    single = a.ndim == 2
    a, b = np.atleast_3d(a.reshape(-1, 4, 2)), np.atleast_3d(b.reshape(-1, 4, 2))
    ok = np.isfinite(a).all((1, 2)) & np.isfinite(b).all((1, 2))
    iou = np.zeros(len(a))
    if ok.any():
        pa, pb = (shapely.make_valid(shapely.polygons(p[ok])) for p in (a, b))
        inter = shapely.area(shapely.intersection(pa, pb))
        union = shapely.area(pa) + shapely.area(pb) - inter
        iou[ok] = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return float(iou[0]) if single else iou


def polygon_to_box(polygon):
    """Smallest axis-aligned box that contains the polygon."""
    low, high = polygon.min(0), polygon.max(0)
    return np.array([*low, *(high - low)], dtype=float)


def box_to_polygon(box):
    x, y, w, h = box
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=float)


def polygon_area(polygon):
    x, y = polygon[:, 0], polygon[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def equal_area_box(polygon):
    """Axis-aligned box with the polygon's center, area and bounding-box aspect ratio.

    A rotated target fills only part of its bounding box. This box holds less
    background, which gives a tracker a cleaner first look at the target. The VOT
    toolkit converts rotated ground truth the same way.
    """
    x, y, w, h = polygon_to_box(polygon)
    if w * h <= 0:
        return np.array([x, y, max(w, 1.0), max(h, 1.0)])
    scale = np.sqrt(polygon_area(polygon) / (w * h))
    cx, cy = polygon.mean(0)
    w, h = max(w * scale, 1.0), max(h * scale, 1.0)
    return np.array([cx - w / 2, cy - h / 2, w, h])


def move_polygon(polygon, old_box, new_box):
    """Apply to `polygon` the shift and stretch that takes `old_box` to `new_box`."""
    old_box, new_box = np.asarray(old_box, float), np.asarray(new_box, float)
    return (polygon - old_box[:2]) / old_box[2:] * new_box[2:] + new_box[:2]


def align_corners(polygon, reference):
    """Reorder the corners of `polygon` to match those of `reference`.

    Averaging two quadrilaterals corner by corner only makes sense when corner i is
    the same corner in both. Annotations do not promise that.
    """
    orders = [np.roll(p, s, axis=0) for p in (polygon, polygon[::-1]) for s in range(4)]
    centered = reference - reference.mean(0)
    return min(orders, key=lambda p: ((p - p.mean(0) - centered) ** 2).sum())


def clip_box(box, shape):
    """Integer (x, y, w, h) inside an image of `shape`, at least 1 x 1."""
    x0, y0 = np.floor(box[:2]).astype(int)
    x1, y1 = np.ceil(box[:2] + np.asarray(box[2:])).astype(int)
    x0, y0 = np.clip(x0, 0, shape[1] - 1), np.clip(y0, 0, shape[0] - 1)
    x1, y1 = np.clip(x1, x0 + 1, shape[1]), np.clip(y1, y0 + 1, shape[0])
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)
