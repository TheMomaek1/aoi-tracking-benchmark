"""Label a few frames, let a tracker fill in the rest.

The report proposed this pipeline and left it untested. A person labels some frames.
Between each pair of neighbouring labels, one tracker runs forward from the first and
another runs backward from the second. Where the two agree, their average is the
annotation. Where they disagree, at least one is wrong, and no ground truth is needed
to notice: that is where the next label goes.

`labels` below stands in for the person: a function from frame index to polygon.
"""

import numpy as np

from .geometry import align_corners, polygon_iou


def uniform_keys(n, count):
    """`count` frames spread evenly over a video of n frames, both ends included."""
    return sorted(set(np.linspace(0, n - 1, max(2, count)).round().astype(int).tolist()))


def every_kth(n, k):
    """0, k, 2k, ... plus the last frame, so that no frame lacks a label on either side."""
    return sorted({*range(0, n, k), n - 1})


def interpolate(keys, labels, n):
    """Straight-line interpolation of the corners between labels."""
    out = np.empty((n, 4, 2))
    out[keys[0]] = labels(keys[0])
    for a, b in zip(keys, keys[1:]):
        pa = labels(a)
        pb = align_corners(labels(b), pa)
        t = ((np.arange(a, b + 1) - a) / (b - a))[:, None, None]
        out[a:b + 1] = (1 - t) * pa + t * pb
        out[b] = labels(b)
    return out


def propagate(make_tracker, frames, start, stop, polygon):
    """Track from the labelled frame `start` up to, not including, `stop`."""
    direction = 1 if stop > start else -1
    out = []
    if abs(stop - start) > 1:
        tracker = make_tracker()
        tracker.initialize(frames[start], polygon)
        for i in range(start + direction, stop, direction):
            out.append(np.array(tracker.track(frames[i]), float))
    return np.array(out[::direction]).reshape(-1, 4, 2)


def track_forward(make_tracker, frames, keys, labels):
    """Restart the tracker at every label and run forward only."""
    n = len(frames)
    out = np.empty((n, 4, 2))
    for a, b in zip(keys, [*keys[1:], n]):
        out[a] = labels(a)
        out[a + 1:b] = propagate(make_tracker, frames, a, b, labels(a))
    return out


class Segment:
    """The frames strictly between two labels, tracked from both sides."""

    def __init__(self, make_tracker, frames, a, b, labels, agree=0.5):
        self.a, self.b = a, b
        self.pa, self.pb = labels(a), labels(b)
        self.forward = propagate(make_tracker, frames, a, b, self.pa)
        self.backward = propagate(make_tracker, frames, b, a, self.pb)
        self.agreement = polygon_iou(self.forward, self.backward) if b - a > 1 else np.zeros(0)
        self.agree = agree

    @property
    def disagreement(self):
        """Expected number of badly placed frames."""
        return float((1 - self.agreement).sum())

    def fused(self):
        """Average where the two runs agree; trust the straight line where they do not."""
        a, b = self.a, self.b
        pb = align_corners(self.pb, self.pa)
        out = np.empty_like(self.forward)
        for i in range(b - a - 1):
            t = (i + 1) / (b - a)
            if self.agreement[i] >= self.agree:
                out[i] = (1 - t) * self.forward[i] + t * align_corners(self.backward[i], self.forward[i])
            else:
                out[i] = (1 - t) * self.pa + t * pb
        return out

    def split_at(self):
        """The frame to label next: the middle of the disagreement."""
        mass = np.cumsum(1 - self.agreement + 1e-6)
        return self.a + 1 + int(np.searchsorted(mass, mass[-1] / 2))


def assemble(segments, labels, n):
    out = np.empty((n, 4, 2))
    for s in segments:
        out[s.a], out[s.b] = labels(s.a), labels(s.b)
        out[s.a + 1:s.b] = s.fused()
    return out


def track_both_ways(make_tracker, frames, keys, labels):
    segments = [Segment(make_tracker, frames, a, b, labels) for a, b in zip(keys, keys[1:])]
    return assemble(segments, labels, len(frames))


def ask_where_unsure(make_tracker, frames, budgets, labels, start=2):
    """Spend labels one at a time on the segment whose two runs disagree the most.

    Returns {budget: (keys, polygons)}. Each budget extends the previous one, as it
    would for a person who keeps labelling until the result is good enough.
    """
    n = len(frames)
    keys = uniform_keys(n, min(start, min(budgets)))
    segments = [Segment(make_tracker, frames, a, b, labels) for a, b in zip(keys, keys[1:])]
    results = {}
    for budget in sorted(budgets):
        while len(segments) + 1 < min(budget, n):
            i = max(range(len(segments)), key=lambda j: segments[j].disagreement)
            s = segments[i]
            if s.b - s.a < 2:
                break
            m = s.split_at()
            segments[i:i + 1] = [Segment(make_tracker, frames, s.a, m, labels),
                                 Segment(make_tracker, frames, m, s.b, labels)]
        results[budget] = ([segments[0].a] + [s.b for s in segments], assemble(segments, labels, n))
    return results
