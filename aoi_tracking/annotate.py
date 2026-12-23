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
    """The frames strictly between two labels, tracked from both sides.

    For each of those frames it holds four candidate outlines: `forward`, `backward`,
    their `average`, and the `line` interpolated between the labels. `agreement` is the
    IoU of the two tracks.
    """

    def __init__(self, make_tracker, frames, a, b, labels):
        self.a, self.b = a, b
        self.forward = propagate(make_tracker, frames, a, b, labels(a))
        self.backward = propagate(make_tracker, frames, b, a, labels(b))
        self.line = interpolate([0, b - a], {0: labels(a), b - a: labels(b)}.get, b - a + 1)[1:-1]
        self.position = np.arange(1, b - a) / (b - a)
        t = self.position[:, None, None]
        aligned = np.array([align_corners(p, q) for p, q in zip(self.backward, self.forward)])
        self.average = (1 - t) * self.forward + t * aligned.reshape(-1, 4, 2)
        self.agreement = polygon_iou(self.forward, self.backward) if b - a > 1 else np.zeros(0)

    @property
    def disagreement(self):
        """Expected number of badly placed frames."""
        return float((1 - self.agreement).sum())

    def split_at(self):
        """The frame to label next: the middle of the disagreement."""
        mass = np.cumsum(1 - self.agreement + 1e-6)
        return self.a + 1 + int(np.searchsorted(mass, mass[-1] / 2))


def choose(forward, backward, average, line, agreement, position, gap, agree=0.3, long_gap=0):
    """Pick one candidate per frame.

    Where the tracks agree, take their average. Where they do not, take the straight
    line if the labels are at most `long_gap` frames apart, else the track that started
    from the nearer label. The candidates can be outlines or anything else per frame.

    The defaults did best on the 15 dev videos, for both CSRT and NanoTrack.
    """
    shape = (-1,) + (1,) * (np.ndim(average) - 1)
    agrees = (np.asarray(agreement) >= agree).reshape(shape)
    near_start = (np.asarray(position) <= 0.5).reshape(shape)
    short = (np.broadcast_to(gap, np.shape(agreement)) <= long_gap).reshape(shape)
    return np.where(agrees, average, np.where(short, line, np.where(near_start, forward, backward)))


def assemble(segments, labels, n, **rule):
    """Outlines for the whole video, from its segments."""
    out = np.empty((n, 4, 2))
    for s in segments:
        out[s.a], out[s.b] = labels(s.a), labels(s.b)
        out[s.a + 1:s.b] = choose(s.forward, s.backward, s.average, s.line,
                                  s.agreement, s.position, s.b - s.a, **rule)
    return out


def segment_keys(segments):
    return [segments[0].a] + [s.b for s in segments]


def track_both_ways(make_tracker, frames, keys, labels):
    """One segment for each pair of neighbouring labels."""
    return [Segment(make_tracker, frames, a, b, labels) for a, b in zip(keys, keys[1:])]


def ask_where_unsure(make_tracker, frames, budgets, labels):
    """Spend labels one at a time on the segment whose two tracks disagree the most.

    Returns {budget: segments}. Each budget extends the previous one, as it would for a
    person who keeps labelling until the result is good enough.
    """
    n = len(frames)
    segments = track_both_ways(make_tracker, frames, [0, n - 1], labels)
    results = {}
    for budget in sorted(budgets):
        while len(segments) + 1 < min(budget, n):
            i = max((j for j, s in enumerate(segments) if s.b - s.a > 1),
                    key=lambda j: segments[j].disagreement)
            s = segments[i]
            m = s.split_at()
            segments[i:i + 1] = track_both_ways(make_tracker, frames, [s.a, m, s.b], labels)
        results[budget] = list(segments)
    return results
