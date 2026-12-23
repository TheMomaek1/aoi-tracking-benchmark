import numpy as np

from ..geometry import equal_area_box, move_polygon


class Tracker:
    """Start on one labelled frame, then return one polygon per new frame."""

    def initialize(self, frame, polygon):
        raise NotImplementedError

    def track(self, frame):
        raise NotImplementedError


class BoxTracker(Tracker):
    """A tracker that follows a box and carries the labelled shape along with it.

    Subclasses implement `start(frame, box)` and `step(frame) -> box`. Returning the
    labelled polygon, moved and stretched like the box, keeps a rotated AOI rotated.
    """

    def initialize(self, frame, polygon):
        self.polygon0 = np.asarray(polygon, float)
        self.box0 = equal_area_box(self.polygon0)
        self.start(frame, self.box0)

    def track(self, frame):
        return move_polygon(self.polygon0, self.box0, self.step(frame))


class Static(Tracker):
    """Never moves. Any tracker worth running has to beat this."""

    def initialize(self, frame, polygon):
        self.polygon = np.asarray(polygon, float)

    def track(self, frame):
        return self.polygon
