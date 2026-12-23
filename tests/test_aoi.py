import cv2
import numpy as np
import pytest

from aoi_tracking import annotate, geometry as g
from aoi_tracking.trackers import (CSRT, Binarized, CamShift, KalmanTemplate, NOTEBOOK, OpticalFlow, Static)

SQUARE = g.box_to_polygon([0, 0, 10, 10])


def video(n=40, step=(1.4, 0.7), size=(200, 260)):
    """A textured, tilted red patch drifting over a textured background."""
    rng = np.random.default_rng(0)
    background = cv2.GaussianBlur(rng.integers(60, 140, (*size, 3), np.uint8), (7, 7), 0)
    patch = cv2.resize(rng.integers(0, 90, (8, 10, 3), np.uint8), (50, 40), interpolation=cv2.INTER_CUBIC)
    patch[..., 2] = np.clip(patch[..., 2].astype(int) + 160, 0, 255)
    c, s = np.cos(0.3), np.sin(0.3)
    frames, truth = [], []
    for i in range(n):
        m = np.array([[c, -s, 60 + step[0] * i], [s, c, 50 + step[1] * i]])
        warped = cv2.warpAffine(patch, m, size[::-1])
        mask = cv2.warpAffine(np.full(patch.shape[:2], 255, np.uint8), m, size[::-1])
        frames.append(np.where(mask[..., None] > 127, warped, background))
        truth.append(g.box_to_polygon([0, 0, 50, 40]) @ m[:, :2].T + m[:, 2])
    return frames, np.array(truth)


def run(tracker, frames, truth):
    tracker.initialize(frames[0], truth[0])
    return np.array([g.polygon_iou(tracker.track(f), t) for f, t in zip(frames[1:], truth[1:])])


def test_iou():
    assert g.polygon_iou(SQUARE, SQUARE) == pytest.approx(1)
    assert g.polygon_iou(SQUARE, SQUARE + [5, 0]) == pytest.approx(1 / 3)
    assert g.polygon_iou(SQUARE, SQUARE + 100) == 0
    assert g.polygon_iou(SQUARE, SQUARE * np.nan) == 0
    assert g.polygon_iou(SQUARE, SQUARE * 0) == 0
    assert g.polygon_iou(np.array([SQUARE, SQUARE]), np.array([SQUARE, SQUARE + 100])) == pytest.approx([1, 0])


def test_equal_area_box():
    diamond = np.array([[5, 0], [10, 5], [5, 10], [0, 5]], float)
    x, y, w, h = g.equal_area_box(diamond)
    assert w * h == pytest.approx(50)
    assert (x + w / 2, y + h / 2) == pytest.approx((5, 5))


def test_align_corners_undoes_reordering():
    tilted = np.array([[3, 0], [10, 2], [8, 9], [1, 7]], float)
    for shuffled in (np.roll(tilted, 2, 0), tilted[::-1]):
        assert g.align_corners(shuffled, tilted) == pytest.approx(tilted)


@pytest.mark.parametrize("make", [CSRT, CamShift, KalmanTemplate, OpticalFlow])
def test_corrected_trackers_follow_an_easy_target(make):
    frames, truth = video()
    assert run(make(), frames, truth).mean() > 0.7
    assert run(Static(), frames, truth).mean() < 0.5


def test_binarized_follows_a_dark_target():
    frames, truth = [], []
    for i in range(30):
        frame = np.full((160, 200, 3), 200, np.uint8)
        cv2.rectangle(frame, (30 + 3 * i, 50), (69 + 3 * i, 79), (20, 20, 20), -1)
        frames.append(frame)
        truth.append(g.box_to_polygon([30 + 3 * i, 50, 40, 30]))
    truth = np.array(truth)
    assert run(Binarized(), frames, truth).mean() > 0.8
    assert run(NOTEBOOK["Binarized"](), frames, truth).mean() < 0.5


def test_notebook_optical_flow_drifts_on_subpixel_motion():
    frames, truth = video(step=(0.4, 0.4))
    assert run(OpticalFlow(), frames, truth)[-1] > 0.7
    tracker = NOTEBOOK["Optical flow"]()
    tracker.initialize(frames[0], truth[0])
    for f in frames[1:]:
        last = tracker.track(f)
    assert (last[0] <= truth[0].min(0)).all()  # the target moved 16 px; the box never followed


def test_interpolation_is_exact_on_straight_motion_and_never_reads_other_frames():
    _, truth = video(n=23)
    asked = set()

    def labels(i):
        asked.add(i)
        return truth[i]

    keys = annotate.every_kth(23, 5)
    out = annotate.interpolate(keys, labels, 23)
    assert out == pytest.approx(truth)
    assert asked == set(keys) == {0, 5, 10, 15, 20, 22}


@pytest.mark.parametrize("budgets", [[4], [3, 6]])
def test_asking_where_unsure_spends_exactly_the_budget(budgets):
    frames, truth = video(n=30)
    asked = set()

    def labels(i):
        asked.add(i)
        return truth[i]

    results = annotate.ask_where_unsure(OpticalFlow, frames, budgets, labels)
    for budget, segments in results.items():
        assert len(annotate.segment_keys(segments)) == budget
        polygons = annotate.assemble(segments, labels, 30)
        assert g.polygon_iou(polygons, truth).mean() > 0.8
    assert asked == set(annotate.segment_keys(results[max(budgets)]))


def test_new_label_goes_where_the_target_is_lost():
    frames, truth = video(n=40)
    hidden = [f if not 24 <= i < 32 else np.full_like(f, 100) for i, f in enumerate(frames)]
    segments = annotate.ask_where_unsure(CSRT, hidden, [3], lambda i: truth[i])[3]
    assert 15 <= annotate.segment_keys(segments)[1] <= 36


def test_choose():
    pick = lambda **rule: annotate.choose(
        forward=np.full(4, 1), backward=np.full(4, 2), average=np.full(4, 3), line=np.full(4, 4),
        agreement=np.array([0.9, 0.1, 0.1, 0.9]), position=np.array([0.2, 0.4, 0.6, 0.8]), gap=5, **rule)
    assert pick().tolist() == [3, 1, 2, 3]
    assert pick(long_gap=5).tolist() == [3, 4, 4, 3]
    assert pick(agree=2).tolist() == [1, 1, 2, 2]
