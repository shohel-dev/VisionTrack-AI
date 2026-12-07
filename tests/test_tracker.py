"""Unit tests for the SORT Kalman + Hungarian object tracker."""

from __future__ import annotations

import numpy as np

from core.detector import Detection
from core.tracker import SORTTracker, compute_iou_matrix


def _det(x1: float, y1: float, x2: float, y2: float, cls_id: int = 0, label: str = "person") -> Detection:
    return Detection(bbox=(x1, y1, x2, y2), class_id=cls_id, label=label, confidence=0.9)


def test_iou_matrix_exact_and_disjoint() -> None:
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float64)
    b = np.array([[0, 0, 10, 10], [50, 50, 60, 60]], dtype=np.float64)
    iou = compute_iou_matrix(a, b)
    assert iou.shape == (2, 2)
    assert iou[0, 0] == 1.0
    assert iou[0, 1] == 0.0
    assert iou[1, 0] == 0.0


def test_sort_assigns_and_persists_ids_across_frames() -> None:
    tracker = SORTTracker(max_age=5, min_hits=1, iou_threshold=0.30)

    # Frame 1: two distinct objects
    out1 = tracker.update([
        _det(50, 50, 150, 200, 0, "person"),
        _det(300, 100, 420, 220, 2, "car"),
    ])
    assert len(out1) == 2
    ids1 = {o.label: o.track_id for o in out1}
    assert ids1["person"] != ids1["car"]

    # Frame 2..4: smooth motion
    for step in range(1, 5):
        shift = step * 8
        out = tracker.update([
            _det(50 + shift, 50, 150 + shift, 200, 0, "person"),
            _det(300, 100 + shift, 420, 220 + shift, 2, "car"),
        ])
        assert len(out) == 2
        ids = {o.label: o.track_id for o in out}
        assert ids["person"] == ids1["person"]
        assert ids["car"] == ids1["car"]

    assert tracker.total_tracks_created == 2


def test_sort_new_object_receives_new_id() -> None:
    tracker = SORTTracker(max_age=5, min_hits=1, iou_threshold=0.30)
    out1 = tracker.update([_det(10, 10, 80, 120)])
    first_id = out1[0].track_id

    out2 = tracker.update([_det(12, 10, 82, 120), _det(400, 300, 480, 400)])
    assert len(out2) == 2
    returned_ids = {o.track_id for o in out2}
    assert first_id in returned_ids
    assert len(returned_ids) == 2


def test_sort_track_expiration_after_max_age() -> None:
    tracker = SORTTracker(max_age=2, min_hits=1, iou_threshold=0.30)
    out1 = tracker.update([_det(100, 100, 180, 220)])
    old_id = out1[0].track_id

    # 3 missed frames -> exceeds max_age=2, track should expire
    tracker.update([])
    tracker.update([])
    tracker.update([])
    assert tracker.active_track_count == 0

    # Re-appearing object gets a fresh tracking ID
    out_reappear = tracker.update([_det(100, 100, 180, 220)])
    assert out_reappear[0].track_id > old_id


def test_sort_virtual_line_crossing_direction_aware() -> None:
    tracker = SORTTracker(
        max_age=5,
        min_hits=1,
        iou_threshold=0.25,
        enable_line_counting=True,
        line_orientation="horizontal",
        line_position=0.5,
    )
    frame_shape = (200, 200)  # horizontal line at y = 100

    # Object moves downward across y=100 (center y: 70 -> 90 -> 115 -> 135)
    for cy in (70, 90, 115, 135):
        tracker.update([_det(80, cy - 20, 120, cy + 20)], frame_shape=frame_shape)

    assert tracker.line_counts["in"] == 1
    assert tracker.line_counts["out"] == 0
    assert tracker.line_counts["total"] == 1

    # Second object moves upward smoothly across y=100 (center y: 140 -> 122 -> 105 -> 88)
    for cy in (140, 122, 105, 88):
        tracker.update([_det(10, cy - 20, 50, cy + 20)], frame_shape=frame_shape)

    assert tracker.line_counts["in"] == 1
    assert tracker.line_counts["out"] == 1
    assert tracker.line_counts["total"] == 2


def test_sort_does_not_match_across_different_classes() -> None:
    tracker = SORTTracker(max_age=5, min_hits=1, iou_threshold=0.20)
    out1 = tracker.update([_det(100, 100, 200, 300, cls_id=0, label="person")])
    person_id = out1[0].track_id

    # Overlapping 'tie' / 'backpack' detection at the exact same location must NOT hijack person_id
    out2 = tracker.update([_det(110, 120, 190, 280, cls_id=27, label="tie")])
    assert len(out2) == 1
    assert out2[0].track_id != person_id
    assert out2[0].label == "tie"
