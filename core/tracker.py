"""Lightweight SORT (Simple Online and Realtime Tracking) implementation.

Implements a 7-state constant-velocity Kalman filter, vectorized IoU computation,
and Hungarian assignment via `scipy.optimize.linear_sum_assignment` (inspired by
Bewley et al., 2016: "Simple Online and Realtime Tracking"). Implemented cleanly
with NumPy and SciPy under an MIT-compatible dependency footprint.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.detector import Detection


def bbox_to_z(bbox: Sequence[float]) -> np.ndarray:
    """Convert [x1, y1, x2, y2] bounding box into [cx, cy, area, aspect_ratio] column vector."""
    w = max(1e-6, float(bbox[2]) - float(bbox[0]))
    h = max(1e-6, float(bbox[3]) - float(bbox[1]))
    cx = float(bbox[0]) + w / 2.0
    cy = float(bbox[1]) + h / 2.0
    s = w * h
    r = w / h
    return np.array([[cx], [cy], [s], [r]], dtype=np.float64)


def z_to_bbox(x: np.ndarray) -> np.ndarray:
    """Convert Kalman state vector [cx, cy, s, r, ...] back into [x1, y1, x2, y2]."""
    cx = float(x[0, 0])
    cy = float(x[1, 0])
    s = max(1e-6, float(x[2, 0]))
    r = max(1e-6, float(x[3, 0]))
    w = np.sqrt(s * r)
    h = s / max(1e-6, w)
    return np.array([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], dtype=np.float64)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (N, M) between two [x1, y1, x2, y2] arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = np.asarray(boxes_a, dtype=np.float64)[:, None, :]  # (N, 1, 4)
    b = np.asarray(boxes_b, dtype=np.float64)[None, :, :]  # (1, M, 4)

    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    intersection = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - intersection

    return np.where(union > 1e-9, intersection / union, 0.0)


@dataclass
class TrackedObject:
    """Represents an active tracked object output by SORT on a given frame."""

    track_id: int
    bbox: tuple[float, float, float, float]
    class_id: int
    label: str
    confidence: float
    center: tuple[float, float]
    trail: list[tuple[int, int]] = field(default_factory=list)
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    crossed_direction: str | None = None


class KalmanBoxTracker:
    """Tracks an individual object bounding box using a 7D constant-velocity Kalman filter."""

    def __init__(
        self,
        track_id: int,
        detection: Detection,
        trail_length: int = 20,
    ) -> None:
        self.id = int(track_id)
        self.class_id = detection.class_id
        self.label = detection.label
        self.confidence = detection.confidence

        # State vector x = [cx, cy, s, r, vx, vy, vs]^T
        self.x = np.zeros((7, 1), dtype=np.float64)
        self.x[:4] = bbox_to_z(detection.bbox)

        # State transition matrix F (constant velocity)
        self.F = np.eye(7, dtype=np.float64)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0

        # Measurement matrix H
        self.H = np.zeros((4, 7), dtype=np.float64)
        self.H[:4, :4] = np.eye(4, dtype=np.float64)

        # Covariance matrices
        self.P = np.eye(7, dtype=np.float64) * 10.0
        self.P[4:, 4:] *= 100.0  # High initial velocity uncertainty

        self.Q = np.eye(7, dtype=np.float64)
        self.Q[4:, 4:] *= 0.01
        self.Q[-1, -1] *= 0.01

        self.R = np.eye(4, dtype=np.float64)
        self.R[2:, 2:] *= 10.0

        self.I = np.eye(7, dtype=np.float64)

        self.time_since_update = 0
        self.hits = 1
        self.hit_streak = 1
        self.age = 0

        cx, cy = detection.center
        self.history: deque[tuple[int, int]] = deque(maxlen=max(1, trail_length))
        if trail_length > 0:
            self.history.append((int(round(cx)), int(round(cy))))
        self.prev_center: tuple[float, float] = (cx, cy)
        self.curr_center: tuple[float, float] = (cx, cy)
        self.has_crossed_line = False

    def predict(self) -> np.ndarray:
        """Advance state one step and return predicted [x1, y1, x2, y2] bounding box."""
        if self.x[6, 0] + self.x[2, 0] <= 0.0:
            self.x[6, 0] = 0.0

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1

        return z_to_bbox(self.x)

    def update(self, detection: Detection) -> None:
        """Update Kalman state with a matched detection."""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.class_id = detection.class_id
        self.label = detection.label
        self.confidence = detection.confidence

        z = bbox_to_z(detection.bbox)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        self.P = (self.I - (K @ self.H)) @ self.P

        self.prev_center = self.curr_center
        cx, cy = detection.center
        self.curr_center = (cx, cy)
        if self.history.maxlen and self.history.maxlen > 0:
            self.history.append((int(round(cx)), int(round(cy))))

    def get_bbox(self) -> tuple[float, float, float, float]:
        """Return current estimated bounding box as (x1, y1, x2, y2)."""
        arr = z_to_bbox(self.x)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))


class SORTTracker:
    """Multi-object tracker using Kalman prediction, IoU cost, and Hungarian matching."""

    def __init__(
        self,
        max_age: int = 15,
        min_hits: int = 1,
        iou_threshold: float = 0.30,
        trail_length: int = 20,
        enable_line_counting: bool = False,
        line_orientation: str = "horizontal",
        line_position: float = 0.5,
    ) -> None:
        self.max_age = max(1, int(max_age))
        self.min_hits = max(1, int(min_hits))
        self.iou_threshold = float(iou_threshold)
        self.trail_length = max(0, int(trail_length))
        self.enable_line_counting = bool(enable_line_counting)
        self.line_orientation = line_orientation
        self.line_position = float(line_position)

        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        self._next_id = 1
        self.line_counts: dict[str, int] = {"in": 0, "out": 0, "total": 0}

    def reset(self) -> None:
        """Reset all active tracks, ID counter, and line-crossing tallies."""
        self.trackers.clear()
        self.frame_count = 0
        self._next_id = 1
        self.line_counts = {"in": 0, "out": 0, "total": 0}

    def update_config(
        self,
        *,
        max_age: int | None = None,
        min_hits: int | None = None,
        iou_threshold: float | None = None,
        trail_length: int | None = None,
        enable_line_counting: bool | None = None,
        line_orientation: str | None = None,
        line_position: float | None = None,
    ) -> None:
        """Update tracker parameters dynamically."""
        if max_age is not None:
            self.max_age = max(1, int(max_age))
        if min_hits is not None:
            self.min_hits = max(1, int(min_hits))
        if iou_threshold is not None:
            self.iou_threshold = float(iou_threshold)
        if trail_length is not None:
            self.trail_length = max(0, int(trail_length))
        if enable_line_counting is not None:
            self.enable_line_counting = bool(enable_line_counting)
        if line_orientation is not None:
            self.line_orientation = line_orientation
        if line_position is not None:
            self.line_position = float(line_position)

    @property
    def active_track_count(self) -> int:
        """Return number of currently maintained track hypotheses."""
        return len(self.trackers)

    @property
    def total_tracks_created(self) -> int:
        """Return total unique tracking IDs assigned since last reset."""
        return self._next_id - 1

    def _associate_detections_to_trackers(
        self,
        detections: Sequence[Detection],
        predicted_boxes: np.ndarray,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Match detections to predicted tracker boxes of the same class using Hungarian algorithm."""
        if len(predicted_boxes) == 0:
            return [], list(range(len(detections))), []
        if len(detections) == 0:
            return [], [], list(range(len(predicted_boxes)))

        det_boxes = np.array([d.bbox for d in detections], dtype=np.float64)
        iou_matrix = compute_iou_matrix(det_boxes, predicted_boxes)

        # Prevent cross-class hijacking (e.g., a 'tie' or 'backpack' inside a 'person' box)
        for d_idx, det in enumerate(detections):
            for t_idx, trk in enumerate(self.trackers):
                if t_idx < len(predicted_boxes) and det.class_id != trk.class_id:
                    iou_matrix[d_idx, t_idx] = 0.0

        row_ind, col_ind = linear_sum_assignment(-iou_matrix)
        matched_indices: list[tuple[int, int]] = []
        unmatched_detections = set(range(len(detections)))
        unmatched_trackers = set(range(len(predicted_boxes)))

        for d_idx, t_idx in zip(row_ind, col_ind):
            if iou_matrix[d_idx, t_idx] >= self.iou_threshold:
                matched_indices.append((int(d_idx), int(t_idx)))
                unmatched_detections.discard(int(d_idx))
                unmatched_trackers.discard(int(t_idx))

        return matched_indices, sorted(unmatched_detections), sorted(unmatched_trackers)

    def _check_line_crossing(
        self,
        tracker: KalmanBoxTracker,
        frame_shape: tuple[int, int] | None,
    ) -> str | None:
        """Evaluate direction-aware virtual line crossing for an updated track."""
        if not self.enable_line_counting or frame_shape is None or tracker.has_crossed_line:
            return None

        height, width = frame_shape[:2]
        if self.line_orientation == "horizontal":
            line_coord = self.line_position * float(height)
            prev_val = tracker.prev_center[1]
            curr_val = tracker.curr_center[1]
        else:
            line_coord = self.line_position * float(width)
            prev_val = tracker.prev_center[0]
            curr_val = tracker.curr_center[0]

        direction: str | None = None
        if prev_val <= line_coord < curr_val:
            direction = "in"
        elif prev_val >= line_coord > curr_val:
            direction = "out"

        if direction is not None:
            tracker.has_crossed_line = True
            self.line_counts[direction] += 1
            self.line_counts["total"] += 1
        return direction

    def update(
        self,
        detections: Sequence[Detection],
        frame_shape: tuple[int, int] | None = None,
    ) -> list[TrackedObject]:
        """Update tracker state for one frame and return confirmed active TrackedObjects."""
        self.frame_count += 1

        # 1. Predict all existing trackers
        predicted_boxes: list[np.ndarray] = []
        invalid_indices: list[int] = []
        for idx, trk in enumerate(self.trackers):
            pos = trk.predict()
            if np.any(np.isnan(pos)) or np.any(np.isinf(pos)):
                invalid_indices.append(idx)
            else:
                predicted_boxes.append(pos)

        for idx in reversed(invalid_indices):
            self.trackers.pop(idx)

        pred_array = (
            np.vstack(predicted_boxes) if predicted_boxes else np.empty((0, 4), dtype=np.float64)
        )

        # 2. Associate detections to trackers
        matched, unmatched_dets, _ = self._associate_detections_to_trackers(
            detections, pred_array
        )

        # 3. Update matched trackers
        crossed_map: dict[int, str | None] = {}
        for det_idx, trk_idx in matched:
            trk = self.trackers[trk_idx]
            trk.update(detections[det_idx])
            crossed_map[trk.id] = self._check_line_crossing(trk, frame_shape)

        # 4. Initialize new trackers for unmatched detections
        for det_idx in unmatched_dets:
            trk = KalmanBoxTracker(
                track_id=self._next_id,
                detection=detections[det_idx],
                trail_length=self.trail_length,
            )
            self._next_id += 1
            self.trackers.append(trk)

        # 5. Collect confirmed active tracks & prune expired tracks
        outputs: list[TrackedObject] = []
        surviving: list[KalmanBoxTracker] = []
        for trk in self.trackers:
            if trk.time_since_update <= self.max_age:
                surviving.append(trk)
                is_confirmed = (
                    trk.time_since_update == 0
                    and (trk.hits >= self.min_hits or self.frame_count <= self.min_hits)
                )
                if is_confirmed:
                    outputs.append(
                        TrackedObject(
                            track_id=trk.id,
                            bbox=trk.get_bbox(),
                            class_id=trk.class_id,
                            label=trk.label,
                            confidence=trk.confidence,
                            center=trk.curr_center,
                            trail=list(trk.history),
                            age=trk.age,
                            hits=trk.hits,
                            time_since_update=trk.time_since_update,
                            crossed_direction=crossed_map.get(trk.id),
                        )
                    )

        self.trackers = surviving
        return outputs
