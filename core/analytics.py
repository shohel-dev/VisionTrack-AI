"""Session analytics engine separating frame-level detections from unique tracked IDs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from core.tracker import TrackedObject


@dataclass(frozen=True)
class DetectionRecord:
    """Single detection event associated with a frame and unique tracking ID."""

    frame_number: int
    timestamp_sec: float
    track_id: int
    class_id: int
    object_class: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        """Convert record to CSV/DataFrame-friendly dictionary."""
        return {
            "Frame number": self.frame_number,
            "Timestamp": round(self.timestamp_sec, 3),
            "Tracking ID": self.track_id,
            "Object class": self.object_class,
            "Confidence": round(self.confidence, 4),
            "X1": round(self.x1, 2),
            "Y1": round(self.y1, 2),
            "X2": round(self.x2, 2),
            "Y2": round(self.y2, 2),
        }


class SessionAnalytics:
    """Maintains genuine detection & tracking metrics for the current processing session."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Clear all recorded session metrics."""
        self.records: list[DetectionRecord] = []
        self.frame_stats: list[dict[str, Any]] = []
        self.unique_tracks: dict[int, dict[str, Any]] = {}
        self.class_frame_counts: Counter[str] = Counter()
        self.line_counts: dict[str, int] = {"in": 0, "out": 0, "total": 0}
        self.source_info: dict[str, Any] = {}
        self.last_active_tracks: int = 0

    def set_source_info(self, info: dict[str, Any]) -> None:
        """Store metadata about the processed video or camera source."""
        self.source_info = dict(info)

    def record_frame(
        self,
        *,
        frame_number: int,
        timestamp_sec: float,
        tracked_objects: Sequence[TrackedObject],
        fps: float,
        inference_ms: float,
        line_counts: dict[str, int] | None = None,
    ) -> None:
        """Record all confirmed detections/tracks from a single processed frame."""
        for obj in tracked_objects:
            x1, y1, x2, y2 = obj.bbox
            rec = DetectionRecord(
                frame_number=int(frame_number),
                timestamp_sec=float(timestamp_sec),
                track_id=int(obj.track_id),
                class_id=int(obj.class_id),
                object_class=str(obj.label),
                confidence=float(obj.confidence),
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
            )
            self.records.append(rec)
            self.class_frame_counts[obj.label] += 1

            meta = self.unique_tracks.get(obj.track_id)
            if meta is None:
                self.unique_tracks[obj.track_id] = {
                    "Tracking ID": obj.track_id,
                    "Object class": obj.label,
                    "First frame": int(frame_number),
                    "Last frame": int(frame_number),
                    "First timestamp": round(float(timestamp_sec), 3),
                    "Last timestamp": round(float(timestamp_sec), 3),
                    "Frame appearances": 1,
                    "Confidences": [float(obj.confidence)],
                    "Crossed direction": obj.crossed_direction,
                }
            else:
                meta["Object class"] = obj.label
                meta["Last frame"] = int(frame_number)
                meta["Last timestamp"] = round(float(timestamp_sec), 3)
                meta["Frame appearances"] += 1
                meta["Confidences"].append(float(obj.confidence))
                if obj.crossed_direction is not None:
                    meta["Crossed direction"] = obj.crossed_direction

        self.last_active_tracks = len(tracked_objects)
        if line_counts is not None:
            self.line_counts = {
                "in": int(line_counts.get("in", 0)),
                "out": int(line_counts.get("out", 0)),
                "total": int(line_counts.get("total", 0)),
            }

        self.frame_stats.append(
            {
                "Frame": int(frame_number),
                "Timestamp (s)": round(float(timestamp_sec), 3),
                "Frame Detections": len(tracked_objects),
                "Active Tracks": len(tracked_objects),
                "Cumulative Unique IDs": len(self.unique_tracks),
                "FPS": round(float(fps), 2),
                "Inference (ms)": round(float(inference_ms), 2),
            }
        )

    @property
    def has_data(self) -> bool:
        """Return True if at least one frame has been recorded."""
        return len(self.frame_stats) > 0

    def get_unique_counts_by_class(self) -> dict[str, int]:
        """Count distinct tracking IDs grouped by their latest assigned class."""
        counts: Counter[str] = Counter()
        for meta in self.unique_tracks.values():
            counts[meta["Object class"]] += 1
        return dict(counts.most_common())

    def get_summary(self) -> dict[str, Any]:
        """Compute genuine summary KPIs for the current session."""
        total_frames = len(self.frame_stats)
        total_detections = len(self.records)
        unique_objects = len(self.unique_tracks)
        active_tracks = self.last_active_tracks

        if total_frames > 0:
            fps_vals = [f["FPS"] for f in self.frame_stats if f["FPS"] > 0]
            avg_fps = float(np.mean(fps_vals)) if fps_vals else 0.0
            avg_inf_ms = float(np.mean([f["Inference (ms)"] for f in self.frame_stats]))
        else:
            avg_fps = 0.0
            avg_inf_ms = 0.0

        unique_by_class = self.get_unique_counts_by_class()
        frame_by_class = dict(self.class_frame_counts.most_common())

        if unique_by_class:
            most_frequent_class = next(iter(unique_by_class.keys()))
        elif frame_by_class:
            most_frequent_class = next(iter(frame_by_class.keys()))
        else:
            most_frequent_class = "N/A"

        confidences = [r.confidence for r in self.records]
        avg_conf = float(np.mean(confidences)) if confidences else 0.0

        return {
            "total_detections": total_detections,
            "unique_tracked_objects": unique_objects,
            "current_active_tracks": active_tracks,
            "total_processed_frames": total_frames,
            "avg_fps": round(avg_fps, 2),
            "avg_inference_ms": round(avg_inf_ms, 2),
            "avg_confidence": round(avg_conf, 4),
            "most_frequent_class": most_frequent_class,
            "class_frame_counts": frame_by_class,
            "class_unique_counts": unique_by_class,
            "line_counts": dict(self.line_counts),
            "source_info": dict(self.source_info),
        }

    def to_detections_dataframe(self) -> pd.DataFrame:
        """Return frame-level detection records as a Pandas DataFrame."""
        columns = [
            "Frame number",
            "Timestamp",
            "Tracking ID",
            "Object class",
            "Confidence",
            "X1",
            "Y1",
            "X2",
            "Y2",
        ]
        if not self.records:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame([r.to_dict() for r in self.records], columns=columns)

    def to_tracks_dataframe(self) -> pd.DataFrame:
        """Return session-level unique tracked object summaries as a Pandas DataFrame."""
        columns = [
            "Tracking ID",
            "Object class",
            "First frame",
            "Last frame",
            "First timestamp",
            "Last timestamp",
            "Duration (s)",
            "Frame appearances",
            "Avg confidence",
            "Crossed direction",
        ]
        if not self.unique_tracks:
            return pd.DataFrame(columns=columns)

        rows = []
        for meta in sorted(self.unique_tracks.values(), key=lambda m: m["Tracking ID"]):
            confs = meta["Confidences"]
            duration = max(0.0, meta["Last timestamp"] - meta["First timestamp"])
            rows.append(
                {
                    "Tracking ID": meta["Tracking ID"],
                    "Object class": meta["Object class"],
                    "First frame": meta["First frame"],
                    "Last frame": meta["Last frame"],
                    "First timestamp": meta["First timestamp"],
                    "Last timestamp": meta["Last timestamp"],
                    "Duration (s)": round(duration, 3),
                    "Frame appearances": meta["Frame appearances"],
                    "Avg confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
                    "Crossed direction": meta["Crossed direction"] or "None",
                }
            )
        return pd.DataFrame(rows, columns=columns)

    def to_timeline_dataframe(self) -> pd.DataFrame:
        """Return per-frame performance and detection timeline as a Pandas DataFrame."""
        columns = [
            "Frame",
            "Timestamp (s)",
            "Frame Detections",
            "Active Tracks",
            "Cumulative Unique IDs",
            "FPS",
            "Inference (ms)",
        ]
        if not self.frame_stats:
            return pd.DataFrame(columns=columns)
        return pd.DataFrame(self.frame_stats, columns=columns)
