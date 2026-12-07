"""Unit tests for SessionAnalytics, counting separation, and video validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.analytics import SessionAnalytics
from core.tracker import TrackedObject
from core.video_processor import VideoProcessingError, inspect_video


def _tracked(tid: int, label: str, conf: float = 0.85) -> TrackedObject:
    return TrackedObject(
        track_id=tid,
        bbox=(10.0, 20.0, 60.0, 100.0),
        class_id=0 if label == "person" else 2,
        label=label,
        confidence=conf,
        center=(35.0, 60.0),
    )


def test_analytics_separates_frame_detections_and_unique_tracks() -> None:
    analytics = SessionAnalytics()
    assert not analytics.has_data

    # Frame 1: Track 1 (person), Track 2 (car)
    analytics.record_frame(
        frame_number=1,
        timestamp_sec=0.0,
        tracked_objects=[_tracked(1, "person", 0.90), _tracked(2, "car", 0.80)],
        fps=12.0,
        inference_ms=70.0,
    )
    # Frame 2: Track 1 (person) persists, Track 2 persists
    analytics.record_frame(
        frame_number=2,
        timestamp_sec=0.04,
        tracked_objects=[_tracked(1, "person", 0.92), _tracked(2, "car", 0.84)],
        fps=14.0,
        inference_ms=65.0,
    )
    # Frame 3: Only Track 1 remains
    analytics.record_frame(
        frame_number=3,
        timestamp_sec=0.08,
        tracked_objects=[_tracked(1, "person", 0.88)],
        fps=16.0,
        inference_ms=60.0,
    )

    summary = analytics.get_summary()
    assert analytics.has_data
    assert summary["total_detections"] == 5          # 2 + 2 + 1 frame-level detections
    assert summary["unique_tracked_objects"] == 2    # Only 2 unique Track IDs (1 & 2)
    assert summary["current_active_tracks"] == 1     # Latest frame had 1 track
    assert summary["total_processed_frames"] == 3
    assert summary["avg_fps"] == pytest.approx(14.0, rel=1e-3)
    assert summary["class_unique_counts"] == {"person": 1, "car": 1}
    assert summary["class_frame_counts"] == {"person": 3, "car": 2}

    tracks_df = analytics.to_tracks_dataframe()
    assert len(tracks_df) == 2
    assert list(tracks_df["Frame appearances"]) == [3, 2]

    timeline_df = analytics.to_timeline_dataframe()
    assert len(timeline_df) == 3
    assert list(timeline_df["Cumulative Unique IDs"]) == [2, 2, 2]


def test_inspect_video_rejects_invalid_and_empty_files(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(VideoProcessingError):
        inspect_video(missing)

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(VideoProcessingError):
        inspect_video(empty)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not a video", encoding="utf-8")
    with pytest.raises(VideoProcessingError):
        inspect_video(bad_ext)

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not valid mp4 bytes at all" * 20)
    with pytest.raises(VideoProcessingError):
        inspect_video(corrupt)
