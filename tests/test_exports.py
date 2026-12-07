"""Unit tests for CSV, JSON, and video export management."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from core.analytics import SessionAnalytics
from core.export_manager import (
    ExportError,
    detections_to_csv_bytes,
    export_analytics_json,
    export_detections_csv,
    export_tracks_csv,
    get_video_export_bytes,
    summary_to_json_bytes,
    tracks_to_csv_bytes,
)
from core.tracker import TrackedObject


def _populated_analytics() -> SessionAnalytics:
    analytics = SessionAnalytics()
    analytics.set_source_info({"source_type": "video_file", "filename": "sample.mp4"})
    analytics.record_frame(
        frame_number=1,
        timestamp_sec=0.0,
        tracked_objects=[
            TrackedObject(
                track_id=1,
                bbox=(10.0, 20.0, 110.0, 220.0),
                class_id=0,
                label="person",
                confidence=0.91,
                center=(60.0, 120.0),
            )
        ],
        fps=15.0,
        inference_ms=60.0,
    )
    return analytics


def test_csv_exports_contain_required_columns(tmp_path: Path) -> None:
    analytics = _populated_analytics()

    det_bytes = detections_to_csv_bytes(analytics)
    reader = list(csv.DictReader(io.StringIO(det_bytes.decode("utf-8"))))
    assert len(reader) == 1
    expected_cols = {
        "Frame number",
        "Timestamp",
        "Tracking ID",
        "Object class",
        "Confidence",
        "X1",
        "Y1",
        "X2",
        "Y2",
    }
    assert expected_cols.issubset(set(reader[0].keys()))
    assert reader[0]["Tracking ID"] == "1"
    assert reader[0]["Object class"] == "person"

    det_file = export_detections_csv(analytics, output_path=tmp_path / "det.csv")
    trk_file = export_tracks_csv(analytics, output_path=tmp_path / "trk.csv")
    assert det_file.exists() and det_file.stat().st_size > 0
    assert trk_file.exists() and trk_file.stat().st_size > 0

    trk_bytes = tracks_to_csv_bytes(analytics)
    assert b"Tracking ID" in trk_bytes


def test_json_export_structure(tmp_path: Path) -> None:
    analytics = _populated_analytics()
    raw = summary_to_json_bytes(analytics, settings={"confidence_threshold": 0.35})
    parsed = json.loads(raw.decode("utf-8"))

    assert parsed["summary"]["unique_tracked_objects"] == 1
    assert parsed["summary"]["total_detections"] == 1
    assert parsed["settings"]["confidence_threshold"] == 0.35
    assert len(parsed["tracks"]) == 1

    json_file = export_analytics_json(analytics, output_path=tmp_path / "summary.json")
    assert json_file.exists()


def test_empty_exports_and_missing_video_raise_export_error(tmp_path: Path) -> None:
    empty = SessionAnalytics()
    with pytest.raises(ExportError):
        detections_to_csv_bytes(empty)
    with pytest.raises(ExportError):
        tracks_to_csv_bytes(empty)
    with pytest.raises(ExportError):
        summary_to_json_bytes(empty)
    with pytest.raises(ExportError):
        get_video_export_bytes(tmp_path / "missing.mp4")

    empty_vid = tmp_path / "empty.mp4"
    empty_vid.write_bytes(b"")
    with pytest.raises(ExportError):
        get_video_export_bytes(empty_vid)
