"""Export manager for CSV, JSON, and processed MP4 video artifacts."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import EXPORTS_DIR, ensure_directories
from core.analytics import SessionAnalytics


class ExportError(RuntimeError):
    """Raised when exporting detections, tracks, analytics, or video fails."""


def check_disk_space(target_dir: Path, min_bytes: int = 5 * 1024 * 1024) -> None:
    """Verify sufficient free disk space before writing export files."""
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    if usage.free < min_bytes:
        free_mb = usage.free / (1024 * 1024)
        raise ExportError(
            f"Insufficient disk space in '{target_dir}' ({free_mb:.1f} MB free)."
        )


def _timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def detections_to_csv_bytes(analytics: SessionAnalytics) -> bytes:
    """Serialize detection records to UTF-8 CSV bytes."""
    if not analytics.records:
        raise ExportError("No detection records available to export.")
    df = analytics.to_detections_dataframe()
    return df.to_csv(index=False).encode("utf-8")


def tracks_to_csv_bytes(analytics: SessionAnalytics) -> bytes:
    """Serialize unique tracking records to UTF-8 CSV bytes."""
    if not analytics.unique_tracks:
        raise ExportError("No tracking records available to export.")
    df = analytics.to_tracks_dataframe()
    return df.to_csv(index=False).encode("utf-8")


def summary_to_json_bytes(
    analytics: SessionAnalytics,
    settings: dict[str, Any] | None = None,
) -> bytes:
    """Serialize session analytics summary and metadata to formatted JSON bytes."""
    if not analytics.has_data:
        raise ExportError("No analytics data available to export.")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": analytics.get_summary(),
        "settings": settings or {},
        "tracks": analytics.to_tracks_dataframe().to_dict(orient="records"),
    }
    return json.dumps(payload, indent=2).encode("utf-8")


def export_detections_csv(
    analytics: SessionAnalytics,
    output_path: Path | None = None,
) -> Path:
    """Write frame-level detection records to a CSV file."""
    ensure_directories()
    data = detections_to_csv_bytes(analytics)
    dest = output_path or (EXPORTS_DIR / f"visiontrack_detections_{_timestamp_tag()}.csv")
    try:
        check_disk_space(dest.parent, min_bytes=max(1024 * 1024, len(data) * 2))
        dest.write_bytes(data)
    except OSError as exc:
        raise ExportError(f"Failed to write detections CSV to '{dest}': {exc}") from exc
    return dest


def export_tracks_csv(
    analytics: SessionAnalytics,
    output_path: Path | None = None,
) -> Path:
    """Write unique track summaries to a CSV file."""
    ensure_directories()
    data = tracks_to_csv_bytes(analytics)
    dest = output_path or (EXPORTS_DIR / f"visiontrack_tracks_{_timestamp_tag()}.csv")
    try:
        check_disk_space(dest.parent, min_bytes=max(1024 * 1024, len(data) * 2))
        dest.write_bytes(data)
    except OSError as exc:
        raise ExportError(f"Failed to write tracks CSV to '{dest}': {exc}") from exc
    return dest


def export_analytics_json(
    analytics: SessionAnalytics,
    output_path: Path | None = None,
    settings: dict[str, Any] | None = None,
) -> Path:
    """Write complete analytics summary to a JSON file."""
    ensure_directories()
    data = summary_to_json_bytes(analytics, settings=settings)
    dest = output_path or (EXPORTS_DIR / f"visiontrack_analytics_{_timestamp_tag()}.json")
    try:
        check_disk_space(dest.parent, min_bytes=max(1024 * 1024, len(data) * 2))
        dest.write_bytes(data)
    except OSError as exc:
        raise ExportError(f"Failed to write analytics JSON to '{dest}': {exc}") from exc
    return dest


def get_video_export_bytes(video_path: str | Path) -> bytes:
    """Read an exported MP4 file safely into bytes for browser download."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise ExportError(f"Processed video file not found: '{path}'.")
    if path.stat().st_size == 0:
        raise ExportError(f"Processed video file is empty: '{path}'.")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ExportError(f"Failed to read video file '{path}': {exc}") from exc
