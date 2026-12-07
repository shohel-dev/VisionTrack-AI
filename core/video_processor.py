"""Sequential OpenCV video processing pipeline with YOLO detection and SORT tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from config import AppSettings, EXPORTS_DIR, SUPPORTED_VIDEO_EXTENSIONS, ensure_directories
from core.analytics import SessionAnalytics
from core.detector import YOLODetector, draw_frame_annotations
from core.export_manager import check_disk_space
from core.tracker import SORTTracker, TrackedObject


class VideoProcessingError(RuntimeError):
    """Raised when a video file cannot be opened, decoded, or exported."""


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata extracted from an input video file."""

    path: Path
    filename: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    codec: str
    file_size_mb: float


@dataclass
class FrameResult:
    """Per-frame output emitted during sequential video processing."""

    frame_number: int
    total_frames: int
    timestamp_sec: float
    progress: float
    fps: float
    inference_ms: float
    annotated_frame: np.ndarray
    tracked_objects: list[TrackedObject]
    active_tracks: int
    unique_tracks: int
    total_detections: int
    line_counts: dict[str, int]
    output_video_path: Path | None = None


def _decode_fourcc(fourcc_int: int) -> str:
    if fourcc_int <= 0:
        return "unknown"
    chars = [chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)]
    decoded = "".join(c if 32 <= ord(c) <= 126 else "?" for c in chars).strip()
    return decoded or "unknown"


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Validate and extract metadata from a video file without loading it into RAM."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoProcessingError(f"Video file does not exist: '{path}'.")

    file_size = path.stat().st_size
    if file_size == 0:
        raise VideoProcessingError(f"Video file is empty (0 bytes): '{path.name}'.")

    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise VideoProcessingError(
            f"Unsupported video format '{path.suffix}'. "
            f"Supported formats: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}."
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError(
                f"Failed to open video '{path.name}'. The file may be corrupted or use an unsupported codec."
            )

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc = _decode_fourcc(int(cap.get(cv2.CAP_PROP_FOURCC) or 0))

        # Verify at least one frame can actually be decoded
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            raise VideoProcessingError(
                f"Video '{path.name}' contains no readable frames (corrupted or unsupported codec)."
            )

        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
        if fps <= 0.0 or np.isnan(fps):
            fps = 25.0
        duration_sec = (total_frames / fps) if total_frames > 0 else 0.0

        return VideoMetadata(
            path=path,
            filename=path.name,
            width=width,
            height=height,
            fps=round(fps, 2),
            total_frames=max(0, total_frames),
            duration_sec=round(duration_sec, 2),
            codec=fourcc,
            file_size_mb=round(file_size / (1024 * 1024), 2),
        )
    finally:
        cap.release()


def resize_frame_for_cpu(frame: np.ndarray, target_width: int) -> np.ndarray:
    """Proportionally downscale frame to target_width if wider, preserving aspect ratio."""
    h, w = frame.shape[:2]
    if target_width <= 0 or w <= target_width:
        return frame
    scale = target_width / float(w)
    new_h = max(2, int(round(h * scale)))
    # Ensure even dimensions for MP4 encoder compatibility
    new_w = target_width - (target_width % 2)
    new_h = new_h - (new_h % 2)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _create_video_writer(
    output_path: Path,
    fps: float,
    frame_size: tuple[int, int],
) -> cv2.VideoWriter:
    """Create an OpenCV VideoWriter trying compatible MP4 codecs in order."""
    width, height = frame_size
    even_w = width - (width % 2)
    even_h = height - (height % 2)
    for codec in ("mp4v", "avc1", "H264"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, max(1.0, fps), (even_w, even_h))
        if writer.isOpened():
            return writer
        writer.release()
    raise VideoProcessingError(
        f"Unable to initialize MP4 VideoWriter for '{output_path}'. Check OpenCV codec support."
    )


class VideoProcessor:
    """Processes video files frame-by-frame with YOLO detection, SORT tracking, and analytics."""

    def __init__(
        self,
        detector: YOLODetector,
        tracker: SORTTracker,
        analytics: SessionAnalytics,
        settings: AppSettings,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.analytics = analytics
        self.settings = settings

    def process_video(
        self,
        video_path: str | Path,
        *,
        output_path: Path | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[FrameResult]:
        """Yield FrameResult sequentially while updating analytics and optionally writing MP4."""
        self.settings.validate()
        meta = inspect_video(video_path)

        self.tracker.reset()
        self.tracker.update_config(
            max_age=self.settings.tracker_max_age,
            min_hits=self.settings.tracker_min_hits,
            iou_threshold=self.settings.tracker_iou_threshold,
            trail_length=self.settings.trail_length,
            enable_line_counting=self.settings.enable_line_counting,
            line_orientation=self.settings.counting_line_orientation,
            line_position=self.settings.counting_line_position,
        )
        self.detector.update_config(
            conf_threshold=self.settings.confidence_threshold,
            iou_threshold=self.settings.iou_threshold,
            imgsz=self.settings.inference_width,
            class_ids=self.settings.resolved_class_ids(),
            clear_class_filter=(len(self.settings.selected_classes) == 0),
        )

        self.analytics.reset()
        self.analytics.set_source_info(
            {
                "source_type": "video_file",
                "filename": meta.filename,
                "resolution": f"{meta.width}x{meta.height}",
                "source_fps": meta.fps,
                "total_frames": meta.total_frames,
                "duration_sec": meta.duration_sec,
                "codec": meta.codec,
            }
        )

        cap = cv2.VideoCapture(str(meta.path))
        writer: cv2.VideoWriter | None = None
        saved_path: Path | None = None

        if self.settings.save_annotated_video:
            ensure_directories()
            check_disk_space(EXPORTS_DIR, min_bytes=10 * 1024 * 1024)
            stem = meta.path.stem.replace(" ", "_")
            saved_path = output_path or (EXPORTS_DIR / f"{stem}_tracked.mp4")

        frame_idx = 0
        processed_count = 0
        try:
            if not cap.isOpened():
                raise VideoProcessingError(f"Could not open '{meta.filename}' for reading.")

            while True:
                if should_stop is not None and should_stop():
                    break

                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                frame_idx += 1
                if (frame_idx - 1) % self.settings.frame_skip != 0:
                    continue

                t0 = time.perf_counter()
                resized = resize_frame_for_cpu(frame, self.settings.inference_width)

                inf_t0 = time.perf_counter()
                detections = self.detector.detect(resized)
                inference_ms = (time.perf_counter() - inf_t0) * 1000.0

                tracked = self.tracker.update(detections, frame_shape=resized.shape[:2])
                annotated = draw_frame_annotations(
                    resized,
                    tracked,
                    show_boxes=self.settings.show_boxes,
                    show_labels=self.settings.show_labels,
                    show_trails=self.settings.show_trails,
                    enable_line_counting=self.settings.enable_line_counting,
                    line_orientation=self.settings.counting_line_orientation,
                    line_position=self.settings.counting_line_position,
                    line_counts=self.tracker.line_counts,
                )

                elapsed = max(1e-6, time.perf_counter() - t0)
                inst_fps = 1.0 / elapsed
                timestamp_sec = (frame_idx - 1) / max(1.0, meta.fps)

                if saved_path is not None:
                    if writer is None:
                        h, w = annotated.shape[:2]
                        out_fps = max(1.0, meta.fps / float(self.settings.frame_skip))
                        writer = _create_video_writer(saved_path, out_fps, (w, h))
                    ah, aw = annotated.shape[:2]
                    even_w = aw - (aw % 2)
                    even_h = ah - (ah % 2)
                    frame_to_write = annotated[:even_h, :even_w]
                    writer.write(frame_to_write)

                self.analytics.record_frame(
                    frame_number=frame_idx,
                    timestamp_sec=timestamp_sec,
                    tracked_objects=tracked,
                    fps=inst_fps,
                    inference_ms=inference_ms,
                    line_counts=self.tracker.line_counts,
                )
                processed_count += 1

                progress = (
                    min(1.0, frame_idx / float(meta.total_frames))
                    if meta.total_frames > 0
                    else 0.0
                )

                yield FrameResult(
                    frame_number=frame_idx,
                    total_frames=meta.total_frames,
                    timestamp_sec=timestamp_sec,
                    progress=progress,
                    fps=inst_fps,
                    inference_ms=inference_ms,
                    annotated_frame=annotated,
                    tracked_objects=tracked,
                    active_tracks=len(tracked),
                    unique_tracks=len(self.analytics.unique_tracks),
                    total_detections=len(self.analytics.records),
                    line_counts=dict(self.tracker.line_counts),
                    output_video_path=saved_path,
                )

            if processed_count == 0 and (should_stop is None or not should_stop()):
                raise VideoProcessingError(
                    f"No frames could be processed from '{meta.filename}'."
                )
        finally:
            cap.release()
            if writer is not None:
                writer.release()
