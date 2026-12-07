"""Live webcam object detection and SORT tracking runner.

Supports two execution modes:
1. Standalone OpenCV window subprocess (`python -m webcam.live_camera ...`) with
   keyboard stop (`q` or `ESC`) and non-blocking stop-file signaling for Streamlit.
2. Generator-based inline frame streaming for embedded Streamlit UI preview.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

# Ensure project root is importable when invoked as `python -m webcam.live_camera`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from config import AppSettings, COCO_NAME_TO_ID, DEFAULT_MODEL_NAME
from core.analytics import SessionAnalytics
from core.detector import YOLODetector, draw_frame_annotations
from core.tracker import SORTTracker, TrackedObject
from core.video_processor import resize_frame_for_cpu
from webcam.camera_utils import open_camera


@dataclass
class LiveFrameUpdate:
    """Single live webcam frame result."""

    frame_number: int
    fps: float
    inference_ms: float
    annotated_frame: np.ndarray
    tracked_objects: list[TrackedObject]
    active_tracks: int
    unique_tracks: int
    total_detections: int
    line_counts: dict[str, int]


def stream_webcam_frames(
    camera_index: int,
    detector: YOLODetector,
    tracker: SORTTracker,
    analytics: SessionAnalytics,
    settings: AppSettings,
    *,
    should_stop: Callable[[], bool] | None = None,
    max_frames: int | None = None,
) -> Iterator[LiveFrameUpdate]:
    """Capture live webcam frames, run detection + SORT tracking, and yield updates."""
    settings.validate()
    tracker.reset()
    tracker.update_config(
        max_age=settings.tracker_max_age,
        min_hits=settings.tracker_min_hits,
        iou_threshold=settings.tracker_iou_threshold,
        trail_length=settings.trail_length,
        enable_line_counting=settings.enable_line_counting,
        line_orientation=settings.counting_line_orientation,
        line_position=settings.counting_line_position,
    )
    detector.update_config(
        conf_threshold=settings.confidence_threshold,
        iou_threshold=settings.iou_threshold,
        imgsz=settings.inference_width,
        class_ids=settings.resolved_class_ids(),
        clear_class_filter=(len(settings.selected_classes) == 0),
    )

    cap = open_camera(camera_index, width=settings.inference_width, height=480)
    analytics.reset()
    analytics.set_source_info(
        {
            "source_type": "live_webcam",
            "camera_index": camera_index,
            "resolution": f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}",
        }
    )

    start_time = time.perf_counter()
    frame_idx = 0
    try:
        while True:
            if should_stop is not None and should_stop():
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_idx += 1
            if (frame_idx - 1) % settings.frame_skip != 0:
                continue

            loop_t0 = time.perf_counter()
            resized = resize_frame_for_cpu(frame, settings.inference_width)

            inf_t0 = time.perf_counter()
            detections = detector.detect(resized)
            inference_ms = (time.perf_counter() - inf_t0) * 1000.0

            tracked = tracker.update(detections, frame_shape=resized.shape[:2])
            annotated = draw_frame_annotations(
                resized,
                tracked,
                show_boxes=settings.show_boxes,
                show_labels=settings.show_labels,
                show_trails=settings.show_trails,
                enable_line_counting=settings.enable_line_counting,
                line_orientation=settings.counting_line_orientation,
                line_position=settings.counting_line_position,
                line_counts=tracker.line_counts,
            )

            loop_elapsed = max(1e-6, time.perf_counter() - loop_t0)
            fps = 1.0 / loop_elapsed
            timestamp_sec = time.perf_counter() - start_time

            analytics.record_frame(
                frame_number=frame_idx,
                timestamp_sec=timestamp_sec,
                tracked_objects=tracked,
                fps=fps,
                inference_ms=inference_ms,
                line_counts=tracker.line_counts,
            )

            yield LiveFrameUpdate(
                frame_number=frame_idx,
                fps=fps,
                inference_ms=inference_ms,
                annotated_frame=annotated,
                tracked_objects=tracked,
                active_tracks=len(tracked),
                unique_tracks=len(analytics.unique_tracks),
                total_detections=len(analytics.records),
                line_counts=dict(tracker.line_counts),
            )
    finally:
        cap.release()


def run_standalone_webcam(
    *,
    camera_index: int = 0,
    settings: AppSettings | None = None,
    stop_file: Path | None = None,
    session_out: Path | None = None,
    headless: bool = False,
    max_frames: int | None = None,
) -> dict:
    """Launch OpenCV webcam window with HUD, keyboard stop ('q'/ESC), and JSON summary export."""
    cfg = settings or AppSettings()
    detector = YOLODetector(
        model_name=cfg.model_name,
        device="cpu",
        conf_threshold=cfg.confidence_threshold,
        iou_threshold=cfg.iou_threshold,
        imgsz=cfg.inference_width,
        class_ids=cfg.resolved_class_ids(),
    )
    tracker = SORTTracker()
    analytics = SessionAnalytics()

    window_name = "VisionTrack AI - Live Camera (Press Q or ESC to Stop)"

    def _stop_check() -> bool:
        return stop_file is not None and stop_file.exists()

    try:
        for update in stream_webcam_frames(
            camera_index,
            detector,
            tracker,
            analytics,
            cfg,
            should_stop=_stop_check,
            max_frames=max_frames,
        ):
            frame = update.annotated_frame.copy()
            hud = (
                f"FPS: {update.fps:.1f} | Active: {update.active_tracks} "
                f"| Unique IDs: {update.unique_tracks} | Press Q / ESC to stop"
            )
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (15, 23, 42), -1)
            cv2.putText(
                frame,
                hud,
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (56, 189, 248),
                1,
                cv2.LINE_AA,
            )

            if not headless:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if not headless:
            cv2.destroyAllWindows()

    summary = analytics.get_summary()
    if session_out is not None:
        session_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": summary,
            "records": [r.to_dict() for r in analytics.records],
            "frame_stats": analytics.frame_stats,
        }
        session_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisionTrack AI Live Webcam Runner")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_NAME, help="YOLO model weights")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--width", type=int, default=640, help="Inference frame width")
    parser.add_argument("--skip", type=int, default=1, help="Frame skip interval")
    parser.add_argument("--max-age", type=int, default=15, help="Tracker max missed frames")
    parser.add_argument("--tracker-iou", type=float, default=0.30, help="Tracker IoU threshold")
    parser.add_argument("--classes", type=str, default="", help="Comma-separated COCO class names")
    parser.add_argument("--stop-file", type=str, default="", help="Path to stop signal file")
    parser.add_argument("--session-out", type=str, default="", help="Path to output session JSON")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional frame limit (0 = unlimited)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    selected = [c.strip() for c in args.classes.split(",") if c.strip() and c.strip().lower() in COCO_NAME_TO_ID]
    cfg = AppSettings(
        model_name=args.model,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        inference_width=args.width,
        frame_skip=args.skip,
        tracker_max_age=args.max_age,
        tracker_iou_threshold=args.tracker_iou,
        selected_classes=selected,
    )
    stop_path = Path(args.stop_file) if args.stop_file else None
    out_path = Path(args.session_out) if args.session_out else None
    limit = args.max_frames if args.max_frames > 0 else None
    run_standalone_webcam(
        camera_index=args.camera,
        settings=cfg,
        stop_file=stop_path,
        session_out=out_path,
        headless=args.headless,
        max_frames=limit,
    )
