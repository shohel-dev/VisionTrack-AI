"""CPU-optimized YOLO object detection engine and frame annotation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

from config import BASE_DIR, COCO_CLASSES, DEFAULT_MODEL_NAME


class ModelLoadError(RuntimeError):
    """Raised when the YOLO detection model cannot be loaded or initialized."""


@dataclass(frozen=True)
class Detection:
    """Single object detection returned by the detector."""

    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    class_id: int
    label: str
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        """Return bounding-box center (cx, cy)."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def area(self) -> float:
        """Return bounding-box area in pixels^2."""
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


# Deterministic high-contrast BGR palette for bounding boxes and trails
_COLOR_PALETTE: tuple[tuple[int, int, int], ...] = (
    (248, 189, 56),   # Sky Cyan
    (241, 102, 99),   # Indigo
    (129, 185, 16),   # Emerald
    (11, 158, 245),   # Amber
    (168, 85, 247),   # Purple
    (94, 63, 244),    # Rose
    (212, 182, 6),    # Teal
    (59, 130, 246),   # Blue
    (22, 115, 249),   # Orange
    (180, 105, 255),  # Pink
)


def get_color_for_id(identifier: int) -> tuple[int, int, int]:
    """Return a consistent BGR color for a track or class ID."""
    return _COLOR_PALETTE[abs(int(identifier)) % len(_COLOR_PALETTE)]


def draw_frame_annotations(
    frame: np.ndarray,
    tracked_objects: Sequence[object],
    *,
    show_boxes: bool = True,
    show_labels: bool = True,
    show_trails: bool = True,
    enable_line_counting: bool = False,
    line_orientation: str = "horizontal",
    line_position: float = 0.5,
    line_counts: dict[str, int] | None = None,
) -> np.ndarray:
    """Draw bounding boxes, IDs, labels, trails, and optional counting line onto a frame copy."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]

    if enable_line_counting:
        if line_orientation == "horizontal":
            y = int(np.clip(line_position, 0.05, 0.95) * height)
            cv2.line(annotated, (0, y), (width, y), (0, 215, 255), 2, cv2.LINE_AA)
            label_pos = (12, max(24, y - 10))
        else:
            x = int(np.clip(line_position, 0.05, 0.95) * width)
            cv2.line(annotated, (x, 0), (x, height), (0, 215, 255), 2, cv2.LINE_AA)
            label_pos = (min(width - 210, x + 10), 28)

        if line_counts is not None:
            line_text = (
                f"Line Crossings | Total: {line_counts.get('total', 0)} "
                f"(In: {line_counts.get('in', 0)}, Out: {line_counts.get('out', 0)})"
            )
            (ltw, lth), lbase = cv2.getTextSize(line_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            lx = min(max(8, label_pos[0]), max(8, width - ltw - 14))
            ly = max(lth + 10, min(label_pos[1], height - 10))
            cv2.rectangle(
                annotated,
                (lx - 6, ly - lth - 6),
                (min(width - 2, lx + ltw + 6), ly + lbase + 4),
                (15, 23, 42),
                -1,
            )
            cv2.putText(
                annotated,
                line_text,
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 215, 255),
                1,
                cv2.LINE_AA,
            )

    for obj in tracked_objects:
        x1, y1, x2, y2 = [int(round(v)) for v in obj.bbox]
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        track_id = getattr(obj, "track_id", None)
        color_key = track_id if track_id is not None else getattr(obj, "class_id", 0)
        color = get_color_for_id(color_key)

        if show_trails and hasattr(obj, "trail") and len(obj.trail) >= 2:
            pts = np.array(obj.trail, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
            cv2.circle(annotated, tuple(obj.trail[-1]), 4, color, -1, cv2.LINE_AA)

        if show_boxes:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

        if show_labels:
            conf_pct = int(round(float(obj.confidence) * 100))
            if track_id is not None:
                text = f"ID {track_id} | {obj.label} {conf_pct}%"
            else:
                text = f"{obj.label} {conf_pct}%"

            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
            box_top = max(th + baseline + 6, y1)
            cv2.rectangle(
                annotated,
                (x1, box_top - th - baseline - 6),
                (min(width - 1, x1 + tw + 10), box_top),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                text,
                (x1 + 5, box_top - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 23, 42),
                1,
                cv2.LINE_AA,
            )

    return annotated


class YOLODetector:
    """Wrapper around Ultralytics YOLO Nano configured for CPU-only inference."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cpu",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        class_ids: Sequence[int] | None = None,
        auto_load: bool = True,
        model_instance: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.class_ids = list(class_ids) if class_ids else None
        self.model = model_instance
        self.class_names: dict[int, str] = dict(COCO_CLASSES)

        if self.model is None and auto_load:
            self.load_model()

    def _resolve_model_source(self) -> str:
        """Resolve local model file inside project directory if already downloaded."""
        local_candidate = BASE_DIR / self.model_name
        if local_candidate.exists():
            return str(local_candidate)
        return self.model_name

    def load_model(self) -> None:
        """Load pretrained YOLO Nano weights onto CPU with clear failure diagnostics."""
        try:
            from ultralytics import YOLO
            import torch

            # Prevent Streamlit's local_sources_watcher from probing torch.classes.__path__._path
            if hasattr(torch, "classes") and hasattr(torch.classes, "__path__"):
                torch.classes.__path__ = []
        except ImportError as exc:
            raise ModelLoadError(
                "Ultralytics package is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        source = self._resolve_model_source()
        try:
            model = YOLO(source)
            # Warm/verify names dictionary if available
            names = getattr(model, "names", None)
            if isinstance(names, dict) and names:
                self.class_names = {int(k): str(v) for k, v in names.items()}
            self.model = model
        except Exception as exc:
            err_msg = str(exc)
            hint = (
                f"Failed to load YOLO model '{self.model_name}'. "
                "If this is the first run, ensure an active internet connection is available "
                "to download pretrained weights automatically, or place valid weights at "
                f"'{BASE_DIR / self.model_name}'. Original error: {err_msg}"
            )
            raise ModelLoadError(hint) from exc

    def update_config(
        self,
        *,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        imgsz: int | None = None,
        class_ids: Sequence[int] | None = None,
        clear_class_filter: bool = False,
    ) -> None:
        """Update runtime inference settings without reloading the model."""
        if conf_threshold is not None:
            self.conf_threshold = float(conf_threshold)
        if iou_threshold is not None:
            self.iou_threshold = float(iou_threshold)
        if imgsz is not None:
            self.imgsz = int(imgsz)
        if clear_class_filter:
            self.class_ids = None
        elif class_ids is not None:
            self.class_ids = list(class_ids) if len(class_ids) > 0 else None

    def detect(
        self,
        frame: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        class_ids: Iterable[int] | None = None,
    ) -> list[Detection]:
        """Run CPU inference on a BGR OpenCV frame and return structured detections."""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            raise ValueError("Input frame must be a non-empty NumPy image array.")

        if self.model is None:
            self.load_model()

        conf_val = float(conf if conf is not None else self.conf_threshold)
        iou_val = float(iou if iou is not None else self.iou_threshold)
        imgsz_val = int(imgsz if imgsz is not None else self.imgsz)
        classes_val = list(class_ids) if class_ids is not None else self.class_ids

        results = self.model.predict(
            source=frame,
            conf=conf_val,
            iou=iou_val,
            imgsz=imgsz_val,
            classes=classes_val,
            device=self.device,
            verbose=False,
        )

        detections: list[Detection] = []
        if not results:
            return detections

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_arr = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
        conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
        cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

        frame_h, frame_w = frame.shape[:2]
        for box, score, cls_idx in zip(xyxy_arr, conf_arr, cls_arr):
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            x1 = max(0.0, min(x1, float(frame_w)))
            y1 = max(0.0, min(y1, float(frame_h)))
            x2 = max(0.0, min(x2, float(frame_w)))
            y2 = max(0.0, min(y2, float(frame_h)))
            if x2 <= x1 or y2 <= y1:
                continue

            cid = int(cls_idx)
            label = self.class_names.get(cid, f"class_{cid}")
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    class_id=cid,
                    label=label,
                    confidence=float(score),
                )
            )

        return detections
