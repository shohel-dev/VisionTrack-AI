"""Centralized configuration and validated settings for VisionTrack AI."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EXPORTS_DIR = BASE_DIR / "exports"
ASSETS_DIR = BASE_DIR / "assets"

APP_NAME = "VisionTrack AI"
APP_SUBTITLE = "Real-time object detection and tracking"
APP_TAGLINE = "Computer vision operations"
APP_VERSION = "1.0.0"

DEFAULT_MODEL_NAME = "yolo11n.pt"
SUPPORTED_MODELS = ("yolo11n.pt", "yolov8n.pt")
SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".wmv")
RESOLUTION_PRESETS = (320, 416, 480, 640, 960)

# Full COCO 80-class vocabulary (class_id -> label)
COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush",
}

COCO_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in COCO_CLASSES.items()}
COCO_NAME_TO_ID["mobile phone"] = 67  # Friendly alias for COCO 'cell phone'

FEATURED_CLASSES: tuple[str, ...] = (
    "person",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "bicycle",
    "dog",
    "cat",
    "chair",
    "bottle",
    "laptop",
    "cell phone",
)

CLASS_DISPLAY_ALIASES: dict[str, str] = {
    "cell phone": "Mobile phone (cell phone)",
}


def format_class_display(label: str) -> str:
    """Return user-friendly label for UI display."""
    return CLASS_DISPLAY_ALIASES.get(label, label.capitalize())


def ensure_directories() -> None:
    """Ensure required runtime directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AppSettings:
    """Validated runtime settings for detection, tracking, and visualization."""

    model_name: str = DEFAULT_MODEL_NAME
    confidence_threshold: float = 0.35
    iou_threshold: float = 0.45
    inference_width: int = 640
    frame_skip: int = 1
    tracker_iou_threshold: float = 0.30
    tracker_max_age: int = 15
    tracker_min_hits: int = 2
    trail_length: int = 20
    class_filter_mode: str = "All Classes"
    selected_classes: list[str] = field(default_factory=list)
    show_boxes: bool = True
    show_labels: bool = True
    show_trails: bool = True
    enable_line_counting: bool = False
    counting_line_position: float = 0.5
    counting_line_orientation: str = "horizontal"
    save_annotated_video: bool = False

    def validate(self) -> None:
        """Validate all configuration values and raise ValueError on invalid input."""
        if self.model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unsupported model '{self.model_name}'. Choose from {SUPPORTED_MODELS}."
            )
        if not (0.05 <= float(self.confidence_threshold) <= 0.95):
            raise ValueError("Confidence threshold must be between 0.05 and 0.95.")
        if not (0.10 <= float(self.iou_threshold) <= 0.95):
            raise ValueError("IoU threshold must be between 0.10 and 0.95.")
        if int(self.inference_width) < 160 or int(self.inference_width) > 1920:
            raise ValueError("Inference width must be between 160 and 1920 pixels.")
        if int(self.frame_skip) < 1 or int(self.frame_skip) > 30:
            raise ValueError("Frame skip must be between 1 and 30.")
        if not (0.05 <= float(self.tracker_iou_threshold) <= 0.90):
            raise ValueError("Tracker IoU threshold must be between 0.05 and 0.90.")
        if int(self.tracker_max_age) < 1 or int(self.tracker_max_age) > 300:
            raise ValueError("Maximum tracking age must be between 1 and 300 frames.")
        if int(self.tracker_min_hits) < 1 or int(self.tracker_min_hits) > 30:
            raise ValueError("Minimum hits must be between 1 and 30.")
        if int(self.trail_length) < 0 or int(self.trail_length) > 120:
            raise ValueError("Trail length must be between 0 and 120.")
        if not (0.05 <= float(self.counting_line_position) <= 0.95):
            raise ValueError("Counting line position must be between 0.05 and 0.95.")
        if self.counting_line_orientation not in ("horizontal", "vertical"):
            raise ValueError("Counting line orientation must be 'horizontal' or 'vertical'.")
        if self.class_filter_mode not in ("All Classes", "Featured Classes", "All 80 COCO Classes"):
            raise ValueError("Invalid class filter mode.")
        for cls_name in self.selected_classes:
            if cls_name.lower() not in COCO_NAME_TO_ID:
                raise ValueError(f"Unknown COCO class filter: '{cls_name}'.")

    def resolved_class_ids(self) -> list[int] | None:
        """Convert selected class names into sorted COCO class IDs, or None for all."""
        if not self.selected_classes:
            return None
        ids = sorted({COCO_NAME_TO_ID[c.lower()] for c in self.selected_classes})
        return ids

    def to_dict(self) -> dict[str, Any]:
        """Serialize settings to dictionary."""
        return asdict(self)
