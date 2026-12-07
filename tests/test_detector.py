"""Unit tests for YOLODetector configuration, output parsing, and error handling."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from config import AppSettings
from core.detector import Detection, ModelLoadError, YOLODetector, draw_frame_annotations
from core.tracker import TrackedObject


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = arr

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls) -> None:
        self.xyxy = _FakeTensor(np.array(xyxy, dtype=np.float32))
        self.conf = _FakeTensor(np.array(conf, dtype=np.float32))
        self.cls = _FakeTensor(np.array(cls, dtype=np.float32))

    def __len__(self) -> int:
        return len(self.conf._arr)


class _MockYOLOModel:
    def __init__(self, boxes=None) -> None:
        self.names = {0: "person", 2: "car", 67: "cell phone"}
        self._boxes = boxes
        self.last_kwargs = None

    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        if self._boxes is None:
            return [SimpleNamespace(boxes=_FakeBoxes([], [], []))]
        return [SimpleNamespace(boxes=self._boxes)]


def test_detector_configuration_and_output_format() -> None:
    boxes = _FakeBoxes(
        xyxy=[[10.0, 20.0, 110.0, 220.0], [300.0, 50.0, 500.0, 180.0]],
        conf=[0.88, 0.64],
        cls=[0, 2],
    )
    mock_model = _MockYOLOModel(boxes=boxes)
    detector = YOLODetector(
        model_name="yolo11n.pt",
        device="cpu",
        conf_threshold=0.40,
        iou_threshold=0.50,
        imgsz=480,
        class_ids=[0, 2],
        model_instance=mock_model,
    )

    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert mock_model.last_kwargs["device"] == "cpu"
    assert mock_model.last_kwargs["conf"] == 0.40
    assert mock_model.last_kwargs["iou"] == 0.50
    assert mock_model.last_kwargs["imgsz"] == 480
    assert mock_model.last_kwargs["classes"] == [0, 2]

    assert len(detections) == 2
    assert isinstance(detections[0], Detection)
    assert detections[0].label == "person"
    assert detections[0].confidence == pytest.approx(0.88, rel=1e-4)
    assert detections[1].label == "car"
    assert detections[0].bbox == (10.0, 20.0, 110.0, 220.0)


def test_detector_clamps_out_of_bounds_boxes() -> None:
    boxes = _FakeBoxes(
        xyxy=[[-15.0, -5.0, 700.0, 400.0]],
        conf=[0.75],
        cls=[0],
    )
    detector = YOLODetector(model_instance=_MockYOLOModel(boxes=boxes))
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)

    assert len(detections) == 1
    x1, y1, x2, y2 = detections[0].bbox
    assert x1 >= 0.0 and y1 >= 0.0
    assert x2 <= 640.0 and y2 <= 360.0


def test_detector_rejects_empty_frame() -> None:
    detector = YOLODetector(model_instance=_MockYOLOModel())
    with pytest.raises(ValueError):
        detector.detect(np.array([], dtype=np.uint8))


def test_detector_missing_weights_error(monkeypatch) -> None:
    import ultralytics

    def _boom(*args, **kwargs):
        raise OSError("Network unreachable")

    monkeypatch.setattr(ultralytics, "YOLO", _boom)
    with pytest.raises(ModelLoadError) as exc_info:
        YOLODetector(model_name="yolo11n.pt", auto_load=True)
    assert "yolo11n.pt" in str(exc_info.value)


def test_draw_frame_annotations_returns_annotated_image() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    obj = TrackedObject(
        track_id=3,
        bbox=(20.0, 30.0, 120.0, 160.0),
        class_id=0,
        label="person",
        confidence=0.91,
        center=(70.0, 95.0),
        trail=[(50, 95), (60, 95), (70, 95)],
    )
    out = draw_frame_annotations(
        frame,
        [obj],
        show_boxes=True,
        show_labels=True,
        show_trails=True,
        enable_line_counting=True,
        line_counts={"in": 1, "out": 0, "total": 1},
    )
    assert out.shape == frame.shape
    assert np.any(out > 0)


def test_settings_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        AppSettings(confidence_threshold=1.5).validate()
    with pytest.raises(ValueError):
        AppSettings(selected_classes=["unicorn"]).validate()
    with pytest.raises(ValueError):
        AppSettings(frame_skip=0).validate()
