"""Webcam discovery, capability probing, and safe OpenCV opening utilities."""

from __future__ import annotations

import platform
from dataclasses import dataclass

import cv2


class WebcamError(RuntimeError):
    """Raised when a webcam cannot be detected, opened, or read."""


@dataclass(frozen=True)
class CameraDevice:
    """Describes an available webcam device."""

    index: int
    name: str
    backend: str
    width: int
    height: int
    fps: float


def _preferred_backend() -> tuple[int, str]:
    """Use DirectShow on Windows to avoid slow MSMF probing hangs."""
    if platform.system().lower() == "windows":
        return cv2.CAP_DSHOW, "DirectShow"
    return cv2.CAP_ANY, "Default"


def open_camera(
    camera_index: int = 0,
    *,
    width: int = 640,
    height: int = 480,
) -> cv2.VideoCapture:
    """Open a webcam device safely and verify a test frame can be captured."""
    backend_id, backend_name = _preferred_backend()
    cap = cv2.VideoCapture(int(camera_index), backend_id)
    if not cap.isOpened() and backend_id != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(int(camera_index))
        backend_name = "Default"

    if not cap.isOpened():
        cap.release()
        raise WebcamError(
            f"Unable to open camera index {camera_index} ({backend_name}). "
            "Verify the camera is connected, enabled in Windows Privacy settings, "
            "and not currently in use by another application."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, frame = cap.read()
    if not ret or frame is None or frame.size == 0:
        cap.release()
        raise WebcamError(
            f"Camera {camera_index} opened via {backend_name}, but failed to deliver a frame. "
            "It may already be in use by another process or lack camera permission."
        )

    return cap


def detect_available_cameras(max_index: int = 4) -> list[CameraDevice]:
    """Probe camera indices 0..max_index-1 and return accessible devices."""
    devices: list[CameraDevice] = []
    backend_id, backend_name = _preferred_backend()

    for idx in range(max(1, int(max_index))):
        cap = cv2.VideoCapture(idx, backend_id)
        try:
            if not cap.isOpened():
                continue
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                continue
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or frame.shape[1])
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or frame.shape[0])
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if fps <= 0:
                fps = 30.0
            devices.append(
                CameraDevice(
                    index=idx,
                    name=f"Camera {idx}",
                    backend=backend_name,
                    width=w,
                    height=h,
                    fps=round(fps, 1),
                )
            )
        finally:
            cap.release()

    return devices
