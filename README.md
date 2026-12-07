<div align="center">
  <img src="assets/logo.svg" alt="VisionTrack AI Logo" width="68" height="68" />
  <h1>VisionTrack AI</h1>
  <p><strong>Real-Time Object Detection &amp; Multi-Object Tracking Platform</strong></p>
  <p>
    An enterprise-styled, CPU-optimized computer vision monitoring application combining
    pretrained <strong>YOLO11n</strong> object detection, a custom <strong>SORT</strong>
    Kalman-filter tracker, interactive analytics, and structured exports for Windows workstations.
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10 | 3.11" />
    <img src="https://img.shields.io/badge/Detection-YOLO11n%20(CPU)-2563EB?style=flat-square" alt="YOLO11n CPU" />
    <img src="https://img.shields.io/badge/Tracking-SORT%20(Kalman%20%2B%20Hungarian)-0F766E?style=flat-square" alt="SORT Tracker" />
    <img src="https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
    <img src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch CPU" />
    <img src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
    <img src="https://img.shields.io/badge/Tests-17%20passed-16A34A?style=flat-square" alt="17 Tests Passed" />
  </p>

  <p>
    <a href="#key-capabilities">Features</a> &nbsp;&bull;&nbsp;
    <a href="#screenshot-gallery">Screenshots</a> &nbsp;&bull;&nbsp;
    <a href="#system-architecture">Architecture</a> &nbsp;&bull;&nbsp;
    <a href="#windows-installation">Installation</a> &nbsp;&bull;&nbsp;
    <a href="#usage-guide">Usage</a> &nbsp;&bull;&nbsp;
    <a href="#exports-and-data-schemas">Exports</a> &nbsp;&bull;&nbsp;
    <a href="#testing">Testing</a>
  </p>
</div>

---

## Project Overview

**VisionTrack AI** is built to run reliable, frame-by-frame object detection and persistent multi-object tracking on standard **Windows 10/11 CPU-only systems** without requiring NVIDIA CUDA or external cloud APIs.

Every metric, track record, timeline chart, and export file is generated strictly from genuine YOLO11n inference and SORT tracking output. The dashboard supports both **Light** (default) and **Dark** themes, putting the live annotated video feed and operational telemetry at the center of the workspace.

---

## Key Capabilities

| Area | Capabilities |
| :--- | :--- |
| **Object Detection** | Pretrained Ultralytics `yolo11n.pt` (with optional `yolov8n.pt`) on CPU; configurable confidence threshold, NMS IoU threshold, inference width (`320`–`960` px), frame skipping, and filtering across all 80 COCO classes. |
| **SORT Multi-Object Tracking** | Custom 7-state constant-velocity Kalman filter, vectorized pairwise IoU matrix, SciPy Hungarian matching (`linear_sum_assignment`), same-class IoU gating, `max_age` track expiration, `min_hits` confirmation, movement trails, and direction-aware virtual line crossing. |
| **Live Monitor** | Monitoring-first workspace (~68% video canvas + ~32% live telemetry rail) supporting DirectShow webcam streaming, uploaded video playback, live FPS/confidence readouts, recent detection events, and a standalone OpenCV desktop window (`Q` / `ESC` stop). |
| **Sequential Video Analysis** | Streams `.mp4`, `.avi`, `.mov`, `.mkv`, and `.wmv` frame-by-frame without loading large files into RAM; validates corrupted/empty inputs and optionally encodes annotated `.mp4` exports. |
| **Analytics & Counting** | Separates frame-level detections from unique tracked IDs; renders interactive theme-aware Plotly charts for activity timelines, class distributions, unique track growth, confidence profiles, and CPU latency. |
| **Export Center** | One-click browser downloads and local `exports/` saves for frame-level detection CSVs, unique track history CSVs, session analytics JSON summaries, and annotated MP4 videos. |

---

## Screenshot Gallery

All screenshots below are captured directly from the running **VisionTrack AI** Streamlit application processing real multi-object video on CPU.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/01_overview_light.png" alt="Overview Light Theme" />
      <br />
      <sub><strong>Overview — Light Theme</strong><br />Session KPI strip, detection activity vs. unique tracks trend, and quick navigation.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/02_overview_dark.png" alt="Overview Dark Theme" />
      <br />
      <sub><strong>Overview — Dark Theme</strong><br />Low-glare monitoring palette with synchronized Plotly styling and telemetry summary.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/03_live_monitor_light.png" alt="Live Monitor Light Theme" />
      <br />
      <sub><strong>Live Monitor — Light Theme</strong><br />Primary detection feed with bounding boxes, SORT IDs, trails, and live right-rail telemetry.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/04_live_monitor_dark.png" alt="Live Monitor Dark Theme" />
      <br />
      <sub><strong>Live Monitor — Dark Theme</strong><br />Camera/video monitoring console with real-time FPS, active tracks, and recent event table.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/05_video_analysis.png" alt="Video Analysis" />
      <br />
      <sub><strong>Video Analysis</strong><br />Sequential file inspection, progress bar, detection preview, and annotated MP4 readiness.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/06_analytics.png" alt="Analytics" />
      <br />
      <sub><strong>Analytics</strong><br />Activity over time, class distribution comparison, unique track growth, confidence, and FPS.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/screenshots/07_track_history.png" alt="Track History" />
      <br />
      <sub><strong>Track History</strong><br />Persistent SORT track ledger with class filters, Track ID search, timestamps, and durations.</sub>
    </td>
    <td width="50%" align="center">
      <img src="assets/screenshots/08_exports.png" alt="Exports" />
      <br />
      <sub><strong>Exports</strong><br />CSV detection records, track history CSV, JSON session summary, and annotated MP4 downloads.</sub>
    </td>
  </tr>
</table>

---

## How Detection & SORT Tracking Work

1. **Frame Preprocessing**: Incoming frames from OpenCV (`VideoCapture`) are downscaled proportionally to the configured `inference_width` (default `640` px) to preserve CPU throughput.
2. **YOLO11n CPU Inference**: `core/detector.py` runs `ultralytics.YOLO` on `device="cpu"` with confidence, NMS IoU, and optional COCO class ID filters, returning structured `Detection` objects clamped to frame boundaries.
3. **Kalman Prediction & Hungarian Association**: `core/tracker.py` maintains a 7-state Kalman filter `[cx, cy, area, aspect_ratio, vx, vy, vs]` per active track, predicts next-frame boxes, gates cross-class pairings, and solves optimal assignment via `scipy.optimize.linear_sum_assignment`.
4. **Track Lifecycle & Line Crossing**: Matched tracks update Kalman state and append centroid trails; unmatched detections initialize new IDs; tracks unseen beyond `max_age` frames expire; optional virtual line crossing checks previous vs. current centroids for directional `in`/`out` tallies.

### Frame Detections vs. Unique Tracked Objects

VisionTrack AI separates frame-level detections from unique tracked entities so objects are never double-counted:

| Metric | Definition | Example (1 Person Visible Across 40 Frames) |
| :--- | :--- | :--- |
| **Frame Detections** | Sum of all bounding boxes detected across every processed frame | `40` frame detections |
| **Unique Tracked Objects** | Count of distinct persistent SORT `Track ID`s observed in the session | `1` unique tracked object |

---

## System Architecture

```mermaid
flowchart LR
    Input["Video File or Webcam"] --> Pre["OpenCV Frame Reader & CPU Resize"]
    Pre --> Det["YOLODetector (YOLO11n CPU)"]
    Det --> Trk["SORTTracker (Kalman + IoU + Hungarian)"]
    Trk --> Draw["Annotation Renderer (Boxes, IDs, Trails, Line)"]
    Trk --> Ana["SessionAnalytics (Detections, Tracks, Timeline)"]
    Draw --> UI["Streamlit UI (Live Monitor & Video Analysis)"]
    Ana --> UI
    Ana --> Exp["ExportManager (CSV, JSON, MP4)"]
```

### Module Breakdown

- `app.py` — Streamlit entrypoint, Light/Dark theme initialization, session-state management, and 8-page router.
- `config.py` — Validated `AppSettings` dataclass, 80-class COCO vocabulary, resolution presets, and paths.
- `core/detector.py` — CPU `YOLODetector`, automatic weight download error handling, and `draw_frame_annotations`.
- `core/tracker.py` — From-scratch `SORTTracker` (`KalmanBoxTracker`, vectorized IoU, Hungarian assignment, virtual line crossing).
- `core/video_processor.py` — Sequential `VideoProcessor`, metadata validation, frame skipping, and MP4 writer (`mp4v` / `avc1` fallback).
- `core/analytics.py` — `SessionAnalytics` managing detection records, unique track summaries, and per-frame telemetry.
- `core/export_manager.py` — Disk-space checked CSV, JSON, and MP4 export helpers.
- `webcam/camera_utils.py` & `webcam/live_camera.py` — DirectShow camera probing, inline frame generator, and standalone OpenCV window runner.
- `components/` — Modular UI views (`theme.py`, `sidebar.py`, `dashboard.py`, `video_viewer.py`, `charts.py`, `pages.py`).

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.10 / 3.11 |
| **Frontend Framework** | Streamlit (`1.35+` / tested on `1.44.1`) |
| **Object Detection** | Ultralytics YOLO11n (`yolo11n.pt`) on PyTorch CPU |
| **Object Tracking** | Custom SORT (NumPy Kalman Filter + SciPy `linear_sum_assignment`) |
| **Computer Vision** | OpenCV (`opencv-python`) |
| **Analytics & Charts** | Pandas, NumPy, Plotly |
| **Testing** | Pytest |

---

## Windows Installation

Run the following commands in **Windows PowerShell** inside the `VisionTrack-AI` directory:

```powershell
git clone https://github.com/shohel-dev/VisionTrack-AI.git
cd VisionTrack-AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

<details>
<summary>PowerShell Execution Policy note (if virtual environment activation is blocked)</summary>

If PowerShell blocks `.\.venv\Scripts\Activate.ps1`, you do not need to change system-wide security policies. Either allow scripts for the current PowerShell process only:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

Or invoke the virtual environment interpreter directly without activating:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

</details>

### Model Weights Download

- On first inference, Ultralytics automatically downloads pretrained **`yolo11n.pt`** weights (~5.4 MB).
- Internet access is required only for that initial download; subsequent runs operate offline using the cached weights.
- If internet access is unavailable during first run, VisionTrack AI displays an explicit error explaining how to connect or place `yolo11n.pt` in the `VisionTrack-AI/` root directory.

---

## Usage Guide

### Quick Start

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Live Monitor & Video Analysis

1. Open **Live Monitor** to stream from a connected webcam (**Start Camera** / **Stop Camera**) or switch to **Video** mode to upload a recording and watch live right-rail telemetry (`Current FPS`, `Objects detected`, `Active tracks`, `Average confidence`, and `Recent detection events`).
2. Open **Video Analysis** for sequential batch inspection of `.mp4`, `.avi`, `.mov`, `.mkv`, or `.wmv` files with **Save annotated MP4 output** enabled.
3. Tune confidence, NMS IoU, CPU inference width, frame skip, COCO class filters, SORT `max_age`/`min_hits`, trails, and virtual line counting in **Detection Lab**.

### Standalone Desktop Webcam Mode (CLI)

Launch a non-blocking OpenCV desktop window directly from PowerShell (or from the **Desktop camera window** expander in **Live Monitor**):

```powershell
.\.venv\Scripts\python.exe -m webcam.live_camera --camera 0 --conf 0.35 --width 640
```

Press **`Q`** or **`ESC`** (or close the window) to stop and release camera resources cleanly.

---

## Exports and Data Schemas

Navigate to **Exports** after running detection or video analysis to download or write files to `exports/`:

| Export | Format | Contents |
| :--- | :--- | :--- |
| **Detection Records** | `visiontrack_detections.csv` | `Frame number`, `Timestamp`, `Tracking ID`, `Object class`, `Confidence`, `X1`, `Y1`, `X2`, `Y2` |
| **Track History** | `visiontrack_tracks.csv` | `Tracking ID`, `Object class`, `First frame`, `Last frame`, `First timestamp`, `Last timestamp`, `Duration (s)`, `Frame appearances`, `Avg confidence`, `Crossed direction` |
| **Analytics Summary** | `visiontrack_analytics.json` | Generation timestamp, session KPIs, per-class counts, line crossings, settings snapshot, and track list |
| **Annotated Video** | `<video_name>_tracked.mp4` | Video rendered with bounding boxes, labels, tracking IDs, and trails (when enabled in **Video Analysis**) |

---

## Testing

Run the automated test suite inside the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The test suite (`tests/`) covers detector configuration, bounding-box clamping, empty/corrupted video validation, SORT ID assignment/persistence/expiration, same-class gating, virtual line crossing, analytics counting separation, and CSV/JSON/MP4 export validation (**17 unit tests passing**).

---

## Known Limitations

- **CPU Throughput**: Real-time FPS depends on host CPU cores and selected `inference_width` (measured ~5–7 FPS at `640` px width on laptop CPU during verification; lower widths such as `320`–`480` px or `frame_skip > 1` increase throughput).
- **Motion-Only Re-Identification**: Standard SORT associates objects by Kalman velocity prediction and bounding-box IoU without deep appearance embeddings; objects occluded longer than `max_age` frames receive a new tracking ID upon re-entry.
- **MP4 Codec Compatibility**: OpenCV encodes exported MP4s using `mp4v` on Windows when `libopenh264` is absent; the files download cleanly and play in desktop players (VLC, Windows Media Player), though some browsers require desktop playback for `mp4v`.
- **Tested Python Versions**: Verified on Windows with Python `3.10.11` (compatible with Python `3.10`–`3.11`).

---

## Project Structure

```text
VisionTrack-AI/
├── .gitignore
├── .streamlit/
│   └── config.toml
├── README.md
├── requirements.txt
├── app.py
├── config.py
├── assets/
│   ├── logo.svg
│   └── screenshots/
├── components/
│   ├── __init__.py
│   ├── charts.py
│   ├── dashboard.py
│   ├── pages.py
│   ├── sidebar.py
│   ├── theme.py
│   └── video_viewer.py
├── core/
│   ├── __init__.py
│   ├── analytics.py
│   ├── detector.py
│   ├── export_manager.py
│   ├── tracker.py
│   └── video_processor.py
├── data/
│   └── .gitkeep
├── exports/
│   └── .gitkeep
├── tests/
│   ├── test_analytics.py
│   ├── test_detector.py
│   ├── test_exports.py
│   └── test_tracker.py
└── webcam/
    ├── __init__.py
    ├── camera_utils.py
    └── live_camera.py
```

---

## Credits & Third-Party Licenses

- **SORT Algorithm**: Inspired by Alex Bewley, Zongyuan Ge, Lionel Ott, Fabio Ramos, and Ben Upcroft, *"Simple Online and Realtime Tracking"* (ICIP 2016); implemented from scratch in `core/tracker.py` using NumPy and SciPy.
- **Ultralytics YOLO**: AGPL-3.0 (used via the official `ultralytics` package for pretrained CPU inference).
- **PyTorch / TorchVision / NumPy / SciPy / Pandas**: BSD-3-Clause.
- **OpenCV / Streamlit**: Apache-2.0.
- **Plotly**: MIT.
