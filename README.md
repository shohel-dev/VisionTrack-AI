# VisionTrack AI — Real-Time Object Detection & Tracking Platform

> **Computer Vision Operations Console**

**VisionTrack AI** is a modular, CPU-optimized computer vision platform built for Windows 10/11 without requiring an NVIDIA GPU or CUDA. It performs real-time object detection using **Ultralytics YOLO11 Nano (`yolo11n.pt`)**, assigns persistent multi-object tracking IDs with a custom **SORT (Simple Online and Realtime Tracking)** engine (Kalman filter + IoU + Hungarian matching), computes genuine session analytics, and supports CSV, JSON, and annotated MP4 exports.

---

## 1. Main Features

- **CPU-Optimized Object Detection**: Pretrained Ultralytics YOLO11n inference on CPU (`device="cpu"`) with configurable confidence threshold, NMS IoU threshold, input resolution (`320`–`960` px), frame skipping, and COCO class filtering (all 80 classes or featured classes).
- **Genuine Multi-Object Tracking (SORT)**: 7-state constant-velocity Kalman filter + vectorized IoU association + SciPy Hungarian matching (`linear_sum_assignment`), persistent tracking IDs, missed-frame expiration (`max_age`), movement trails, and optional direction-aware virtual line crossing.
- **Sequential Video Processing**: Supports `.mp4`, `.avi`, `.mov`, `.mkv`, and `.wmv` files without loading entire videos into RAM, displaying live progress, current frame, measured FPS, inference latency, and resource cleanup.
- **Live Webcam Mode**: Hardware discovery via DirectShow (`CAP_DSHOW`), selectable camera devices, non-blocking standalone OpenCV window (`Q` / `ESC` keyboard stop) with session import, plus embedded Streamlit preview.
- **Real-Time Analytics Dashboard**: Interactive Plotly visualizations driven strictly by actual session data — class distribution, frame detections vs. unique tracked IDs, confidence histogram, detections over time, cumulative unique IDs, and FPS/latency telemetry.
- **Export Center**: Download frame-level detections CSV, unique track summaries CSV, full analytics JSON, and annotated MP4 videos.

---

## 2. Counting Metrics: Frame Detections vs. Unique Tracked Objects

VisionTrack AI strictly separates two complementary metrics so objects are never double-counted:

- **Frame Detections**: Total bounding boxes detected across all processed frames (e.g., 1 person visible across 30 frames = 30 frame detections).
- **Unique Tracked Objects**: Count of distinct persistent SORT `Tracking ID`s assigned during the session (e.g., 1 person tracked across 30 frames = 1 unique tracked object).

---

## 3. Screenshots

### Overview (Light & Dark Themes)
![VisionTrack AI Overview Light](assets/screenshots/01_overview_light.png)
![VisionTrack AI Overview Dark](assets/screenshots/02_overview_dark.png)

### Live Monitor (Light & Dark Themes)
![VisionTrack AI Live Monitor Light](assets/screenshots/03_live_monitor_light.png)
![VisionTrack AI Live Monitor Dark](assets/screenshots/04_live_monitor_dark.png)

### Video Analysis
![VisionTrack AI Video Analysis](assets/screenshots/05_video_analysis.png)

### Analytics
![VisionTrack AI Analytics](assets/screenshots/06_analytics.png)

### Track History
![VisionTrack AI Track History](assets/screenshots/07_track_history.png)

### Exports
![VisionTrack AI Exports](assets/screenshots/08_exports.png)

---

## 4. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.10 / 3.11 |
| **Frontend Dashboard** | Streamlit |
| **Object Detection** | Ultralytics YOLO11n (`yolo11n.pt`) on PyTorch CPU |
| **Object Tracking** | Custom SORT (NumPy Kalman Filter + SciPy Hungarian Matching) |
| **Computer Vision & Video** | OpenCV (`opencv-python`) |
| **Analytics & Visualization** | Pandas, NumPy, Plotly |
| **Testing** | Pytest |

---

## 5. Architecture Overview

- `app.py` — Streamlit entrypoint, Light/Dark theme initialization, session state lifecycle, and 8-page router.
- `config.py` — Validated `AppSettings`, COCO class mappings, featured classes, and directory constants.
- `core/detector.py` — CPU YOLO11n loader, inference wrapper, graceful weight/network error handling, and shared annotation renderer.
- `core/tracker.py` — 7D Kalman filter (`KalmanBoxTracker`), IoU matrix, Hungarian matching (`SORTTracker`), trail history, and direction-aware line crossing.
- `core/video_processor.py` — Sequential OpenCV video reader/writer, metadata validation, CPU resizing, frame skipping, and safe resource cleanup.
- `core/analytics.py` — `SessionAnalytics` separating frame-level detection records from unique track registries.
- `core/export_manager.py` — Disk-space checked CSV, JSON, and MP4 export helpers.
- `webcam/camera_utils.py` & `webcam/live_camera.py` — Camera probing, standalone non-blocking OpenCV webcam runner, and frame generator.
- `components/` — Modular Streamlit views (`theme.py`, `sidebar.py`, `dashboard.py`, `video_viewer.py`, `charts.py`, `pages.py`).

---

## 6. Windows Installation Instructions (PowerShell)

Open Windows PowerShell inside the `VisionTrack-AI` directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### PowerShell Execution Policy Note

If PowerShell blocks `.\.venv\Scripts\Activate.ps1` with *"running scripts is disabled on this system"*, you do **not** need to weaken system-wide security settings. Either:

1. Allow scripts only for the current PowerShell session:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
   .\.venv\Scripts\Activate.ps1
   ```
2. Or invoke the virtual environment Python directly without activating:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

---

## 7. Model Download Information

- On first inference, Ultralytics automatically downloads lightweight pretrained **`yolo11n.pt`** weights (~5.5 MB).
- An active internet connection is required only on the first run; once cached locally, inference works offline.
- If internet access is unavailable during first run, VisionTrack AI displays a clear error message explaining how to connect or place `yolo11n.pt` in `VisionTrack-AI/`.

---

## 8. Launching the Application

### Main Web Dashboard
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```
Then open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Video Processing Instructions
1. Navigate to **Video Analysis** (or **Live Monitor** in Video mode) in the sidebar.
2. Upload an `.mp4`, `.avi`, `.mov`, `.mkv`, or `.wmv` file.
3. Configure Confidence, IoU, Inference Width, Frame Skip, and Class Filters in **Detection Lab** or **Live Monitor**.
4. Optionally enable **Save annotated MP4 output**.
5. Click **Start Processing** (use **Stop Processing** anytime to halt safely).

### Live Webcam Instructions
- **Inside the Dashboard**: Navigate to **Live Monitor** (Camera mode), choose your camera, and click **Start Camera** for inline monitoring, or expand **Desktop camera window (keyboard Q / ESC)** and click **Launch Window** / **Stop Window**.
- **Direct CLI Launch**:
  ```powershell
  .\.venv\Scripts\python.exe -m webcam.live_camera --camera 0 --conf 0.35 --width 640
  ```

### Export Instructions
Navigate to **Exports** after processing a video or camera session to download or save to `exports/`:
- `visiontrack_detections.csv` (`Frame number`, `Timestamp`, `Tracking ID`, `Object class`, `Confidence`, `X1`, `Y1`, `X2`, `Y2`)
- `visiontrack_tracks.csv` (unique track IDs & durations)
- `visiontrack_analytics.json` (session summary & configuration)
- `<video_name>_tracked.mp4` (when **Save annotated MP4 output** was enabled)

---

## 9. Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 10. Known Limitations

- **CPU Throughput**: Processing FPS depends on host CPU cores and selected `Inference Width` (`320`–`640` px recommended on laptops without a GPU).
- **Appearance Re-Identification**: Standard SORT associates objects by Kalman motion prediction and bounding-box IoU; objects occluded longer than `max_age` frames or re-entering far from their predicted path receive a new tracking ID.
- **MP4 Browser Inline Codec**: OpenCV writes `.mp4` using `avc1`/`H264` when supported by the host or falls back to `mp4v`, which downloads cleanly and plays in standard media players (VLC, Windows Media Player).
- **Python Version**: Tested on Windows with Python 3.10.11 (compatible with Python 3.10–3.11).

---

## 11. Project Folder Structure

```text
VisionTrack-AI/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── core/
│   ├── __init__.py
│   ├── detector.py
│   ├── tracker.py
│   ├── video_processor.py
│   ├── analytics.py
│   └── export_manager.py
├── components/
│   ├── __init__.py
│   ├── theme.py
│   ├── sidebar.py
│   ├── dashboard.py
│   ├── video_viewer.py
│   ├── charts.py
│   └── pages.py
├── webcam/
│   ├── __init__.py
│   ├── camera_utils.py
│   └── live_camera.py
├── assets/
│   ├── logo.svg
│   └── screenshots/
├── data/
│   └── .gitkeep
├── exports/
│   └── .gitkeep
└── tests/
    ├── test_detector.py
    ├── test_tracker.py
    ├── test_analytics.py
    └── test_exports.py
```

---

## 12. License & Third-Party Attribution

- **SORT Algorithm**: Inspired by Alex Bewley et al., *"Simple Online and Realtime Tracking"* (ICIP 2016); implemented cleanly from scratch in `core/tracker.py` using NumPy and SciPy.
- **Ultralytics YOLO**: Licensed under AGPL-3.0 (used strictly via official `ultralytics` Python package for pretrained CPU inference).
- **PyTorch / TorchVision / NumPy / SciPy / Pandas**: BSD-3-Clause.
- **OpenCV / Streamlit**: Apache-2.0.
- **Plotly**: MIT.
