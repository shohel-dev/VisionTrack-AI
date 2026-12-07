"""Live Monitor, Video Analysis, Detection Lab, and Track History workspaces."""

from __future__ import annotations

import html
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from components.theme import (
    get_active_theme,
    render_data_table,
    render_empty_state,
    render_metric_card,
    render_page_header,
)
from config import (
    AppSettings,
    BASE_DIR,
    COCO_CLASSES,
    COCO_NAME_TO_ID,
    DATA_DIR,
    FEATURED_CLASSES,
    RESOLUTION_PRESETS,
    SUPPORTED_MODELS,
    SUPPORTED_VIDEO_EXTENSIONS,
    ensure_directories,
    format_class_display,
)
from core.analytics import DetectionRecord, SessionAnalytics
from core.detector import ModelLoadError, YOLODetector
from core.tracker import SORTTracker
from core.video_processor import VideoProcessingError, VideoProcessor, inspect_video
from webcam.camera_utils import WebcamError, detect_available_cameras
from webcam.live_camera import stream_webcam_frames


def get_or_init_detector(settings: AppSettings) -> YOLODetector:
    """Lazily initialize and reuse a single YOLODetector on CPU inside session_state."""
    detector: YOLODetector | None = st.session_state.get("detector")
    if detector is None or detector.model_name != settings.model_name:
        with st.spinner(f"Loading {settings.model_name} on CPU..."):
            detector = YOLODetector(
                model_name=settings.model_name,
                device="cpu",
                conf_threshold=settings.confidence_threshold,
                iou_threshold=settings.iou_threshold,
                imgsz=settings.inference_width,
                class_ids=settings.resolved_class_ids(),
                auto_load=True,
            )
        st.session_state["detector"] = detector
        st.session_state["detector_loaded"] = True
    return detector


def _save_uploaded_video(uploaded_file) -> Path:
    """Persist an uploaded Streamlit video to data/ using streaming chunks."""
    ensure_directories()
    safe_name = Path(uploaded_file.name).name.replace(" ", "_")
    dest_path = DATA_DIR / f"input_{safe_name}"
    signature = (uploaded_file.name, uploaded_file.size)

    if st.session_state.get("uploaded_signature") != signature or not dest_path.exists():
        uploaded_file.seek(0)
        with open(dest_path, "wb") as f:
            while True:
                chunk = uploaded_file.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        st.session_state["uploaded_signature"] = signature
        st.session_state["uploaded_video_path"] = str(dest_path)
        st.session_state["last_frame_rgb"] = None
        st.session_state["exported_video_path"] = None
        st.session_state["last_status_msg"] = None
    return Path(st.session_state["uploaded_video_path"])


def _resolve_loaded_video(uploaded_file) -> Path | None:
    """Return path from newly uploaded file or previously loaded session video."""
    if uploaded_file is not None:
        return _save_uploaded_video(uploaded_file)
    stored = st.session_state.get("uploaded_video_path")
    if stored and Path(stored).exists():
        return Path(stored)
    return None


def _clear_loaded_video() -> None:
    st.session_state["uploaded_video_path"] = None
    st.session_state["uploaded_signature"] = None
    st.session_state["last_frame_rgb"] = None
    st.session_state["exported_video_path"] = None
    st.session_state["last_status_msg"] = None


def _recent_events_dataframe(analytics: SessionAnalytics, limit: int = 10) -> pd.DataFrame:
    """Build a compact DataFrame of the most recent detection events."""
    cols = ["Track ID", "Class", "Confidence", "Frame"]
    if not analytics.records:
        return pd.DataFrame(columns=cols)
    recent = list(reversed(analytics.records[-limit:]))
    return pd.DataFrame(
        [
            {
                "Track ID": r.track_id,
                "Class": r.object_class,
                "Confidence": f"{r.confidence * 100:.0f}%",
                "Frame": r.frame_number,
            }
            for r in recent
        ],
        columns=cols,
    )


def _render_telemetry_rail_cards(
    fps_val: str,
    det_val: str,
    trk_val: str,
    conf_val: str,
) -> tuple[str, str, str, str]:
    """Return HTML strings for the 4 right-panel monitoring metrics."""
    return (
        render_metric_card("Current FPS", fps_val, "Live processing rate", highlight=True),
        render_metric_card("Objects detected", det_val, "Current frame / total"),
        render_metric_card("Active tracks", trk_val, "Tracked IDs in frame"),
        render_metric_card("Average confidence", conf_val, "Session detection score"),
    )


def _import_standalone_session(session_json_path: Path, analytics: SessionAnalytics) -> bool:
    """Import analytics recorded by the standalone OpenCV webcam subprocess."""
    if not session_json_path.exists():
        return False
    try:
        payload = json.loads(session_json_path.read_text(encoding="utf-8"))
        analytics.reset()
        summary = payload.get("summary", {})
        analytics.set_source_info(summary.get("source_info", {"source_type": "live_webcam"}))
        analytics.line_counts = summary.get("line_counts", {"in": 0, "out": 0, "total": 0})

        for row in payload.get("records", []):
            obj_cls = str(row["Object class"])
            rec = DetectionRecord(
                frame_number=int(row["Frame number"]),
                timestamp_sec=float(row["Timestamp"]),
                track_id=int(row["Tracking ID"]),
                class_id=COCO_NAME_TO_ID.get(obj_cls.lower(), 0),
                object_class=obj_cls,
                confidence=float(row["Confidence"]),
                x1=float(row["X1"]),
                y1=float(row["Y1"]),
                x2=float(row["X2"]),
                y2=float(row["Y2"]),
            )
            analytics.records.append(rec)
            analytics.class_frame_counts[rec.object_class] += 1
            meta = analytics.unique_tracks.get(rec.track_id)
            if meta is None:
                analytics.unique_tracks[rec.track_id] = {
                    "Tracking ID": rec.track_id,
                    "Object class": rec.object_class,
                    "First frame": rec.frame_number,
                    "Last frame": rec.frame_number,
                    "First timestamp": rec.timestamp_sec,
                    "Last timestamp": rec.timestamp_sec,
                    "Frame appearances": 1,
                    "Confidences": [rec.confidence],
                    "Crossed direction": None,
                }
            else:
                meta["Last frame"] = rec.frame_number
                meta["Last timestamp"] = rec.timestamp_sec
                meta["Frame appearances"] += 1
                meta["Confidences"].append(rec.confidence)

        analytics.frame_stats = list(payload.get("frame_stats", []))
        if analytics.frame_stats:
            analytics.last_active_tracks = int(analytics.frame_stats[-1].get("Active Tracks", 0))
        return True
    except Exception:
        return False


def _run_video_pipeline(
    video_path: Path,
    settings: AppSettings,
    analytics: SessionAnalytics,
    tracker: SORTTracker,
    *,
    frame_box=None,
    progress_bar=None,
    status_box=None,
    telemetry_slots: tuple | None = None,
) -> None:
    """Execute sequential video detection and tracking without duplicate loops."""
    try:
        settings.validate()
        detector = get_or_init_detector(settings)
    except (ValueError, ModelLoadError) as exc:
        st.error(str(exc))
        return

    processor = VideoProcessor(
        detector=detector,
        tracker=tracker,
        analytics=analytics,
        settings=settings,
    )

    st.session_state["stop_requested"] = False
    st.session_state["is_processing"] = True
    st.session_state["exported_video_path"] = None
    st.session_state["last_status_msg"] = None

    status_ph = status_box or st.empty()
    progress_ph = progress_bar or st.progress(0.0, text="Initializing video pipeline")
    frame_ph = frame_box or st.empty()

    try:
        status_ph.info("Processing video sequentially on CPU")
        for result in processor.process_video(
            video_path,
            should_stop=lambda: bool(st.session_state.get("stop_requested", False)),
        ):
            rgb_frame = cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB)
            st.session_state["last_frame_rgb"] = rgb_frame
            if result.output_video_path is not None:
                st.session_state["exported_video_path"] = str(result.output_video_path)

            total_lbl = str(result.total_frames) if result.total_frames > 0 else "?"
            progress_ph.progress(
                result.progress,
                text=f"Frame {result.frame_number} / {total_lbl} ({result.progress * 100:.1f}%)",
            )

            frame_ph.image(rgb_frame, channels="RGB", use_container_width=True)

            if telemetry_slots is not None:
                fps_ph, det_ph, trk_ph, conf_ph, events_ph = telemetry_slots
                summary = analytics.get_summary()
                avg_conf = (
                    f"{summary['avg_confidence'] * 100:.1f}%"
                    if summary["total_detections"] > 0
                    else "0.0%"
                )
                c_fps, c_det, c_trk, c_conf = _render_telemetry_rail_cards(
                    f"{result.fps:.1f}",
                    f"{len(result.tracked_objects)} / {result.total_detections}",
                    f"{result.active_tracks}",
                    avg_conf,
                )
                fps_ph.markdown(c_fps, unsafe_allow_html=True)
                det_ph.markdown(c_det, unsafe_allow_html=True)
                trk_ph.markdown(c_trk, unsafe_allow_html=True)
                conf_ph.markdown(c_conf, unsafe_allow_html=True)
                events_ph.markdown(
                    render_data_table(_recent_events_dataframe(analytics), max_rows=10),
                    unsafe_allow_html=True,
                )

        summary = analytics.get_summary()
        if summary["total_detections"] == 0:
            st.session_state["last_status_msg"] = (
                "warning",
                f"Processed {summary['total_processed_frames']} frames with 0 detections matching active filters",
            )
        else:
            st.session_state["last_status_msg"] = (
                "success",
                f"Completed {summary['total_processed_frames']} frames · "
                f"{summary['total_detections']} detections · "
                f"{summary['unique_tracked_objects']} unique tracks · "
                f"{summary['avg_fps']:.2f} avg FPS",
            )
        st.session_state["is_processing"] = False
        st.session_state["stop_requested"] = False
        st.rerun()
    except VideoProcessingError as exc:
        status_ph.error(f"Video processing error: {exc}")
    except ModelLoadError as exc:
        status_ph.error(f"Model error: {exc}")
    except Exception as exc:
        status_ph.error(f"Unexpected processing error: {exc}")
    finally:
        st.session_state["is_processing"] = False
        st.session_state["stop_requested"] = False


def render_live_monitor_page(
    settings: AppSettings,
    analytics: SessionAnalytics,
    tracker: SORTTracker,
) -> None:
    """Render the monitoring-first Live Monitor workspace (main feed + right telemetry rail)."""
    tokens = get_active_theme()
    summary = analytics.get_summary()
    proc: subprocess.Popen | None = st.session_state.get("cam_subprocess")
    window_running = proc is not None and proc.poll() is None

    if window_running:
        status_label, status_tone = "Desktop window active", "success"
    elif analytics.has_data:
        status_label, status_tone = f"{summary['unique_tracked_objects']} tracks in session", "success"
    else:
        status_label, status_tone = "Standby", "neutral"

    render_page_header(
        "Live Monitor",
        "Primary computer vision feed with real-time YOLO11n detection, SORT tracking IDs, and live telemetry",
        status_label=status_label,
        status_tone=status_tone,
    )

    # Monitoring-first 2-column split: ~68% live feed canvas, ~32% live telemetry rail
    col_feed, col_rail = st.columns([2.15, 1.0], gap="large")

    with col_rail:
        st.markdown('<div class="vt-section-title">Live telemetry</div>', unsafe_allow_html=True)
        r_top = st.columns(2)
        fps_ph = r_top[0].empty()
        det_ph = r_top[1].empty()
        r_bot = st.columns(2)
        trk_ph = r_bot[0].empty()
        conf_ph = r_bot[1].empty()

        avg_fps_str = f"{summary['avg_fps']:.1f}" if summary["avg_fps"] > 0 else "0.0"
        det_str = f"{summary['total_detections']:,}" if analytics.has_data else "0"
        trk_str = f"{summary['current_active_tracks']}" if analytics.has_data else "0"
        conf_str = (
            f"{summary['avg_confidence'] * 100:.1f}%"
            if summary["total_detections"] > 0
            else "0.0%"
        )
        c_fps, c_det, c_trk, c_conf = _render_telemetry_rail_cards(
            avg_fps_str, det_str, trk_str, conf_str
        )
        fps_ph.markdown(c_fps, unsafe_allow_html=True)
        det_ph.markdown(c_det, unsafe_allow_html=True)
        trk_ph.markdown(c_trk, unsafe_allow_html=True)
        conf_ph.markdown(c_conf, unsafe_allow_html=True)

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="vt-section-title">Recent detection events</div>', unsafe_allow_html=True)
        events_ph = st.empty()
        recent_df = _recent_events_dataframe(analytics)
        if recent_df.empty:
            events_ph.markdown(
                f"""
                <div class="vt-card" style="padding:16px;">
                    <div style="font-size:13px;color:{tokens.text_secondary};">
                        No detection events recorded yet. Start camera or run detection on a video to populate track events.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            events_ph.markdown(
                render_data_table(recent_df, max_rows=10),
                unsafe_allow_html=True,
            )

    with col_feed:
        # Compact inline control strip above the feed
        ctrl_a, ctrl_b, ctrl_c = st.columns([1.1, 1.1, 1.4])
        with ctrl_a:
            source_mode = st.radio(
                "Input source",
                options=["Camera", "Video"],
                horizontal=True,
                key="lm_source_mode",
            )
        with ctrl_b:
            settings.confidence_threshold = st.slider(
                "Confidence threshold",
                min_value=0.05,
                max_value=0.95,
                value=float(settings.confidence_threshold),
                step=0.05,
                key="lm_conf_slider",
            )
        with ctrl_c:
            all_names = [COCO_CLASSES[i] for i in sorted(COCO_CLASSES.keys())]
            current_defaults = [c for c in settings.selected_classes if c in all_names]
            settings.selected_classes = st.multiselect(
                "Class filters (empty = all)",
                options=all_names,
                default=current_defaults,
                format_func=format_class_display,
                key="lm_class_filter",
            )
            settings.class_filter_mode = (
                "All 80 COCO Classes"
                if any(c not in FEATURED_CLASSES for c in settings.selected_classes)
                else ("Featured Classes" if settings.selected_classes else "All Classes")
            )

        if source_mode == "Camera":
            if "detected_cameras" not in st.session_state:
                with st.spinner("Checking local cameras..."):
                    st.session_state["detected_cameras"] = detect_available_cameras(max_index=4)

            cameras = st.session_state.get("detected_cameras", [])
            cam_c1, cam_c2, cam_c3, cam_c4 = st.columns([1.5, 1.0, 1.0, 1.0])
            if cameras:
                cam_labels = [f"{c.name} ({c.width}x{c.height})" for c in cameras]
                cam_idx_pos = cam_c1.selectbox(
                    "Camera device",
                    options=list(range(len(cameras))),
                    format_func=lambda i: cam_labels[i],
                    key="lm_cam_select",
                    label_visibility="collapsed",
                )
                selected_cam = cameras[cam_idx_pos]
            else:
                selected_cam = None
                cam_c1.warning("No accessible camera found")

            start_cam = cam_c2.button(
                "Start Camera",
                type="primary",
                disabled=(selected_cam is None),
                use_container_width=True,
            )
            stop_cam = cam_c3.button(
                "Stop Camera",
                disabled=(selected_cam is None),
                use_container_width=True,
                on_click=lambda: st.session_state.__setitem__("stop_live_preview", True),
            )
            if cam_c4.button("Refresh Cameras", use_container_width=True):
                st.session_state["detected_cameras"] = detect_available_cameras(max_index=4)
                st.rerun()

            if stop_cam:
                st.info("Camera preview stopped")

            # Feed viewport container
            cam_res_lbl = f"{selected_cam.width}x{selected_cam.height}" if selected_cam else "Unavailable"
            cam_name_lbl = selected_cam.name if selected_cam else "No camera"
            st.markdown(
                f"""
                <div class="vt-video-shell">
                    <div class="vt-video-bar">
                        <span>Source: {html.escape(cam_name_lbl)}</span>
                        <span>Resolution: {html.escape(cam_res_lbl)}</span>
                        <span>Inference: CPU ({html.escape(settings.model_name)})</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            video_box = st.empty()
            st.markdown("</div>", unsafe_allow_html=True)

            if start_cam and selected_cam is not None:
                try:
                    settings.validate()
                    detector = get_or_init_detector(settings)
                except (ValueError, ModelLoadError) as exc:
                    st.error(str(exc))
                    return

                st.session_state["stop_live_preview"] = False
                try:
                    for update in stream_webcam_frames(
                        selected_cam.index,
                        detector,
                        tracker,
                        analytics,
                        settings,
                        should_stop=lambda: bool(st.session_state.get("stop_live_preview", False)),
                    ):
                        rgb = cv2.cvtColor(update.annotated_frame, cv2.COLOR_BGR2RGB)
                        st.session_state["last_frame_rgb"] = rgb
                        video_box.image(rgb, channels="RGB", use_container_width=True)

                        s = analytics.get_summary()
                        avg_conf = (
                            f"{s['avg_confidence'] * 100:.1f}%"
                            if s["total_detections"] > 0
                            else "0.0%"
                        )
                        c_fps, c_det, c_trk, c_conf = _render_telemetry_rail_cards(
                            f"{update.fps:.1f}",
                            f"{len(update.tracked_objects)} / {update.total_detections}",
                            f"{update.active_tracks}",
                            avg_conf,
                        )
                        fps_ph.markdown(c_fps, unsafe_allow_html=True)
                        det_ph.markdown(c_det, unsafe_allow_html=True)
                        trk_ph.markdown(c_trk, unsafe_allow_html=True)
                        conf_ph.markdown(c_conf, unsafe_allow_html=True)
                        events_ph.markdown(
                            render_data_table(_recent_events_dataframe(analytics), max_rows=10),
                            unsafe_allow_html=True,
                        )
                        time.sleep(0.005)
                except WebcamError as exc:
                    st.error(f"Camera error: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected camera error: {exc}")
            elif st.session_state.get("last_frame_rgb") is not None:
                video_box.image(st.session_state["last_frame_rgb"], channels="RGB", use_container_width=True)
            else:
                with video_box.container():
                    render_empty_state(
                        "Camera feed ready",
                        "Click Start Camera to stream real-time YOLO11n bounding boxes and SORT tracking IDs, or switch to Video mode.",
                    )

            # Optional standalone OpenCV desktop window strip (supports Q/ESC hardware stop)
            if selected_cam is not None:
                with st.expander("Desktop camera window (keyboard Q / ESC)", expanded=window_running):
                    w1, w2, w3 = st.columns(3)
                    if w1.button("Launch Window", disabled=window_running, use_container_width=True):
                        ensure_directories()
                        stop_file = DATA_DIR / "webcam_stop.signal"
                        session_out = DATA_DIR / "webcam_session.json"
                        if stop_file.exists():
                            stop_file.unlink()
                        if session_out.exists():
                            session_out.unlink()

                        cmd = [
                            sys.executable,
                            "-m",
                            "webcam.live_camera",
                            "--camera",
                            str(selected_cam.index),
                            "--model",
                            settings.model_name,
                            "--conf",
                            str(settings.confidence_threshold),
                            "--iou",
                            str(settings.iou_threshold),
                            "--width",
                            str(settings.inference_width),
                            "--skip",
                            str(settings.frame_skip),
                            "--max-age",
                            str(settings.tracker_max_age),
                            "--tracker-iou",
                            str(settings.tracker_iou_threshold),
                            "--stop-file",
                            str(stop_file),
                            "--session-out",
                            str(session_out),
                        ]
                        if settings.selected_classes:
                            cmd.extend(["--classes", ",".join(settings.selected_classes)])

                        proc = subprocess.Popen(cmd, cwd=str(BASE_DIR))
                        st.session_state["cam_subprocess"] = proc
                        st.session_state["cam_stop_file"] = str(stop_file)
                        st.session_state["cam_session_out"] = str(session_out)
                        st.rerun()

                    if w2.button("Stop Window", disabled=not window_running, use_container_width=True):
                        stop_file = Path(st.session_state.get("cam_stop_file", DATA_DIR / "webcam_stop.signal"))
                        stop_file.write_text("stop", encoding="utf-8")
                        if proc is not None:
                            try:
                                proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                proc.terminate()
                        st.session_state["cam_subprocess"] = None
                        out_path = Path(st.session_state.get("cam_session_out", DATA_DIR / "webcam_session.json"))
                        _import_standalone_session(out_path, analytics)
                        st.rerun()

                    if w3.button("Sync Session", use_container_width=True):
                        out_path = Path(st.session_state.get("cam_session_out", DATA_DIR / "webcam_session.json"))
                        if _import_standalone_session(out_path, analytics):
                            st.success("Desktop camera session imported")
                            st.rerun()
                        else:
                            st.info("No finished desktop camera session found")

                    if proc is not None and proc.poll() is not None:
                        st.session_state["cam_subprocess"] = None
                        out_path = Path(st.session_state.get("cam_session_out", DATA_DIR / "webcam_session.json"))
                        if _import_standalone_session(out_path, analytics):
                            st.success("Desktop camera window closed and session imported")
        else:
            # Video mode inside Live Monitor
            uploaded = st.file_uploader(
                "Upload Video",
                type=[ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS],
                key="lm_video_uploader",
            )
            try:
                video_path = _resolve_loaded_video(uploaded)
            except OSError as exc:
                st.error(f"Failed to read uploaded video: {exc}")
                video_path = None

            meta = None
            if video_path is not None:
                try:
                    meta = inspect_video(video_path)
                except VideoProcessingError as exc:
                    st.error(f"Invalid video file: {exc}")
                    video_path = None

            vb1, vb2, vb3 = st.columns([1.2, 1.0, 0.8])
            start_det = vb1.button(
                "Start Detection",
                type="primary",
                disabled=(video_path is None),
                use_container_width=True,
            )
            stop_det = vb2.button(
                "Stop Detection",
                disabled=(video_path is None),
                use_container_width=True,
                on_click=lambda: st.session_state.__setitem__("stop_requested", True),
            )
            if vb3.button("Clear", disabled=(video_path is None), use_container_width=True):
                _clear_loaded_video()
                st.rerun()

            if stop_det:
                st.info("Processing stopped cleanly")

            src_lbl = meta.filename if meta else "No video loaded"
            res_lbl = f"{meta.width}x{meta.height}" if meta else "—"
            st.markdown(
                f"""
                <div class="vt-video-shell">
                    <div class="vt-video-bar">
                        <span>Source: {html.escape(src_lbl)}</span>
                        <span>Resolution: {html.escape(res_lbl)}</span>
                        <span>Inference: CPU ({html.escape(settings.model_name)})</span>
                    </div>
                """,
                unsafe_allow_html=True,
            )
            status_box = st.empty()
            progress_bar = st.empty()
            frame_box = st.empty()
            st.markdown("</div>", unsafe_allow_html=True)

            if start_det and video_path is not None:
                _run_video_pipeline(
                    video_path,
                    settings,
                    analytics,
                    tracker,
                    frame_box=frame_box,
                    progress_bar=progress_bar.progress(0.0, text="Starting"),
                    status_box=status_box,
                    telemetry_slots=(fps_ph, det_ph, trk_ph, conf_ph, events_ph),
                )
            else:
                last_msg = st.session_state.get("last_status_msg")
                if last_msg and analytics.has_data:
                    kind, text = last_msg
                    getattr(status_box, kind)(text)
                if st.session_state.get("last_frame_rgb") is not None:
                    frame_box.image(st.session_state["last_frame_rgb"], channels="RGB", use_container_width=True)
                else:
                    with frame_box.container():
                        render_empty_state(
                            "Video monitor ready",
                            "Upload an MP4, AVI, MOV, MKV, or WMV video and click Start Detection to stream annotated frames and tracking IDs.",
                        )


def render_video_analysis_page(
    settings: AppSettings,
    analytics: SessionAnalytics,
    tracker: SORTTracker,
) -> None:
    """Render the dedicated sequential Video Analysis workspace."""
    tokens = get_active_theme()
    render_page_header(
        "Video Analysis",
        "Sequential CPU video processing with metadata inspection, progress tracking, and MP4 export",
        status_label="Processing ready" if st.session_state.get("uploaded_video_path") else "Awaiting file",
        status_tone="success" if st.session_state.get("uploaded_video_path") else "neutral",
    )

    c_up, c_opts = st.columns([2.0, 1.0], gap="large")
    with c_up:
        uploaded_file = st.file_uploader(
            "Upload video file (MP4, AVI, MOV, MKV, WMV)",
            type=[ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS],
            key="va_video_uploader",
        )
    with c_opts:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        settings.save_annotated_video = st.checkbox(
            "Save annotated MP4 output",
            value=settings.save_annotated_video,
            key="va_save_mp4",
        )
        settings.show_boxes = st.checkbox("Draw bounding boxes", value=settings.show_boxes, key="va_boxes")
        settings.show_trails = st.checkbox("Draw movement trails", value=settings.show_trails, key="va_trails")

    try:
        video_path = _resolve_loaded_video(uploaded_file)
    except OSError as exc:
        st.error(f"Failed to save uploaded video: {exc}")
        return

    if video_path is None:
        render_empty_state(
            "No video uploaded",
            "Select a video file above to inspect codec/duration metadata and run sequential frame-by-frame object detection and tracking.",
        )
        return

    try:
        meta = inspect_video(video_path)
    except VideoProcessingError as exc:
        st.error(f"Invalid video file: {exc}")
        return

    # File information row
    i1, i2, i3, i4, i5, i6 = st.columns(6)
    i1.metric("File", meta.filename[:18])
    i2.metric("Resolution", f"{meta.width}x{meta.height}")
    i3.metric("Source FPS", f"{meta.fps:.2f}")
    i4.metric("Duration", f"{meta.duration_sec:.2f} s")
    i5.metric("Frames", f"{meta.total_frames:,}")
    i6.metric("Size", f"{meta.file_size_mb:.2f} MB")

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    b1, b2, b3, b4 = st.columns([1.2, 1.0, 0.9, 1.2])
    start_clicked = b1.button("Start Processing", type="primary", use_container_width=True)
    stop_clicked = b2.button(
        "Stop Processing",
        use_container_width=True,
        on_click=lambda: st.session_state.__setitem__("stop_requested", True),
    )
    if b3.button("Clear Video", use_container_width=True):
        _clear_loaded_video()
        st.rerun()
    if b4.button("Open Exports", use_container_width=True):
        st.session_state["active_page"] = "Exports"
        st.rerun()

    if stop_clicked:
        st.info("Processing stopped cleanly")

    status_box = st.empty()
    progress_box = st.empty()
    col_prev, col_summary = st.columns([2.0, 1.0], gap="large")
    with col_prev:
        st.markdown(
            f"""
            <div class="vt-video-shell">
                <div class="vt-video-bar">
                    <span>Detection preview: {html.escape(meta.filename)}</span>
                    <span>Width: {settings.inference_width}px · Skip: {settings.frame_skip}</span>
                </div>
            """,
            unsafe_allow_html=True,
        )
        frame_box = st.empty()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_summary:
        summary = analytics.get_summary()
        mp4_path = st.session_state.get("exported_video_path")
        mp4_ready = bool(mp4_path and Path(mp4_path).exists())
        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-section-title">Analysis results</div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Processed frames</span><span>{summary['total_processed_frames']}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Total detections</span><span>{summary['total_detections']}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Unique tracks</span><span>{summary['unique_tracked_objects']}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Average FPS</span><span>{summary['avg_fps']:.2f}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Annotated MP4</span><span>{"Ready" if mp4_ready else "Not saved"}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if start_clicked:
        _run_video_pipeline(
            video_path,
            settings,
            analytics,
            tracker,
            frame_box=frame_box,
            progress_bar=progress_box.progress(0.0, text="Initializing sequential processing"),
            status_box=status_box,
        )
    else:
        last_msg = st.session_state.get("last_status_msg")
        if last_msg and analytics.has_data:
            kind, text = last_msg
            getattr(status_box, kind)(text)
        if st.session_state.get("last_frame_rgb") is not None:
            frame_box.image(st.session_state["last_frame_rgb"], channels="RGB", use_container_width=True)
        else:
            with frame_box.container():
                render_empty_state(
                    "Preview standby",
                    "Click Start Processing to run frame-by-frame YOLO11n inference and SORT tracking.",
                )


def render_detection_lab_page(settings: AppSettings) -> None:
    """Render Detection Lab exposing all supported detector, tracker, and CPU parameters."""
    tokens = get_active_theme()
    model_loaded = st.session_state.get("detector_loaded", False)

    render_page_header(
        "Detection Lab",
        "Configure YOLO inference parameters, COCO class filters, SORT tracking, and CPU preprocessing",
        status_label=f"{settings.model_name} ready" if model_loaded else f"{settings.model_name} standby",
        status_tone="success" if model_loaded else "neutral",
    )

    col_ctrl, col_info = st.columns([2.0, 1.0], gap="large")

    with col_ctrl:
        st.markdown('<div class="vt-section-title">Detection parameters</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        settings.confidence_threshold = c1.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(settings.confidence_threshold),
            step=0.05,
            key="lab_conf",
        )
        settings.iou_threshold = c2.slider(
            "NMS IoU threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(settings.iou_threshold),
            step=0.05,
            key="lab_iou",
        )
        res_idx = (
            RESOLUTION_PRESETS.index(settings.inference_width)
            if settings.inference_width in RESOLUTION_PRESETS
            else 3
        )
        settings.inference_width = c3.selectbox(
            "CPU inference width (px)",
            options=list(RESOLUTION_PRESETS),
            index=res_idx,
            key="lab_width",
        )
        settings.frame_skip = c4.slider(
            "Frame skip",
            min_value=1,
            max_value=10,
            value=int(settings.frame_skip),
            step=1,
            key="lab_skip",
        )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="vt-section-title">Class selection</div>', unsafe_allow_html=True)
        mode_options = ["All Classes", "Featured Classes", "All 80 COCO Classes"]
        if settings.selected_classes and any(c not in FEATURED_CLASSES for c in settings.selected_classes):
            default_mode_idx = 2
        elif settings.class_filter_mode in mode_options:
            default_mode_idx = mode_options.index(settings.class_filter_mode)
        else:
            default_mode_idx = 0

        f_left, f_right = st.columns([1.0, 2.0])
        with f_left:
            filter_mode = st.radio(
                "Filter mode",
                options=mode_options,
                index=default_mode_idx,
                key="lab_cls_mode",
            )
            settings.class_filter_mode = filter_mode
        with f_right:
            if filter_mode == "All Classes":
                settings.selected_classes = []
                st.caption("Detecting all 80 pretrained COCO object classes.")
            elif filter_mode == "Featured Classes":
                defaults = [c for c in settings.selected_classes if c in FEATURED_CLASSES]
                settings.selected_classes = st.multiselect(
                    "Featured COCO classes",
                    options=list(FEATURED_CLASSES),
                    default=defaults,
                    format_func=format_class_display,
                    key="lab_feat_cls",
                )
            else:
                all_names = [COCO_CLASSES[i] for i in sorted(COCO_CLASSES.keys())]
                defaults = [c for c in settings.selected_classes if c in all_names]
                settings.selected_classes = st.multiselect(
                    "All 80 COCO classes",
                    options=all_names,
                    default=defaults,
                    format_func=format_class_display,
                    key="lab_all_cls",
                )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="vt-section-title">SORT tracking and overlays</div>', unsafe_allow_html=True)
        t1, t2, t3, t4 = st.columns(4)
        settings.tracker_iou_threshold = t1.slider(
            "Tracker IoU match",
            min_value=0.05,
            max_value=0.85,
            value=float(settings.tracker_iou_threshold),
            step=0.05,
            key="lab_trk_iou",
        )
        settings.tracker_max_age = t2.slider(
            "Max missed frames",
            min_value=1,
            max_value=120,
            value=int(settings.tracker_max_age),
            step=1,
            key="lab_trk_age",
        )
        settings.tracker_min_hits = t3.slider(
            "Min hits to confirm",
            min_value=1,
            max_value=10,
            value=int(settings.tracker_min_hits),
            step=1,
            key="lab_trk_hits",
        )
        settings.trail_length = t4.slider(
            "Trail length",
            min_value=0,
            max_value=60,
            value=int(settings.trail_length),
            step=2,
            key="lab_trail",
        )

        o1, o2, o3, o4 = st.columns(4)
        settings.show_boxes = o1.checkbox("Show bounding boxes", value=settings.show_boxes, key="lab_boxes")
        settings.show_labels = o2.checkbox("Show labels and IDs", value=settings.show_labels, key="lab_labels")
        settings.show_trails = o3.checkbox("Show movement trails", value=settings.show_trails, key="lab_trails")
        settings.enable_line_counting = o4.checkbox(
            "Virtual line counting", value=settings.enable_line_counting, key="lab_line_en"
        )

        if settings.enable_line_counting:
            lc1, lc2 = st.columns(2)
            settings.counting_line_orientation = lc1.selectbox(
                "Line orientation",
                options=["horizontal", "vertical"],
                index=0 if settings.counting_line_orientation == "horizontal" else 1,
                key="lab_line_orient",
            )
            settings.counting_line_position = lc2.slider(
                "Line position",
                min_value=0.10,
                max_value=0.90,
                value=float(settings.counting_line_position),
                step=0.05,
                key="lab_line_pos",
            )

    with col_info:
        selected_model_idx = (
            SUPPORTED_MODELS.index(settings.model_name)
            if settings.model_name in SUPPORTED_MODELS
            else 0
        )
        settings.model_name = st.selectbox(
            "YOLO weights",
            options=list(SUPPORTED_MODELS),
            index=selected_model_idx,
            key="lab_model_select",
        )
        active_filter_desc = (
            f"{len(settings.selected_classes)} selected"
            if settings.selected_classes
            else "All 80 COCO classes"
        )
        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-section-title">Model and CPU runtime</div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Weights</span><span>{html.escape(settings.model_name)}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Execution device</span><span>CPU</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Model state</span><span>{"Loaded" if model_loaded else "Standby"}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Class scope</span><span>{html.escape(active_filter_desc)}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Input width</span><span>{settings.inference_width} px</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        if st.button("Preload Model on CPU", type="primary", use_container_width=True):
            try:
                settings.validate()
                get_or_init_detector(settings)
                st.success(f"{settings.model_name} loaded on CPU")
            except (ValueError, ModelLoadError) as exc:
                st.error(str(exc))

        if st.button("Reset Parameters", use_container_width=True):
            st.session_state["settings"] = AppSettings()
            for k in list(st.session_state.keys()):
                if k.startswith(("lab_", "lm_", "va_")):
                    st.session_state.pop(k, None)
            st.rerun()


def render_track_history_page(analytics: SessionAnalytics) -> None:
    """Render the Track History page showing persistent SORT tracking records."""
    summary = analytics.get_summary()
    has_data = analytics.has_data

    render_page_header(
        "Track History",
        "Persistent multi-object SORT track ledger with first/last timestamps, confidence, and durations",
        status_label=f"{summary['unique_tracked_objects']} unique tracks" if has_data else "No tracks",
        status_tone="success" if has_data else "neutral",
    )

    if not has_data:
        render_empty_state(
            "No tracking records in current session",
            "Process a video or camera stream to inspect persistent Track IDs, durations, and detection counts.",
        )
        return

    tracks_df = analytics.to_tracks_dataframe()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Unique tracks", f"{summary['unique_tracked_objects']:,}")
    m2.metric("Frame detections", f"{summary['total_detections']:,}")
    m3.metric("Line crossings", f"{summary['line_counts'].get('total', 0)}")
    m4.metric("Top class", str(summary["most_frequent_class"]).capitalize())

    if tracks_df.empty:
        st.info("No confirmed tracks met the minimum-hits threshold.")
        return

    # Rename columns cleanly to match Track History schema
    display_df = tracks_df.rename(
        columns={
            "Tracking ID": "Track ID",
            "First timestamp": "First seen (s)",
            "Last timestamp": "Last seen (s)",
            "Avg confidence": "Confidence",
            "Frame appearances": "Detection count",
        }
    )

    f1, f2 = st.columns([1.2, 1.0])
    classes = sorted(display_df["Object class"].unique().tolist())
    selected_cls = f1.multiselect("Filter by class", options=classes, default=[], key="th_cls_filter")
    track_query = f2.text_input("Filter by Track ID", value="", key="th_id_search")

    filtered = display_df
    if selected_cls:
        filtered = filtered[filtered["Object class"].isin(selected_cls)]
    if track_query.strip():
        filtered = filtered[filtered["Track ID"].astype(str) == track_query.strip()]

    st.markdown(
        render_data_table(
            filtered[
                [
                    "Track ID",
                    "Object class",
                    "First seen (s)",
                    "Last seen (s)",
                    "Confidence",
                    "Duration (s)",
                    "Detection count",
                    "First frame",
                    "Last frame",
                    "Crossed direction",
                ]
            ],
            max_rows=500,
        ),
        unsafe_allow_html=True,
    )
