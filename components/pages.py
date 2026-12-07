"""Exports and Settings pages for VisionTrack AI."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from components.theme import get_active_theme, render_data_table, render_empty_state, render_page_header
from config import (
    APP_NAME,
    APP_VERSION,
    AppSettings,
    COCO_CLASSES,
    FEATURED_CLASSES,
    RESOLUTION_PRESETS,
    SUPPORTED_MODELS,
    format_class_display,
)
from core.analytics import SessionAnalytics
from core.export_manager import (
    ExportError,
    detections_to_csv_bytes,
    export_analytics_json,
    export_detections_csv,
    export_tracks_csv,
    get_video_export_bytes,
    summary_to_json_bytes,
    tracks_to_csv_bytes,
)


def render_exports_page(analytics: SessionAnalytics, settings: AppSettings) -> None:
    """Render the Exports page for CSV, JSON, and annotated MP4 downloads."""
    tokens = get_active_theme()
    has_data = analytics.has_data
    summary = analytics.get_summary()

    render_page_header(
        "Exports",
        "Download structured detection records, track history, JSON summaries, and annotated MP4 videos",
        status_label="Files ready" if has_data else "No session data",
        status_tone="success" if has_data else "neutral",
    )

    if not has_data:
        render_empty_state(
            "No exportable session data",
            "Run Live Monitor or process a recording in Video Analysis before exporting CSV, JSON, or MP4 files.",
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detection rows", f"{summary['total_detections']:,}")
    c2.metric("Track rows", f"{summary['unique_tracked_objects']:,}")
    c3.metric("Processed frames", f"{summary['total_processed_frames']:,}")
    c4.metric("Top class", str(summary["most_frequent_class"]).capitalize())

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            f"""
            <div class="vt-card vt-export-card">
                <div class="vt-section-title">Detection records (CSV)</div>
                <div style="font-size:13px;color:{tokens.text_secondary};">
                    Frame number, Timestamp, Tracking ID, Object class, Confidence, X1, Y1, X2, Y2
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        try:
            det_bytes = detections_to_csv_bytes(analytics)
            b_dl, b_save = st.columns(2)
            b_dl.download_button(
                "Download CSV",
                data=det_bytes,
                file_name="visiontrack_detections.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
                key="dl_det_csv",
            )
            if b_save.button("Save to exports/", key="save_det_csv", use_container_width=True):
                saved = export_detections_csv(analytics)
                st.success(f"Saved: {saved.name}")
        except ExportError as exc:
            st.warning(str(exc))

    with col_b:
        st.markdown(
            f"""
            <div class="vt-card vt-export-card">
                <div class="vt-section-title">Track history (CSV)</div>
                <div style="font-size:13px;color:{tokens.text_secondary};">
                    Unique SORT Track IDs with first/last timestamps, duration, detection count, and confidence
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        try:
            trk_bytes = tracks_to_csv_bytes(analytics)
            b_dl, b_save = st.columns(2)
            b_dl.download_button(
                "Download Tracks CSV",
                data=trk_bytes,
                file_name="visiontrack_tracks.csv",
                mime="text/csv",
                use_container_width=True,
                type="primary",
                key="dl_trk_csv",
            )
            if b_save.button("Save to exports/", key="save_trk_csv", use_container_width=True):
                saved = export_tracks_csv(analytics)
                st.success(f"Saved: {saved.name}")
        except ExportError as exc:
            st.warning(str(exc))

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    col_c, col_d = st.columns(2, gap="large")
    with col_c:
        st.markdown(
            f"""
            <div class="vt-card vt-export-card">
                <div class="vt-section-title">Analytics summary (JSON)</div>
                <div style="font-size:13px;color:{tokens.text_secondary};">
                    Session KPIs, per-class counts, virtual line-crossing totals, and configuration metadata
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        try:
            json_bytes = summary_to_json_bytes(analytics, settings=settings.to_dict())
            b_dl, b_save = st.columns(2)
            b_dl.download_button(
                "Download JSON",
                data=json_bytes,
                file_name="visiontrack_analytics.json",
                mime="application/json",
                use_container_width=True,
                type="primary",
                key="dl_json",
            )
            if b_save.button("Save to exports/", key="save_json", use_container_width=True):
                saved = export_analytics_json(analytics, settings=settings.to_dict())
                st.success(f"Saved: {saved.name}")
        except ExportError as exc:
            st.warning(str(exc))

    with col_d:
        video_out = st.session_state.get("exported_video_path")
        video_exists = bool(video_out and Path(video_out).exists())
        status_note = (
            f"Ready: {html.escape(Path(video_out).name)}"
            if video_exists
            else "Enable Save annotated MP4 output in Video Analysis before processing"
        )
        st.markdown(
            f"""
            <div class="vt-card vt-export-card">
                <div class="vt-section-title">Annotated video (MP4)</div>
                <div style="font-size:13px;color:{tokens.text_secondary};">{status_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if video_exists and video_out is not None:
            try:
                vid_bytes = get_video_export_bytes(video_out)
                st.download_button(
                    "Download Annotated MP4",
                    data=vid_bytes,
                    file_name=Path(video_out).name,
                    mime="video/mp4",
                    use_container_width=True,
                    type="primary",
                    key="dl_mp4",
                )
                st.caption(f"File size: {len(vid_bytes) / (1024 * 1024):.2f} MB")
            except ExportError as exc:
                st.error(str(exc))
        else:
            st.info("No annotated MP4 generated in the current session")

    with st.expander("Preview detection records table", expanded=False):
        st.markdown(
            render_data_table(analytics.to_detections_dataframe(), max_rows=200),
            unsafe_allow_html=True,
        )


def render_settings_page(settings: AppSettings) -> None:
    """Render Settings page with persistent Light/Dark theme and validated defaults."""
    tokens = get_active_theme()

    render_page_header(
        "Settings",
        "Appearance theme, default detection preferences, CPU runtime status, and documentation",
        status_label=f"{tokens.mode.capitalize()} theme",
        status_tone="neutral",
    )

    col_main, col_meta = st.columns([2.0, 1.0], gap="large")

    with col_main:
        st.markdown('<div class="vt-section-title">Appearance</div>', unsafe_allow_html=True)
        current_label = "Dark" if st.session_state.get("theme_mode", "light") == "dark" else "Light"
        chosen = st.radio(
            "Interface theme",
            options=["Light", "Dark"],
            index=1 if current_label == "Dark" else 0,
            horizontal=True,
            key="settings_theme_radio",
        )
        desired_mode = "dark" if chosen == "Dark" else "light"
        if desired_mode != st.session_state.get("theme_mode", "light"):
            st.session_state["theme_mode"] = desired_mode
            st.rerun()

        st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="vt-section-title">Processing defaults</div>', unsafe_allow_html=True)

        with st.form("visiontrack_settings_form"):
            c1, c2 = st.columns(2)
            with c1:
                model_name = st.selectbox(
                    "YOLO model weights",
                    options=list(SUPPORTED_MODELS),
                    index=SUPPORTED_MODELS.index(settings.model_name)
                    if settings.model_name in SUPPORTED_MODELS
                    else 0,
                )
                conf = st.slider(
                    "Default confidence threshold",
                    min_value=0.05,
                    max_value=0.95,
                    value=float(settings.confidence_threshold),
                    step=0.05,
                )
                iou = st.slider(
                    "Default NMS IoU threshold",
                    min_value=0.10,
                    max_value=0.95,
                    value=float(settings.iou_threshold),
                    step=0.05,
                )
                inf_w = st.selectbox(
                    "Input inference width (px)",
                    options=list(RESOLUTION_PRESETS),
                    index=RESOLUTION_PRESETS.index(settings.inference_width)
                    if settings.inference_width in RESOLUTION_PRESETS
                    else 3,
                )
                frame_skip = st.slider(
                    "Frame skip interval",
                    min_value=1,
                    max_value=10,
                    value=int(settings.frame_skip),
                    step=1,
                )

            with c2:
                max_age = st.slider(
                    "Maximum tracking age (missed frames)",
                    min_value=1,
                    max_value=120,
                    value=int(settings.tracker_max_age),
                    step=1,
                )
                trk_iou = st.slider(
                    "Tracker IoU match threshold",
                    min_value=0.05,
                    max_value=0.85,
                    value=float(settings.tracker_iou_threshold),
                    step=0.05,
                )
                trail_len = st.slider(
                    "Movement trail length",
                    min_value=0,
                    max_value=60,
                    value=int(settings.trail_length),
                    step=2,
                )
                show_boxes = st.checkbox("Bounding box visibility", value=settings.show_boxes)
                show_labels = st.checkbox("Label and confidence visibility", value=settings.show_labels)
                show_trails = st.checkbox("Tracking trail visibility", value=settings.show_trails)

            all_coco = [COCO_CLASSES[i] for i in sorted(COCO_CLASSES.keys())]
            selected_classes = st.multiselect(
                "Default class filter (empty = all 80 COCO classes)",
                options=all_coco,
                default=[c for c in settings.selected_classes if c in all_coco],
                format_func=format_class_display,
                help=f"Common classes: {', '.join(FEATURED_CLASSES)}",
            )

            col_save, col_reset = st.columns(2)
            submitted = col_save.form_submit_button("Apply Settings", type="primary", use_container_width=True)
            reset_clicked = col_reset.form_submit_button("Reset to Defaults", use_container_width=True)

        if reset_clicked:
            st.session_state["settings"] = AppSettings()
            for k in list(st.session_state.keys()):
                if k.startswith(("lab_", "lm_", "va_")):
                    st.session_state.pop(k, None)
            st.success("Settings restored to CPU-optimized defaults")
            st.rerun()

        if submitted:
            mode_for_save = (
                "All 80 COCO Classes"
                if any(c not in FEATURED_CLASSES for c in selected_classes)
                else ("Featured Classes" if selected_classes else "All Classes")
            )
            candidate = AppSettings(
                model_name=model_name,
                confidence_threshold=conf,
                iou_threshold=iou,
                inference_width=inf_w,
                frame_skip=frame_skip,
                tracker_iou_threshold=trk_iou,
                tracker_max_age=max_age,
                tracker_min_hits=settings.tracker_min_hits,
                trail_length=trail_len,
                class_filter_mode=mode_for_save,
                selected_classes=selected_classes,
                show_boxes=show_boxes,
                show_labels=show_labels,
                show_trails=show_trails,
                enable_line_counting=settings.enable_line_counting,
                counting_line_position=settings.counting_line_position,
                counting_line_orientation=settings.counting_line_orientation,
                save_annotated_video=settings.save_annotated_video,
            )
            try:
                candidate.validate()
                st.session_state["settings"] = candidate
                st.success("Settings validated and saved")
            except ValueError as exc:
                st.error(f"Invalid settings: {exc}")

    with col_meta:
        model_loaded = st.session_state.get("detector_loaded", False)
        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-section-title">Application information</div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Application</span><span>{APP_NAME}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Version</span><span>{APP_VERSION}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Execution mode</span><span>CPU only</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Detection engine</span><span>Ultralytics YOLO11n</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Tracking engine</span><span>SORT (Kalman + Hungarian)</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Model status</span><span>{"Loaded" if model_loaded else "Standby"}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-section-title">Engine references</div>
                <p style="font-size:13px;line-height:20px;color:{tokens.text_secondary};margin:0;">
                    Object detection uses pretrained Ultralytics YOLO11n on PyTorch CPU.
                    Multi-object tracking implements SORT (Bewley et al., ICIP 2016) with Kalman filtering and SciPy Hungarian matching.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
