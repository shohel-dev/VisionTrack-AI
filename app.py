"""VisionTrack AI — Enterprise Computer Vision Monitoring Platform."""

from __future__ import annotations

import streamlit as st

from components.charts import render_analytics_page
from components.dashboard import render_overview_page
from components.pages import render_exports_page, render_settings_page
from components.sidebar import render_sidebar
from components.theme import get_active_theme, inject_theme_css
from components.video_viewer import (
    render_detection_lab_page,
    render_live_monitor_page,
    render_track_history_page,
    render_video_analysis_page,
)
from config import APP_NAME, APP_SUBTITLE, ASSETS_DIR, AppSettings, ensure_directories
from core.analytics import SessionAnalytics
from core.tracker import SORTTracker


st.set_page_config(
    page_title=f"{APP_NAME} — {APP_SUBTITLE}",
    page_icon=str(ASSETS_DIR / "logo.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    ensure_directories()
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "light"
    if "settings" not in st.session_state:
        st.session_state["settings"] = AppSettings()
    if "analytics" not in st.session_state:
        st.session_state["analytics"] = SessionAnalytics()
    if "tracker" not in st.session_state:
        cfg: AppSettings = st.session_state["settings"]
        st.session_state["tracker"] = SORTTracker(
            max_age=cfg.tracker_max_age,
            min_hits=cfg.tracker_min_hits,
            iou_threshold=cfg.tracker_iou_threshold,
            trail_length=cfg.trail_length,
        )
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview"


def main() -> None:
    _init_session_state()
    tokens = get_active_theme()
    inject_theme_css(tokens)

    settings: AppSettings = st.session_state["settings"]
    analytics: SessionAnalytics = st.session_state["analytics"]
    tracker: SORTTracker = st.session_state["tracker"]

    page = render_sidebar(analytics)

    if page == "Overview":
        render_overview_page(analytics)
    elif page == "Live Monitor":
        render_live_monitor_page(settings, analytics, tracker)
    elif page == "Video Analysis":
        render_video_analysis_page(settings, analytics, tracker)
    elif page == "Detection Lab":
        render_detection_lab_page(settings)
    elif page == "Track History":
        render_track_history_page(analytics)
    elif page == "Analytics":
        render_analytics_page(analytics)
    elif page == "Exports":
        render_exports_page(analytics, settings)
    elif page == "Settings":
        render_settings_page(settings)


if __name__ == "__main__":
    main()
