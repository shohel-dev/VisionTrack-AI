"""Sidebar navigation, flat brand mark, theme switcher, and operational status footer."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from components.theme import get_active_theme
from config import APP_NAME, APP_TAGLINE, APP_VERSION, ASSETS_DIR
from core.analytics import SessionAnalytics


NAV_PAGES: tuple[str, ...] = (
    "Overview",
    "Live Monitor",
    "Video Analysis",
    "Detection Lab",
    "Track History",
    "Analytics",
    "Exports",
    "Settings",
)


def _render_brand_html() -> str:
    tokens = get_active_theme()
    logo_path: Path = ASSETS_DIR / "logo.svg"
    if logo_path.exists():
        svg_b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
        img_tag = f'<img src="data:image/svg+xml;base64,{svg_b64}" width="28" height="28" alt="{APP_NAME}"/>'
    else:
        img_tag = f'<div style="width:28px;height:28px;border-radius:6px;background:{tokens.accent};"></div>'

    return f"""
    <div style="display:flex;align-items:center;gap:12px;padding:4px 4px 16px 4px;border-bottom:1px solid {tokens.border};margin-bottom:16px;">
        {img_tag}
        <div>
            <div style="font-size:15px;font-weight:600;color:{tokens.text_primary};line-height:20px;">{APP_NAME}</div>
            <div style="font-size:12px;color:{tokens.text_secondary};line-height:16px;">{APP_TAGLINE}</div>
        </div>
    </div>
    """


def _sync_nav_selection() -> None:
    st.session_state["active_page"] = st.session_state["_nav_radio"]


def _sync_theme_from_sidebar() -> None:
    choice = st.session_state["_sidebar_theme_toggle"]
    st.session_state["theme_mode"] = "dark" if choice == "Dark" else "light"


def render_sidebar(analytics: SessionAnalytics) -> str:
    """Render sidebar navigation, theme switcher, and CPU status footer."""
    tokens = get_active_theme()

    with st.sidebar:
        st.markdown(_render_brand_html(), unsafe_allow_html=True)

        current_page = st.session_state.get("active_page", "Overview")
        if current_page not in NAV_PAGES:
            current_page = "Overview"
            st.session_state["active_page"] = current_page

        if st.session_state.get("_nav_radio") != current_page:
            st.session_state["_nav_radio"] = current_page

        selected_page = st.radio(
            "Navigation",
            options=list(NAV_PAGES),
            key="_nav_radio",
            on_change=_sync_nav_selection,
            label_visibility="collapsed",
        )
        st.session_state["active_page"] = selected_page

        st.markdown(
            f"<div style='height:1px;background:{tokens.border};margin:16px 0;'></div>",
            unsafe_allow_html=True,
        )

        # Theme switcher (Light default, persisted across reruns)
        current_label = "Dark" if st.session_state.get("theme_mode", "light") == "dark" else "Light"
        if st.session_state.get("_sidebar_theme_toggle") != current_label:
            st.session_state["_sidebar_theme_toggle"] = current_label

        st.radio(
            "Theme",
            options=["Light", "Dark"],
            key="_sidebar_theme_toggle",
            on_change=_sync_theme_from_sidebar,
            horizontal=True,
        )

        st.markdown(
            f"<div style='height:1px;background:{tokens.border};margin:16px 0;'></div>",
            unsafe_allow_html=True,
        )

        # Compact bottom operational status block
        model_loaded = st.session_state.get("detector_loaded", False)
        is_processing = st.session_state.get("is_processing", False)
        if is_processing:
            dot_color = tokens.accent
            status_text = "Inference active"
        elif model_loaded:
            dot_color = tokens.success
            status_text = "YOLO11n ready"
        else:
            dot_color = tokens.text_secondary
            status_text = "Model standby"

        summary = analytics.get_summary()
        fps_text = f"{summary['avg_fps']:.1f}" if summary["avg_fps"] > 0 else "0.0"

        st.markdown(
            f"""
            <div style="padding:12px;border-radius:8px;background:{tokens.surface_secondary};border:1px solid {tokens.border};font-variant-numeric:tabular-nums;">
                <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">
                    <div style="display:flex;align-items:center;gap:8px;font-size:12px;font-weight:500;color:{tokens.text_primary};">
                        <span style="width:6px;height:6px;border-radius:50%;background:{dot_color};display:inline-block;"></span>
                        <span>{status_text}</span>
                    </div>
                    <span style="font-size:11px;color:{tokens.text_secondary};">v{APP_VERSION}</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:12px;color:{tokens.text_secondary};padding:4px 0;">
                    <span>Runtime</span>
                    <span style="color:{tokens.text_primary};font-weight:500;">CPU Mode</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:12px;color:{tokens.text_secondary};padding:4px 0;">
                    <span>Session FPS</span>
                    <span style="color:{tokens.text_primary};font-weight:500;">{fps_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page
