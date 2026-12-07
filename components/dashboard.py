"""Overview dashboard showing genuine session KPIs, trend chart, and quick actions."""

from __future__ import annotations

import html

import streamlit as st

from components.charts import render_overview_trend_chart
from components.theme import get_active_theme, render_empty_state, render_metric_card, render_page_header
from core.analytics import SessionAnalytics


def render_overview_page(analytics: SessionAnalytics) -> None:
    """Render the operational Overview page from real SessionAnalytics metrics."""
    summary = analytics.get_summary()
    has_data = analytics.has_data
    tokens = get_active_theme()

    render_page_header(
        "Overview",
        "Operational summary of object detection, SORT tracking, and CPU processing throughput",
        status_label=f"{summary['total_processed_frames']} frames recorded" if has_data else "Standby",
        status_tone="success" if has_data else "neutral",
    )

    # 5 compact uniform KPI cards on a single desktop row
    cols = st.columns(5)
    cards = [
        ("Total detections", f"{summary['total_detections']:,}" if has_data else "0", "Frame-level detections", True),
        ("Unique tracks", f"{summary['unique_tracked_objects']:,}" if has_data else "0", "Distinct SORT IDs", False),
        ("Average FPS", f"{summary['avg_fps']:.2f}" if has_data and summary["avg_fps"] > 0 else "0.00", "Measured CPU speed", False),
        (
            "Average confidence",
            f"{summary['avg_confidence'] * 100:.1f}%" if has_data and summary["total_detections"] > 0 else "0.0%",
            "Mean detection score",
            False,
        ),
        ("Processed frames", f"{summary['total_processed_frames']:,}" if has_data else "0", "Analyzed frames", False),
    ]
    for col, (label, val, cap, accent) in zip(cols, cards):
        with col:
            st.markdown(render_metric_card(label, val, cap, highlight=accent), unsafe_allow_html=True)

    st.markdown("<div style='height:20px;'></div>", unsafe_allow_html=True)

    if not has_data:
        c_main, c_side = st.columns([1.85, 1.0])
        with c_main:
            render_empty_state(
                "No monitoring or analysis session recorded",
                "All telemetry on this console is computed strictly from YOLO11n inference and SORT tracking. "
                "Open Live Monitor for camera or video monitoring, or upload a recording in Video Analysis.",
            )
        with c_side:
            st.markdown(
                f"""
                <div class="vt-card">
                    <div class="vt-section-title">Quick navigation</div>
                    <p style="font-size:13px;color:{tokens.text_secondary};margin:0 0 12px 0;">
                        Jump directly to an operational workspace
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            if st.button("Open Live Monitor", type="primary", use_container_width=True):
                st.session_state["active_page"] = "Live Monitor"
                st.rerun()
            if st.button("Open Video Analysis", use_container_width=True):
                st.session_state["active_page"] = "Video Analysis"
                st.rerun()
            if st.button("Open Detection Lab", use_container_width=True):
                st.session_state["active_page"] = "Detection Lab"
                st.rerun()
        return

    # Varied layout: dominant trend chart (left) + recent activity & quick navigation (right)
    c_chart, c_panel = st.columns([1.85, 1.0])
    with c_chart:
        render_overview_trend_chart(analytics)

    with c_panel:
        src = summary.get("source_info", {})
        src_name = html.escape(str(src.get("filename") or f"Camera {src.get('camera_index', 0)}"))
        resolution = html.escape(str(src.get("resolution", "N/A")))
        top_class = html.escape(str(summary["most_frequent_class"]).capitalize())
        recent_rows = list(reversed(analytics.records[-4:]))

        recent_html = ""
        if recent_rows:
            items = "".join(
                f"<div class='vt-kv-row'><span>ID {r.track_id} · {html.escape(r.object_class)}</span>"
                f"<span style='color:{tokens.text_secondary};'>{r.confidence * 100:.0f}% · f{r.frame_number}</span></div>"
                for r in recent_rows
            )
            recent_html = f"<div style='margin-top:12px;'><div class='vt-kpi-label'>Recent activity</div>{items}</div>"

        st.markdown(
            f"""
            <div class="vt-card">
                <div class="vt-section-title">Session summary</div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Source</span><span>{src_name}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Resolution</span><span>{resolution}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Active tracks</span><span>{summary['current_active_tracks']}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Top class</span><span>{top_class}</span></div>
                <div class="vt-kv-row"><span style="color:{tokens.text_secondary};">Line crossings</span><span>{summary['line_counts'].get('total', 0)}</span></div>
                {recent_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        q1, q2 = st.columns(2)
        if q1.button("Live Monitor", use_container_width=True, type="primary"):
            st.session_state["active_page"] = "Live Monitor"
            st.rerun()
        if q2.button("Video Analysis", use_container_width=True):
            st.session_state["active_page"] = "Video Analysis"
            st.rerun()
        q3, q4 = st.columns(2)
        if q3.button("Analytics", use_container_width=True):
            st.session_state["active_page"] = "Analytics"
            st.rerun()
        if q4.button("Exports", use_container_width=True):
            st.session_state["active_page"] = "Exports"
            st.rerun()
