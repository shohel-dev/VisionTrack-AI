"""Theme-coupled Plotly visualizations driven strictly by real SessionAnalytics data."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.theme import get_plotly_theme, render_empty_state, render_page_header
from core.analytics import SessionAnalytics


def _style_figure(fig: go.Figure, title: str, height: int = 320) -> go.Figure:
    pt = get_plotly_theme()
    fig.update_layout(
        template=pt["template"],
        title=dict(
            text=title,
            font=dict(size=14, color=pt["font_color"], family="Inter, system-ui, sans-serif"),
            y=0.95,
            x=0.0,
        ),
        paper_bgcolor=pt["paper_bgcolor"],
        plot_bgcolor=pt["plot_bgcolor"],
        height=height,
        margin=dict(l=16, r=16, t=64, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            title_text="",
            font=dict(size=12, color=pt["secondary_color"]),
        ),
        font=dict(color=pt["font_color"], family="Inter, system-ui, sans-serif", size=12),
    )
    fig.update_xaxes(
        gridcolor=pt["grid_color"],
        linecolor=pt["grid_color"],
        tickfont=dict(color=pt["secondary_color"], size=11),
        title_font=dict(color=pt["secondary_color"], size=12),
    )
    fig.update_yaxes(
        gridcolor=pt["grid_color"],
        linecolor=pt["grid_color"],
        tickfont=dict(color=pt["secondary_color"], size=11),
        title_font=dict(color=pt["secondary_color"], size=12),
    )
    return fig


def render_overview_trend_chart(analytics: SessionAnalytics) -> None:
    """Render the primary detection activity chart for Overview."""
    pt = get_plotly_theme()
    timeline_df = analytics.to_timeline_dataframe()
    if timeline_df.empty:
        return

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=timeline_df["Frame"],
            y=timeline_df["Frame Detections"],
            mode="lines",
            name="Frame detections",
            line=dict(color=pt["accent"], width=2.2),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)" if pt["template"] == "plotly_white" else "rgba(96, 165, 250, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=timeline_df["Frame"],
            y=timeline_df["Cumulative Unique IDs"],
            mode="lines",
            name="Unique tracks",
            line=dict(color=pt["neutral"], width=1.8, dash="dot"),
        )
    )
    st.plotly_chart(
        _style_figure(fig, "Detection activity and cumulative unique tracks", height=320),
        use_container_width=True,
    )


def render_analytics_page(analytics: SessionAnalytics) -> None:
    """Render the Analytics page from real Pandas session data."""
    summary = analytics.get_summary()
    has_data = analytics.has_data

    render_page_header(
        "Analytics",
        "Session detection distribution, tracking continuity, confidence profile, and CPU throughput",
        status_label=f"{summary['total_processed_frames']} frames analyzed" if has_data else "No session data",
        status_tone="success" if has_data else "neutral",
    )

    if not has_data:
        render_empty_state(
            "No processed session data available",
            "Run live monitoring or process a video in Video Analysis to generate real detection and tracking charts.",
        )
        return

    pt = get_plotly_theme()
    det_df = analytics.to_detections_dataframe()
    timeline_df = analytics.to_timeline_dataframe()

    # Compact 4-card summary strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total detections", f"{summary['total_detections']:,}")
    m2.metric("Unique tracks", f"{summary['unique_tracked_objects']:,}")
    m3.metric("Average confidence", f"{summary['avg_confidence'] * 100:.1f}%")
    m4.metric("Average FPS", f"{summary['avg_fps']:.2f}")

    st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

    # 1. Dominant full-width chart: Detection activity over time
    if not timeline_df.empty:
        fig_activity = go.Figure()
        fig_activity.add_trace(
            go.Scatter(
                x=timeline_df["Timestamp (s)"],
                y=timeline_df["Frame Detections"],
                mode="lines",
                name="Frame detections",
                line=dict(color=pt["accent"], width=2.4),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.08)" if pt["template"] == "plotly_white" else "rgba(96, 165, 250, 0.12)",
            )
        )
        fig_activity.add_trace(
            go.Scatter(
                x=timeline_df["Timestamp (s)"],
                y=timeline_df["Active Tracks"],
                mode="lines",
                name="Active tracks",
                line=dict(color=pt["neutral"], width=1.8),
            )
        )
        fig_activity.update_xaxes(title_text="Timestamp (s)")
        fig_activity.update_yaxes(title_text="Count")
        st.plotly_chart(
            _style_figure(fig_activity, "Detection activity over time", height=320),
            use_container_width=True,
        )

    # 2. Asymmetric pair: Object distribution & Unique tracks
    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        frame_counts = summary.get("class_frame_counts", {})
        unique_counts = summary.get("class_unique_counts", {})
        all_classes = sorted(set(frame_counts.keys()) | set(unique_counts.keys()))
        if all_classes:
            rows = []
            for cls in all_classes:
                rows.append({"Object class": cls, "Metric": "Unique tracks", "Count": unique_counts.get(cls, 0)})
                rows.append({"Object class": cls, "Metric": "Frame detections", "Count": frame_counts.get(cls, 0)})
            comp_df = pd.DataFrame(rows)
            fig_dist = px.bar(
                comp_df,
                x="Object class",
                y="Count",
                color="Metric",
                barmode="group",
                color_discrete_sequence=[pt["accent"], pt["muted"]],
            )
            st.plotly_chart(
                _style_figure(fig_dist, "Object distribution by class", height=320),
                use_container_width=True,
            )
        else:
            st.info("No objects matched the active filters in this session.")

    with c_right:
        if not timeline_df.empty:
            fig_unique = px.line(
                timeline_df,
                x="Frame",
                y="Cumulative Unique IDs",
                color_discrete_sequence=[pt["accent"]],
            )
            fig_unique.update_traces(line=dict(width=2.2))
            st.plotly_chart(
                _style_figure(fig_unique, "Unique tracks accumulation", height=320),
                use_container_width=True,
            )

    # 3. Confidence distribution & Processing FPS
    c3, c4 = st.columns(2)
    with c3:
        if not det_df.empty:
            fig_conf = px.histogram(
                det_df,
                x="Confidence",
                nbins=20,
                range_x=[0.0, 1.0],
                color_discrete_sequence=[pt["accent"]],
            )
            fig_conf.update_yaxes(title_text="Detections")
            st.plotly_chart(
                _style_figure(fig_conf, "Confidence distribution", height=300),
                use_container_width=True,
            )
        else:
            st.info("No detection confidence scores recorded.")

    with c4:
        if not timeline_df.empty:
            fig_fps = go.Figure()
            fig_fps.add_trace(
                go.Scatter(
                    x=timeline_df["Frame"],
                    y=timeline_df["FPS"],
                    mode="lines",
                    name="FPS",
                    line=dict(color=pt["accent"], width=2.0),
                )
            )
            fig_fps.add_trace(
                go.Scatter(
                    x=timeline_df["Frame"],
                    y=timeline_df["Inference (ms)"],
                    mode="lines",
                    name="Inference (ms)",
                    yaxis="y2",
                    line=dict(color=pt["neutral"], width=1.6, dash="dot"),
                )
            )
            fig_fps = _style_figure(fig_fps, "Processing FPS and CPU latency", height=300)
            fig_fps.update_layout(
                yaxis=dict(title="FPS"),
                yaxis2=dict(title="Inference (ms)", overlaying="y", side="right", showgrid=False),
            )
            st.plotly_chart(fig_fps, use_container_width=True)
