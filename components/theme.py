"""Centralized Light/Dark design system tokens, CSS injection, and UI primitives for VisionTrack AI."""

from __future__ import annotations

from dataclasses import dataclass
import html
from typing import Literal

import streamlit as st


ThemeMode = Literal["light", "dark"]


@dataclass(frozen=True)
class ThemeTokens:
    """Color and surface tokens derived from the VisionTrack design direction."""

    mode: ThemeMode
    bg: str
    surface: str
    surface_secondary: str
    text_primary: str
    text_secondary: str
    text_muted: str
    border: str
    accent: str
    accent_hover: str
    accent_subtle: str
    accent_text_on: str
    success: str
    warning: str
    error: str
    shadow_sm: str
    chart_grid: str
    chart_neutral: str
    chart_muted: str


LIGHT_THEME = ThemeTokens(
    mode="light",
    bg="#F5F7FA",
    surface="#FFFFFF",
    surface_secondary="#F1F5F9",
    text_primary="#111827",
    text_secondary="#64748B",
    text_muted="#64748B",
    border="#E2E8F0",
    accent="#2563EB",
    accent_hover="#1D4ED8",
    accent_subtle="rgba(37, 99, 235, 0.08)",
    accent_text_on="#FFFFFF",
    success="#16A34A",
    warning="#D97706",
    error="#DC2626",
    shadow_sm="0 1px 2px rgba(15, 23, 42, 0.04)",
    chart_grid="#E2E8F0",
    chart_neutral="#64748B",
    chart_muted="#CBD5E1",
)

DARK_THEME = ThemeTokens(
    mode="dark",
    bg="#0B1220",
    surface="#151F30",
    surface_secondary="#1C293B",
    text_primary="#F8FAFC",
    text_secondary="#94A3B8",
    text_muted="#94A3B8",
    border="#293548",
    accent="#60A5FA",
    accent_hover="#3B82F6",
    accent_subtle="rgba(96, 165, 250, 0.12)",
    accent_text_on="#0B1220",
    success="#22C55E",
    warning="#F59E0B",
    error="#F87171",
    shadow_sm="none",
    chart_grid="#293548",
    chart_neutral="#94A3B8",
    chart_muted="#334155",
)


def get_active_theme() -> ThemeTokens:
    """Return active ThemeTokens, defaulting to Light theme."""
    mode = st.session_state.get("theme_mode", "light")
    return DARK_THEME if mode == "dark" else LIGHT_THEME


def inject_theme_css(tokens: ThemeTokens) -> None:
    """Apply centralized, contrast-verified Light or Dark CSS variables cleanly."""
    # Lucide 16px stroke=1.5 SVG data URIs for the 8 sidebar navigation routes
    nav_svgs = [
        # 1. Overview (layout-grid)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1'/%3E%3C/svg%3E",
        # 2. Live Monitor (video)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='m16 13 5.223 3.482a.5.5 0 0 0 .777-.416V7.87a.5.5 0 0 0-.752-.432L16 10.5'/%3E%3Crect x='2' y='6' width='14' height='12' rx='2'/%3E%3C/svg%3E",
        # 3. Video Analysis (film)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect width='18' height='18' x='3' y='3' rx='2'/%3E%3Cpath d='M7 3v18'/%3E%3Cpath d='M3 7.5h4'/%3E%3Cpath d='M3 12h18'/%3E%3Cpath d='M3 16.5h4'/%3E%3Cpath d='M17 3v18'/%3E%3Cpath d='M17 7.5h4'/%3E%3Cpath d='M17 16.5h4'/%3E%3C/svg%3E",
        # 4. Detection Lab (sliders-horizontal)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='21' x2='14' y1='4' y2='4'/%3E%3Cline x1='10' x2='3' y1='4' y2='4'/%3E%3Cline x1='21' x2='12' y1='12' y2='12'/%3E%3Cline x1='8' x2='3' y1='12' y2='12'/%3E%3Cline x1='21' x2='16' y1='20' y2='20'/%3E%3Cline x1='12' x2='3' y1='20' y2='20'/%3E%3Cline x1='14' x2='14' y1='2' y2='6'/%3E%3Cline x1='8' x2='8' y1='10' y2='14'/%3E%3Cline x1='16' x2='16' y1='18' y2='22'/%3E%3C/svg%3E",
        # 5. Track History (crosshair)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='10'/%3E%3Cline x1='22' x2='18' y1='12' y2='12'/%3E%3Cline x1='6' x2='2' y1='12' y2='12'/%3E%3Cline x1='12' x2='12' y1='6' y2='2'/%3E%3Cline x1='12' x2='12' y1='22' y2='18'/%3E%3C/svg%3E",
        # 6. Analytics (bar-chart-2)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' x2='18' y1='20' y2='10'/%3E%3Cline x1='12' x2='12' y1='20' y2='4'/%3E%3Cline x1='6' x2='6' y1='20' y2='14'/%3E%3C/svg%3E",
        # 7. Exports (download)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4'/%3E%3Cpolyline points='7 10 12 15 17 10'/%3E%3Cline x1='12' x2='12' y1='15' y2='3'/%3E%3C/svg%3E",
        # 8. Settings (settings)
        "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.75' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z'/%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3C/svg%3E",
    ]
    nav_icon_css = "\n".join(
        f"""
        [data-testid="stSidebar"] [role="radiogroup"][aria-label="Navigation"] label:nth-of-type({i + 1}) p::before {{
            content: "";
            display: inline-block;
            width: 16px;
            height: 16px;
            min-width: 16px;
            margin-right: 10px;
            vertical-align: -3px;
            background-color: currentColor;
            -webkit-mask: url("data:image/svg+xml,{svg}") no-repeat center / contain;
            mask: url("data:image/svg+xml,{svg}") no-repeat center / contain;
        }}
        """
        for i, svg in enumerate(nav_svgs)
    )

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

        :root {{
            --vt-bg: {tokens.bg};
            --vt-surface: {tokens.surface};
            --vt-surface-2: {tokens.surface_secondary};
            --vt-text: {tokens.text_primary};
            --vt-text-2: {tokens.text_secondary};
            --vt-border: {tokens.border};
            --vt-accent: {tokens.accent};
            --vt-accent-hover: {tokens.accent_hover};
            --vt-accent-subtle: {tokens.accent_subtle};
            --vt-accent-on: {tokens.accent_text_on};
            --vt-success: {tokens.success};
            --vt-warning: {tokens.warning};
            --vt-error: {tokens.error};
            --vt-shadow: {tokens.shadow_sm};
        }}

        html, body, [class*="css"], .stApp {{
            font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
            color: var(--vt-text);
        }}

        .stApp {{
            background-color: var(--vt-bg) !important;
            color: var(--vt-text) !important;
        }}

        .block-container {{
            max-width: 1480px;
            padding-top: 24px !important;
            padding-bottom: 32px !important;
            padding-left: 32px !important;
            padding-right: 32px !important;
        }}

        [data-testid="stHeader"] {{
            background-color: var(--vt-bg) !important;
            border-bottom: 1px solid var(--vt-border);
        }}

        [data-testid="stHeader"] button,
        [data-testid="stHeader"] svg {{
            color: var(--vt-text-2) !important;
        }}

        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: var(--vt-surface) !important;
            border-right: 1px solid var(--vt-border) !important;
        }}

        [data-testid="stSidebar"] > div:first-child {{
            padding: 16px 16px 20px 16px;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] {{
            gap: 4px;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label {{
            height: 36px;
            padding: 0 12px !important;
            margin: 0 !important;
            border-radius: 8px;
            border: 1px solid transparent;
            display: flex;
            align-items: center;
            transition: background-color 150ms cubic-bezier(0.22, 1, 0.36, 1), border-color 150ms cubic-bezier(0.22, 1, 0.36, 1);
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{
            display: none !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label p {{
            font-size: 14px !important;
            font-weight: 500 !important;
            color: var(--vt-text-2) !important;
            margin: 0 !important;
            line-height: 20px !important;
            display: flex;
            align-items: center;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {{
            background-color: var(--vt-surface-2) !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:hover p {{
            color: var(--vt-text) !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
            background-color: var(--vt-accent-subtle) !important;
            border-color: var(--vt-border) !important;
        }}

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
            color: var(--vt-accent) !important;
            font-weight: 600 !important;
        }}

        {nav_icon_css}

        /* Typography & headings */
        h1, h2, h3, h4 {{
            color: var(--vt-text) !important;
            font-weight: 500 !important;
            letter-spacing: -0.01em !important;
        }}

        p, span, label, li {{
            color: var(--vt-text);
        }}

        [data-testid="stCaptionContainer"] p,
        .stCaption {{
            color: var(--vt-text-2) !important;
            font-size: 13px !important;
            line-height: 20px !important;
        }}

        /* Controls & inputs */
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div,
        [data-baseweb="popover"],
        [data-baseweb="popover"] > div,
        [role="listbox"],
        [role="option"],
        [data-testid="stFileUploaderDropzone"],
        [data-testid="stExpander"] {{
            background-color: var(--vt-surface) !important;
            border-color: var(--vt-border) !important;
            color: var(--vt-text) !important;
            border-radius: 8px !important;
        }}

        [role="option"]:hover,
        [role="option"][aria-selected="true"] {{
            background-color: var(--vt-surface-2) !important;
            color: var(--vt-text) !important;
        }}

        [data-testid="stWidgetLabel"] p,
        [data-testid="stCheckbox"] label p,
        [data-testid="stRadio"] label p,
        [data-testid="stTickBar"] span {{
            color: var(--vt-text) !important;
        }}

        [data-testid="stFileUploaderDropzone"] section,
        [data-testid="stFileUploaderDropzone"] small {{
            color: var(--vt-text-2) !important;
        }}

        [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {{
            background-color: var(--vt-surface) !important;
            color: var(--vt-text) !important;
            border: 1px solid var(--vt-border);
            border-radius: 8px;
        }}

        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {{
            color: var(--vt-text) !important;
            font-weight: 500 !important;
        }}

        /* Buttons */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFormSubmitButton"] > button {{
            min-height: 36px;
            padding: 8px 16px;
            border-radius: 8px !important;
            font-size: 14px !important;
            font-weight: 500 !important;
            border: 1px solid var(--vt-border) !important;
            background-color: var(--vt-surface) !important;
            color: var(--vt-text) !important;
            box-shadow: var(--vt-shadow) !important;
            transition: background-color 150ms cubic-bezier(0.22, 1, 0.36, 1), border-color 150ms cubic-bezier(0.22, 1, 0.36, 1) !important;
        }}

        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {{
            background-color: var(--vt-surface-2) !important;
            border-color: var(--vt-accent) !important;
        }}

        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
            background-color: var(--vt-accent) !important;
            border-color: var(--vt-accent) !important;
            color: var(--vt-accent-on) !important;
        }}

        .stButton > button[kind="primary"] p,
        .stDownloadButton > button[kind="primary"] p,
        [data-testid="stFormSubmitButton"] > button[kind="primary"] p {{
            color: var(--vt-accent-on) !important;
        }}

        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {{
            background-color: var(--vt-accent-hover) !important;
            border-color: var(--vt-accent-hover) !important;
        }}

        /* Tabs */
        [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid var(--vt-border);
        }}

        [data-baseweb="tab"] {{
            color: var(--vt-text-2) !important;
            font-weight: 500 !important;
            padding: 8px 12px !important;
        }}

        [data-baseweb="tab"][aria-selected="true"] {{
            color: var(--vt-accent) !important;
            border-bottom-color: var(--vt-accent) !important;
        }}

        /* Native Streamlit Metrics */
        div[data-testid="stMetric"] {{
            background-color: var(--vt-surface) !important;
            border: 1px solid var(--vt-border) !important;
            border-radius: 12px !important;
            padding: 12px 16px !important;
            box-shadow: var(--vt-shadow) !important;
        }}

        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {{
            color: var(--vt-text-2) !important;
            font-size: 12px !important;
            font-weight: 500 !important;
        }}

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            color: var(--vt-text) !important;
            font-size: 24px !important;
            font-weight: 500 !important;
            font-variant-numeric: tabular-nums !important;
        }}

        /* Tables / DataFrames */
        [data-testid="stDataFrame"] {{
            border: 1px solid var(--vt-border) !important;
            border-radius: 12px !important;
            overflow: hidden;
        }}

        /* Theme-consistent data tables */
        .vt-table-wrap {{
            width: 100%;
            overflow-x: auto;
            background-color: var(--vt-surface);
            border: 1px solid var(--vt-border);
            border-radius: 12px;
            box-shadow: var(--vt-shadow);
        }}

        .vt-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            line-height: 20px;
            font-variant-numeric: tabular-nums;
        }}

        .vt-table th {{
            text-align: left;
            padding: 10px 12px;
            font-weight: 500;
            font-size: 12px;
            color: var(--vt-text-2);
            background-color: var(--vt-surface-2);
            border-bottom: 1px solid var(--vt-border);
            white-space: nowrap;
        }}

        .vt-table td {{
            padding: 10px 12px;
            color: var(--vt-text);
            border-bottom: 1px solid var(--vt-border);
            white-space: nowrap;
        }}

        .vt-table tbody tr:last-child td {{
            border-bottom: none;
        }}

        .vt-table tbody tr:hover td {{
            background-color: var(--vt-surface-2);
        }}

        .vt-export-card {{
            min-height: 96px;
            margin-bottom: 8px;
        }}

        /* Reusable VisionTrack Components */
        .vt-page-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 0 16px 0;
            margin-bottom: 20px;
            border-bottom: 1px solid var(--vt-border);
        }}

        .vt-page-title {{
            font-size: 24px;
            line-height: 32px;
            font-weight: 600;
            color: var(--vt-text);
            margin: 0;
        }}

        .vt-page-subtitle {{
            font-size: 13px;
            line-height: 20px;
            color: var(--vt-text-2);
            margin: 4px 0 0 0;
        }}

        .vt-status-chip {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 6px 12px;
            border-radius: 8px;
            background-color: var(--vt-surface);
            border: 1px solid var(--vt-border);
            font-size: 12px;
            font-weight: 500;
            color: var(--vt-text-2);
            font-variant-numeric: tabular-nums;
        }}

        .vt-status-dot {{
            width: 6px;
            height: 6px;
            border-radius: 50%;
            display: inline-block;
        }}

        .vt-card {{
            background-color: var(--vt-surface);
            border: 1px solid var(--vt-border);
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: var(--vt-shadow);
        }}

        .vt-kpi-label {{
            font-size: 12px;
            line-height: 16px;
            font-weight: 500;
            color: var(--vt-text-2);
            margin-bottom: 8px;
        }}

        .vt-kpi-value {{
            font-size: 28px;
            line-height: 32px;
            font-weight: 500;
            color: var(--vt-text);
            font-variant-numeric: tabular-nums;
        }}

        .vt-kpi-value.accent {{
            color: var(--vt-accent);
        }}

        .vt-kpi-sub {{
            font-size: 12px;
            line-height: 16px;
            color: var(--vt-text-2);
            margin-top: 8px;
        }}

        .vt-video-shell {{
            background-color: var(--vt-surface);
            border: 1px solid var(--vt-border);
            border-radius: 12px;
            padding: 12px;
            box-shadow: var(--vt-shadow);
        }}

        .vt-video-bar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 4px 10px 4px;
            margin-bottom: 8px;
            border-bottom: 1px solid var(--vt-border);
            font-size: 12px;
            color: var(--vt-text-2);
            font-variant-numeric: tabular-nums;
        }}

        .vt-empty-state {{
            background-color: var(--vt-surface);
            border: 1px solid var(--vt-border);
            border-radius: 12px;
            padding: 32px 24px;
            text-align: center;
            box-shadow: var(--vt-shadow);
        }}

        .vt-empty-title {{
            font-size: 16px;
            font-weight: 500;
            color: var(--vt-text);
            margin: 0 0 8px 0;
        }}

        .vt-empty-body {{
            font-size: 13px;
            line-height: 20px;
            color: var(--vt-text-2);
            max-width: 520px;
            margin: 0 auto;
        }}

        .vt-section-title {{
            font-size: 15px;
            line-height: 20px;
            font-weight: 500;
            color: var(--vt-text);
            margin: 0 0 8px 0;
        }}

        .vt-kv-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
            border-bottom: 1px solid var(--vt-border);
            font-size: 13px;
            font-variant-numeric: tabular-nums;
        }}

        .vt-kv-row:last-child {{
            border-bottom: none;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(
    title: str,
    subtitle: str,
    *,
    status_label: str = "Standby",
    status_tone: Literal["neutral", "success", "warning", "error"] = "neutral",
) -> None:
    """Render standardized enterprise page header with live operational status dot."""
    tokens = get_active_theme()
    dot_color = {
        "neutral": tokens.text_secondary,
        "success": tokens.success,
        "warning": tokens.warning,
        "error": tokens.error,
    }.get(status_tone, tokens.text_secondary)

    st.markdown(
        f"""
        <div class="vt-page-header">
            <div>
                <h1 class="vt-page-title">{html.escape(title)}</h1>
                <p class="vt-page-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div class="vt-status-chip">
                <span class="vt-status-dot" style="background-color:{dot_color};"></span>
                <span>{html.escape(status_label)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    caption: str,
    *,
    highlight: bool = False,
) -> str:
    """Return HTML markup for a flat hairline metric card."""
    cls = "vt-kpi-value accent" if highlight else "vt-kpi-value"
    return f"""
    <div class="vt-card">
        <div class="vt-kpi-label">{html.escape(label)}</div>
        <div class="{cls}">{html.escape(value)}</div>
        <div class="vt-kpi-sub">{html.escape(caption)}</div>
    </div>
    """


def render_empty_state(title: str, description: str) -> None:
    """Render a calm, border-framed empty state without decorative clutter."""
    st.markdown(
        f"""
        <div class="vt-empty-state">
            <div class="vt-empty-title">{html.escape(title)}</div>
            <div class="vt-empty-body">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_data_table(df, *, max_rows: int = 200) -> str:
    """Return theme-aware HTML table markup with tabular figures and distinct header/hover states."""
    if df is None or df.empty:
        return ""
    subset = df.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in subset.columns)
    rows_html = []
    for _, row in subset.iterrows():
        cells = "".join(f"<td>{html.escape(str(row[col]))}</td>" for col in subset.columns)
        rows_html.append(f"<tr>{cells}</tr>")
    return (
        '<div class="vt-table-wrap"><table class="vt-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def get_plotly_theme() -> dict[str, object]:
    """Return theme-synchronized Plotly layout properties."""
    t = get_active_theme()
    return {
        "template": "plotly_dark" if t.mode == "dark" else "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": t.surface,
        "font_color": t.text_primary,
        "secondary_color": t.text_secondary,
        "grid_color": t.chart_grid,
        "accent": t.accent,
        "neutral": t.chart_neutral,
        "muted": t.chart_muted,
        "success": t.success,
        "warning": t.warning,
    }
