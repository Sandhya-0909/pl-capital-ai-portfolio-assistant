"""Shared styling helpers for the Streamlit app (financial-services look)."""

from __future__ import annotations

import streamlit as st

from src.formatting import money as _format_money

NAVY = "#0F4C81"
INK = "#1B2A41"
MUTED = "#5A6B7B"

_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1320px; }
    .app-title { font-size: 1.9rem; font-weight: 800; color: #0F4C81; margin: 0; letter-spacing: -0.02em; }
    .app-subtitle { color: #5A6B7B; margin: 0.15rem 0 0.6rem 0; font-size: 0.95rem; }
    .section-title { font-size: 1.2rem; font-weight: 700; color: #1B2A41; margin: 0.4rem 0 0.2rem 0; }
    .section-note { color: #5A6B7B; font-size: 0.88rem; margin-bottom: 0.6rem; }
    .card {
        background: #FFFFFF; border: 1px solid #E3E8EF; border-radius: 12px;
        padding: 0.9rem 1.1rem; box-shadow: 0 1px 2px rgba(16,24,40,0.04);
    }
    .badge {
        display: inline-block; padding: 0.14rem 0.6rem; margin: 0.1rem 0.3rem 0.1rem 0;
        border-radius: 999px; background: #E7EEF7; color: #0F4C81;
        font-size: 0.76rem; font-weight: 700; border: 1px solid #CBD8E7;
    }
    .badge-ok { background: #E3F4EA; color: #1B7F4B; border-color: #BFE3CD; }
    .badge-fail { background: #FCE8E8; color: #B3261E; border-color: #F2C6C6; }
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #FBFCFE 100%);
        border: 1px solid #E0E7F0; border-radius: 14px;
        padding: 0.72rem 0.9rem; box-shadow: 0 3px 10px rgba(16,24,40,0.035);
    }
    div[data-testid="stMetricLabel"] { color: #586A7C; font-size: 0.82rem; }
    div[data-testid="stMetricValue"] {
        font-weight: 750; color: #0F4C81;
        font-size: clamp(1.05rem, 2.2vw, 1.8rem);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #E1E8F0; border-radius: 14px;
        box-shadow: 0 3px 12px rgba(16,24,40,0.035);
    }
    div[data-testid="stDataFrame"] { border: 1px solid #E1E8F0; border-radius: 10px; }
    section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E3E8EF; }
    .dashboard-kicker {
        color: #5A6B7B; font-size: 0.78rem; font-weight: 750;
        letter-spacing: 0.08em; text-transform: uppercase; margin: 0 0 0.25rem 0;
    }
    .dashboard-date {
        display: inline-block; padding: 0.28rem 0.65rem; border-radius: 999px;
        background: #EAF2F8; color: #35536E; border: 1px solid #D7E4EF;
        font-size: 0.78rem; font-weight: 650;
    }
    .dashboard-note {
        color: #5A6B7B; font-size: 0.83rem; line-height: 1.5;
        padding-top: 0.25rem;
    }
    .dashboard-insight-title { color: #0F4C81; font-weight: 750; font-size: 1.02rem; }
    @media (max-width: 800px) {
        .block-container { padding-left: 1rem; padding-right: 1rem; }
        div[data-testid="stHorizontalBlock"] { flex-wrap: wrap; gap: 0.6rem; }
        div[data-testid="column"] { min-width: min(100%, 280px) !important; flex: 1 1 280px !important; }
    }

    /* --- AI chat: typography, headings, financial tables, insight cards --- */
    div[data-testid="stChatMessage"] { padding: 0.25rem 0.1rem; }
    div[data-testid="stChatMessage"] .stMarkdown { font-size: 0.95rem; }
    div[data-testid="stChatMessage"] .stMarkdown p { margin: 0 0 0.35rem 0; line-height: 1.55; }
    div[data-testid="stChatMessage"] .stMarkdown h1,
    div[data-testid="stChatMessage"] .stMarkdown h2,
    div[data-testid="stChatMessage"] .stMarkdown h3,
    div[data-testid="stChatMessage"] .stMarkdown h4 { color: #0F4C81; margin: 0.2rem 0 0.3rem 0; }
    div[data-testid="stChatMessage"] strong { color: #1B2A41; font-weight: 650; }
    div[data-testid="stChatMessage"] table {
        border-collapse: collapse; width: 100%; margin: 0.35rem 0 0.25rem 0;
        font-size: 0.85rem; border: 1px solid #E3E8EF; border-radius: 8px; overflow: hidden;
    }
    div[data-testid="stChatMessage"] th {
        background: #0F4C81; color: #FFFFFF; text-align: left;
        padding: 0.42rem 0.7rem; border: 1px solid #0F4C81; font-weight: 600;
        white-space: nowrap;
    }
    div[data-testid="stChatMessage"] td {
        padding: 0.35rem 0.7rem; border: 1px solid #E3E8EF; color: #1B2A41;
    }
    div[data-testid="stChatMessage"] tbody tr:nth-child(even) { background: #F6F9FC; }
    div[data-testid="stChatMessage"] blockquote {
        border-left: 3px solid #0F4C81; background: #F6F9FC;
        margin: 0.25rem 0; padding: 0.35rem 0.85rem; color: #5A6B7B;
    }
    div[data-testid="stChatMessage"] div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid #D6E0EC; background: #F6F9FC; border-radius: 10px;
    }
</style>
"""


def inject_theme() -> None:
    """Inject the base stylesheet once per page render."""
    st.markdown(_CSS, unsafe_allow_html=True)


def page_title(title: str, subtitle: str = "") -> None:
    """Render the application/page title block."""
    st.markdown(f"<p class='app-title'>{title}</p>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<p class='app-subtitle'>{subtitle}</p>", unsafe_allow_html=True)


def section_title(title: str, note: str = "") -> None:
    """Render a section heading with an optional explanatory note."""
    st.markdown(f"<p class='section-title'>{title}</p>", unsafe_allow_html=True)
    if note:
        st.markdown(f"<p class='section-note'>{note}</p>", unsafe_allow_html=True)


def badges(labels: list[str], variant: str = "") -> str:
    """Return HTML for a row of pill badges (``variant`` = '' | 'ok' | 'fail')."""
    cls = f"badge badge-{variant}" if variant else "badge"
    return " ".join(f"<span class='{cls}'>{label}</span>" for label in labels)


def render_badges(labels: list[str], variant: str = "") -> None:
    """Render badges directly into the page."""
    if labels:
        st.markdown(badges(labels, variant), unsafe_allow_html=True)


def money(value: float | None) -> str:
    """Format a number as a compact USD amount (delegates to shared formatter)."""
    return _format_money(value)
