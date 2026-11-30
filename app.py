"""PL Capital - AI Portfolio Assistant (Streamlit application).

Launch with:
    streamlit run app.py

Three sections are wired here with sidebar navigation:
    * AI Chat Assistant        - natural-language Q&A (reuses PortfolioAgent)
    * Portfolio Analytics      - database-backed dashboard
    * Agent Evaluation Center  - scores the agent (reuses the evaluator)

This is a presentation layer only; all logic lives in the reusable packages
under ``src`` so the CLI and evaluator keep working independently.
"""

from __future__ import annotations

import sqlite3

import streamlit as st

from src.config import DB_PATH
from src.db.connection import DatabaseNotFoundError, read_only_connection
from src.ui import data_access, theme
from src.ui.sections import chat, dashboard, evaluation

CHAT = "AI Portfolio Assistant"
DASHBOARD = "Portfolio Analytics Dashboard"
EVALUATION = "Agent Evaluation Center"
SECTIONS = [CHAT, DASHBOARD, EVALUATION]


def _sidebar(conn: sqlite3.Connection) -> str:
    """Render sidebar navigation and status; return the selected section."""
    with st.sidebar:
        st.markdown("### PL Capital")
        st.caption("AI Portfolio Assistant")
        st.divider()
        section = st.radio("Navigate", SECTIONS, label_visibility="collapsed")
        st.divider()
        overview = data_access.portfolio_overview(conn)
        st.caption("Database status")
        st.write(
            f"- {overview['n_portfolios']} portfolios "
            f"({overview['n_active']} active)\n"
            f"- {overview['n_securities']} securities "
            f"({overview['n_stocks']} stocks / {overview['n_bonds']} bonds)\n"
            f"- Total AUM {theme.money(overview['total_aum'])}"
        )
    return section


def main() -> None:
    st.set_page_config(
        page_title="PL Capital - AI Portfolio Assistant",
        page_icon=":bar_chart:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    theme.inject_theme()

    try:
        conn = read_only_connection(DB_PATH)
    except DatabaseNotFoundError:
        theme.page_title("PL Capital - AI Portfolio Assistant")
        st.error(
            "The portfolio database was not found. Build it first with:\n\n"
            "```\npython -m src.db.build_db\n```"
        )
        return

    try:
        section = _sidebar(conn)
        theme.page_title(
            "AI Portfolio Assistant",
            "Interactive analytics over the portfolio database.",
        )
        if section == CHAT:
            chat.render(conn)
        elif section == DASHBOARD:
            dashboard.render(conn)
        else:
            evaluation.render(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
