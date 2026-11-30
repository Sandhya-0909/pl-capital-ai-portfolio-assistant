"""AI Chat Assistant section: natural-language Q&A over the portfolio database.

The section is a thin presentation layer. All routing, SQL generation and
exposure maths happen in the existing agent/tools; this module only renders the
answer, the tools that were used, their explanations and the supporting rows.
"""

from __future__ import annotations

import sqlite3

import pandas as pd
import streamlit as st

from src.agent.agent import AgentResponse
from src.ui import theme
from src.ui.agent_service import GEMINI, OFFLINE, build_agent

_EXAMPLES = [
    "How many portfolios do we have in total?",
    "What are the names of all active portfolios?",
    "Which securities are in the Technology sector?",
    "Show me the top 5 holdings by cost basis in the Growth Equity Fund",
    "What are the sector exposures for the Tech Innovation Fund?",
    "Calculate the sector exposure breakdown for international equity",
]


def _render_tool_result(result) -> None:
    """Render a single tool invocation: badge, explanation and supporting rows."""
    theme.render_badges([result.tool], "ok" if result.ok else "fail")
    if result.message:
        st.caption(result.message)
    if not result.ok:
        st.error(result.error or "The tool could not complete this request.")
        return

    if result.columns and result.rows:
        frame = pd.DataFrame(result.rows, columns=result.columns)
        if result.tool == "sector_exposure":
            chart = frame.set_index(result.columns[0])[result.columns[1]]
            st.bar_chart(chart, height=240)
        st.dataframe(frame, use_container_width=True, hide_index=True)
        if result.truncated:
            st.caption("Results were truncated to the maximum row limit.")
    else:
        st.info(result.message or "The query returned no rows.")

    if result.sql:
        with st.expander("Executed SQL (read-only, validated)"):
            st.code(result.sql, language="sql")


_FOLLOWUP_HEADER = "**You might also ask:**"
_INSIGHT_PREFIX = "**Insight:**"
_NOTE_PREFIXES = ("**How this was calculated:**", "**In plain terms:**")


def _split_answer(answer: str) -> list[str]:
    """Split a composed answer into paragraph/table segments (presentation only).

    The agent composes answers as blank-line separated blocks, so the chat can
    present each block with the right styling without touching any agent logic.
    """
    if not answer:
        return []
    return [segment.strip() for segment in answer.split("\n\n") if segment.strip()]


def _is_table(segment: str) -> bool:
    lines = segment.splitlines()
    return len(lines) >= 2 and all(line.lstrip().startswith("|") for line in lines)


def _extract_followups(segment: str) -> list[str]:
    return [line[2:].strip() for line in segment.splitlines() if line.strip().startswith("-")]


def _render_followups(tips: list[str], key_prefix: str) -> None:
    """Render suggested follow-ups as buttons that submit the next question."""
    if not tips:
        return
    st.caption("Suggested follow-ups")
    columns = st.columns(min(len(tips), 2))
    for index, tip in enumerate(tips):
        if columns[index % len(columns)].button(
            tip, key=f"{key_prefix}_followup_{index}", use_container_width=True
        ):
            st.session_state.pending_question = tip


def _render_answer(answer: str, key_prefix: str) -> None:
    """Render an answer with improved typography, tables and insight cards."""
    followups: list[str] = []
    for segment in _split_answer(answer):
        if segment.startswith(_FOLLOWUP_HEADER):
            followups = _extract_followups(segment)
        elif _is_table(segment):
            st.markdown(segment)
        elif segment.startswith(_INSIGHT_PREFIX):
            with st.container(border=True):
                st.markdown(segment)
        elif segment.startswith(_NOTE_PREFIXES):
            st.caption(segment)
        else:
            st.markdown(segment)
    _render_followups(followups, key_prefix)


def _render_response(response: AgentResponse, key_prefix: str = "live") -> None:
    """Render an agent response with tools, explanations and supporting data."""
    if response.answer:
        _render_answer(response.answer, key_prefix)
    if not response.ok:
        st.error(response.error or "The assistant could not answer this question.")

    tools = [r.tool for r in response.tool_results]
    mode_label = "Gemini function calling" if response.mode == "gemini" else "offline routing"
    st.caption(f"Routing mode: {mode_label}  |  tools selected: {', '.join(tools) or 'none'}")
    if response.note.startswith("offline fallback"):
        st.info(
            "Gemini was requested but the call did not succeed, so the deterministic "
            f"offline router answered instead ({response.note})."
        )
    for result in response.tool_results:
        with st.expander(f"Tool: {result.tool}", expanded=False):
            _render_tool_result(result)


def render(conn: sqlite3.Connection) -> None:
    """Render the AI Chat Assistant section."""
    theme.section_title(
        "AI Chat Assistant",
        "Ask questions in plain English. The assistant selects the right tool "
        "(SQL query or exposure calculator), shows what it ran and the rows it used.",
    )

    controls = st.columns([3, 2])
    with controls[0]:
        mode = st.radio(
            "Routing mode",
            options=[OFFLINE, GEMINI],
            index=0,
            horizontal=True,
            help="Offline is deterministic and needs no API key. Gemini uses function calling.",
        )
    with controls[1]:
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    agent, warning = build_agent(mode, conn=conn)
    if warning:
        st.warning(warning)

    st.write("Try one of these:")
    example_cols = st.columns(3)
    for index, example in enumerate(_EXAMPLES):
        if example_cols[index % 3].button(example, key=f"example_{index}", use_container_width=True):
            st.session_state.pending_question = example

    history: list[dict] = st.session_state.setdefault("chat_history", [])

    for index, turn in enumerate(history):
        with st.chat_message(turn["role"]):
            if turn["role"] == "user":
                st.markdown(turn["question"])
            else:
                _render_response(turn["response"], key_prefix=f"turn{index}")

    question = st.chat_input("Ask about portfolios, holdings, sectors, exposure or performance")
    if not question:
        question = st.session_state.pop("pending_question", None)

    if question:
        history.append({"role": "user", "question": question})
        with st.chat_message("user"):
            st.markdown(question)
        # Use the answer's final history index as the widget key prefix so the
        # follow-up button keys stay stable across reruns.
        assistant_index = len(history)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing the question and querying the database..."):
                response = agent.answer(question)
            _render_response(response, key_prefix=f"turn{assistant_index}")
        history.append({"role": "assistant", "response": response})
        st.session_state.chat_history = history
