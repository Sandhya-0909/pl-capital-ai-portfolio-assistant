"""Agent Evaluation Center section.

Reuses the existing deterministic evaluator (``src.evaluation.evaluator``) which
runs every ground-truth question through the real agent and grades tool choice
and answer correctness. No result is hardcoded - the report is computed on demand.
"""

from __future__ import annotations

import sqlite3

import pandas as pd
import streamlit as st

from src.ui import theme
from src.ui.agent_service import GEMINI, OFFLINE, build_agent


def _outcomes_frame(report) -> pd.DataFrame:
    rows = []
    for outcome in report.outcomes:
        rows.append(
            {
                "Q": outcome.question_id,
                "Status": "PASS" if outcome.passed else "FAIL",
                "Type": outcome.question_type,
                "Difficulty": outcome.difficulty,
                "Expected tool": outcome.expected_tool,
                "Tool used": ", ".join(outcome.actual_tools) or "none",
                "Question": outcome.question,
                "Detail": outcome.detail,
            }
        )
    return pd.DataFrame(rows)


def _breakdown_frame(groups: dict) -> pd.DataFrame:
    rows = [
        {"Group": name, "Total": bucket["total"], "Passed": bucket["passed"],
         "Accuracy %": round(bucket["accuracy"] * 100, 1)}
        for name, bucket in groups.items()
    ]
    return pd.DataFrame(rows)


def render(conn: sqlite3.Connection) -> None:
    """Render the Agent Evaluation Center."""
    theme.section_title(
        "Agent Evaluation Center",
        "Runs each ground-truth question through the real portfolio agent and "
        "verifies tool selection and answer correctness against the source data. "
        "Results are computed live - nothing here is hardcoded.",
    )

    controls = st.columns([3, 1])
    with controls[0]:
        mode = st.radio(
            "Routing mode",
            options=[OFFLINE, GEMINI],
            index=0,
            horizontal=True,
            key="eval_mode",
        )
    with controls[1]:
        run = st.button("Run evaluation", type="primary", use_container_width=True)

    report_key = f"evaluation_report_{mode}"
    if run:
        agent, warning = build_agent(mode, conn=conn)
        if warning:
            st.warning(warning)
        with st.spinner("Evaluating all ground-truth questions through the agent..."):
            from src.evaluation.evaluator import evaluate_all

            st.session_state[report_key] = evaluate_all(agent=agent, conn=conn)

    report = st.session_state.get(report_key)
    if report is None:
        st.info("Click *Run evaluation* to score the agent against the ground-truth dataset.")
        return

    st.divider()
    theme.section_title("Summary")
    metrics = st.columns(5)
    metrics[0].metric("Accuracy", f"{report.accuracy * 100:.1f}%")
    metrics[1].metric("Passed / Total", f"{report.passed} / {report.total}")
    metrics[2].metric("Failed", report.failed)
    metrics[3].metric("Tool selection", f"{report.tool_selection_accuracy * 100:.1f}%")
    metrics[4].metric("Answer correctness", f"{report.answer_accuracy * 100:.1f}%")

    left, right = st.columns(2)
    with left:
        theme.section_title("By question type")
        st.dataframe(_breakdown_frame(report.by_type()), use_container_width=True, hide_index=True)
    with right:
        theme.section_title("By difficulty")
        st.dataframe(
            _breakdown_frame(report.by_difficulty()), use_container_width=True, hide_index=True
        )

    theme.section_title("Per-question results")
    st.dataframe(_outcomes_frame(report), use_container_width=True, hide_index=True)

    failures = report.failures()
    if failures:
        theme.section_title("Failures")
        for outcome in failures:
            st.error(
                f"Q{outcome.question_id} ({outcome.question_type}): "
                f"{outcome.detail or 'incorrect answer'}  \n"
                f"Expected: {outcome.expected_summary}  \n"
                f"Got: {outcome.actual_summary}"
            )
    else:
        st.success("All questions passed.")
