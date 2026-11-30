"""Phase 5 tests: the deterministic agent evaluator and its CLI."""

from __future__ import annotations

import json
import sqlite3

import pytest

from src.agent.agent import AgentResponse, PortfolioAgent
from src.agent.llm_client import ToolCall
from src.analytics.exposure import sector_exposure_for_portfolio
from src.cli.evaluate_cli import main as evaluate_main
from src.evaluation.evaluator import (
    TYPE_TO_TOOL,
    compare_exposure,
    compare_results,
    evaluate_all,
    evaluate_question,
    load_questions,
    reference_exposure,
)
from src.tools.base import ToolResult
from src.tools.sql_tool import extract_portfolio_name

QUESTIONS = load_questions()
BY_ID = {q["id"]: q for q in QUESTIONS}


# --- stubs -------------------------------------------------------------------

class StaticClient:
    """Gemini stub returning a fixed list of tool calls."""

    def __init__(self, calls: list[ToolCall]) -> None:
        self._calls = calls

    def select_tools(self, question, function_declarations):  # noqa: ANN001
        return self._calls


class EchoSqlClient:
    """Gemini stub that always routes the question to the SQL tool."""

    def select_tools(self, question, function_declarations):  # noqa: ANN001
        return [ToolCall("sql_query", {"question": question})]


class FakeAgent:
    """Agent stub returning a canned response (for answer-mismatch tests)."""

    def __init__(self, response: AgentResponse) -> None:
        self._response = response

    def answer(self, question: str) -> AgentResponse:  # noqa: ARG002
        return self._response


# --- comparison helpers (unit) -----------------------------------------------

def test_table_comparison_is_order_independent() -> None:
    ok, detail = compare_results([[1], [2]], [[2], [1]], "table")
    assert ok and detail == ""


def test_table_comparison_detects_missing_row() -> None:
    ok, detail = compare_results([[1], [2]], [[1]], "table")
    assert not ok and "expected" in detail


def test_table_comparison_numeric_tolerance() -> None:
    ok, _ = compare_results([[1.0000001]], [[1.0]], "table")
    assert ok


def test_single_value_comparison_tolerance() -> None:
    ok, _ = compare_results([[13.0]], [[13]], "single_value")
    assert ok
    bad, detail = compare_results([[13.0]], [[13.01]], "single_value")
    assert not bad and "13" in detail


def test_list_comparison_is_set_based() -> None:
    ok, _ = compare_results([["a"], ["b"]], [["b"], ["a"]], "list")
    assert ok
    bad, detail = compare_results([["a"], ["b"]], [["a"]], "list")
    assert not bad and "missing" in detail


def test_compare_exposure_ok_and_mismatch() -> None:
    ok, _ = compare_exposure({"Technology": 100.0}, {"Technology": 100.0})
    assert ok
    bad_sectors, detail = compare_exposure({"Technology": 60.0}, {"Energy": 60.0})
    assert not bad_sectors and "sector set" in detail
    bad_value, detail = compare_exposure({"Technology": 100.0}, {"Technology": 90.0})
    assert not bad_value and "Technology" in detail


# --- independent exposure reference (unit) -----------------------------------

def test_type_to_tool_mapping() -> None:
    assert TYPE_TO_TOOL["text2sql"] == "sql_query"
    assert TYPE_TO_TOOL["exposure_calculator"] == "sector_exposure"


@pytest.mark.parametrize("qid", [9, 10])
def test_reference_exposure_matches_tool(conn: sqlite3.Connection, qid: int) -> None:
    name = BY_ID[qid]["ground_truth"]["parameters"]["portfolio_name"]
    reference = reference_exposure(name)
    tool = sector_exposure_for_portfolio(portfolio_name=name, conn=conn)
    actual = {b.sector_name: b.percentage for b in tool.breakdown}
    assert set(reference) == set(actual)
    for sector, value in reference.items():
        assert abs(actual[sector] - value) < 0.01


def test_reference_exposure_sums_to_100(conn: sqlite3.Connection) -> None:
    reference = reference_exposure("International Equity Fund")
    assert abs(sum(reference.values()) - 100.0) < 0.01


def test_reference_exposure_unknown_portfolio_raises() -> None:
    with pytest.raises(ValueError):
        reference_exposure("Nonexistent Fund")


# --- portfolio name resolution (requirement 7) -------------------------------

@pytest.mark.parametrize(
    "question, expected",
    [
        ("Calculate the sector exposure breakdown for international equity",
         "International Equity Fund"),
        ("What are the sector exposures for the Tech Innovation Fund?",
         "Tech Innovation Fund"),
        ("Show me the top 5 holdings by cost basis in the Growth Equity Fund",
         "Growth Equity Fund"),
        ("TECH INNOVATION FUND sector exposure", "Tech Innovation Fund"),
    ],
)
def test_portfolio_name_resolution(
    conn: sqlite3.Connection, question: str, expected: str
) -> None:
    assert extract_portfolio_name(question, conn) == expected


def test_portfolio_name_resolution_returns_none(conn: sqlite3.Connection) -> None:
    assert extract_portfolio_name("How many portfolios are there?", conn) is None


# --- full evaluation (integration) -------------------------------------------

def test_evaluate_all_offline_all_pass(conn: sqlite3.Connection) -> None:
    report = evaluate_all(
        agent=PortfolioAgent(client=None, conn=conn, mode="offline"), conn=conn
    )
    assert report.total == len(QUESTIONS)
    assert report.passed == report.total
    assert report.failed == 0
    assert report.accuracy == 1.0
    assert report.tool_selection_accuracy == 1.0
    assert report.answer_accuracy == 1.0


def test_report_outcomes_have_expected_fields(conn: sqlite3.Connection) -> None:
    report = evaluate_all(conn=conn)
    assert len(report.outcomes) == len(QUESTIONS)
    for outcome in report.outcomes:
        assert outcome.expected_tool == TYPE_TO_TOOL[outcome.question_type]
        assert outcome.actual_tools == [outcome.expected_tool]
        assert outcome.expected_summary
        assert outcome.actual_summary


def test_report_by_type_and_difficulty(conn: sqlite3.Connection) -> None:
    report = evaluate_all(conn=conn)
    by_type = report.by_type()
    assert set(by_type) == {"text2sql", "exposure_calculator"}
    assert all(b["accuracy"] == 1.0 for b in by_type.values())
    assert sum(b["total"] for b in by_type.values()) == report.total


def test_wrong_tool_selection_is_detected(conn: sqlite3.Connection) -> None:
    # The model answers a data question with the exposure tool -> wrong tool.
    q1 = BY_ID[1]
    client = StaticClient([ToolCall("sector_exposure", {"portfolio_name": "Growth Equity Fund"})])
    agent = PortfolioAgent(client=client, conn=conn, mode="auto")
    outcome = evaluate_question(q1, agent, conn)
    assert outcome.tool_selection_ok is False
    assert outcome.answer_correct is False
    assert outcome.passed is False
    assert "sql_query" in outcome.detail and "sector_exposure" in outcome.detail


def test_incorrect_answer_is_detected(conn: sqlite3.Connection) -> None:
    q9 = BY_ID[9]
    wrong = AgentResponse(
        question=q9["question"], ok=True, mode="offline", answer="Technology 90.0%",
        tool_results=[
            ToolResult(
                tool="sector_exposure", ok=True,
                columns=["sector_name", "exposure_percentage"],
                rows=[["Technology", 90.0]], row_count=1, message="exposure",
            )
        ],
    )
    outcome = evaluate_question(q9, FakeAgent(wrong), conn)
    assert outcome.tool_selection_ok is True
    assert outcome.answer_correct is False
    assert outcome.passed is False
    assert "Technology" in outcome.detail


def test_accuracy_reflects_partial_failures(conn: sqlite3.Connection) -> None:
    # An agent that always uses the SQL tool passes the data questions and fails
    # the two exposure questions; the report must reflect that honestly.
    agent = PortfolioAgent(client=EchoSqlClient(), conn=conn, mode="auto")
    report = evaluate_all(agent=agent, conn=conn)
    expected_pass = sum(1 for q in QUESTIONS if q["type"] == "text2sql")
    assert report.passed == expected_pass
    assert report.failed == len(QUESTIONS) - expected_pass
    assert 0.0 < report.accuracy < 1.0
    assert {o.question_type for o in report.failures()} == {"exposure_calculator"}


# --- CLI execution (requirement 7) -------------------------------------------

def test_cli_offline_runs_and_reports(capsys: pytest.CaptureFixture) -> None:
    code = evaluate_main(["--offline"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Overall accuracy" in out
    assert f"Questions evaluated : {len(QUESTIONS)}" in out
    assert "100.0%" in out


def test_cli_json_output(capsys: pytest.CaptureFixture) -> None:
    code = evaluate_main(["--json"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0
    assert data["total"] == len(QUESTIONS)
    assert data["failed"] == 0
    assert len(data["outcomes"]) == data["total"]


def test_cli_rejects_conflicting_flags() -> None:
    with pytest.raises(SystemExit):
        evaluate_main(["--offline", "--gemini"])
