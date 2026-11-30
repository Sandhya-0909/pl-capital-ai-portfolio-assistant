"""Phase 4 tests: routing, agent behaviour and graceful failure handling."""

from __future__ import annotations

import json
import os
import sqlite3

import pandas as pd
import pytest

from src.agent.agent import PortfolioAgent
from src.agent.llm_client import GeminiClient, ToolCall
from src.agent.router import offline_route, route
from src.config import DATA_DIR, GROUND_TRUTH_PATH, ConfigError
from src.tools.base import Tool, ToolResult
from src.tools.exposure_tool import ExposureTool
from src.tools.registry import default_tools, gemini_function_declarations


# --- helpers -----------------------------------------------------------------

def _ground_truth() -> list[dict]:
    return json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))["questions"]


GROUND_TRUTH = _ground_truth()
TEXT2SQL = [q for q in GROUND_TRUTH if q["type"] == "text2sql"]
EXPOSURE = [q for q in GROUND_TRUTH if q["type"] == "exposure_calculator"]


def _execute(conn: sqlite3.Connection, sql: str) -> list[list]:
    cur = conn.execute(sql)
    return [list(r) for r in cur.fetchall()]


def _norm(rows: list[list]) -> list:
    def cell(v):
        if v is None:
            return None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return round(float(v), 4)
        return str(v)

    return sorted((tuple(cell(v) for v in row) for row in rows), key=str)


def _reference_exposure(portfolio_name: str) -> dict[str, float]:
    portfolios = pd.read_csv(DATA_DIR / "portfolios.csv")
    holdings = pd.read_csv(DATA_DIR / "holdings.csv")
    securities = pd.read_csv(DATA_DIR / "securities.csv")
    sectors = pd.read_csv(DATA_DIR / "sectors.csv")
    pid = int(portfolios.loc[portfolios["portfolio_name"] == portfolio_name, "portfolio_id"].iloc[0])
    joined = holdings[holdings["portfolio_id"] == pid].merge(
        securities[["security_id", "asset_type", "sector_id"]], on="security_id", how="left"
    )
    equities = joined[joined["asset_type"] == "Stock"].merge(
        sectors[["sector_id", "sector_name"]], on="sector_id", how="left"
    )
    weights = equities["current_weight"].astype(float)
    weights = weights / weights.sum()
    aggregated = (weights.groupby(equities["sector_name"].fillna("Unknown")).sum() * 100).round(2)
    return aggregated.to_dict()


# --- stubs -------------------------------------------------------------------

class RaisingClient:
    """Gemini stub whose routing call always fails (simulates an API error)."""

    def select_tools(self, question, function_declarations):  # noqa: ANN001
        raise RuntimeError("simulated API outage")


class StaticClient:
    """Gemini stub that returns a fixed list of tool calls."""

    def __init__(self, calls: list[ToolCall]) -> None:
        self._calls = calls

    def select_tools(self, question, function_declarations):  # noqa: ANN001
        return self._calls


class QuotaClient:
    """Gemini stub that raises a quota (HTTP 429) error and counts calls."""

    def __init__(self) -> None:
        self.call_count = 0

    def select_tools(self, question, function_declarations):  # noqa: ANN001
        self.call_count += 1
        raise RuntimeError(
            "429 RESOURCE_EXHAUSTED: quota exceeded "
            "(generate_content_free_tier_requests, limit: 20)"
        )


class BoomTool(Tool):
    name = "sql_query"
    description = "always fails"

    def run(self, **kwargs) -> ToolResult:  # noqa: ANN003
        raise RuntimeError("boom")


# --- tool schemas (requirement 1) --------------------------------------------

def test_function_declarations_cover_both_tools() -> None:
    decls = gemini_function_declarations()
    names = {d["name"] for d in decls}
    assert names == {"sql_query", "sector_exposure"}
    for decl in decls:
        assert decl["description"]
        assert decl["parameters"]["type"] == "object"


# --- offline routing (requirements 2, 4, 8) ----------------------------------

@pytest.mark.parametrize("question", TEXT2SQL, ids=[f"Q{q['id']}" for q in TEXT2SQL])
def test_offline_routes_data_questions_to_sql(conn: sqlite3.Connection, question: dict) -> None:
    decision = offline_route(question["question"], conn)
    assert [c.name for c in decision.calls] == ["sql_query"]
    assert decision.mode == "offline"


@pytest.mark.parametrize("question", EXPOSURE, ids=[f"Q{q['id']}" for q in EXPOSURE])
def test_offline_routes_exposure_questions(conn: sqlite3.Connection, question: dict) -> None:
    decision = offline_route(question["question"], conn)
    assert [c.name for c in decision.calls] == ["sector_exposure"]
    assert decision.calls[0].args["portfolio_name"] == question["ground_truth"]["parameters"]["portfolio_name"]


def test_offline_route_is_hybrid_when_needed(conn: sqlite3.Connection) -> None:
    question = (
        "What are the sector exposures for the Tech Innovation Fund "
        "and how many portfolios do we have in total?"
    )
    decision = offline_route(question, conn)
    assert [c.name for c in decision.calls] == ["sector_exposure", "sql_query"]


# --- offline answering of Q1-Q10 (requirement 8) -----------------------------

@pytest.mark.parametrize("question", TEXT2SQL, ids=[f"Q{q['id']}" for q in TEXT2SQL])
def test_agent_answers_text2sql_offline(conn: sqlite3.Connection, question: dict) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    response = agent.answer(question["question"])
    assert response.ok, response.error
    assert response.mode == "offline"

    gt = question["ground_truth"]
    expected = _execute(conn, gt["sql_query"])
    actual = response.tool_results[0].rows
    if gt["expected_result_type"] == "single_value":
        assert abs(float(actual[0][0]) - float(expected[0][0])) < 1e-6
    elif gt["expected_result_type"] == "list":
        assert {r[0] for r in actual} == {r[0] for r in expected}
    else:
        assert _norm(actual) == _norm(expected)


@pytest.mark.parametrize("question", EXPOSURE, ids=[f"Q{q['id']}" for q in EXPOSURE])
def test_agent_answers_exposure_offline(conn: sqlite3.Connection, question: dict) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    response = agent.answer(question["question"])
    assert response.ok, response.error
    actual = {row[0]: row[1] for row in response.tool_results[0].rows}
    expected = _reference_exposure(question["ground_truth"]["parameters"]["portfolio_name"])
    assert set(actual) == set(expected)
    for key, value in expected.items():
        assert abs(actual[key] - value) < 0.01


def test_agent_hybrid_uses_both_tools(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    response = agent.answer(
        "What are the sector exposures for the Tech Innovation Fund "
        "and how many portfolios do we have in total?"
    )
    assert response.ok
    tools_used = [r.tool for r in response.tool_results]
    assert tools_used == ["sector_exposure", "sql_query"]
    assert "Technology 100.0%" in response.answer
    assert "13" in response.answer


# --- never fabricate (requirement 5) -----------------------------------------

def test_answer_only_contains_tool_output(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    response = agent.answer("How many portfolios do we have in total?")
    assert response.tool_results[0].rows == [[13]]
    assert "13" in response.answer


# --- graceful handling (requirements 6, 7) -----------------------------------

def test_empty_question_is_rejected() -> None:
    response = PortfolioAgent(client=None, mode="offline").answer("   ")
    assert response.ok is False and "empty" in (response.error or "").lower()


# --- F4 regression: greetings are handled gracefully -------------------------

def test_greeting_is_answered_without_tools(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    response = agent.answer("Hello!")
    assert response.ok
    assert response.tool_results == []
    assert "no sql" not in response.answer.lower()


def test_greeting_does_not_call_gemini(conn: sqlite3.Connection) -> None:
    client = QuotaClient()
    agent = PortfolioAgent(client=client, conn=conn, mode="auto")
    response = agent.answer("Hi there")
    assert response.ok and response.tool_results == []
    assert client.call_count == 0


def test_capability_question_is_answered_without_tools(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    response = agent.answer("What can you do?")
    assert response.ok and response.tool_results == []


def test_missing_api_key_uses_offline_mode(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        GeminiClient()
    response = PortfolioAgent(client=None, conn=conn, mode="auto").answer(
        "How many portfolios do we have?"
    )
    assert response.mode == "offline"
    assert response.ok


def test_gemini_failure_falls_back_to_offline(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=RaisingClient(), conn=conn, mode="auto")
    response = agent.answer("How many portfolios do we have in total?")
    assert response.ok
    assert response.mode == "offline"
    assert response.tool_results[0].rows == [[13]]


def test_route_reports_gemini_error_in_fallback_note(conn: sqlite3.Connection) -> None:
    decision = route(
        "How many portfolios do we have in total?",
        client=RaisingClient(),
        conn=conn,
        force_mode="auto",
    )
    assert decision.mode == "offline"
    assert "gemini error" in decision.note.lower()


def test_route_quota_error_uses_short_fallback_note(conn: sqlite3.Connection) -> None:
    decision = route(
        "How many portfolios do we have in total?",
        client=QuotaClient(),
        conn=conn,
        force_mode="auto",
    )
    assert decision.mode == "offline"
    assert "quota" in decision.note.lower()
    # The raw 429 payload must not be surfaced verbatim.
    assert "RESOURCE_EXHAUSTED" not in decision.note


def test_quota_error_does_not_repeat_api_calls(conn: sqlite3.Connection) -> None:
    client = QuotaClient()
    agent = PortfolioAgent(client=client, conn=conn, mode="auto")
    response = agent.answer("How many portfolios do we have in total?")
    assert response.ok and response.mode == "offline"
    assert response.tool_results[0].rows == [[13]]
    # One routing attempt only: no retries or secondary SQL-generation call.
    assert client.call_count == 1


def test_gemini_route_is_used_when_available(conn: sqlite3.Connection) -> None:
    client = StaticClient([ToolCall("sql_query", {"question": "How many portfolios do we have in total?"})])
    agent = PortfolioAgent(client=client, conn=conn, mode="auto")
    response = agent.answer("How many portfolios do we have in total?")
    assert response.mode == "gemini" and response.ok
    assert response.tool_results[0].rows == [[13]]


def test_incorrect_tool_selection_is_handled(conn: sqlite3.Connection) -> None:
    # Simulate the model selecting the exposure tool with a bad portfolio name.
    client = StaticClient([ToolCall("sector_exposure", {"portfolio_name": "Nonexistent Fund"})])
    agent = PortfolioAgent(client=client, conn=conn, mode="auto")
    response = agent.answer("What are the sector exposures for the Nonexistent Fund?")
    assert response.ok is False
    assert "not found" in (response.error or "").lower()


def test_unknown_tool_is_handled(conn: sqlite3.Connection) -> None:
    client = StaticClient([ToolCall("bogus_tool", {})])
    agent = PortfolioAgent(client=client, conn=conn, mode="auto")
    response = agent.answer("Do something unsupported")
    assert response.ok is False
    assert "unknown tool" in (response.error or "").lower()


def test_tool_execution_failure_is_handled(conn: sqlite3.Connection) -> None:
    tools = {"sql_query": BoomTool(), "sector_exposure": ExposureTool()}
    agent = PortfolioAgent(client=None, tools=tools, conn=conn, mode="offline")
    response = agent.answer("How many portfolios do we have in total?")
    assert response.ok is False
    assert "boom" in (response.error or "")


def test_force_gemini_without_client_falls_back(conn: sqlite3.Connection) -> None:
    decision = route("How many portfolios?", client=None, conn=conn, force_mode="gemini")
    assert decision.mode == "offline" and decision.calls


# --- response quality: conversational answers (no raw SQL dumps) --------------

def test_single_value_answer_is_conversational(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    answer = agent.answer("How many portfolios do we have in total?").answer
    assert answer.startswith("We have 13 portfolios in total.")
    # The raw SQL dump and technical prefixes must be gone.
    assert "SQL result" not in answer
    assert "|" not in answer


def test_answer_shows_a_readable_table_and_followups(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    answer = agent.answer("Which securities are in the Technology sector?").answer
    assert "SQL result" not in answer
    assert "| symbol | company_name |" in answer
    assert "You might also ask" in answer


def test_table_answer_reports_a_grounded_insight(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    response = agent.answer("What is the average current price of securities in each sector?")
    # The insight must be derived from the returned rows, never hardcoded.
    top_sector = max(response.tool_results[0].rows, key=lambda row: row[1])[0]
    assert "Insight" in response.answer
    assert top_sector in response.answer


def test_exposure_answer_is_conversational(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    answer = agent.answer("What are the sector exposures for the Tech Innovation Fund?").answer
    assert "Technology 100.0%" in answer
    assert "| Sector | Exposure |" in answer
    assert "How this was calculated" in answer


def test_aum_answer_explains_the_term(conn: sqlite3.Connection) -> None:
    agent = PortfolioAgent(client=None, conn=conn, mode="offline")
    answer = agent.answer(
        "What is the total AUM for portfolios with high target risk level?"
    ).answer
    assert "Assets Under Management" in answer


def test_failed_tool_answer_is_conversational(conn: sqlite3.Connection) -> None:
    client = StaticClient([ToolCall("sector_exposure", {"portfolio_name": "Nonexistent Fund"})])
    agent = PortfolioAgent(client=client, conn=conn, mode="auto")
    response = agent.answer("What are the sector exposures for the Nonexistent Fund?")
    assert response.ok is False
    assert "couldn't complete" in response.answer.lower()


def test_theme_money_reuses_the_shared_formatter() -> None:
    from src.formatting import money as shared_money
    from src.ui import theme

    for value in (None, 0, 999.5, 45_000_000, 2_500_000_000):
        assert theme.money(value) == shared_money(value)
