"""Phase 2 tests: SQL generation, validation, execution and ground-truth parity."""

from __future__ import annotations

import json
import os
import sqlite3

import pytest

from src.config import GROUND_TRUTH_PATH
from src.db.schema_context import APPROVED_TABLES, load_schema, schema_text
from src.tools.sql_tool import (
    SQLTool,
    SQLValidationError,
    build_offline_sql,
    enforce_limit,
    run_sql,
    validate_sql,
)


# --- helpers -----------------------------------------------------------------

def _load_ground_truth() -> list[dict]:
    data = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
    return data["questions"]


GROUND_TRUTH = _load_ground_truth()
TEXT2SQL = [q for q in GROUND_TRUTH if q["type"] == "text2sql"]


def _execute(conn: sqlite3.Connection, sql: str) -> tuple[list[str], list[list]]:
    cur = conn.execute(sql)
    columns = [d[0] for d in cur.description]
    rows = [list(r) for r in cur.fetchall()]
    return columns, rows


def _norm(rows: list[list]) -> list:
    def cell(v):
        if v is None:
            return None
        if isinstance(v, bool):
            return bool(v)
        if isinstance(v, (int, float)):
            return round(float(v), 4)
        return str(v)

    normalized = [tuple(cell(v) for v in row) for row in rows]
    return sorted(normalized, key=str)


def _assert_matches(result_type: str, expected: list[list], actual: list[list]) -> None:
    if result_type == "single_value":
        assert len(actual) == 1 and len(actual[0]) == 1
        assert abs(float(actual[0][0]) - float(expected[0][0])) < 1e-6
    elif result_type == "list":
        assert {r[0] for r in actual} == {r[0] for r in expected}
    elif result_type == "table":
        assert _norm(actual) == _norm(expected)
    else:  # pragma: no cover
        raise AssertionError(f"Unexpected result type: {result_type}")


# --- schema verification (requirement 1) -------------------------------------

def test_approved_tables_match_database(conn: sqlite3.Connection) -> None:
    actual = set(load_schema(conn).keys())
    assert set(APPROVED_TABLES) == actual


def test_schema_text_lists_all_approved_tables() -> None:
    text = schema_text()
    for table in APPROVED_TABLES:
        assert f"{table}(" in text


# --- validator unit tests (requirements 3, 4, 6) -----------------------------

@pytest.mark.parametrize(
    "sql",
    [
        "SELECT COUNT(*) FROM portfolios",
        "SELECT portfolio_name FROM portfolios WHERE status = 'Active'",
        "WITH t AS (SELECT 1 AS x) SELECT x FROM t",
        "SELECT * FROM holdings h JOIN securities s ON h.security_id = s.security_id",
        "SELECT 'DROP TABLE' AS s FROM portfolios",  # keyword inside a string literal
    ],
)
def test_validate_accepts_safe_sql(sql: str) -> None:
    assert validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE portfolios",
        "DELETE FROM portfolios",
        "UPDATE portfolios SET total_aum = 0",
        "INSERT INTO sectors (sector_id) VALUES (1)",
        "SELECT 1; DROP TABLE portfolios",
        "SELECT * FROM portfolios; SELECT * FROM sectors",
        "PRAGMA table_info(portfolios)",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM secret_table",
        "",
    ],
)
def test_validate_rejects_unsafe_sql(sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


def test_cte_names_are_not_treated_as_tables() -> None:
    sql = (
        "WITH tech AS (SELECT 1 AS x FROM securities) SELECT x FROM tech"
    )
    assert validate_sql(sql)


def test_enforce_limit_adds_and_preserves() -> None:
    assert enforce_limit("SELECT * FROM portfolios", 50).endswith("LIMIT 50")
    assert enforce_limit("SELECT * FROM portfolios LIMIT 5", 50) == (
        "SELECT * FROM portfolios LIMIT 5"
    )


# --- execution tests ----------------------------------------------------------

def test_run_sql_rejects_write(conn: sqlite3.Connection) -> None:
    result = run_sql("DELETE FROM portfolios", conn=conn)
    assert result.ok is False and result.error


def test_run_sql_reports_unknown_column(conn: sqlite3.Connection) -> None:
    result = run_sql("SELECT does_not_exist FROM portfolios", conn=conn)
    assert result.ok is False
    assert "validation" in (result.error or "").lower()


def test_run_sql_truncates_to_cap(conn: sqlite3.Connection) -> None:
    # A statement with its own (larger) LIMIT exercises the post-fetch cap.
    result = run_sql(
        "SELECT * FROM historical_prices LIMIT 5000", conn=conn, max_rows=10
    )
    assert result.ok and result.row_count == 10 and result.truncated is True


def test_result_is_structured(conn: sqlite3.Connection) -> None:
    result = run_sql("SELECT COUNT(*) AS n FROM portfolios", conn=conn)
    assert result.ok
    assert result.columns == ["n"]
    assert result.rows == [[13]]
    assert result.row_count == 1
    assert result.sql and "LIMIT" in result.sql


# --- ground-truth parity (requirement 9) -------------------------------------

@pytest.mark.parametrize("question", TEXT2SQL, ids=[f"Q{q['id']}" for q in TEXT2SQL])
def test_ground_truth_queries_via_tool(conn: sqlite3.Connection, question: dict) -> None:
    """Every ground-truth SQL must pass our validator and match its own result."""
    gt = question["ground_truth"]
    _, expected = _execute(conn, gt["sql_query"])

    result = run_sql(gt["sql_query"], conn=conn)
    assert result.ok, f"Tool rejected ground-truth SQL: {result.error}"

    _assert_matches(gt["expected_result_type"], expected, result.rows)


@pytest.mark.parametrize("question", TEXT2SQL, ids=[f"Q{q['id']}" for q in TEXT2SQL])
def test_offline_template_or_skip(conn: sqlite3.Connection, question: dict) -> None:
    """Offline templates that match a question must reproduce its result."""
    sql = build_offline_sql(question["question"])
    if sql is None:
        pytest.skip("no offline template for this question (handled by Gemini)")
    gt = question["ground_truth"]
    _, expected = _execute(conn, gt["sql_query"])
    result = run_sql(sql, conn=conn)
    assert result.ok, result.error
    _assert_matches(gt["expected_result_type"], expected, result.rows)


# --- agent tool behaviour (offline) ------------------------------------------

def test_agent_offline_answer(monkeypatch: pytest.MonkeyPatch, conn: sqlite3.Connection) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    tool = SQLTool(client=None)
    result = tool.answer_question("How many portfolios do we have in total?", conn=conn)
    assert result.ok and result.rows == [[13]]


def test_agent_missing_param() -> None:
    result = SQLTool().run()
    assert result.ok is False and "question" in (result.error or "")


# --- F1-F3 regression tests: offline template routing ------------------------

def test_highest_aum_uses_max_template_not_high_risk(conn: sqlite3.Connection) -> None:
    """F1: 'highest AUM' must query the maximum AUM, not the High risk level."""
    sql = build_offline_sql("Which portfolio has the highest AUM?", conn=conn)
    assert sql is not None
    assert "target_risk_level" not in sql.lower()

    result = run_sql(sql, conn=conn)
    assert result.ok, result.error
    columns, expected = _execute(
        conn,
        "SELECT portfolio_name, total_aum FROM portfolios "
        "ORDER BY total_aum DESC LIMIT 1",
    )
    assert result.columns == columns
    assert _norm(result.rows) == _norm(expected)


def test_high_risk_aum_template_still_matches(conn: sqlite3.Connection) -> None:
    """F1: the genuine 'high target risk level' question keeps working."""
    sql = build_offline_sql(
        "What is the total AUM for portfolios with high target risk level?",
        conn=conn,
    )
    assert sql is not None and "target_risk_level = 'High'" in sql
    result = run_sql(sql, conn=conn)
    assert result.ok, result.error
    _, expected = _execute(
        conn, "SELECT SUM(total_aum) FROM portfolios WHERE target_risk_level = 'High'"
    )
    assert abs(float(result.rows[0][0]) - float(expected[0][0])) < 1e-6


def test_total_aum_template(conn: sqlite3.Connection) -> None:
    """F3: a 'total AUM' question returns the portfolio-wide sum."""
    sql = build_offline_sql("What is the total AUM across all portfolios?", conn=conn)
    assert sql is not None
    result = run_sql(sql, conn=conn)
    assert result.ok, result.error
    _, expected = _execute(conn, "SELECT SUM(total_aum) FROM portfolios")
    assert abs(float(result.rows[0][0]) - float(expected[0][0])) < 1e-6


def test_holdings_count_for_named_portfolio(conn: sqlite3.Connection) -> None:
    """F2: 'how many holdings ... <portfolio>' counts holdings, not portfolios."""
    sql = build_offline_sql(
        "How many holdings does the Balanced Portfolio have?", conn=conn
    )
    assert sql is not None
    assert "portfolio_count" not in sql
    result = run_sql(sql, conn=conn)
    assert result.ok, result.error
    _, expected = _execute(
        conn,
        "SELECT COUNT(*) FROM holdings h "
        "JOIN portfolios p ON h.portfolio_id = p.portfolio_id "
        "WHERE p.portfolio_name = 'Balanced Portfolio'",
    )
    assert result.rows[0][0] == expected[0][0]


def test_plain_portfolio_count_still_works(conn: sqlite3.Connection) -> None:
    """F2: the generic portfolio count is unaffected."""
    sql = build_offline_sql("How many portfolios do we have in total?", conn=conn)
    result = run_sql(sql, conn=conn)
    assert result.ok and result.rows == [[13]]


def test_bond_count_template(conn: sqlite3.Connection) -> None:
    """F3: a 'how many bonds' question counts bond securities."""
    sql = build_offline_sql("How many bonds do we have?", conn=conn)
    assert sql is not None and "asset_type = 'Bond'" in sql
    result = run_sql(sql, conn=conn)
    assert result.ok, result.error
    _, expected = _execute(
        conn, "SELECT COUNT(*) FROM securities WHERE asset_type = 'Bond'"
    )
    assert result.rows[0][0] == expected[0][0]


def test_portfolio_market_value_template(conn: sqlite3.Connection) -> None:
    """F3: a portfolio market-value question sums quantity x current price."""
    sql = build_offline_sql(
        "What is the market value of the Balanced Portfolio?", conn=conn
    )
    assert sql is not None
    result = run_sql(sql, conn=conn)
    assert result.ok, result.error
    _, expected = _execute(
        conn,
        "SELECT SUM(h.quantity * s.current_price) FROM holdings h "
        "JOIN securities s ON h.security_id = s.security_id "
        "JOIN portfolios p ON h.portfolio_id = p.portfolio_id "
        "WHERE p.portfolio_name = 'Balanced Portfolio'",
    )
    assert abs(float(result.rows[0][0]) - float(expected[0][0])) < 1e-6


# --- live Gemini test (skipped without a key) --------------------------------

requires_key = pytest.mark.skipif(
    not os.getenv("GEMINI_API_KEY"),
    reason="GEMINI_API_KEY not set; live Gemini test skipped",
)


@requires_key
def test_live_gemini_text2sql(conn: sqlite3.Connection) -> None:
    tool = SQLTool()
    result = tool.answer_question("How many portfolios do we have in total?", conn=conn)
    assert result.ok, result.error
    assert result.rows == [[13]]
