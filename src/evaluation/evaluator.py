"""Deterministic agent evaluator for the ten ground-truth questions.

For every question the evaluator:

1. runs the question through the real :class:`~src.agent.agent.PortfolioAgent`,
2. verifies that the agent selected the expected tool, and
3. compares the tool output against an **independently derived** expected result:

   * data (``text2sql``) questions: the ground-truth SQL is executed directly on
     the database and the rows are compared structurally (order-independent for
     lists/tables, numeric tolerance for scalars);
   * exposure questions: a separate CSV-based reference recomputes the
     equity-only sector exposure from the raw datasets.

No expected answer is hardcoded anywhere - expected results always come from the
ground-truth SQL or the raw data files.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.agent.agent import AgentResponse, PortfolioAgent
from src.config import DATA_DIR, DB_PATH, GROUND_TRUTH_PATH
from src.db.connection import read_only_connection

# Ground-truth question type -> the agent tool that should answer it.
TYPE_TO_TOOL: dict[str, str] = {
    "text2sql": "sql_query",
    "exposure_calculator": "sector_exposure",
}

# Tolerance for comparing two exposure percentages (percentage points).
EXPOSURE_TOLERANCE = 0.01
# Tolerance for comparing scalar numeric results.
SCALAR_TOLERANCE = 1e-6


# --- ground truth loading ----------------------------------------------------

def load_questions(path=GROUND_TRUTH_PATH) -> list[dict[str, Any]]:
    """Load the ground-truth questions from the JSON dataset."""
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


# --- structural comparison helpers -------------------------------------------

def _canonical_cell(value: Any) -> tuple:
    """Return a hashable, rounded representation of a single cell value."""
    if value is None:
        return ("none",)
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", round(float(value), 6))
    return ("str", str(value))


def _canonical_rows(rows: list[list[Any]]) -> list[tuple]:
    """Order-independent, tolerance-aware representation of a row set."""
    return sorted(tuple(_canonical_cell(c) for c in row) for row in rows)


def _format_rows(rows: list[list[Any]], limit: int = 3) -> str:
    """Short human-readable preview of a result set."""
    preview = "; ".join(
        "(" + ", ".join("NULL" if c is None else str(c) for c in row) + ")"
        for row in rows[:limit]
    )
    suffix = " ..." if len(rows) > limit else ""
    return f"{len(rows)} row(s): {preview}{suffix}" if rows else "no rows"


def compare_results(
    expected: list[list[Any]],
    actual: list[list[Any]],
    result_type: str,
    tolerance: float = SCALAR_TOLERANCE,
) -> tuple[bool, str]:
    """Compare expected vs actual rows according to the result type.

    Returns ``(ok, detail)`` where ``detail`` explains a mismatch (empty when ok).
    """
    if result_type == "single_value":
        if len(expected) != 1 or len(actual) != 1 or not expected[0] or not actual[0]:
            return False, (
                f"expected a single value, got expected={_format_rows(expected)}, "
                f"actual={_format_rows(actual)}"
            )
        exp, act = expected[0][0], actual[0][0]
        if exp is None or act is None:
            return exp is act, f"expected {exp!r}, got {act!r}"
        try:
            ok = math.isclose(float(exp), float(act), rel_tol=1e-9, abs_tol=tolerance)
        except (TypeError, ValueError):
            ok = str(exp) == str(act)
        return ok, "" if ok else f"expected {exp!r}, got {act!r}"

    if result_type == "list":
        exp = {_canonical_cell(r[0]) for r in expected if r}
        act = {_canonical_cell(r[0]) for r in actual if r}
        if exp == act:
            return True, ""
        missing = sorted(str(v) for v in exp - act)
        extra = sorted(str(v) for v in act - exp)
        return False, f"missing={missing}, unexpected={extra}"

    # default: table (order-independent multiset of rows)
    exp_rows = _canonical_rows(expected)
    act_rows = _canonical_rows(actual)
    if exp_rows == act_rows:
        return True, ""
    return False, (
        f"expected {_format_rows(expected)} but got {_format_rows(actual)}"
    )


# --- independent exposure reference (CSV-based) ------------------------------

def reference_exposure(portfolio_name: str) -> dict[str, float]:
    """Recompute equity-only sector exposure independently from the raw CSVs.

    This is a deliberately separate code path from ``src.analytics.exposure``
    (it reads the CSV files directly) so it can act as a cross-check. It follows
    the locked rules: exclude bonds, use ``current_weight`` when valid, otherwise
    fall back to market value, then normalise equity weights to 100%.
    """
    portfolios = pd.read_csv(DATA_DIR / "portfolios.csv")
    holdings = pd.read_csv(DATA_DIR / "holdings.csv")
    securities = pd.read_csv(DATA_DIR / "securities.csv")
    sectors = pd.read_csv(DATA_DIR / "sectors.csv")

    match = portfolios[portfolios["portfolio_name"].str.lower() == portfolio_name.lower()]
    if match.empty:
        raise ValueError(f"Unknown portfolio: {portfolio_name}")
    pid = int(match["portfolio_id"].iloc[0])

    joined = holdings[holdings["portfolio_id"] == pid].merge(
        securities[["security_id", "asset_type", "sector_id", "current_price"]],
        on="security_id",
        how="left",
    )
    equity = joined[joined["asset_type"] == "Stock"].merge(
        sectors[["sector_id", "sector_name"]], on="sector_id", how="left"
    )
    if equity.empty:
        return {}

    weights = pd.to_numeric(equity["current_weight"], errors="coerce")
    if weights.notna().all() and (weights >= 0).all() and weights.sum() > 0:
        base = weights.astype(float)
    else:
        quantity = pd.to_numeric(equity["quantity"], errors="coerce")
        price = pd.to_numeric(equity["current_price"], errors="coerce")
        base = quantity * price

    normalized = base / base.sum()
    aggregated = (normalized.groupby(equity["sector_name"].fillna("Unknown")).sum() * 100).round(2)
    return {str(k): float(v) for k, v in aggregated.items()}


def compare_exposure(
    reference: dict[str, float],
    actual: dict[str, float],
    tolerance: float = EXPOSURE_TOLERANCE,
) -> tuple[bool, str]:
    """Compare a reference exposure mapping against the tool's output."""
    if set(reference) != set(actual):
        missing = sorted(set(reference) - set(actual))
        extra = sorted(set(actual) - set(reference))
        return False, f"sector set differs (missing={missing}, unexpected={extra})"
    for sector, expected in reference.items():
        if abs(actual[sector] - expected) > tolerance:
            return False, f"{sector}: expected {expected}%, got {actual[sector]}%"
    return True, ""


def _exposure_summary(breakdown: dict[str, float]) -> str:
    if not breakdown:
        return "no equity holdings"
    ordered = sorted(breakdown.items(), key=lambda kv: kv[1], reverse=True)
    return "; ".join(f"{sector} {value}%" for sector, value in ordered)


# --- result records ----------------------------------------------------------

@dataclass
class QuestionOutcome:
    """The evaluation outcome for a single question."""

    question_id: int
    question: str
    question_type: str
    difficulty: str
    expected_tool: str
    actual_tools: list[str]
    tool_selection_ok: bool
    answer_correct: bool
    passed: bool
    mode: str
    expected_summary: str
    actual_summary: str
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question": self.question,
            "question_type": self.question_type,
            "difficulty": self.difficulty,
            "expected_tool": self.expected_tool,
            "actual_tools": self.actual_tools,
            "tool_selection_ok": self.tool_selection_ok,
            "answer_correct": self.answer_correct,
            "passed": self.passed,
            "mode": self.mode,
            "expected_summary": self.expected_summary,
            "actual_summary": self.actual_summary,
            "detail": self.detail,
        }


@dataclass
class EvaluationReport:
    """Aggregate evaluation report with genuine pass/fail statistics."""

    outcomes: list[QuestionOutcome] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.outcomes)

    @property
    def passed(self) -> int:
        return sum(1 for o in self.outcomes if o.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def accuracy(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def tool_selection_accuracy(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(1 for o in self.outcomes if o.tool_selection_ok) / self.total

    @property
    def answer_accuracy(self) -> float:
        if not self.outcomes:
            return 0.0
        return sum(1 for o in self.outcomes if o.answer_correct) / self.total

    def by_type(self) -> dict[str, dict[str, Any]]:
        return self._group_by(lambda o: o.question_type)

    def by_difficulty(self) -> dict[str, dict[str, Any]]:
        return self._group_by(lambda o: o.difficulty)

    def _group_by(self, key_fn) -> dict[str, dict[str, Any]]:
        groups: dict[str, dict[str, Any]] = {}
        for outcome in self.outcomes:
            key = key_fn(outcome) or "unknown"
            bucket = groups.setdefault(key, {"total": 0, "passed": 0, "accuracy": 0.0})
            bucket["total"] += 1
            if outcome.passed:
                bucket["passed"] += 1
        for bucket in groups.values():
            bucket["accuracy"] = bucket["passed"] / bucket["total"] if bucket["total"] else 0.0
        return groups

    def failures(self) -> list[QuestionOutcome]:
        return [o for o in self.outcomes if not o.passed]

    def as_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "accuracy": self.accuracy,
            "tool_selection_accuracy": self.tool_selection_accuracy,
            "answer_accuracy": self.answer_accuracy,
            "by_type": self.by_type(),
            "by_difficulty": self.by_difficulty(),
            "outcomes": [o.as_dict() for o in self.outcomes],
        }


# --- evaluation logic --------------------------------------------------------

def _execute(conn: sqlite3.Connection, sql: str) -> list[list[Any]]:
    cursor = conn.execute(sql)
    return [list(row) for row in cursor.fetchall()]


def evaluate_question(
    question: dict[str, Any],
    agent: PortfolioAgent,
    conn: sqlite3.Connection,
) -> QuestionOutcome:
    """Run one question through the agent and grade tool choice and answer."""
    qtype = question["type"]
    expected_tool = TYPE_TO_TOOL.get(qtype, "")
    response: AgentResponse = agent.answer(question["question"])
    actual_tools = [r.tool for r in response.tool_results]
    tool_ok = actual_tools == [expected_tool]

    expected_summary = ""
    actual_summary = ""
    answer_ok = False
    detail = ""

    if not response.ok:
        detail = f"agent error: {response.error or 'unknown error'}"
    elif not tool_ok:
        detail = f"expected tool '{expected_tool}' but agent used {actual_tools or ['none']}"
    elif qtype == "text2sql":
        expected_rows = _execute(conn, question["ground_truth"]["sql_query"])
        actual_rows = response.tool_results[0].rows
        result_type = question["ground_truth"]["expected_result_type"]
        answer_ok, detail = compare_results(expected_rows, actual_rows, result_type)
        expected_summary = _format_rows(expected_rows)
        actual_summary = _format_rows(actual_rows)
    else:  # exposure_calculator
        name = question["ground_truth"]["parameters"]["portfolio_name"]
        reference = reference_exposure(name)
        actual_breakdown = {str(r[0]): float(r[1]) for r in response.tool_results[0].rows}
        answer_ok, detail = compare_exposure(reference, actual_breakdown)
        expected_summary = _exposure_summary(reference)
        actual_summary = _exposure_summary(actual_breakdown)

    return QuestionOutcome(
        question_id=question["id"],
        question=question["question"],
        question_type=qtype,
        difficulty=question.get("difficulty", ""),
        expected_tool=expected_tool,
        actual_tools=actual_tools,
        tool_selection_ok=tool_ok,
        answer_correct=answer_ok,
        passed=tool_ok and answer_ok,
        mode=response.mode,
        expected_summary=expected_summary,
        actual_summary=actual_summary,
        detail=detail,
    )


def evaluate_all(
    questions: list[dict[str, Any]] | None = None,
    agent: PortfolioAgent | None = None,
    conn: sqlite3.Connection | None = None,
) -> EvaluationReport:
    """Evaluate all questions through the agent and return the report.

    When ``agent`` is not supplied a deterministic offline agent is created so
    the evaluation can run without an API key.
    """
    questions = questions if questions is not None else load_questions()
    owns_conn = conn is None
    conn = conn or read_only_connection(DB_PATH)
    agent = agent or PortfolioAgent(client=None, conn=conn, mode="offline")
    try:
        outcomes = [evaluate_question(q, agent, conn) for q in questions]
    finally:
        if owns_conn:
            conn.close()
    return EvaluationReport(outcomes=outcomes)
