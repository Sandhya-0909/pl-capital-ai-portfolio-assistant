"""Gemini-powered Portfolio Analytics Agent.

The agent routes a natural-language question to one or more tools, executes
them on a read-only database connection and composes a deterministic answer
from the tool output. It never fabricates numbers: every figure in the answer
comes from a tool result.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

from src.config import DB_PATH
from src.db.connection import read_only_connection
from src.agent.llm_client import GeminiClient
from src.agent.router import ToolCall, route
from src.formatting import money
from src.tools.base import Tool, ToolResult
from src.tools.registry import default_tools
from src.tools.sql_tool import extract_portfolio_name

_PORTFOLIO_ID_RE = re.compile(r"portfolio\s*(?:id\s*|#\s*)?(\d+)", re.IGNORECASE)

# Greetings / capability questions are answered directly instead of being sent
# to a tool, so no SQL error is produced for a simple "hello".
_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|hiya|howdy|yo|greetings|"
    r"good\s+(morning|afternoon|evening)|thanks|thank\s+you|ty)\b",
    re.IGNORECASE,
)
_CAPABILITY_RE = re.compile(
    r"(what can you do|what do you do|who are you|how can you help|"
    r"what can you help( me)? with|what are you able to do)",
    re.IGNORECASE,
)
_GREETING_MESSAGE = (
    "Hello! I'm the PL Capital AI Portfolio Assistant. I can answer questions "
    "about portfolios, holdings, securities, sectors, performance, risk and "
    "equity sector exposure. Try asking, for example, \"How many portfolios do "
    "we have in total?\" or \"What are the sector exposures for the Tech "
    "Innovation Fund?\""
)

# --- Conversational answer composition ---------------------------------------
# Answers are assembled purely from tool output. These helpers turn structured
# tool results into a short financial explanation - the key answer first, then a
# readable table, a grounded insight and a few follow-up suggestions. No figure
# is ever invented; technical details (SQL, raw rows) stay in the tool panels.

_QUOTED_RE = re.compile(r"'([^']+)'")

# Plain-language definitions of the financial terms the assistant may use.
_GLOSSARY: dict[str, str] = {
    "aum": (
        "AUM (Assets Under Management) is the total market value of the money a "
        "fund or portfolio manages."
    ),
    "cost basis": (
        "Cost basis is the original amount paid for a holding, used to measure "
        "gains and losses."
    ),
    "market value": (
        "Market value is a holding's quantity multiplied by its current price."
    ),
    "sector exposure": (
        "Sector exposure shows how a portfolio's equity is spread across market "
        "sectors."
    ),
    "diversification": (
        "Diversification describes how widely a portfolio is spread across "
        "sectors or holdings."
    ),
}

# Direct sentences for the most common single-value questions.
_SINGLE_VALUE_SENTENCES: dict[str, str] = {
    "portfolio_count": "We have {v} portfolios in total",
    "holding_count": "There are {v} holdings",
    "bond_count": "There are {v} bonds",
    "security_count": "There are {v} securities",
    "total_aum": "The total Assets Under Management (AUM) is {v}",
    "total_high_risk_aum": "The total AUM for high-risk portfolios is {v}",
    "market_value": "The market value is {v}",
    "tech_value": "The Technology sector value is {v}",
    "avg_price": "The average price is {v}",
}

_MONEY_HINTS = ("aum", "value", "price", "cost", "basis", "amount")


def _humanize(column: str) -> str:
    return column.replace("_", " ").strip().lower()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _looks_like_money(column: str) -> bool:
    name = column.lower()
    if "percent" in name or name == "id" or name.endswith("_id"):
        return False
    return any(hint in name for hint in _MONEY_HINTS)


def _format_cell(column: str, value: Any) -> str:
    """Format one cell for display without altering the underlying value."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if _is_number(value):
        if _looks_like_money(column):
            return money(float(value))
        if "percent" in column.lower():
            return f"{float(value):,.2f}%"
        number = float(value)
        return f"{int(number):,}" if number.is_integer() else f"{number:,.2f}"
    return str(value)


def _markdown_table(columns: list[str], rows: list[list[Any]]) -> str:
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_format_cell(col, val) for col, val in zip(columns, row)) + " |"
        for row in rows
    ]
    return "\n".join([header, divider, *body])


def _insight_column(columns: list[str], rows: list[list[Any]]) -> int | None:
    """Return the index of the most meaningful numeric column, if any."""
    indexes: list[int] = []
    for index, column in enumerate(columns):
        name = column.lower()
        if name == "id" or name.endswith("_id"):
            continue
        if all(row[index] is None or _is_number(row[index]) for row in rows) and any(
            _is_number(row[index]) for row in rows
        ):
            indexes.append(index)
    return indexes[-1] if indexes else None


def _table_insight(columns: list[str], rows: list[list[Any]]) -> str:
    if not rows or len(columns) < 2:
        return ""
    index = _insight_column(columns, rows)
    if index is None:
        return ""
    candidates = [row for row in rows if _is_number(row[index])]
    if not candidates:
        return ""
    best = max(candidates, key=lambda row: row[index])
    column = columns[index]
    label = next(
        (value for i, value in enumerate(best) if i != index and isinstance(value, str) and value.strip()),
        best[0],
    )
    return (
        f"**Insight:** the highest {_humanize(column)} is **{label}** "
        f"({_format_cell(column, best[index])})."
    )


def _terms_note(question: str, results: list[ToolResult]) -> str:
    """Return a short plain-language glossary note for terms actually used."""
    haystack = (question or "").lower()
    for result in results:
        haystack += " " + " ".join(result.columns).lower() + " " + (result.message or "").lower()
    found = [text for term, text in _GLOSSARY.items() if term in haystack]
    if not found:
        return ""
    return "**In plain terms:** " + " ".join(found[:2])


def _followups(results: list[ToolResult]) -> str:
    names = [
        match.group(1)
        for result in results
        if result.tool == "sector_exposure" and result.ok
        for match in [_QUOTED_RE.search(result.message or "")]
        if match
    ]
    tips: list[str] = []
    if names:
        fund = names[0]
        tips.append(f"What are the top 5 holdings in {fund} by cost basis?")
        tips.append(f"What is the market value of {fund}?")
    else:
        tips.append("Which portfolios are active?")
    tips.append("What are the sector exposures for the Tech Innovation Fund?")
    return "**You might also ask:**\n" + "\n".join(f"- {tip}" for tip in tips)


def _format_error(result: ToolResult) -> str:
    detail = result.error or result.message or "The tool returned an error."
    return (
        f"I couldn't complete that request with the **{result.tool}** tool.\n\n"
        f"> {detail}\n\n"
        "Try rephrasing, or ask about portfolios, holdings, securities, sectors, "
        "performance, risk or sector exposure."
    )


def _format_sql(result: ToolResult) -> str:
    if not result.rows:
        message = result.message or "The query returned no rows."
        return f"I ran the query but found no matching records. ({message})"

    if len(result.rows) == 1 and len(result.columns) == 1:
        column = result.columns[0]
        rendered = _format_cell(column, result.rows[0][0])
        template = _SINGLE_VALUE_SENTENCES.get(column.lower())
        sentence = template.format(v=rendered) if template else f"The {_humanize(column)} is {rendered}"
        return f"{sentence}."

    lines = [f"Here are the **{result.row_count}** result(s):", "", _markdown_table(result.columns, result.rows)]
    insight = _table_insight(result.columns, result.rows)
    if insight:
        lines += ["", insight]
    return "\n".join(lines)


def _exposure_note(message: str) -> str:
    """Explain how the exposure was computed, in plain language."""
    text = message or ""
    lowered = text.lower()
    if "current_weight" in text:
        basis = "each holding's stated current weight, normalized to 100%"
    elif "market-value" in lowered:
        basis = "market value (quantity multiplied by current price), normalized to 100%"
    else:
        basis = "the portfolio's equity weights, normalized to 100%"
    match = re.search(r"(\d+)\s+bond", text)
    excluded = ""
    if match and match.group(1) != "0":
        excluded = f" {match.group(1)} bond holding(s) are excluded."
    return f"**How this was calculated:** weights use {basis}.{excluded}"


def _format_exposure(result: ToolResult) -> str:
    if not result.rows:
        return result.message or "This portfolio has no equity holdings to break down."

    breakdown = "; ".join(f"{row[0]} {row[1]}%" for row in result.rows)
    match = _QUOTED_RE.search(result.message or "")
    subject = f" for **{match.group(1)}**" if match else ""
    top = max(result.rows, key=lambda row: float(row[1]))
    lines = [
        f"Equity-only sector exposure{subject}: {breakdown}.",
        "",
        _markdown_table(["Sector", "Exposure"], [[row[0], f"{row[1]}%"] for row in result.rows]),
        "",
        f"**Insight:** {top[0]} is the largest sector at {top[1]}% of equity.",
        "",
        _exposure_note(result.message),
    ]
    return "\n".join(lines)


@dataclass
class AgentResponse:
    """The agent's answer to a single question."""

    question: str
    ok: bool
    mode: str
    answer: str
    tool_results: list[ToolResult] = field(default_factory=list)
    error: str | None = None
    note: str = ""  # routing note (e.g. why Gemini fell back to offline)

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "ok": self.ok,
            "mode": self.mode,
            "answer": self.answer,
            "tool_results": [r.as_dict() for r in self.tool_results],
            "error": self.error,
            "note": self.note,
        }


class PortfolioAgent:
    """Route questions to tools and return deterministic answers."""

    def __init__(
        self,
        client: GeminiClient | None = None,
        tools: dict[str, Tool] | None = None,
        conn: sqlite3.Connection | None = None,
        mode: str = "auto",
        max_rows: int = 200,
    ) -> None:
        self.client = client
        self.tools = tools or default_tools()
        self._conn = conn
        self.mode = mode
        self.max_rows = max_rows

    # -- public API -----------------------------------------------------------

    def answer(self, question: str) -> AgentResponse:
        """Answer a question, handling routing and tool errors gracefully."""
        if not question or not question.strip():
            return AgentResponse(
                question=question or "", ok=False, mode=self.mode,
                answer="Please provide a non-empty question.",
                error="Empty question.",
            )

        # Answer greetings / capability questions directly: no tool call, no
        # SQL error, and no needless Gemini request.
        if _GREETING_RE.match(question) or _CAPABILITY_RE.search(question):
            return AgentResponse(
                question=question, ok=True, mode=self.mode,
                answer=_GREETING_MESSAGE, note="greeting",
            )

        conn = self._conn or read_only_connection(DB_PATH)
        try:
            decision = route(question, client=self.client, conn=conn, force_mode=self.mode)
            results = [
                self._execute(call, conn, question, decision.mode)
                for call in decision.calls
            ]
            ok = bool(results) and all(r.ok for r in results)
            return AgentResponse(
                question=question, ok=ok, mode=decision.mode,
                answer=self._format(results, question),
                tool_results=results,
                error=None if ok else self._first_error(results),
                note=decision.note,
            )
        finally:
            if self._conn is None:
                conn.close()

    # -- internals ------------------------------------------------------------

    def _execute(
        self, call: ToolCall, conn: sqlite3.Connection, question: str, mode: str
    ) -> ToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolResult(
                tool=call.name, ok=False,
                error=f"Unknown tool '{call.name}'.",
                message="Unknown tool requested.",
            )
        args: dict[str, Any] = dict(call.args)
        if call.name == "sql_query":
            if not args.get("question"):
                args["question"] = question
            # Only let the SQL tool call Gemini when routing used a real Gemini
            # client, so offline runs and stubbed tests stay deterministic even
            # when an API key is present in the environment.
            args["use_gemini"] = mode != "offline" and isinstance(self.client, GeminiClient)
        if call.name == "sector_exposure":
            args = self._normalize_exposure_args(args, question, conn)
        args["conn"] = conn
        try:
            return tool.run(**args)
        except Exception as exc:  # noqa: BLE001 - converted to a structured error
            return ToolResult(
                tool=call.name, ok=False,
                error=f"Tool '{call.name}' failed: {exc}",
                message="Tool execution failed.",
            )

    @staticmethod
    def _normalize_exposure_args(
        args: dict[str, Any], question: str, conn: sqlite3.Connection
    ) -> dict[str, Any]:
        """Resolve a sector_exposure call to a real portfolio identifier.

        Gemini sometimes passes a partial name (e.g. "international equity") or
        the whole question. Reuse the existing name extractor so the exposure
        tool receives a valid identifier instead of failing.
        """
        if args.get("portfolio_id") is not None:
            return args

        text = str(args.get("portfolio_name") or "").strip()

        if text:
            row = conn.execute(
                "SELECT portfolio_name FROM portfolios WHERE LOWER(portfolio_name) = LOWER(?)",
                (text,),
            ).fetchone()
            if row is not None:
                args["portfolio_name"] = str(row["portfolio_name"])
                return args

        for source in (text, question):
            match = _PORTFOLIO_ID_RE.search(source or "")
            if match:
                args.pop("portfolio_name", None)
                args["portfolio_id"] = int(match.group(1))
                return args

        for source in (text, question):
            if not source:
                continue
            name = extract_portfolio_name(source, conn)
            if name:
                args["portfolio_name"] = name
                return args

        return args

    @staticmethod
    def _first_error(results: list[ToolResult]) -> str | None:
        for result in results:
            if not result.ok:
                return result.error or "Tool execution failed."
        return None

    @staticmethod
    def _format(results: list[ToolResult], question: str = "") -> str:
        """Compose a conversational answer purely from tool output.

        The key answer comes first, followed by a readable table, a grounded
        insight, a plain-language note for any financial terms used and a few
        follow-up suggestions. Every figure is taken from a tool result.
        """
        if not results:
            return "I couldn't determine which tool to use for that question."

        blocks: list[str] = []
        for result in results:
            if not result.ok:
                blocks.append(_format_error(result))
            elif result.tool == "sector_exposure":
                blocks.append(_format_exposure(result))
            else:
                blocks.append(_format_sql(result))

        terms = _terms_note(question, results)
        if terms:
            blocks.append(terms)
        blocks.append(_followups(results))
        return "\n\n".join(block for block in blocks if block)
