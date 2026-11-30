"""Tool routing: decide which tool(s) answer a question.

Two strategies are provided:

* ``gemini_route`` - Gemini function calling selects the tool(s) using the
  declared schemas. Used when an API key/client is available.
* ``offline_route`` - a deterministic keyword/intent router used when no key is
  configured or when the Gemini call fails, so the agent always works offline.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from src.agent.llm_client import GeminiClient, ToolCall, is_quota_error
from src.tools.registry import gemini_function_declarations
from src.tools.sql_tool import extract_portfolio_name

# Signals that a question is about sector exposure/allocation.
EXPOSURE_SIGNALS = (
    "sector exposure",
    "sector exposures",
    "sector breakdown",
    "sector allocation",
    "sector weight",
    "exposure breakdown",
    "exposure for",
    "exposure of",
)

# Signals that a question needs the SQL tool.
SQL_SIGNALS = (
    "how many",
    "number of",
    "count",
    "active",
    "aum",
    "average",
    "top ",
    "diversification",
    "total value",
    "which securit",
    "names of",
    "list ",
    "total assets",
)


@dataclass
class Decision:
    """The routing decision for a question."""

    calls: list[ToolCall] = field(default_factory=list)
    mode: str = "offline"  # "gemini" | "offline"
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "note": self.note,
            "calls": [c.as_dict() for c in self.calls],
        }


def _has_exposure_signal(question: str) -> bool:
    q = question.lower()
    return any(signal in q for signal in EXPOSURE_SIGNALS)


def _has_sql_signal(question: str) -> bool:
    q = question.lower()
    return any(signal in q for signal in SQL_SIGNALS)


def offline_route(question: str, conn: sqlite3.Connection | None = None) -> Decision:
    """Deterministically route a question to tool call(s) without any API.

    * exposure signal + portfolio mentioned -> exposure tool (+ sql if the
      question also contains a data-lookup clause -> hybrid).
    * otherwise -> sql tool.
    """
    has_exposure = _has_exposure_signal(question)
    has_sql = _has_sql_signal(question)
    portfolio = extract_portfolio_name(question, conn)

    calls: list[ToolCall] = []
    if has_exposure and portfolio:
        calls.append(ToolCall("sector_exposure", {"portfolio_name": portfolio}))
        if has_sql:
            calls.append(ToolCall("sql_query", {"question": question}))
        return Decision(calls=calls, mode="offline", note="offline: exposure intent")

    if has_exposure and not portfolio:
        # Ask the exposure tool to resolve; it will report an unknown portfolio.
        calls.append(ToolCall("sector_exposure", {"portfolio_name": question}))
        return Decision(calls=calls, mode="offline", note="offline: exposure intent")

    calls.append(ToolCall("sql_query", {"question": question}))
    return Decision(calls=calls, mode="offline", note="offline: sql intent")


def gemini_route(question: str, client: GeminiClient) -> Decision:
    """Route a question using Gemini function calling."""
    declarations = gemini_function_declarations()
    calls = client.select_tools(question, declarations)
    if not calls:
        raise RuntimeError("Gemini did not select any tool.")
    return Decision(calls=calls, mode="gemini", note="gemini: function calling")


def route(
    question: str,
    client: GeminiClient | None = None,
    conn: sqlite3.Connection | None = None,
    force_mode: str = "auto",
) -> Decision:
    """Route a question, preferring Gemini and falling back to offline routing.

    Args:
        force_mode: "auto" (default), "offline" (never call Gemini) or "gemini".
    """
    if force_mode == "offline" or client is None:
        return offline_route(question, conn)

    try:
        return gemini_route(question, client)
    except Exception as exc:  # noqa: BLE001 - any API failure falls back
        fallback = offline_route(question, conn)
        reason = "quota / rate limit reached (HTTP 429)" if is_quota_error(exc) else str(exc)
        fallback.note = f"offline fallback (gemini error: {reason})"
        return fallback
