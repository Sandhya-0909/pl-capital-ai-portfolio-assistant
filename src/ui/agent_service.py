"""Agent construction helpers for the Streamlit UI.

Kept free of Streamlit imports so the logic can be unit-tested. The UI reuses the
existing :class:`~src.agent.agent.PortfolioAgent`; nothing here re-implements
routing, SQL generation or exposure maths.
"""

from __future__ import annotations

import sqlite3

from src.agent.agent import PortfolioAgent
from src.agent.llm_client import GeminiClient
from src.config import ConfigError

OFFLINE = "offline"
GEMINI = "gemini"


def build_agent(
    mode: str = OFFLINE, conn: sqlite3.Connection | None = None
) -> tuple[PortfolioAgent, str | None]:
    """Create a PortfolioAgent for the requested routing mode.

    Args:
        mode: ``"offline"`` (deterministic, no API key) or ``"gemini"``
            (function calling, falling back to offline when no key is set).
        conn: optional read-only connection the agent should reuse.

    Returns:
        ``(agent, warning)`` where ``warning`` is a human-readable message when
        Gemini was requested but unavailable (``None`` otherwise).
    """
    if mode == GEMINI:
        try:
            return PortfolioAgent(client=GeminiClient(), conn=conn, mode="auto"), None
        except ConfigError as exc:
            return (
                PortfolioAgent(client=None, conn=conn, mode="offline"),
                f"Gemini unavailable ({exc}) - using deterministic offline routing.",
            )
    return PortfolioAgent(client=None, conn=conn, mode="offline"), None
