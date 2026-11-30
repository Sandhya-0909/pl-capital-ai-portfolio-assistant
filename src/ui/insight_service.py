"""Select grounded dashboard observations with Gemini or deterministic rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.agent.llm_client import is_quota_error


@dataclass(frozen=True)
class InsightResult:
    """Selected observations and their truthful provenance."""

    insights: list[dict[str, str]]
    source: str
    message: str = ""


def select_insights(
    facts: list[dict[str, str]], client: Any | None = None
) -> InsightResult:
    """Select up to three known facts; never display model-authored assertions."""
    if not facts:
        return InsightResult([], "deterministic", "No verified observations are available.")

    if client is None:
        return InsightResult(facts[:3], "deterministic")

    allowed = {fact["id"]: fact for fact in facts}
    try:
        selected_ids = client.select_dashboard_insights(
            [{"id": fact["id"], "text": fact["text"]} for fact in facts]
        )
        if not isinstance(selected_ids, list):
            raise ValueError("Gemini returned an invalid insight selection.")
        selected = []
        for fact_id in selected_ids:
            if isinstance(fact_id, str) and fact_id in allowed and allowed[fact_id] not in selected:
                selected.append(allowed[fact_id])
            if len(selected) == 3:
                break
        if selected:
            return InsightResult(selected, "gemini")
        raise ValueError("Gemini did not select any available observations.")
    except Exception as exc:  # noqa: BLE001 - deterministic insights remain available
        message = (
            "Gemini is temporarily unavailable; showing deterministic database insights."
            if is_quota_error(exc)
            else "Gemini could not select insights; showing deterministic database insights."
        )
        return InsightResult(facts[:3], "deterministic", message)
