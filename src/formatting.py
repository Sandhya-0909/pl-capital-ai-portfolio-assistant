"""Shared number formatting used by both the agent answers and the UI.

Keeping these helpers in one place means the CLI/agent answers and the Streamlit
dashboard format figures identically (no duplicated formatting logic between the
two interfaces).
"""

from __future__ import annotations


def money(value: float | None) -> str:
    """Format a number as a compact USD amount (e.g. 45000000 -> '$45.00M')."""
    if value is None:
        return "n/a"
    value = float(value)
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.1f}K"
    return f"${value:,.2f}"
