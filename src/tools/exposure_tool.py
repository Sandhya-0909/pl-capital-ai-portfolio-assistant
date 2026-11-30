"""Agent tool wrapping the equity-only sector exposure calculator."""

from __future__ import annotations

import sqlite3
from typing import Any

from src.analytics.exposure import ExposureResult, sector_exposure_for_portfolio
from src.tools.base import Tool, ToolResult


class ExposureTool(Tool):
    """Calculate equity-only sector exposures for a given portfolio."""

    name = "sector_exposure"
    description = (
        "Calculate the equity-only sector exposure breakdown for a portfolio. "
        "Use this tool for ANY question about a portfolio's sector exposure, "
        "sector allocation, sector breakdown, sector diversification or sector "
        "weighting. Bond holdings are excluded and the equity weights are "
        "normalized to 100%. Provide the portfolio by name (or id)."
    )

    @staticmethod
    def parameters_schema() -> dict[str, Any]:  # type: ignore[override]
        return {
            "type": "object",
            "properties": {
                "portfolio_name": {
                    "type": "string",
                    "description": "Name of the portfolio, e.g. 'Tech Innovation Fund'.",
                },
                "portfolio_id": {
                    "type": "integer",
                    "description": "Numeric portfolio id (alternative to portfolio_name).",
                },
            },
            "required": [],
        }

    @staticmethod
    def _to_result(result: ExposureResult) -> ToolResult:
        if not result.ok:
            return ToolResult(
                tool="sector_exposure", ok=False,
                error=result.error, message=result.message or "Exposure failed.",
            )
        if not result.has_equity:
            return ToolResult(
                tool="sector_exposure", ok=True, columns=[], rows=[],
                row_count=0, message=result.message,
            )
        rows = [[b.sector_name, b.percentage] for b in result.breakdown]
        return ToolResult(
            tool="sector_exposure", ok=True,
            columns=["sector_name", "exposure_percentage"],
            rows=rows, row_count=len(rows), message=result.message,
        )

    def run(self, **kwargs: Any) -> ToolResult:
        portfolio_name = kwargs.get("portfolio_name")
        portfolio_id = kwargs.get("portfolio_id")
        conn: sqlite3.Connection | None = kwargs.get("conn")

        if not portfolio_name and portfolio_id is None:
            return ToolResult(
                tool=self.name, ok=False,
                error="Provide either portfolio_name or portfolio_id.",
                message="Invalid tool arguments.",
            )
        result = sector_exposure_for_portfolio(
            portfolio_name=portfolio_name, portfolio_id=portfolio_id, conn=conn
        )
        return self._to_result(result)
