"""Equity-only sector exposure calculation (deterministic).

Rules (locked with the project owner):

* Only ``asset_type = 'Stock'`` holdings are considered; ``asset_type = 'Bond'``
  holdings are excluded entirely.
* Weights: ``holdings.current_weight`` is used when it is present and valid for
  every equity holding in the portfolio. Market-value weights
  (``quantity * securities.current_price``) are used **only** when individual
  weights are missing or invalid.
* Whatever source is used, the equity weights are normalized so they sum to
  100% (a valid 0.98 total is scaled up, not rejected).
* A portfolio with no equity holdings yields an explicit "no equity" result.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.config import DB_PATH
from src.db.connection import read_only_connection

EQUITY_ASSET_TYPE = "Stock"
BOND_ASSET_TYPE = "Bond"
UNKNOWN_SECTOR = "Unknown"

_HOLDINGS_SQL = """
SELECT h.portfolio_id,
       p.portfolio_name,
       s.symbol,
       s.asset_type,
       s.sector_id,
       sec.sector_name,
       h.quantity,
       h.current_weight,
       h.purchase_price,
       s.current_price
FROM holdings h
JOIN portfolios p ON h.portfolio_id = p.portfolio_id
JOIN securities s ON h.security_id = s.security_id
LEFT JOIN sectors sec ON s.sector_id = sec.sector_id
WHERE {where}
"""


@dataclass
class SectorExposure:
    """Exposure to a single sector."""

    sector_name: str
    weight: float       # normalized weight in [0, 1]
    percentage: float   # percentage rounded to 2 dp


@dataclass
class ExposureResult:
    """Full result of an equity-only sector exposure calculation."""

    ok: bool
    portfolio_id: int | None = None
    portfolio_name: str | None = None
    has_equity: bool = False
    method: str = "none"          # "current_weight" | "market_value" | "none"
    renormalized: bool = False
    breakdown: list[SectorExposure] = field(default_factory=list)
    total_equity_weight: float = 0.0
    equity_holdings: int = 0
    bond_holdings: int = 0
    message: str = ""
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "portfolio_id": self.portfolio_id,
            "portfolio_name": self.portfolio_name,
            "has_equity": self.has_equity,
            "method": self.method,
            "renormalized": self.renormalized,
            "total_equity_weight": self.total_equity_weight,
            "equity_holdings": self.equity_holdings,
            "bond_holdings": self.bond_holdings,
            "breakdown": [
                {"sector_name": b.sector_name, "weight": b.weight, "percentage": b.percentage}
                for b in self.breakdown
            ],
            "message": self.message,
            "error": self.error,
        }


def compute_equity_exposure(
    holdings: pd.DataFrame,
    portfolio_id: int | None = None,
    portfolio_name: str | None = None,
) -> ExposureResult:
    """Compute sector exposure from an already-joined holdings DataFrame.

    Expected columns: ``asset_type``, ``sector_name``, ``quantity``,
    ``current_weight``, ``current_price``. This pure function performs no I/O so
    it can be unit-tested with synthetic frames.
    """
    if holdings is None or holdings.empty:
        return ExposureResult(
            ok=True, portfolio_id=portfolio_id, portfolio_name=portfolio_name,
            has_equity=False, method="none",
            message=f"Portfolio '{portfolio_name}' has no holdings.",
        )

    holdings = holdings.reset_index(drop=True)
    equity = holdings[holdings["asset_type"] == EQUITY_ASSET_TYPE].copy()
    bond_count = int((holdings["asset_type"] == BOND_ASSET_TYPE).sum())

    if equity.empty:
        return ExposureResult(
            ok=True, portfolio_id=portfolio_id, portfolio_name=portfolio_name,
            has_equity=False, method="none", bond_holdings=bond_count,
            message=(
                f"Portfolio '{portfolio_name}' has no equity holdings "
                "(bonds only); sector exposure is not applicable."
            ),
        )

    current_weight = pd.to_numeric(equity["current_weight"], errors="coerce")
    weights_valid = bool(
        current_weight.notna().all()
        and (current_weight >= 0).all()
        and current_weight.sum() > 0
    )

    if weights_valid:
        weights = current_weight.astype(float)
        method = "current_weight"
    else:
        quantity = pd.to_numeric(equity["quantity"], errors="coerce")
        price = pd.to_numeric(equity["current_price"], errors="coerce")
        market_value = quantity * price
        if market_value.isna().any() or market_value.sum() <= 0:
            return ExposureResult(
                ok=False, portfolio_id=portfolio_id, portfolio_name=portfolio_name,
                has_equity=True, method="none", bond_holdings=bond_count,
                equity_holdings=len(equity),
                error=(
                    "Cannot compute exposure: holdings have missing/invalid "
                    "weights and missing quantity or current_price."
                ),
                message="Exposure could not be computed.",
            )
        weights = market_value.astype(float)
        method = "market_value"

    total = float(weights.sum())
    renormalized = abs(total - 1.0) > 1e-9
    normalized = weights / total

    sectors = equity["sector_name"].fillna(UNKNOWN_SECTOR)
    aggregated = normalized.groupby(sectors).sum().sort_values(ascending=False)
    breakdown = [
        SectorExposure(sector_name=str(name), weight=float(w), percentage=round(float(w) * 100, 2))
        for name, w in aggregated.items()
    ]

    method_note = (
        "using provided current_weight"
        if method == "current_weight"
        else "using computed market-value weights (quantity x current_price)"
    )
    if method == "current_weight" and renormalized:
        method_note += f"; normalized from total {round(total, 4)} to 100%"

    return ExposureResult(
        ok=True, portfolio_id=portfolio_id, portfolio_name=portfolio_name,
        has_equity=True, method=method, renormalized=renormalized,
        breakdown=breakdown, total_equity_weight=round(total, 6),
        equity_holdings=len(equity), bond_holdings=bond_count,
        message=(
            f"Equity-only sector exposure for '{portfolio_name}' ({method_note}); "
            f"{bond_count} bond holding(s) excluded."
        ),
    )


def sector_exposure_for_portfolio(
    portfolio_name: str | None = None,
    portfolio_id: int | None = None,
    conn: sqlite3.Connection | None = None,
) -> ExposureResult:
    """Resolve a portfolio and compute its equity-only sector exposure."""
    owns_conn = conn is None
    conn = conn or read_only_connection(DB_PATH)
    try:
        if portfolio_id is not None:
            row = conn.execute(
                "SELECT portfolio_id, portfolio_name FROM portfolios WHERE portfolio_id = ?",
                (portfolio_id,),
            ).fetchone()
        elif portfolio_name:
            row = conn.execute(
                "SELECT portfolio_id, portfolio_name FROM portfolios "
                "WHERE LOWER(portfolio_name) = LOWER(?)",
                (portfolio_name,),
            ).fetchone()
        else:
            return ExposureResult(
                ok=False, error="A portfolio_name or portfolio_id is required.",
                message="Invalid request.",
            )

        if row is None:
            identifier = portfolio_name if portfolio_name else portfolio_id
            return ExposureResult(
                ok=False, portfolio_name=portfolio_name, portfolio_id=portfolio_id,
                error=f"Portfolio not found: {identifier}.",
                message="Unknown portfolio.",
            )

        pid, pname = int(row["portfolio_id"]), str(row["portfolio_name"])
        holdings = pd.read_sql_query(_HOLDINGS_SQL.format(where="h.portfolio_id = ?"), conn, params=(pid,))
        return compute_equity_exposure(holdings, portfolio_id=pid, portfolio_name=pname)
    finally:
        if owns_conn:
            conn.close()


def list_portfolios(conn: sqlite3.Connection | None = None) -> list[str]:
    """Return the names of all portfolios (used by the dashboard and CLI)."""
    owns_conn = conn is None
    conn = conn or read_only_connection(DB_PATH)
    try:
        return [r[0] for r in conn.execute("SELECT portfolio_name FROM portfolios ORDER BY portfolio_id")]
    finally:
        if owns_conn:
            conn.close()
