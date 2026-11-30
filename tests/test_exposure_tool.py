"""Phase 3 tests: equity-only sector exposure calculator."""

from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from src.analytics.exposure import compute_equity_exposure, sector_exposure_for_portfolio
from src.config import DATA_DIR
from src.tools.exposure_tool import ExposureTool


# --- independent reference computed directly from the CSV files --------------

def _reference_exposure(portfolio_name: str) -> dict[str, float]:
    """Recompute equity sector exposure from the raw CSVs, independent of src."""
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
    aggregated = (
        weights.groupby(equities["sector_name"].fillna("Unknown")).sum() * 100
    ).round(2).sort_values(ascending=False)
    return aggregated.to_dict()


def _assert_close(actual: dict[str, float], expected: dict[str, float]) -> None:
    assert set(actual) == set(expected), f"keys differ: {actual} vs {expected}"
    for key, value in expected.items():
        assert abs(actual[key] - value) < 0.01, f"{key}: {actual[key]} != {value}"


# --- Q9 / Q10 verified against the CSVs (requirement 9) ----------------------

def test_q9_tech_innovation_fund(conn: sqlite3.Connection) -> None:
    result = sector_exposure_for_portfolio("Tech Innovation Fund", conn=conn)
    assert result.ok and result.has_equity
    assert result.method == "current_weight"
    expected = _reference_exposure("Tech Innovation Fund")
    _assert_close({b.sector_name: b.percentage for b in result.breakdown}, expected)


def test_q10_international_equity_fund(conn: sqlite3.Connection) -> None:
    result = sector_exposure_for_portfolio("International Equity Fund", conn=conn)
    assert result.ok and result.has_equity
    expected = _reference_exposure("International Equity Fund")
    _assert_close({b.sector_name: b.percentage for b in result.breakdown}, expected)


def test_all_equity_portfolios_match_reference(conn: sqlite3.Connection) -> None:
    portfolios = pd.read_csv(DATA_DIR / "portfolios.csv")
    for name in portfolios["portfolio_name"]:
        result = sector_exposure_for_portfolio(name, conn=conn)
        assert result.ok, f"{name}: {result.error}"
        if not result.has_equity:
            continue
        expected = _reference_exposure(name)
        _assert_close({b.sector_name: b.percentage for b in result.breakdown}, expected)
        assert abs(sum(e.percentage for e in result.breakdown) - 100.0) < 0.05


# --- bond-only portfolios (requirement: P8, P12) -----------------------------

@pytest.mark.parametrize(
    "name",
    ["Fixed Income Plus", "Total Bond Market Index Fund"],
)
def test_no_equity_portfolios(conn: sqlite3.Connection, name: str) -> None:
    result = sector_exposure_for_portfolio(name, conn=conn)
    assert result.ok and result.has_equity is False
    assert result.breakdown == []
    assert "no equity holdings" in result.message.lower()

    tool_result = ExposureTool().run(portfolio_name=name, conn=conn)
    assert tool_result.ok and tool_result.rows == []
    assert "no equity holdings" in tool_result.message.lower()


# --- weight normalization (requirement: P11) ---------------------------------

def test_p11_weights_are_normalized(conn: sqlite3.Connection) -> None:
    result = sector_exposure_for_portfolio("Total Stock Market Index Fund", conn=conn)
    assert result.ok and result.has_equity
    assert result.method == "current_weight"      # 0.98 total must NOT trigger fallback
    assert result.renormalized is True
    assert abs(result.total_equity_weight - 0.98) < 1e-6
    assert abs(sum(b.percentage for b in result.breakdown) - 100.0) < 0.05


# --- unit tests on the pure function (missing/zero/negative weights) ---------

def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_missing_individual_weight_uses_market_value() -> None:
    frame = _frame(
        [
            {"asset_type": "Stock", "sector_name": "Technology", "quantity": 10, "current_weight": None, "current_price": 100.0},
            {"asset_type": "Stock", "sector_name": "Energy", "quantity": 10, "current_weight": 0.5, "current_price": 100.0},
        ]
    )
    result = compute_equity_exposure(frame, portfolio_name="X")
    assert result.method == "market_value"
    assert _assert_close_keys(result, {"Technology": 50.0, "Energy": 50.0})


def test_all_zero_weights_fall_back_to_market_value() -> None:
    frame = _frame(
        [
            {"asset_type": "Stock", "sector_name": "Technology", "quantity": 3, "current_weight": 0.0, "current_price": 100.0},
            {"asset_type": "Stock", "sector_name": "Energy", "quantity": 1, "current_weight": 0.0, "current_price": 100.0},
        ]
    )
    result = compute_equity_exposure(frame, portfolio_name="X")
    assert result.method == "market_value"
    assert _assert_close_keys(result, {"Technology": 75.0, "Energy": 25.0})


def test_negative_weight_is_invalid_and_falls_back() -> None:
    frame = _frame(
        [
            {"asset_type": "Stock", "sector_name": "Technology", "quantity": 1, "current_weight": -0.1, "current_price": 100.0},
            {"asset_type": "Stock", "sector_name": "Energy", "quantity": 1, "current_weight": 1.1, "current_price": 100.0},
        ]
    )
    result = compute_equity_exposure(frame, portfolio_name="X")
    assert result.method == "market_value"


def test_missing_price_in_fallback_returns_error() -> None:
    frame = _frame(
        [
            {"asset_type": "Stock", "sector_name": "Technology", "quantity": 1, "current_weight": None, "current_price": None},
        ]
    )
    result = compute_equity_exposure(frame, portfolio_name="X")
    assert result.ok is False
    assert "missing" in (result.error or "").lower()


def _assert_close_keys(result, expected: dict[str, float]) -> bool:
    _assert_close({b.sector_name: b.percentage for b in result.breakdown}, expected)
    return True


# --- input validation --------------------------------------------------------

def test_invalid_portfolio_name(conn: sqlite3.Connection) -> None:
    result = sector_exposure_for_portfolio("Nonexistent Fund", conn=conn)
    assert result.ok is False
    assert "not found" in (result.error or "").lower()


def test_tool_requires_identifier(conn: sqlite3.Connection) -> None:
    result = ExposureTool().run(conn=conn)
    assert result.ok is False
    assert "portfolio_name" in (result.error or "")


def test_tool_returns_structured_output(conn: sqlite3.Connection) -> None:
    result = ExposureTool().run(portfolio_name="Tech Innovation Fund", conn=conn)
    assert result.ok
    assert result.columns == ["sector_name", "exposure_percentage"]
    assert result.row_count == len(result.rows) >= 1
    assert result.rows[0] == ["Technology", 100.0]
