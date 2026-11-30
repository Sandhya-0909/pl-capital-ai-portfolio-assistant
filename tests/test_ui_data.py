"""Unit tests for the read-only dashboard data access helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from src.ui import data_access


def test_portfolio_overview_counts(conn):
    overview = data_access.portfolio_overview(conn)
    assert overview["n_portfolios"] == 13
    assert overview["n_active"] == 10
    assert overview["n_passive"] == 3
    assert overview["n_stocks"] == 25
    assert overview["n_bonds"] == 5
    assert overview["total_aum"] > 0
    assert overview["total_market_value"] > 0


def test_list_portfolio_rows(conn):
    frame = data_access.list_portfolio_rows(conn)
    assert len(frame) == 13
    assert {"portfolio_id", "portfolio_name", "status"} <= set(frame.columns)


def test_portfolio_comparison_matches_source_rows(conn):
    frame = data_access.portfolio_comparison(conn, [1, 5])
    assert set(frame["portfolio_id"]) == {1, 5}
    assert {
        "stated_aum", "holdings_market_value", "n_holdings",
        "performance_date", "total_return_1m", "risk_date", "beta",
    } <= set(frame.columns)

    for row in frame.itertuples():
        portfolio = data_access.get_portfolio(conn, row.portfolio_id)
        holdings = data_access.holdings_detail(conn, row.portfolio_id)
        assert row.stated_aum == portfolio["total_aum"]
        assert row.holdings_market_value == pytest.approx(holdings["MarketValue"].sum())
        assert row.n_holdings == len(holdings)

    uncovered = frame.loc[frame["portfolio_id"] == 5].iloc[0]
    assert pd.isna(uncovered["performance_date"])
    assert pd.isna(uncovered["total_return_1m"])
    assert pd.isna(uncovered["risk_date"])
    assert pd.isna(uncovered["beta"])


def test_portfolio_comparison_empty_selection(conn):
    frame = data_access.portfolio_comparison(conn, [])
    assert frame.empty
    assert "portfolio_id" in frame.columns


def test_source_date_summary_matches_history_tables(conn):
    dates = data_access.source_date_summary(conn)
    assert dates["first_price_date"] == conn.execute(
        "SELECT MIN(price_date) FROM historical_prices"
    ).fetchone()[0]
    assert dates["last_price_date"] == conn.execute(
        "SELECT MAX(price_date) FROM historical_prices"
    ).fetchone()[0]
    assert dates["last_performance_date"] == conn.execute(
        "SELECT MAX(performance_date) FROM portfolio_performance"
    ).fetchone()[0]
    assert dates["last_risk_date"] == conn.execute(
        "SELECT MAX(calculation_date) FROM risk_metrics"
    ).fetchone()[0]


def test_chart_selection_and_filtered_holdings_use_selected_values(conn):
    from types import SimpleNamespace

    from src.ui.sections.dashboard_view import _chart_selection, _filter_holdings

    event = SimpleNamespace(
        selection={"sector_click": [{"Sector": "Technology"}]}
    )
    sector = _chart_selection(event, "sector_click", "Sector")
    assert sector == "Technology"

    holdings = data_access.holdings_detail(conn, 1)
    filtered = _filter_holdings(holdings, sector=sector, asset_type="Stock")
    assert not filtered.empty
    assert set(filtered["Sector"]) == {"Technology"}
    assert set(filtered["AssetType"]) == {"Stock"}
    assert len(filtered) < len(holdings)


def test_chart_selection_handles_empty_and_unknown_values():
    from types import SimpleNamespace

    from src.ui.sections.dashboard_view import _chart_selection

    assert _chart_selection(SimpleNamespace(selection={}), "sector_click", "Sector") is None
    assert (
        _chart_selection(
            SimpleNamespace(selection={"sector_click": [{"Other": "Technology"}]}),
            "sector_click",
            "Sector",
        )
        is None
    )
    assert (
        _chart_selection(
            SimpleNamespace(selection={"sector_click": {"Sector": ["Technology"]}}),
            "sector_click",
            "Sector",
        )
        == "Technology"
    )


def test_holdings_csv_payload_exports_visible_rows(conn):
    from src.ui.sections.dashboard_view import _csv_payload, _filter_holdings

    holdings = data_access.holdings_detail(conn, 1)
    visible = _filter_holdings(holdings, asset_type="Stock")
    csv_bytes = _csv_payload(visible)
    csv_text = csv_bytes.decode("utf-8-sig")
    assert csv_text.splitlines()[0].startswith("Symbol,Company,AssetType")
    assert "Bond" not in csv_text
    assert len(csv_text.splitlines()) == len(visible) + 1


def test_holdings_detail_is_sorted_by_market_value(conn):
    frame = data_access.holdings_detail(conn, 1)
    assert not frame.empty
    assert {"Symbol", "Company", "AssetType", "Sector", "MarketValue"} <= set(frame.columns)
    values = list(frame["MarketValue"])
    assert values == sorted(values, reverse=True)


def test_top_holdings_respects_limit(conn):
    assert len(data_access.top_holdings(conn, 1, n=3)) == 3


def test_asset_allocation_uses_known_asset_types(conn):
    frame = data_access.asset_allocation(conn, 1)
    assert not frame.empty
    assert set(frame["AssetType"]) <= {"Stock", "Bond"}


def test_performance_history_present_and_absent(conn):
    assert len(data_access.performance_history(conn, 1)) == 11
    assert data_access.performance_history(conn, 5).empty


def test_latest_performance_and_risk(conn):
    performance = data_access.latest_performance(conn, 1)
    assert performance is not None and performance["nav"] > 0
    assert data_access.latest_performance(conn, 5) is None

    risk = data_access.latest_risk(conn, 1)
    assert risk is not None and risk["beta"] > 0
    assert data_access.latest_risk(conn, 5) is None


def test_has_performance(conn):
    assert data_access.has_performance(conn, 1) is True
    assert data_access.has_performance(conn, 5) is False


def test_performance_risk_coverage(conn):
    """F7: only a subset of portfolios carry performance/risk history."""
    coverage = data_access.performance_risk_coverage(conn)
    assert coverage["n_portfolios"] == 13
    assert coverage["n_performance"] == 4
    assert coverage["n_risk"] == 4


def test_sector_market_values_excludes_bonds(conn):
    frame = data_access.sector_market_values(conn, 1)
    assert not frame.empty
    # Bonds have no sector; the equity-only query must not surface "Unknown".
    assert "Unknown" not in set(frame["Sector"])


def test_percent_weights_scales_fraction_to_percentage(conn):
    """F8: holding weights are stored as fractions and must display as percentages."""
    from src.ui.sections import dashboard

    source = data_access.holdings_detail(conn, 1)
    assert "Weight" in source.columns
    display = dashboard._percent_weights(source)
    # The raw column is renamed and scaled; the source frame is left untouched.
    assert "Weight %" in display.columns
    assert "Weight" not in display.columns
    assert "Weight" in source.columns
    # Stored weights are fractions (0-1); the display must be on a 0-100 scale
    # and match the conversion exactly.
    assert display["Weight %"].max() > 1
    assert display["Weight %"].max() <= 100
    assert display["Weight %"].iloc[0] == round(source["Weight"].iloc[0] * 100, 2)
