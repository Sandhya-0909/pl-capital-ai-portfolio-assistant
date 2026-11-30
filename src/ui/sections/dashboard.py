"""Portfolio Analytics Dashboard section.

All figures come straight from the SQLite database. The sector exposure block
reuses the existing equity-only exposure calculator rather than recomputing it,
and the remaining blocks reuse the read-only helpers in ``src.ui.data_access``.
"""

from __future__ import annotations

import sqlite3

import pandas as pd
import streamlit as st

from src.analytics.exposure import sector_exposure_for_portfolio
from src.ui import data_access
from src.ui import theme


def _metric_row(metrics: list[tuple[str, str]]) -> None:
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}%"


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}"


def _percent_weights(holdings: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy with ``Weight`` (a fraction) shown as a percentage.

    ``holdings.current_weight`` is stored as a fraction (e.g. 0.18); the UI shows
    it as ``Weight %`` (18.00) so figures match the exposure percentages. The
    source frame is left untouched.
    """
    table = holdings.rename(columns={"Weight": "Weight %"})
    if "Weight %" in table.columns:
        table["Weight %"] = (table["Weight %"] * 100).round(2)
    return table


def _render_overview(conn: sqlite3.Connection) -> None:
    overview = data_access.portfolio_overview(conn)
    coverage = data_access.performance_risk_coverage(conn)
    theme.section_title("Book Overview", "Headline figures across every portfolio in the database.")
    _metric_row(
        [
            (
                "Portfolios",
                f"{overview['n_portfolios']} "
                f"({overview['n_active']} active, {overview['n_passive']} passive)",
            ),
            ("Stated AUM", theme.money(overview["total_aum"])),
            # The stock/bond split lives here (and only here) so it is not duplicated.
            (
                "Securities",
                f"{overview['n_securities']} "
                f"({overview['n_stocks']} stocks / {overview['n_bonds']} bonds)",
            ),
            ("Sectors", str(overview["n_sectors"])),
        ]
    )
    _metric_row(
        [
            ("Holdings rows", str(overview["n_holdings"])),
            ("Market value of holdings", theme.money(overview["total_market_value"])),
            (
                "Performance / risk coverage",
                f"{coverage['n_performance']}/{coverage['n_portfolios']} portfolios",
            ),
        ]
    )
    st.caption(
        "**Stated AUM** is the AUM recorded for each portfolio in the dataset "
        "(portfolios.total_aum). **Market value of holdings** is computed from the "
        "holdings table (quantity \u00d7 current price) and covers only the securities "
        "listed there, so it is smaller than the stated AUM. Performance and risk "
        f"history is supplied for {coverage['n_performance']} of "
        f"{coverage['n_portfolios']} portfolios."
    )


def _render_portfolio(conn: sqlite3.Connection, portfolio_id: int) -> None:
    portfolio = data_access.get_portfolio(conn, portfolio_id)
    holdings = data_access.holdings_detail(conn, portfolio_id)
    latest_perf = data_access.latest_performance(conn, portfolio_id)
    coverage = data_access.performance_risk_coverage(conn)
    holdings_mv = float(holdings["MarketValue"].sum()) if not holdings.empty else 0.0

    theme.section_title(
        f"{portfolio['portfolio_name']}",
        f"Strategy: {portfolio['strategy_type']}  |  Target risk: "
        f"{portfolio['target_risk_level']}  |  Benchmark: {portfolio['benchmark_index'] or 'n/a'}",
    )
    n_equity = int((holdings["AssetType"] == "Stock").sum())
    n_bonds = int((holdings["AssetType"] == "Bond").sum())
    _metric_row(
        [
            ("Stated AUM", theme.money(portfolio["total_aum"])),
            ("Holdings market value", theme.money(holdings_mv)),
            ("Holdings", str(len(holdings))),
            ("Equity / Bonds", f"{n_equity} / {n_bonds}"),
            ("Latest NAV", _num(latest_perf["nav"]) if latest_perf else "n/a"),
        ]
    )
    st.caption(
        "Stated AUM is the value recorded for this portfolio in the dataset; "
        "holdings market value is computed from its holdings "
        "(quantity \u00d7 current price) and is naturally smaller."
    )

    left, right = st.columns(2)

    with left:
        exposure = sector_exposure_for_portfolio(portfolio_id=portfolio_id, conn=conn)
        basis_labels = {
            "current_weight": "weight-based (stated current_weight, normalized to 100%)",
            "market_value": "market-value basis (quantity \u00d7 current price)",
        }
        theme.section_title(
            "Sector Exposure (equity-only)",
            f"Primary basis: {basis_labels.get(exposure.method, 'not applicable')}.",
        )
        if not exposure.ok:
            st.warning(exposure.error or "Exposure could not be computed.")
        elif not exposure.has_equity:
            st.info(exposure.message)
        else:
            frame = pd.DataFrame(
                [(b.sector_name, b.percentage) for b in exposure.breakdown],
                columns=["Sector", "Exposure %"],
            ).set_index("Sector")
            st.bar_chart(frame["Exposure %"], height=280)
            st.caption(
                exposure.message
                + " Weight-based exposure uses the portfolio's stated holding "
                "weights; the market-value basis (when shown below) instead uses "
                "quantity \u00d7 current price, so the two can differ."
            )
            # Show the market-value basis alongside the weight-based one so the
            # two views are clearly distinguishable. Bonds are excluded from both.
            if exposure.method == "current_weight":
                market = data_access.sector_market_values(conn, portfolio_id)
                if not market.empty:
                    market_total = float(market["MarketValue"].sum())
                    theme.section_title("Sector Exposure \u2013 market-value basis")
                    mv_pct = market.assign(
                        ExposurePct=(market["MarketValue"] / market_total * 100).round(2)
                    ).set_index("Sector")["ExposurePct"]
                    st.bar_chart(mv_pct, height=280)
                    st.caption(
                        "Market-value basis (equity only): each sector's share of "
                        "the portfolio's equity market value (quantity \u00d7 current "
                        "price), excluding bonds. Use this to compare against the "
                        "weight-based figures above."
                    )

    with right:
        theme.section_title("Asset Allocation")
        allocation = data_access.asset_allocation(conn, portfolio_id)
        if allocation.empty:
            st.info("No holdings to allocate.")
        else:
            alloc = allocation.set_index("AssetType")["MarketValue"]
            st.bar_chart(alloc, height=280)
            st.caption("Market value by asset type (bonds carry no sector).")

    theme.section_title("Performance")
    history = data_access.performance_history(conn, portfolio_id)
    if history.empty:
        st.info(
            "No performance history is recorded for this portfolio. "
            f"Performance data covers {coverage['n_performance']} of "
            f"{coverage['n_portfolios']} portfolios in the dataset."
        )
    else:
        nav = history.set_index("performance_date")["nav"]
        st.line_chart(nav, height=260)
        _metric_row(
            [
                ("1M return", _pct(latest_perf["total_return_1m"])),
                ("3M return", _pct(latest_perf["total_return_3m"])),
                ("1Y return", _pct(latest_perf["total_return_1y"])),
                ("Sharpe", _num(latest_perf["sharpe_ratio"])),
                ("Max drawdown", _pct(latest_perf["max_drawdown"])),
            ]
        )

    theme.section_title("Risk Metrics")
    risk = data_access.latest_risk(conn, portfolio_id)
    if risk is None:
        st.info(
            "No risk metrics are recorded for this portfolio. "
            f"Risk data covers {coverage['n_risk']} of "
            f"{coverage['n_portfolios']} portfolios in the dataset."
        )
    else:
        _metric_row(
            [
                ("VaR 95%", _pct(risk["var_95"])),
                ("VaR 99%", _pct(risk["var_99"])),
                ("CVaR 95%", _pct(risk["cvar_95"])),
                ("Beta", _num(risk["beta"])),
                ("Correlation (S&P 500)", _num(risk["correlation_sp500"])),
            ]
        )
        _metric_row(
            [
                ("Tracking error", _num(risk["tracking_error"])),
                ("Information ratio", _num(risk["information_ratio"])),
                ("Sortino ratio", _num(risk["sortino_ratio"])),
                ("As of", str(risk["calculation_date"])),
            ]
        )

    theme.section_title(
        "Top Holdings",
        "Largest positions by market value, with their stated weight and concentration.",
    )
    top = data_access.top_holdings(conn, portfolio_id, n=5)
    if top.empty:
        st.info("This portfolio has no holdings to rank.")
    else:
        ranked = _percent_weights(top)[
            ["Symbol", "Company", "AssetType", "Weight %", "MarketValue"]
        ]
        st.dataframe(ranked, use_container_width=True, hide_index=True)
        if holdings_mv > 0:
            concentration = float(top["MarketValue"].sum()) / holdings_mv * 100
            st.caption(
                f"Top {len(top)} holdings account for {concentration:.2f}% of this "
                "portfolio's holdings market value (quantity \u00d7 current price)."
            )

    theme.section_title(
        "Holdings",
        "All positions; the Weight % column is the holding's stated current_weight.",
    )
    if holdings.empty:
        st.info("This portfolio has no holdings.")
    else:
        st.dataframe(_percent_weights(holdings), use_container_width=True, hide_index=True)


def render(conn: sqlite3.Connection) -> None:
    """Render the Portfolio Analytics Dashboard."""
    from src.ui.sections.dashboard_view import render as render_dashboard

    render_dashboard(conn)
