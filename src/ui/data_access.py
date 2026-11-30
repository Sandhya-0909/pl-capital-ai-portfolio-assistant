"""Read-only data access helpers for the dashboard.

This module contains no Streamlit imports so it stays unit-testable. Every
figure is read straight from the SQLite database built from the raw CSVs; the
agent, exposure calculator and evaluator are reused rather than reimplemented.
"""

from __future__ import annotations

import sqlite3

import pandas as pd

# Portfolios that actually carry performance / risk history in the dataset.
PORTFOLIOS_WITH_PERFORMANCE_SQL = (
    "SELECT DISTINCT portfolio_id FROM portfolio_performance"
)

_HOLDINGS_SQL = """
SELECT s.symbol                          AS Symbol,
       s.company_name                    AS Company,
       s.asset_type                      AS AssetType,
       COALESCE(sec.sector_name, '—')    AS Sector,
       h.quantity                        AS Quantity,
       h.current_weight                  AS Weight,
       h.cost_basis                      AS CostBasis,
       s.current_price                   AS Price,
       ROUND(h.quantity * s.current_price, 2) AS MarketValue
FROM holdings h
JOIN securities s ON h.security_id = s.security_id
LEFT JOIN sectors sec ON s.sector_id = sec.sector_id
WHERE h.portfolio_id = ?
ORDER BY MarketValue DESC
"""


def _frame(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)


def portfolio_overview(conn: sqlite3.Connection) -> dict[str, float | int]:
    """Headline counts and totals across the whole book."""
    portfolio_row = conn.execute(
        """
        SELECT COUNT(*)                                              AS n_portfolios,
               SUM(CASE WHEN status = 'Active'  THEN 1 ELSE 0 END)   AS n_active,
               SUM(CASE WHEN status = 'Passive' THEN 1 ELSE 0 END)   AS n_passive,
               SUM(total_aum)                                        AS total_aum
        FROM portfolios
        """
    ).fetchone()
    count_row = conn.execute(
        """
        SELECT (SELECT COUNT(*) FROM holdings)                                AS n_holdings,
               (SELECT COUNT(*) FROM securities)                              AS n_securities,
               (SELECT COUNT(*) FROM securities WHERE asset_type='Stock')     AS n_stocks,
               (SELECT COUNT(*) FROM securities WHERE asset_type='Bond')      AS n_bonds,
               (SELECT COUNT(*) FROM sectors)                                 AS n_sectors
        """
    ).fetchone()
    overview = {**dict(portfolio_row), **dict(count_row)}
    # Market value of all holdings (quantity x current price) for context.
    mv = conn.execute(
        """
        SELECT SUM(h.quantity * s.current_price) AS total_market_value
        FROM holdings h JOIN securities s ON h.security_id = s.security_id
        """
    ).fetchone()
    overview["total_market_value"] = mv["total_market_value"] or 0.0
    return overview


def list_portfolio_rows(conn: sqlite3.Connection) -> pd.DataFrame:
    """All portfolios with their key attributes."""
    return _frame(
        conn,
        """
        SELECT portfolio_id, portfolio_name, target_risk_level, strategy_type,
               total_aum, benchmark_index, status
        FROM portfolios
        ORDER BY portfolio_id
        """,
    )


def portfolio_comparison(
    conn: sqlite3.Connection, portfolio_ids: list[int] | None = None
) -> pd.DataFrame:
    """Return comparable database-backed measures for selected portfolios.

    Market value uses the same quantity × current_price calculation as the
    holdings view. Latest performance and risk values remain NULL when absent.
    """
    params: tuple = ()
    filter_sql = ""
    if portfolio_ids is not None:
        ids = [int(portfolio_id) for portfolio_id in portfolio_ids]
        if not ids:
            return pd.DataFrame(
                columns=[
                    "portfolio_id", "portfolio_name", "status", "strategy_type",
                    "target_risk_level", "benchmark_index", "stated_aum",
                    "holdings_market_value", "n_holdings", "latest_nav",
                    "performance_date", "total_return_1m", "risk_date", "beta",
                ]
            )
        filter_sql = f"WHERE p.portfolio_id IN ({','.join('?' for _ in ids)})"
        params = tuple(ids)

    return _frame(
        conn,
        f"""
        WITH holdings_summary AS (
            SELECT h.portfolio_id,
                   COUNT(*) AS n_holdings,
                   SUM(h.quantity * s.current_price) AS holdings_market_value
            FROM holdings h
            JOIN securities s ON h.security_id = s.security_id
            GROUP BY h.portfolio_id
        ),
        latest_performance_date AS (
            SELECT portfolio_id, MAX(performance_date) AS performance_date
            FROM portfolio_performance
            GROUP BY portfolio_id
        ),
        latest_risk_date AS (
            SELECT portfolio_id, MAX(calculation_date) AS calculation_date
            FROM risk_metrics
            GROUP BY portfolio_id
        )
        SELECT p.portfolio_id,
               p.portfolio_name,
               p.status,
               p.strategy_type,
               p.target_risk_level,
               p.benchmark_index,
               p.total_aum AS stated_aum,
               COALESCE(hs.holdings_market_value, 0) AS holdings_market_value,
               COALESCE(hs.n_holdings, 0) AS n_holdings,
               pp.nav AS latest_nav,
               pp.performance_date,
               pp.total_return_1m,
               rm.calculation_date AS risk_date,
               rm.beta
        FROM portfolios p
        LEFT JOIN holdings_summary hs ON hs.portfolio_id = p.portfolio_id
        LEFT JOIN latest_performance_date lpd ON lpd.portfolio_id = p.portfolio_id
        LEFT JOIN portfolio_performance pp
          ON pp.portfolio_id = lpd.portfolio_id
         AND pp.performance_date = lpd.performance_date
        LEFT JOIN latest_risk_date lrd ON lrd.portfolio_id = p.portfolio_id
        LEFT JOIN risk_metrics rm
          ON rm.portfolio_id = lrd.portfolio_id
         AND rm.calculation_date = lrd.calculation_date
        {filter_sql}
        ORDER BY p.portfolio_name
        """,
        params,
    )


def source_date_summary(conn: sqlite3.Connection) -> dict[str, str | None]:
    """Return date bounds that actually exist in the source history tables."""
    row = conn.execute(
        """
        SELECT (SELECT MIN(price_date) FROM historical_prices) AS first_price_date,
               (SELECT MAX(price_date) FROM historical_prices) AS last_price_date,
               (SELECT MAX(transaction_date) FROM transactions) AS last_transaction_date,
               (SELECT MAX(performance_date) FROM portfolio_performance)
                   AS last_performance_date,
               (SELECT MAX(calculation_date) FROM risk_metrics) AS last_risk_date
        """
    ).fetchone()
    return {key: row[key] for key in row.keys()}


def get_portfolio(conn: sqlite3.Connection, portfolio_id: int) -> dict | None:
    """Fetch a single portfolio by id."""
    row = conn.execute(
        "SELECT * FROM portfolios WHERE portfolio_id = ?", (portfolio_id,)
    ).fetchone()
    return dict(row) if row else None


def holdings_detail(conn: sqlite3.Connection, portfolio_id: int) -> pd.DataFrame:
    """Holdings joined with security and sector information."""
    return _frame(conn, _HOLDINGS_SQL, (portfolio_id,))


def top_holdings(
    conn: sqlite3.Connection, portfolio_id: int, n: int = 10
) -> pd.DataFrame:
    """The largest holdings by market value."""
    return holdings_detail(conn, portfolio_id).head(n)


def asset_allocation(conn: sqlite3.Connection, portfolio_id: int) -> pd.DataFrame:
    """Market value split by asset type (Stock vs Bond)."""
    return _frame(
        conn,
        """
        SELECT s.asset_type AS AssetType,
               ROUND(SUM(h.quantity * s.current_price), 2) AS MarketValue
        FROM holdings h JOIN securities s ON h.security_id = s.security_id
        WHERE h.portfolio_id = ?
        GROUP BY s.asset_type
        ORDER BY MarketValue DESC
        """,
        (portfolio_id,),
    )


def performance_history(conn: sqlite3.Connection, portfolio_id: int) -> pd.DataFrame:
    """Time series of NAV and return metrics (empty when unavailable)."""
    return _frame(
        conn,
        """
        SELECT performance_date, nav, total_return_1m, total_return_3m,
               total_return_6m, total_return_1y, volatility, sharpe_ratio, max_drawdown
        FROM portfolio_performance
        WHERE portfolio_id = ?
        ORDER BY performance_date
        """,
        (portfolio_id,),
    )


def latest_performance(conn: sqlite3.Connection, portfolio_id: int) -> dict | None:
    """Most recent performance snapshot (or None)."""
    row = conn.execute(
        """
        SELECT performance_date, nav, total_return_1m, total_return_3m,
               total_return_6m, total_return_1y, volatility, sharpe_ratio, max_drawdown
        FROM portfolio_performance
        WHERE portfolio_id = ?
        ORDER BY performance_date DESC LIMIT 1
        """,
        (portfolio_id,),
    ).fetchone()
    return dict(row) if row else None


def latest_risk(conn: sqlite3.Connection, portfolio_id: int) -> dict | None:
    """Most recent risk snapshot (or None)."""
    row = conn.execute(
        """
        SELECT calculation_date, var_95, var_99, cvar_95, beta,
               correlation_sp500, tracking_error, information_ratio, sortino_ratio
        FROM risk_metrics
        WHERE portfolio_id = ?
        ORDER BY calculation_date DESC LIMIT 1
        """,
        (portfolio_id,),
    ).fetchone()
    return dict(row) if row else None


def has_performance(conn: sqlite3.Connection, portfolio_id: int) -> bool:
    """Whether a portfolio has any performance history."""
    row = conn.execute(
        "SELECT 1 FROM portfolio_performance WHERE portfolio_id = ? LIMIT 1",
        (portfolio_id,),
    ).fetchone()
    return row is not None


def performance_risk_coverage(conn: sqlite3.Connection) -> dict[str, int]:
    """How many portfolios carry performance and risk history.

    Only a subset of the supplied portfolios include performance/risk rows; the
    dashboard surfaces this coverage so missing charts are not mistaken for a
    rendering problem.
    """
    row = conn.execute(
        f"""
        SELECT (SELECT COUNT(*) FROM portfolios)                            AS n_portfolios,
               (SELECT COUNT(*) FROM ({PORTFOLIOS_WITH_PERFORMANCE_SQL}))   AS n_performance,
               (SELECT COUNT(DISTINCT portfolio_id) FROM risk_metrics)      AS n_risk
        """
    ).fetchone()
    return {
        "n_portfolios": int(row["n_portfolios"]),
        "n_performance": int(row["n_performance"]),
        "n_risk": int(row["n_risk"]),
    }


def sector_market_values(conn: sqlite3.Connection, portfolio_id: int) -> pd.DataFrame:
    """Equity market value by sector (bonds have no sector and are excluded)."""
    return _frame(
        conn,
        """
        SELECT COALESCE(sec.sector_name, 'Unknown') AS Sector,
               ROUND(SUM(h.quantity * s.current_price), 2) AS MarketValue
        FROM holdings h
        JOIN securities s ON h.security_id = s.security_id
        LEFT JOIN sectors sec ON s.sector_id = sec.sector_id
        WHERE h.portfolio_id = ? AND s.asset_type = 'Stock'
        GROUP BY COALESCE(sec.sector_name, 'Unknown')
        ORDER BY MarketValue DESC
        """,
        (portfolio_id,),
    )
