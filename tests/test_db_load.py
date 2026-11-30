"""Phase 1 tests: database build, integrity and data-quality behaviour."""

from __future__ import annotations

import sqlite3

import pytest

from src.db.quality import run_quality_checks

# Expected row counts taken directly from the provided CSV datasets.
EXPECTED_COUNTS = {
    "sectors": 10,
    "securities": 30,
    "benchmarks": 13,
    "portfolios": 13,
    "holdings": 95,
    "transactions": 24,
    "historical_prices": 330,
    "portfolio_performance": 44,
    "risk_metrics": 44,
}


@pytest.mark.parametrize("table,expected", EXPECTED_COUNTS.items())
def test_row_counts(conn: sqlite3.Connection, table: str, expected: int) -> None:
    got = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    assert got == expected, f"{table}: expected {expected} rows, got {got}"


def test_foreign_key_integrity(conn: sqlite3.Connection) -> None:
    violations = conn.execute("PRAGMA foreign_key_check").fetchall()
    assert violations == [], f"Foreign key violations: {violations}"


def test_all_tables_created(conn: sqlite3.Connection) -> None:
    names = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert set(EXPECTED_COUNTS).issubset(names)


def test_securities_composition(conn: sqlite3.Connection) -> None:
    stocks = conn.execute(
        "SELECT COUNT(*) FROM securities WHERE asset_type='Stock'"
    ).fetchone()[0]
    bonds = conn.execute(
        "SELECT COUNT(*) FROM securities WHERE asset_type='Bond'"
    ).fetchone()[0]
    assert (stocks, bonds) == (25, 5)

    # Bonds carry no sector (they are excluded from equity exposure).
    bond_sectors = conn.execute(
        "SELECT COUNT(*) FROM securities WHERE asset_type='Bond' AND sector_id IS NOT NULL"
    ).fetchone()[0]
    assert bond_sectors == 0


def test_portfolio_status_counts(conn: sqlite3.Connection) -> None:
    active = conn.execute(
        "SELECT COUNT(*) FROM portfolios WHERE status='Active'"
    ).fetchone()[0]
    total = conn.execute("SELECT COUNT(*) FROM portfolios").fetchone()[0]
    assert (active, total) == (10, 13)


def test_only_portfolio_11_has_off_weight_sum(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        "SELECT portfolio_id, SUM(current_weight) AS w "
        "FROM holdings GROUP BY portfolio_id"
    ).fetchall()
    off = {r["portfolio_id"]: round(r["w"], 4) for r in rows if abs(r["w"] - 1.0) > 1e-6}
    assert off == {11: 0.98}, f"Unexpected weight sums: {off}"


def test_tech_innovation_fund_is_all_technology(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """
        SELECT DISTINCT sec.sector_name
        FROM holdings h
        JOIN portfolios p ON h.portfolio_id = p.portfolio_id
        JOIN securities s ON h.security_id = s.security_id
        JOIN sectors sec ON s.sector_id = sec.sector_id
        WHERE p.portfolio_name = 'Tech Innovation Fund'
        """
    ).fetchall()
    assert [r["sector_name"] for r in rows] == ["Technology"]


def test_bond_only_portfolios_have_no_equity(conn: sqlite3.Connection) -> None:
    rows = conn.execute(
        """
        SELECT p.portfolio_name, COUNT(s.asset_type) AS equities
        FROM portfolios p
        JOIN holdings h ON p.portfolio_id = h.portfolio_id
        JOIN securities s ON h.security_id = s.security_id
        WHERE s.asset_type = 'Stock'
          AND p.portfolio_name IN ('Fixed Income Plus', 'Total Bond Market Index Fund')
        GROUP BY p.portfolio_id
        """
    ).fetchall()
    assert rows == []


def test_read_only_connection_blocks_writes(conn: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("INSERT INTO sectors (sector_id, sector_name) VALUES (999, 'X')")


def test_quality_checks_cover_known_issues() -> None:
    categories = {f.category for f in run_quality_checks()}
    expected = {
        "weight_sum",
        "zero_equity_portfolios",
        "aum_vs_market_value",
        "coverage",
        "quoted_numeric_cells",
        "benchmark_link",
    }
    assert expected.issubset(categories), f"Missing checks: {expected - categories}"
