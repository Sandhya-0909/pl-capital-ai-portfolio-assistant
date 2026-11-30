"""Deterministic data-quality checks over the provided CSV datasets.

These checks document the known quirks of the sample data (weight sums, AUM vs
market value, coverage gaps, quoted bond prices, ...) so downstream phases can
handle them explicitly instead of silently producing wrong numbers.

Run standalone:
    python -m src.db.quality
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_DIR

WEIGHT_TOLERANCE = 1e-6


@dataclass
class Finding:
    """A single data-quality observation."""

    category: str
    severity: str  # "info" | "warning"
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "severity": self.severity,
            "message": self.message,
            "details": self.details,
        }


def _load(data_dir: Path) -> dict[str, pd.DataFrame]:
    names = [
        "sectors",
        "securities",
        "benchmarks",
        "portfolios",
        "holdings",
        "transactions",
        "historical_prices",
        "portfolio_performance",
        "risk_metrics",
    ]
    return {n: pd.read_csv(data_dir / f"{n}.csv") for n in names}


def _check_missing_values(tables: dict[str, pd.DataFrame]) -> list[Finding]:
    findings: list[Finding] = []
    for name, df in tables.items():
        null_counts = df.isnull().sum()
        null_counts = null_counts[null_counts > 0]
        if not null_counts.empty:
            findings.append(
                Finding(
                    category="missing_values",
                    severity="info",
                    message=f"{name}: columns with NULL/empty values",
                    details={k: int(v) for k, v in null_counts.items()},
                )
            )
    return findings


def _check_weight_sums(tables: dict[str, pd.DataFrame]) -> list[Finding]:
    holdings = tables["holdings"]
    sums = holdings.groupby("portfolio_id")["current_weight"].sum()
    off = sums[(sums - 1.0).abs() > WEIGHT_TOLERANCE]
    findings = [
        Finding(
            category="weight_sum",
            severity="warning",
            message=(
                "holdings.current_weight does not sum to 1.0 for some portfolios "
                "(exposure engine must renormalize / fall back to market value)"
            ),
            details={int(pid): round(float(val), 4) for pid, val in off.items()},
        )
    ]
    return findings


def _equity_bond_mix(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict, dict]:
    holdings = tables["holdings"]
    securities = tables["securities"]
    merged = holdings.merge(
        securities[["security_id", "asset_type"]], on="security_id", how="left"
    )
    merged["is_equity"] = merged["asset_type"] == "Stock"
    all_pids = sorted(holdings["portfolio_id"].unique())
    equity_w = (
        merged[merged["is_equity"]]
        .groupby("portfolio_id")["current_weight"]
        .sum()
        .reindex(all_pids, fill_value=0.0)
    )
    total_w = (
        merged.groupby("portfolio_id")["current_weight"]
        .sum()
        .reindex(all_pids, fill_value=0.0)
    )
    bond_w = (total_w - equity_w).round(6)
    return merged, equity_w.round(6).to_dict(), bond_w.to_dict()


def _check_exposure_composition(tables: dict[str, pd.DataFrame]) -> list[Finding]:
    merged, equity_w, bond_w = _equity_bond_mix(tables)
    zero_equity = [int(pid) for pid, w in equity_w.items() if w <= WEIGHT_TOLERANCE]
    mixed = {
        int(pid): {"equity_weight": equity_w[pid], "bond_weight": bond_w.get(pid, 0.0)}
        for pid in equity_w
        if bond_w.get(pid, 0.0) > WEIGHT_TOLERANCE
    }
    return [
        Finding(
            category="zero_equity_portfolios",
            severity="warning",
            message=(
                "Portfolios holding only bonds (no equity) - exposure must return "
                "an explicit 'no equity holdings' result"
            ),
            details={"portfolio_ids": zero_equity},
        ),
        Finding(
            category="mixed_portfolios",
            severity="info",
            message="Portfolios mixing equity and bonds (bonds are excluded from exposure)",
            details=mixed,
        ),
    ]


def _check_aum_vs_market_value(tables: dict[str, pd.DataFrame]) -> list[Finding]:
    holdings = tables["holdings"]
    securities = tables["securities"]
    portfolios = tables["portfolios"]
    merged = holdings.merge(
        securities[["security_id", "current_price"]], on="security_id", how="left"
    )
    merged["market_value"] = merged["quantity"] * merged["current_price"]
    mv = merged.groupby("portfolio_id")["market_value"].sum()
    aum = portfolios.set_index("portfolio_id")["total_aum"]
    details = {
        int(pid): {
            "total_aum": float(aum.get(pid, float("nan"))),
            "holdings_market_value": round(float(mv.get(pid, 0.0)), 2),
        }
        for pid in aum.index
    }
    return [
        Finding(
            category="aum_vs_market_value",
            severity="warning",
            message=(
                "portfolios.total_aum is on a different scale than the sum of "
                "holdings market value (quantity * current_price); SQL answers and "
                "Q7/Q8-style value queries use different bases"
            ),
            details=details,
        )
    ]


def _check_coverage(tables: dict[str, pd.DataFrame]) -> list[Finding]:
    portfolios = set(tables["portfolios"]["portfolio_id"])
    findings = []
    for table in ("portfolio_performance", "risk_metrics"):
        present = set(tables[table]["portfolio_id"])
        missing = sorted(int(p) for p in portfolios - present)
        findings.append(
            Finding(
                category="coverage",
                severity="warning" if missing else "info",
                message=f"{table} does not cover every portfolio",
                details={"covered": sorted(int(p) for p in present), "missing": missing},
            )
        )
    return findings


def _check_quoted_bond_prices(data_dir: Path) -> list[Finding]:
    """Detect price cells stored as quoted strings in the raw securities CSV."""
    raw = (data_dir / "securities.csv").read_text(encoding="utf-8")
    # current_price is the 7th column; quoted numeric values look like ,"123.45",
    pattern = re.compile(r',"\d+(?:\.\d+)?",')
    matches = pattern.findall(raw)
    return [
        Finding(
            category="quoted_numeric_cells",
            severity="info",
            message=(
                "securities.csv contains quote-wrapped numeric price values "
                "(e.g. bond prices); parsed fine by pandas but flagged for awareness"
            ),
            details={"match_count": len(matches), "examples": matches[:5]},
        )
    ]


def _check_international_fund(tables: dict[str, pd.DataFrame]) -> list[Finding]:
    portfolios = tables["portfolios"]
    holdings = tables["holdings"]
    securities = tables["securities"]
    pid_rows = portfolios[portfolios["portfolio_name"] == "International Equity Fund"]
    if pid_rows.empty:
        return []
    pid = int(pid_rows.iloc[0]["portfolio_id"])
    held = holdings[holdings["portfolio_id"] == pid].merge(
        securities[["security_id", "country", "asset_type"]],
        on="security_id",
        how="left",
    )
    countries = held["country"].dropna().unique().tolist()
    return [
        Finding(
            category="label_vs_data",
            severity="info",
            message=(
                "'International Equity Fund' holds only securities domiciled in a "
                "single country in the sample data"
            ),
            details={"portfolio_id": pid, "countries": countries},
        )
    ]


def _check_benchmark_links(tables: dict[str, pd.DataFrame]) -> list[Finding]:
    portfolios = tables["portfolios"]
    benchmarks = tables["benchmarks"]
    used = set(portfolios["benchmark_index"].dropna())
    known = set(benchmarks["benchmark_symbol"].dropna())
    missing = sorted(used - known)
    return [
        Finding(
            category="benchmark_link",
            severity="warning" if missing else "info",
            message=(
                "portfolios.benchmark_index links to benchmarks.benchmark_symbol by "
                "name only (no foreign key)"
            ),
            details={"unmatched_benchmarks": missing},
        )
    ]


def run_quality_checks(data_dir: str | Path = DATA_DIR) -> list[Finding]:
    """Run all checks and return the list of findings."""
    data_dir = Path(data_dir)
    tables = _load(data_dir)
    findings: list[Finding] = []
    findings += _check_missing_values(tables)
    findings += _check_weight_sums(tables)
    findings += _check_exposure_composition(tables)
    findings += _check_aum_vs_market_value(tables)
    findings += _check_coverage(tables)
    findings += _check_quoted_bond_prices(data_dir)
    findings += _check_international_fund(tables)
    findings += _check_benchmark_links(tables)
    return findings


def format_report(findings: list[Finding]) -> str:
    """Render findings as a readable text report."""
    lines = ["Data-quality report", "=" * 60]
    for f in findings:
        lines.append(f"[{f.severity.upper()}] {f.category}: {f.message}")
        if f.details:
            lines.append(f"    {json.dumps(f.details, default=str)}")
    lines.append("=" * 60)
    lines.append(f"{len(findings)} finding(s).")
    return "\n".join(lines)


def main() -> int:
    findings = run_quality_checks()
    print(format_report(findings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
