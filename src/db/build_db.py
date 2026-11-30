"""Build the SQLite portfolio database from the schema and the CSV datasets.

Usage:
    python -m src.db.build_db

The builder is idempotent: it recreates the database file from scratch each time
so the result is always reproducible from the provided source files.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.config import DATA_DIR, DB_PATH, SCHEMA_PATH

# CSV file -> destination table, listed in foreign-key-safe load order.
LOAD_ORDER: list[tuple[str, str]] = [
    ("sectors.csv", "sectors"),
    ("securities.csv", "securities"),
    ("benchmarks.csv", "benchmarks"),
    ("portfolios.csv", "portfolios"),
    ("holdings.csv", "holdings"),
    ("transactions.csv", "transactions"),
    ("historical_prices.csv", "historical_prices"),
    ("portfolio_performance.csv", "portfolio_performance"),
    ("risk_metrics.csv", "risk_metrics"),
]


def _read_schema(schema_path: Path) -> str:
    """Return the contents of the SQL schema file."""
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")
    return schema_path.read_text(encoding="utf-8")


def _native(value: Any) -> Any:
    """Convert a pandas/numpy scalar into a plain Python value for sqlite3.

    Empty values become ``None`` (SQL NULL); numpy integers/floats are converted
    to native types because Python 3.12+ no longer adapts numpy scalars.
    """
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        f = float(value)
        return None if math.isnan(f) else f
    if isinstance(value, np.bool_):
        return bool(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _df_to_rows(df: pd.DataFrame) -> tuple[list[str], list[tuple]]:
    """Convert a DataFrame into (column names, native-valued row tuples)."""
    columns = list(df.columns)
    rows = [
        tuple(_native(record[col]) for col in columns)
        for record in df.to_dict(orient="records")
    ]
    return columns, rows


def _insert_dataframe(conn: sqlite3.Connection, df: pd.DataFrame, table: str) -> int:
    """Insert every row of ``df`` into ``table`` using an explicit column list."""
    if df.empty:
        return 0
    columns, rows = _df_to_rows(df)
    placeholders = ", ".join("?" for _ in columns)
    col_list = ", ".join(columns)
    sql = f'INSERT INTO "{table}" ({col_list}) VALUES ({placeholders})'
    conn.executemany(sql, rows)
    return len(rows)


def build_database(
    db_path: str | Path = DB_PATH,
    data_dir: str | Path = DATA_DIR,
    schema_path: str | Path = SCHEMA_PATH,
    verbose: bool = True,
) -> Path:
    """Create the database file and load all CSV datasets into it.

    Returns the path to the freshly built database.
    """
    db_path = Path(db_path)
    data_dir = Path(data_dir)
    schema_path = Path(schema_path)

    # Start from a clean file so builds are deterministic.
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(_read_schema(schema_path))
        for csv_name, table in LOAD_ORDER:
            csv_path = data_dir / csv_name
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing dataset: {csv_path}")
            df = pd.read_csv(csv_path)
            inserted = _insert_dataframe(conn, df, table)
            if verbose:
                print(f"  loaded {inserted:>4} rows -> {table}")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    if verbose:
        print(f"Database built at: {db_path}")
    return db_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the portfolio SQLite DB.")
    parser.add_argument("--db", default=str(DB_PATH), help="output database path")
    parser.add_argument("--data-dir", default=str(DATA_DIR), help="CSV directory")
    parser.add_argument("--schema", default=str(SCHEMA_PATH), help="schema SQL file")
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    print("Building portfolio database from source CSVs...")
    build_database(
        db_path=args.db,
        data_dir=args.data_dir,
        schema_path=args.schema,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
