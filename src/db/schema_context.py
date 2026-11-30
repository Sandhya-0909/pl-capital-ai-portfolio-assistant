"""Schema introspection for the portfolio database.

Provides the approved-table list, a structured view of every table (columns and
foreign keys read from the live database) and a text rendering used as context
for the Gemini text-to-SQL prompt.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from src.config import DB_PATH
from src.db.connection import read_only_connection

# Tables the SQL tool is allowed to query. Any other table is rejected.
APPROVED_TABLES: tuple[str, ...] = (
    "sectors",
    "securities",
    "benchmarks",
    "portfolios",
    "holdings",
    "transactions",
    "historical_prices",
    "portfolio_performance",
    "risk_metrics",
)


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    notnull: bool
    pk: bool


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...] = field(default_factory=tuple)
    foreign_keys: tuple[tuple[str, str, str], ...] = field(default_factory=tuple)

    def column_names(self) -> set[str]:
        return {c.name.lower() for c in self.columns}


def load_schema(conn: sqlite3.Connection | None = None) -> dict[str, Table]:
    """Read table/column/foreign-key metadata from the live database.

    Args:
        conn: optional existing connection; a read-only one is opened otherwise.
    """
    owns_conn = conn is None
    conn = conn or read_only_connection(DB_PATH)
    try:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        tables: dict[str, Table] = {}
        for name in names:
            columns = tuple(
                Column(
                    name=row["name"],
                    type=row["type"],
                    notnull=bool(row["notnull"]),
                    pk=bool(row["pk"]),
                )
                for row in conn.execute(f"PRAGMA table_info({name})")
            )
            fks = tuple(
                (row["from"], row["table"], row["to"])
                for row in conn.execute(f"PRAGMA foreign_key_list({name})")
            )
            tables[name] = Table(name=name, columns=columns, foreign_keys=fks)
        return tables
    finally:
        if owns_conn:
            conn.close()


def schema_text(tables: dict[str, Table] | None = None) -> str:
    """Render the schema as compact DDL-like text for an LLM prompt."""
    tables = tables or load_schema()
    lines: list[str] = []
    for name in APPROVED_TABLES:
        table = tables.get(name)
        if table is None:
            continue
        cols = ", ".join(
            f"{c.name} {c.type or 'TEXT'}{' PK' if c.pk else ''}" for c in table.columns
        )
        lines.append(f"{name}({cols})")
        for from_col, to_table, to_col in table.foreign_keys:
            lines.append(f"  FK {from_col} -> {to_table}({to_col})")
    return "\n".join(lines)


def validate_against_schema(sql: str, conn: sqlite3.Connection) -> None:
    """Validate that ``sql`` compiles against the real schema.

    Uses SQLite's own compiler via ``EXPLAIN`` (which does not execute the
    statement), so unknown tables/columns and syntax errors are caught
    regardless of how the SQL was produced.

    Raises:
        sqlite3.Error: with SQLite's diagnostic message on failure.
    """
    conn.execute(f"EXPLAIN {sql}")


def main() -> int:
    print(schema_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
