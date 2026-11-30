"""SQLite connection helpers.

The default connection is opened in **read-only** mode so the agent, dashboard
and any ad-hoc query can never mutate the portfolio data.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.config import DB_PATH


class DatabaseNotFoundError(FileNotFoundError):
    """Raised when the SQLite database file does not exist yet."""


def read_only_connection(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    """Open a read-only connection to the portfolio database.

    Raises:
        DatabaseNotFoundError: if the database file has not been built yet.
    """
    path = Path(db_path)
    if not path.exists():
        raise DatabaseNotFoundError(
            f"Database not found at {path}. Build it first with "
            "`python -m src.db.build_db`."
        )
    uri = f"file:{path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def writable_connection(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    """Open a read/write connection (used only by the database builder)."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# Backwards-friendly alias used across the app: read-only by default.
def get_connection(db_path: str | Path = DB_PATH) -> sqlite3.Connection:
    return read_only_connection(db_path)


@contextmanager
def connection(db_path: str | Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a read-only connection and always closing it."""
    conn = read_only_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()
