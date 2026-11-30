"""Shared pytest fixtures for the AI Portfolio Assistant test suite."""

from __future__ import annotations

import sqlite3

import pytest

from src.db.build_db import build_database
from src.db.connection import read_only_connection


@pytest.fixture(scope="session")
def built_db(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Build a fresh database once per test session in a temp directory."""
    db_file = tmp_path_factory.mktemp("db") / "portfolio_database.db"
    build_database(db_path=db_file, verbose=False)
    return str(db_file)


@pytest.fixture(scope="session")
def conn(built_db: str) -> sqlite3.Connection:
    """Read-only connection to the freshly built test database."""
    connection = read_only_connection(built_db)
    yield connection
    connection.close()
