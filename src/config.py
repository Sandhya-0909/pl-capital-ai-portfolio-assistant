"""Central configuration: filesystem paths, runtime settings and the API key loader.

All other modules import paths from here so that locations are defined in a single
place. Secrets are read from the environment (``.env``) and never hardcoded.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a local .env file if it exists (no-op otherwise).
load_dotenv()

# --- Filesystem layout -------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
SCHEMA_PATH: Path = BASE_DIR / "database_schema.sql"
GROUND_TRUTH_PATH: Path = BASE_DIR / "ground_truth_dataset.json"
DB_PATH: Path = BASE_DIR / "portfolio_database.db"

# --- Gemini settings ---------------------------------------------------------
GEMINI_API_KEY_ENV: str = "GEMINI_API_KEY"
DEFAULT_MODEL: str = "gemini-3.5-flash-lite"


class ConfigError(RuntimeError):
    """Raised when required configuration (e.g. the API key) is missing."""


def get_model_name() -> str:
    """Return the Gemini model name, overridable via the GEMINI_MODEL env var."""
    return os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def get_api_key(required: bool = True) -> str | None:
    """Return the Gemini API key.

    Args:
        required: when True, raise ``ConfigError`` if the key is absent.

    Returns:
        The API key string, or ``None`` when ``required`` is False and unset.
    """
    key = os.getenv(GEMINI_API_KEY_ENV, "").strip()
    if not key:
        if required:
            raise ConfigError(
                f"{GEMINI_API_KEY_ENV} is not set. Copy .env.example to .env and "
                "add your Google AI Studio key."
            )
        return None
    return key
