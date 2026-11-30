"""Tests for grounded dashboard insight selection and offline fallback."""

from __future__ import annotations

from types import SimpleNamespace

from src.agent.llm_client import GeminiClient
from src.ui.insight_service import select_insights


FACTS = [
    {"id": "largest_sector", "text": "Technology is 62.50% of listed equity exposure."},
    {"id": "top_five", "text": "Top five holdings account for 74.20% of holdings market value."},
    {"id": "latest_return", "text": "The recorded 1M return is 2.10% as of 2023-10-09."},
    {"id": "extra", "text": "A fourth verified observation."},
]


class SelectingClient:
    def __init__(self, selected: list[str]) -> None:
        self.selected = selected
        self.received: list[dict[str, str]] | None = None

    def select_dashboard_insights(self, facts: list[dict[str, str]]) -> list[str]:
        self.received = facts
        return self.selected


class FailingClient:
    def __init__(self, message: str) -> None:
        self.message = message

    def select_dashboard_insights(self, facts: list[dict[str, str]]) -> list[str]:
        raise RuntimeError(self.message)


def test_deterministic_insights_use_only_existing_database_facts():
    result = select_insights(FACTS)
    assert result.source == "deterministic"
    assert result.insights == FACTS[:3]
    assert result.message == ""


def test_gemini_can_only_select_allowlisted_fact_ids():
    client = SelectingClient(["top_five", "invented", "largest_sector"])
    result = select_insights(FACTS, client)
    assert result.source == "gemini"
    assert [fact["id"] for fact in result.insights] == ["top_five", "largest_sector"]
    assert client.received == [{"id": fact["id"], "text": fact["text"]} for fact in FACTS]


def test_invalid_gemini_selection_falls_back_to_deterministic_facts():
    result = select_insights(FACTS, SelectingClient(["invented"]))
    assert result.source == "deterministic"
    assert result.insights == FACTS[:3]
    assert "could not select" in result.message


def test_gemini_failure_falls_back_without_exposing_raw_error():
    result = select_insights(FACTS, FailingClient("429 RESOURCE_EXHAUSTED: secret payload"))
    assert result.source == "deterministic"
    assert result.insights == FACTS[:3]
    assert "temporarily unavailable" in result.message.lower()
    assert "secret payload" not in result.message


def test_empty_fact_set_never_calls_gemini():
    result = select_insights([], SelectingClient(["anything"]))
    assert result.source == "deterministic"
    assert result.insights == []
    assert "No verified observations" in result.message


def test_gemini_client_requests_only_allowlisted_observation_ids():
    class FakeModels:
        prompt = ""
        config = None

        def generate_content(self, *, model, contents, config):
            self.prompt = contents
            self.config = config
            return SimpleNamespace(text='{"insight_ids":["largest_sector"]}')

    models = FakeModels()
    client = object.__new__(GeminiClient)
    client.model = "test-model"
    client._client = SimpleNamespace(models=models)
    assert client.select_dashboard_insights(FACTS) == ["largest_sector"]
    assert "Do not write or alter financial claims" in models.prompt
    assert "largest_sector" in models.prompt
    assert models.config.response_mime_type == "application/json"
