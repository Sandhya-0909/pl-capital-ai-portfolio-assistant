"""Smoke tests for the Streamlit UI wiring (imports + agent construction)."""

from __future__ import annotations

import importlib

from src.ui.agent_service import GEMINI, OFFLINE, build_agent


def test_build_agent_offline(conn):
    agent, warning = build_agent(OFFLINE, conn=conn)
    assert warning is None
    assert agent.mode == "offline"
    assert agent._conn is conn


def test_build_agent_gemini_falls_back_without_key(conn, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent, warning = build_agent(GEMINI, conn=conn)
    assert agent.mode == "offline"
    assert warning is not None and "Gemini" in warning


def test_section_modules_import():
    for module in (
        "src.ui.sections.chat",
        "src.ui.sections.dashboard",
        "src.ui.sections.evaluation",
    ):
        assert importlib.import_module(module) is not None


def test_app_module_imports_without_running():
    # main() is guarded by ``if __name__ == "__main__"`` so importing is safe.
    assert importlib.import_module("app") is not None
