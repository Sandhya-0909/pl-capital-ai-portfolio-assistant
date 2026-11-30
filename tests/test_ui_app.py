"""Integration tests: each Streamlit section renders without errors.

Uses Streamlit's AppTest harness to execute the real ``app.py`` script, switch to
each of the three sections and (for the evaluation centre) run an evaluation.
"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _open_section(section: str) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=60)
    app.run()
    assert not app.exception
    navigate = next(r for r in app.radio if r.label == "Navigate")
    navigate.set_value(section).run()
    return app


def test_chat_section_renders():
    app = _open_section("AI Portfolio Assistant")
    assert not app.exception


def test_chat_answers_a_question_with_a_tool():
    app = _open_section("AI Portfolio Assistant")
    app.chat_input[0].set_value("How many portfolios do we have in total?").run()
    assert not app.exception
    history = app.session_state["chat_history"]
    assert len(history) == 2
    response = history[1]["response"]
    assert response.ok
    assert response.tool_results[0].tool == "sql_query"
    assert response.tool_results[0].rows == [[13]]


def test_chat_handles_unanswerable_question_gracefully():
    app = _open_section("AI Portfolio Assistant")
    app.chat_input[0].set_value("what is the weather in Paris today?").run()
    # The application must never crash on an out-of-scope question.
    assert not app.exception
    assert len(app.session_state["chat_history"]) == 2


def test_chat_renders_tables_insights_and_followup_buttons():
    app = _open_section("AI Portfolio Assistant")
    app.chat_input[0].set_value(
        "What is the average current price of securities in each sector?"
    ).run()
    assert not app.exception
    text = _text(app)
    # A financial table and an insight card are rendered from the tool output.
    assert "| sector_name | avg_price |" in text
    assert "**Insight:**" in text
    # Follow-up suggestions become clickable buttons, not raw answer text.
    assert "You might also ask" not in text
    assert any("Suggested follow-ups" in str(c.value) for c in app.get("caption"))
    followups = [b for b in app.button if b.key and "_followup_" in b.key]
    assert len(followups) >= 1


def test_chat_followup_button_submits_the_next_question():
    app = _open_section("AI Portfolio Assistant")
    app.chat_input[0].set_value("How many portfolios do we have in total?").run()
    followups = [b for b in app.button if b.key and "_followup_" in b.key]
    assert followups, "follow-ups must be clickable buttons"
    target = followups[0]
    target.click().run()
    assert not app.exception
    history = app.session_state["chat_history"]
    # The clicked suggestion is submitted as the next user question.
    assert len(history) == 4
    assert history[2] == {"role": "user", "question": target.label}


def test_chat_keeps_sql_details_available_for_transparency():
    app = _open_section("AI Portfolio Assistant")
    app.chat_input[0].set_value("Which securities are in the Technology sector?").run()
    assert not app.exception
    # Raw SQL is no longer dumped into the answer body...
    assert "SQL result" not in _text(app)
    # ...but stays available in the tool panel for transparency.
    codes = [str(c.value) for c in app.get("code")]
    assert any("SELECT" in code for code in codes)


def test_dashboard_section_renders():
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    # The dashboard must surface real metrics read from the database.
    assert len(app.metric) > 0


def _text(app: AppTest) -> str:
    parts = [getattr(e, "value", "") for e in app.get("caption")]
    parts += [getattr(e, "value", "") for e in app.get("markdown")]
    return " ".join(str(p) for p in parts)


def test_dashboard_removes_duplicate_aum_kpi_and_shows_coverage():
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    labels = [m.label for m in app.metric]
    assert "Stated AUM" in labels
    assert "Holdings market value" in labels
    assert "Performance coverage" in labels
    # The duplicate AUM KPI is gone and the ambiguous label is no longer used.
    assert "Total AUM" not in labels
    assert "Total AUM (incl. all)" not in labels

    coverage = next(m.value for m in app.metric if m.label == "Performance coverage")
    assert coverage == "4 / 13"


def test_dashboard_explains_aum_vs_market_value_and_exposure_basis():
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    text = _text(app)
    # F6: stated AUM contrasted with holdings market value.
    assert "Stated AUM" in text
    assert "Holdings market value" in text
    assert "do not have individual as-of timestamps" in text
    assert "Historical security-price observations" in text
    assert "Latest recorded performance" in text
    # F5: the available exposure basis is clearly named and its method explained.
    assert "Stated weights are normalized to 100%" in text
    assert any(r.label == "Exposure basis" for r in app.radio)


def test_dashboard_overview_uses_passive_count_and_drops_duplicate():
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    labels = [m.label for m in app.metric]
    # F10: the duplicated stock/bond breakdown is consolidated into one metric.
    assert "Stocks / Bonds" not in labels
    portfolios = next(m.value for m in app.metric if m.label == "Portfolios")
    assert portfolios == "13"
    assert "10 active" in _text(app)
    assert "3 passive" in _text(app)
    securities = next(m.value for m in app.metric if m.label == "Securities")
    assert "25 stocks" in securities and "5 bonds" in securities


def test_dashboard_shows_weight_percentages_and_top_holdings():
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    frames = [df.value for df in app.dataframe]
    weight_frames = [df for df in frames if "Weight %" in list(df.columns)]
    # F8: holdings and the top-holdings table display weights as percentages.
    assert weight_frames, "holdings must display weights as percentages"
    assert all("Weight" not in list(df.columns) for df in weight_frames)
    # The stored fraction is shown on a 0-100 percentage scale, not 0-1.
    assert max(float(df["Weight %"].max()) for df in weight_frames) > 1

    # F9: a top-holdings concentration insight is surfaced.
    text = _text(app)
    assert "Top " in text
    assert "holdings market value" in text


def test_dashboard_comparison_chart_and_exports_render():
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    assert any(m.label == "Portfolios to compare" for m in app.multiselect)
    assert any(s.label == "Comparison measure" for s in app.selectbox)
    assert len(app.get("arrow_vega_lite_chart")) >= 4
    download_labels = [button.label for button in app.get("download_button")]
    assert "Export comparison CSV" in download_labels
    assert "Export visible holdings CSV" in download_labels
    assert "Portfolio comparison" in _text(app)


def test_dashboard_comparison_shows_dates_for_historical_metrics():
    app = _open_section("Portfolio Analytics Dashboard")
    metric = next(s for s in app.selectbox if s.label == "Comparison measure")
    metric.set_value("Latest 1M return").run()
    assert not app.exception
    assert "Data date" in app.dataframe[0].value.columns


def test_dashboard_chart_selection_filters_holdings_table(monkeypatch):
    from src.ui.sections import dashboard_view

    monkeypatch.setattr(
        dashboard_view,
        "_sector_chart",
        lambda frame, key, axis_title: (None, "Technology"),
    )
    monkeypatch.setattr(
        dashboard_view,
        "_asset_chart",
        lambda allocation, key: (None, None),
    )
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    visible_holdings = app.dataframe[-1].value
    assert not visible_holdings.empty
    assert set(visible_holdings["Sector"]) == {"Technology"}
    assert len(visible_holdings) < 8


def test_dashboard_insights_default_to_labeled_deterministic_mode():
    app = _open_section("Portfolio Analytics Dashboard")
    assert not app.exception
    mode = next(r for r in app.radio if r.label == "Insight source")
    assert mode.value == "Deterministic"
    assert "Deterministic" in _text(app)


def test_dashboard_gemini_insight_selection_is_explicit_and_allowlisted(monkeypatch):
    from src.ui.sections import dashboard_view

    class FakeGemini:
        def select_dashboard_insights(self, facts):
            return [facts[0]["id"]]

    monkeypatch.setattr(dashboard_view, "GeminiClient", FakeGemini)
    app = _open_section("Portfolio Analytics Dashboard")
    mode = next(r for r in app.radio if r.label == "Insight source")
    mode.set_value("Gemini-curated").run()
    button = next(b for b in app.button if "Gemini" in b.label)
    button.click().run()
    assert not app.exception
    result = app.session_state["dashboard_insights_1"]
    assert result.source == "gemini"
    assert len(result.insights) == 1
    assert "Gemini-curated" in _text(app)


def test_evaluation_section_runs_an_evaluation():
    app = _open_section("Agent Evaluation Center")
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert len(app.dataframe) > 0
