# Phase 7 — Final Audit Report

**Project:** PL Capital — AI Portfolio Assistant
**Date:** 2026-11-30
**Auditor:** implementation agent
**Scope:** Workstreams WS1–WS8 (full audit, verification, hardening, docs, CI)

All results below are **observed**, not assumed. Where something could not be run
(e.g. free-tier quota), it is marked **skipped/blocked** rather than reported as a
pass. No evaluation answer is hardcoded anywhere in the codebase.

---

## 1. Method

- Read every source module, test module, config and data file.
- Ran the full test suite and the deterministic evaluator against the real DB.
- Exercised live Gemini paths (routing + SQL generation + exposure function call).
- Initialised a local git repo (no commit, no push) to verify ignore rules with
  `git check-ignore`.
- Made only scoped changes; re-ran the full suite afterwards to confirm no
  regressions.

Environment: Windows, Python **3.13.5**, pytest 9.2.0, pandas 2.2.3, numpy 2.2.5,
streamlit 1.50.0, google-genai 3.6.1, python-dotenv 1.0.0.

---

## 2. Requirement conformance (WS1 / WS2)

| Mandatory requirement | Status | Evidence |
|---|---|---|
| SQL Query Tool (NL → SQL) | **Present & wired** | `src/tools/sql_tool.py`; `SQLTool` registered in `src/tools/registry.py` |
| Exposure Calculator (equity-only, bonds excluded) | **Present & wired** | `src/analytics/exposure.py`; `src/tools/exposure_tool.py` |
| Gemini-powered Portfolio Analytics Agent | **Present & wired** | `src/agent/agent.py` + `router.py` + `llm_client.py`; CLI `src/cli/agent_cli.py` |
| Ground-truth Agent Evaluator | **Present & wired** | `src/evaluation/evaluator.py`; CLI `src/cli/evaluate_cli.py`; UI section |
| Working agent (deliverable) | **Met** | CLI + Streamlit, both reuse the core |
| Evaluation script (deliverable) | **Met** | `python -m src.cli.evaluate_cli` → 10/10 |
| Brief documentation on how to run | **Met** | `SOLUTION.md` (root `README.md` left as the original brief) |
| Clean code + error handling | **Met** | typed modules, structured `ToolResult`, graceful fallbacks |

Both agent tools are discoverable via Gemini function declarations
(`gemini_function_declarations()`), so the model can select either tool.

---

## 3. Financial correctness (WS3)

Rules implemented in `src/analytics/exposure.py` (documented in its module
docstring):

- Only `asset_type = 'Stock'` holdings are used; `asset_type = 'Bond'` is
  excluded and reported as `bond_holdings`.
- Weights come from `holdings.current_weight` when present **and** valid for
  every equity holding; otherwise market-value weights (`quantity × price`).
- Equity weights are normalised to sum to 100% (a 0.98 total is scaled up).
- Portfolios with no equity return an explicit `has_equity=False` result;
  missing price + invalid weights return an explicit error (never a silent 0).

**Verification.** The evaluator recomputes reference exposure **independently
from the raw CSVs** and compares with a 0.01 tolerance. Result:
**Q9 and Q10 PASS**; `tests/test_exposure_tool.py` includes cross-checks of every
equity portfolio against the reference, plus normalisation, zero-equity,
missing-weight, all-zero-weight, negative-weight and missing-price cases.

Reference exposure for Q10 (International Equity Fund):
`Energy 38.0%; Technology 36.0%; Automotive 15.0%; Consumer Staples 11.0%` — the
tool returned exactly this.

---

## 4. SQL generation & security (WS4)

`src/tools/sql_tool.py` protects the pipeline with four independent gates:

1. **Tokenise** (string-literal and comment aware) and require a single
   `SELECT` / `WITH … SELECT`; any embedded `;` is rejected.
2. **Forbidden keyword** scan (`INSERT/UPDATE/DELETE/DROP/ALTER/PRAGMA/…`).
3. **Approved-table allow-list** (`APPROVED_TABLES`, 9 tables); CTE names are
   correctly not treated as tables.
4. **SQLite `EXPLAIN` compile check** against the real schema, then execution on
   a **read-only** connection (`file:…?mode=ro`) with a row cap
   (`fetchmany(max_rows+1)` → truncation flag).

The SQL connection is opened read-only, so even if validation were bypassed the
database cannot be mutated. `tests/test_sql_tool.py` asserts write statements are
rejected, unknown columns are reported and results are capped/truncated.

---

## 5. Gemini integration — live results (WS5)

Live tests were executed where quota allowed. **Results below are from actual
runs.**

| Check | Result |
|---|---|
| Detect `GEMINI_API_KEY` without printing it | **PASS** (key never read into logs/UI) |
| Model configuration | **PASS** — `GEMINI_MODEL=gemini-3.5-flash-lite` in `.env`/`.env.example` and `src/config.py` default |
| Real Gemini API call (`test_live_gemini_text2sql`) | **PASS** — ran (not skipped), 2.73 s |
| Function calling — SQL tool | **PASS** — `--gemini -q "How many portfolios do we have in total?"` → `mode: gemini`, `13` |
| Function calling — Exposure tool | **PASS** — `--gemini -q "What are the sector exposures for the Tech Innovation Fund?"` → `mode: gemini`, `Technology 100.0%` |
| Complete agent response from real DB | **PASS** — both calls above returned real DB rows |
| Gemini routing mode | **PASS** — `mode: gemini` reported by the agent |
| Offline fallback preserved | **PASS** — offline evaluator 10/10; quota-fallback unit tests pass |

**Quota behaviour.** The free tier is a **per-model, per-day** limit (HTTP `429
RESOURCE_EXHAUSTED`). The client is configured with `retry_args=None`, so a `429`
triggers **exactly one** API call — never a retry storm. `is_quota_error()`
converts it into a short fallback note, and the agent silently and deterministically
falls back to offline routing. This is covered by
`test_quota_error_does_not_repeat_api_calls` (asserts exactly one call) and
`test_route_quota_error_uses_short_fallback_note`.

> Any future live run may be **blocked by the free-tier daily quota**. When that
> happens the live test is reported as **skipped/blocked**, never as a pass.

---

## 6. UI / UX (WS6)

The Streamlit app (navy financial-services theme) has three sections, all reusing
the shared core:

- **AI Portfolio Assistant** — chat that shows the routing mode, tools selected,
  per-tool explanations, executed SQL and supporting rows; sector answers render
  as a bar chart.
- **Portfolio Analytics Dashboard** — book overview, per-portfolio equity-only
  sector chart, asset allocation, NAV history, returns, risk metrics and holdings.
- **Agent Evaluation Center** — on-demand evaluation with accuracy by type and
  difficulty and per-question results.

**Change made this phase:** when Gemini is requested but the call fails (e.g.
quota), the chat now surfaces an explicit note that the deterministic offline
router answered instead of silently changing mode. Previously the fallback reason
was dropped before reaching the UI.

**Verified:** AppTest integration tests drive the real `app.py`, switch sections,
answer a question, and run an evaluation — all pass, no exceptions.

---

## 7. Error handling & edge cases (WS7)

| Scenario | Handling |
|---|---|
| Missing database file | `app.py` shows a build hint instead of crashing |
| Empty question | rejected with a clear message |
| Unknown tool / tool exception | converted to a structured `ToolResult(ok=False)` |
| Unknown portfolio (exposure) | explicit "Portfolio not found" error |
| Portfolio with no equity | explicit "no equity holdings" result, not an error |
| Missing/invalid weights + missing price | explicit error, no silent zero |
| Gemini unavailable / `429` | offline fallback with a short note; one API call only |
| Unanswerable question | agent returns a graceful message; UI does not crash |

No fabricated numbers: the answer text is built **only** from tool output
(`_format`), and `test_answer_only_contains_tool_output` asserts this.

---

## 8. Docs, Git & CI (WS8)

**Documentation.** `SOLUTION.md` added (setup, run, test, architecture, design
decisions). Root `README.md` — the original assessment brief — was **left
unchanged** as instructed.

**CI.** `.github/workflows/ci.yml` added: on push/PR it installs
`requirements.txt`, builds the DB from the committed CSVs, runs
`pytest -q` and the offline evaluator — **with no API key**, so it never touches
secrets and the live test is skipped automatically.

**Git.**
- Repository initialised locally on branch `main`. **No commit and no push** were
  performed (per instruction).
- `git check-ignore -v` confirms:
  - `.env` → ignored by `.gitignore:2`
  - `portfolio_database.db` → ignored by `.gitignore:5` (`*.db`)
  - `__pycache__/…` → ignored by `.gitignore:10`
- `.env` and the DB do **not** appear in the untracked list.
- Supplied datasets (`data/*.csv`, `ground_truth_dataset.json`) are **kept
  tracked** — per your decision they are non-sensitive sample data required to
  rebuild the DB reproducibly. `.env.example` (placeholder only) is tracked.

**Changes made in WS6–WS8:** `src/agent/agent.py` (added `note` to
`AgentResponse`), `src/ui/sections/chat.py` (surface fallback note),
`.github/workflows/ci.yml`, `SOLUTION.md`. No unrelated files were modified.

---

## 9. Test & evaluator results

```
python -m pytest -q                 ->  151 passed in 7.57s   (0 failed, 0 skipped)
python -m src.cli.evaluate_cli      ->  10/10  (100%)
                                         tool selection 100%, answer correctness 100%
                                         text2sql 8/8, exposure 2/2
                                         easy 3/3, medium 5/5, hard 2/2
```

- **Skipped tests:** none on this machine (an API key is present, so the live
  test ran). On a machine without a key the live test is the only one skipped.
- **Blocked tests:** none at audit time; live runs remain subject to the
  free-tier daily quota described in §5.

---

## 10. Remaining gaps & limitations

1. **Free-tier quota** (per model, per day) can block live Gemini checks on any
   given day; the system degrades to offline by design.
2. **No LICENSE** — omitted by your instruction.
3. **No commit / no push** — the repo is initialised only; committing and
   publishing are left for you to trigger.
4. **Offline router is intent-based** (keyword + fuzzy portfolio-name matching).
   It is deterministic and covers the assessment questions, but a question
   phrased very differently from a known pattern could still fall through to the
   "unable to answer" path.
5. **Data quirks are documented, not "fixed"** — e.g. weights not summing to 1.0
   for one portfolio, AUM vs market-value scale differences, and a
   performance/risk coverage gap. These are recorded in `src/db/quality.py` so
   downstream numbers are handled explicitly.
6. **UI requires the DB to be built first** (`python -m src.db.build_db`); it
   shows a hint when the file is missing.

---

## 11. How to reproduce

```powershell
pip install -r requirements.txt
python -m src.db.build_db
python -m pytest -q
python -m src.cli.evaluate_cli
streamlit run app.py
```
