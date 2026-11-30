# AI Portfolio Assistant — Solution Guide

An AI-powered portfolio analytics assistant built for the PL Capital AI Engineer
internship assessment. It answers natural-language questions over a portfolio
database using a **SQL Query Tool** and an **equity-only Exposure Calculator**,
routed by a **Gemini-powered agent**, and scored by a **ground-truth evaluator**.

The same core is exposed through two interfaces — a command-line agent and a
Streamlit dashboard — so no logic is duplicated between them.

---

## 1. Requirements

- Python 3.10+ (developed and verified on **3.13.5**)
- Packages in `requirements.txt` (`pandas`, `numpy`, `streamlit`,
  `google-genai`, `python-dotenv`, `pytest`)
- A Google AI Studio API key — **optional**; the assistant runs fully offline
  without one.

---

## 2. Setup

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. Build the SQLite database from the provided CSVs
python -m src.db.build_db
```

The builder is idempotent: it recreates `portfolio_database.db` from
`database_schema.sql` and the nine files in `data/`.

---

## 3. Configuration

Copy `.env.example` to `.env` and fill in your own values:

```
GEMINI_API_KEY=your-google-ai-studio-api-key
GEMINI_MODEL=gemini-3.5-flash-lite
```

- `.env` is **git-ignored** and must never be committed.
- `GEMINI_MODEL` is optional; the default is defined in `src/config.py`.
- With no key present the assistant automatically uses **deterministic offline
  routing**, so every command below still works.

---

## 4. Running

### 4.1 Interactive CLI agent

```powershell
python -m src.cli.agent_cli                      # interactive session
python -m src.cli.agent_cli -q "How many portfolios do we have in total?"
python -m src.cli.agent_cli --offline -q "..."   # force deterministic mode
python -m src.cli.agent_cli --gemini  -q "..."   # force Gemini function calling
python -m src.cli.agent_cli --show-route -q "..."  # preview the offline route
```

### 4.2 Ground-truth evaluator (CLI)

```powershell
python -m src.cli.evaluate_cli             # all 10 questions, offline
python -m src.cli.evaluate_cli --verbose   # per-question detail
python -m src.cli.evaluate_cli --json      # machine-readable report
python -m src.cli.evaluate_cli --gemini    # route via Gemini (falls back offline)
```

Exit code is `0` only when every question passes.

### 4.3 Streamlit dashboard

```powershell
streamlit run app.py
```

Three sections are available from the sidebar:

- **AI Portfolio Assistant** — natural-language chat; shows the tools selected,
  their explanations, the executed SQL and the supporting rows.
- **Portfolio Analytics Dashboard** — database-backed metrics, equity-only
  sector charts, asset allocation, performance, holdings and risk.
- **Agent Evaluation Center** — runs the evaluator on demand and reports
  accuracy by type and difficulty. Results are computed live; nothing is stored.

---

## 5. Testing

```powershell
python -m pytest -q
```

- The suite rebuilds a fresh database from the CSVs in a temp directory, so it is
  independent of your local `portfolio_database.db`.
- One **live** test (`tests/test_sql_tool.py::test_live_gemini_text2sql`) calls
  the real Gemini API and is **skipped automatically** when `GEMINI_API_KEY` is
  not set.
- CI (`.github/workflows/ci.yml`) runs the suite offline with no API key.

---

## 6. Architecture

```
src/
  config.py            Central paths, model default and API-key loader
  db/
    build_db.py        CSV -> SQLite builder (idempotent)
    connection.py      Read-only (mode=ro) and writable connections
    schema_context.py  Approved-table allow-list + schema text + EXPLAIN check
    quality.py         Data-quality findings over the raw CSVs
  analytics/
    exposure.py        Equity-only sector exposure (pure + DB-backed)
  tools/
    base.py            Tool / ToolResult abstractions
    sql_tool.py        NL -> validated SELECT + offline templates
    exposure_tool.py   Agent wrapper over the exposure calculator
    registry.py        Single source of truth for agent tools
  agent/
    prompts.py         Gemini system instruction
    llm_client.py      Thin google-genai wrapper + quota detection
    router.py          Gemini + offline routing
    agent.py           PortfolioAgent: route -> execute -> deterministic answer
  evaluation/
    evaluator.py       Ground-truth comparison (no hardcoded answers)
  cli/
    agent_cli.py       Interactive/one-shot CLI
    evaluate_cli.py    Evaluation CLI
  ui/
    theme.py           Financial-services styling
    data_access.py     Read-only dashboard queries (no Streamlit imports)
    agent_service.py   Agent construction for the UI
    sections/          chat.py | dashboard.py | evaluation.py
app.py                 Streamlit entry point
```

**Design principle:** presentation layers (CLI, UI) are thin. Routing, SQL
generation, exposure maths and evaluation live once, in `src`, and are reused
everywhere.

---

## 7. Key design decisions

**Equity-only exposure.** Bonds (`asset_type = 'Bond'`) are excluded entirely.
When `holdings.current_weight` is present and valid for every equity holding it
is used; otherwise market-value weights (`quantity × current_price`) are used.
Either way the equity weights are normalised to sum to 100%. A portfolio with no
equity returns an explicit "no equity holdings" result.

**SQL safety.** Generated SQL is tokenised (string/comment aware), restricted to
a single `SELECT`/`WITH`, screened against a forbidden-keyword list and an
approved-table allow-list, compiled by SQLite via `EXPLAIN`, then executed on a
read-only connection with an enforced row cap.

**No fabrication.** Every figure in an answer comes from a tool result. The
evaluator recomputes reference exposure independently from the raw CSVs.

**Offline fallback.** If no key is configured, or a Gemini call fails (including
free-tier quota `429`), the agent falls back to deterministic offline routing and
says so — it never repeats the API call.
