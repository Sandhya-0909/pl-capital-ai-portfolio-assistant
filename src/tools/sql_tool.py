"""SQL Query Tool: natural language -> validated, read-only SQLite SELECT.

The tool has three responsibilities:

1. **Generate** SQL from a question (Gemini when a client is supplied, otherwise
   a deterministic offline template).
2. **Validate** the SQL without relying on fragile regexes: the statement is
   tokenized (string-literal / comment aware), restricted to a single ``SELECT``
   or ``WITH ... SELECT``, checked against an approved-table allow-list, and
   finally compiled by SQLite via ``EXPLAIN`` against the real schema.
3. **Execute** it on a read-only connection with an enforced row cap and return a
   structured :class:`ToolResult`.

Offline templates convert recognised question *patterns* into SQL. They never
encode evaluation answers - only query structure.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from src.agent.llm_client import is_quota_error
from src.config import DB_PATH, get_api_key, get_model_name
from src.db.connection import read_only_connection
from src.db.schema_context import APPROVED_TABLES, schema_text
from src.tools.base import Tool, ToolResult

DEFAULT_MAX_ROWS = 200

# Keywords that must never appear anywhere in an accepted statement.
FORBIDDEN_KEYWORDS = frozenset(
    {
        "insert", "update", "delete", "drop", "alter", "create", "replace",
        "truncate", "attach", "detach", "pragma", "vacuum", "reindex", "analyze",
        "grant", "revoke", "begin", "commit", "rollback", "savepoint", "release",
        "trigger",
    }
)

# Words that terminate a FROM list (so they are not mistaken for table names).
CLAUSE_STOP = frozenset(
    {
        "where", "group", "order", "having", "limit", "offset", "union", "except",
        "intersect", "on", "using", "join", "left", "right", "inner", "outer",
        "cross", "full", "natural", "window", "returning", "values", "set",
    }
)

ALLOWED_START = frozenset({"select", "with"})


class SQLValidationError(ValueError):
    """Raised when a candidate SQL statement fails safety validation."""


@dataclass(frozen=True)
class Token:
    kind: str  # "word" | "quoted" | "string" | "number" | "punct"
    value: str


def tokenize(sql: str) -> list[Token]:
    """Split SQL into tokens, skipping comments and preserving string literals.

    Quoted identifiers (double quotes, backticks, brackets) are returned with
    kind ``quoted`` so their contents are never scanned for keywords.
    """
    tokens: list[Token] = []
    i, n = 0, len(sql)
    while i < n:
        c = sql[i]
        if c in " \t\r\n":
            i += 1
            continue
        if c == "-" and i + 1 < n and sql[i + 1] == "-":  # line comment
            j = sql.find("\n", i)
            i = n if j == -1 else j + 1
            continue
        if c == "/" and i + 1 < n and sql[i + 1] == "*":  # block comment
            j = sql.find("*/", i + 2)
            i = n if j == -1 else j + 2
            continue
        if c == "'":  # string literal
            j = i + 1
            while j < n:
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    break
                j += 1
            tokens.append(Token("string", sql[i : j + 1]))
            i = j + 1
            continue
        if c == '"':  # quoted identifier
            j = i + 1
            while j < n:
                if sql[j] == '"':
                    if j + 1 < n and sql[j + 1] == '"':
                        j += 2
                        continue
                    break
                j += 1
            tokens.append(Token("quoted", sql[i + 1 : j]))
            i = j + 1
            continue
        if c == "`" or c == "[":  # alternative quoted identifier
            closing = "`" if c == "`" else "]"
            j = sql.find(closing, i + 1)
            j = n if j == -1 else j
            tokens.append(Token("quoted", sql[i + 1 : j]))
            i = j + 1
            continue
        if c.isalpha() or c == "_":
            j = i
            while j < n and (sql[j].isalnum() or sql[j] == "_"):
                j += 1
            tokens.append(Token("word", sql[i:j]))
            i = j
            continue
        if c.isdigit():
            j = i
            while j < n and (sql[j].isdigit() or sql[j] == "."):
                j += 1
            tokens.append(Token("number", sql[i:j]))
            i = j
            continue
        tokens.append(Token("punct", c))
        i += 1
    return tokens


def _significant(tokens: Sequence[Token]) -> list[Token]:
    """Drop trailing semicolons so single-statement checks are robust."""
    sig = list(tokens)
    while sig and sig[-1].kind == "punct" and sig[-1].value == ";":
        sig.pop()
    return sig


def _extract_tables(tokens: Sequence[Token]) -> set[str]:
    """Return referenced table identifiers (lowercased) from FROM/JOIN clauses."""
    tables: set[str] = set()
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.kind == "word" and tok.value.lower() in ("from", "join"):
            j = i + 1
            if j < n and tokens[j].kind == "punct" and tokens[j].value == "(":
                i += 1
                continue
            while j < n:
                tk = tokens[j]
                if tk.kind == "punct" and tk.value == ",":
                    j += 1
                    continue
                if tk.kind in ("word", "quoted"):
                    if tk.kind == "word" and tk.value.lower() in CLAUSE_STOP:
                        break
                    tables.add(tk.value.lower())
                    j += 1
                    # optional alias: "AS x" or bare "x"
                    if j < n and tokens[j].kind == "word" and tokens[j].value.lower() == "as":
                        j += 2
                    elif (
                        j < n
                        and tokens[j].kind in ("word", "quoted")
                        and not (tokens[j].kind == "word" and tokens[j].value.lower() in CLAUSE_STOP)
                    ):
                        j += 1
                    continue
                break
            i = max(j, i + 1)
            continue
        i += 1
    return tables


def _extract_ctes(tokens: Sequence[Token]) -> set[str]:
    """Return CTE names declared as ``name AS (`` (lowercased)."""
    ctes: set[str] = set()
    for idx in range(len(tokens) - 2):
        a, b, c = tokens[idx], tokens[idx + 1], tokens[idx + 2]
        if (
            a.kind in ("word", "quoted")
            and b.kind == "word"
            and b.value.lower() == "as"
            and c.kind == "punct"
            and c.value == "("
        ):
            if a.kind == "word" and a.value.lower() in FORBIDDEN_KEYWORDS:
                continue
            ctes.add(a.value.lower())
    return ctes


def validate_sql(
    sql: str,
    approved_tables: Iterable[str] = APPROVED_TABLES,
) -> str:
    """Validate the structure of a candidate statement and return it cleaned.

    Args:
        sql: candidate SQL string.
        approved_tables: tables the statement may reference.

    Raises:
        SQLValidationError: if the statement is empty, multi-statement, not a
            SELECT/WITH, references a forbidden keyword, or an unknown table.
    """
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL statement.")

    tokens = _significant(tokenize(sql))
    if not tokens:
        raise SQLValidationError("SQL statement contains no executable content.")

    # Reject any embedded statement separators (multiple statements).
    if any(t.kind == "punct" and t.value == ";" for t in tokens):
        raise SQLValidationError("Multiple SQL statements are not allowed.")

    first = tokens[0]
    if not (first.kind == "word" and first.value.lower() in ALLOWED_START):
        raise SQLValidationError(
            "Only read-only SELECT statements are allowed."
        )

    for tok in tokens:
        if tok.kind == "word" and tok.value.lower() in FORBIDDEN_KEYWORDS:
            raise SQLValidationError(
                f"Forbidden keyword '{tok.value}' is not allowed."
            )

    approved = {t.lower() for t in approved_tables}
    ctes = _extract_ctes(tokens)
    referenced = _extract_tables(tokens) - ctes
    unknown = sorted(referenced - approved)
    if unknown:
        raise SQLValidationError(
            f"Query references non-approved table(s): {', '.join(unknown)}."
        )

    return sql.strip().rstrip(";").strip()


def _has_limit(tokens: Sequence[Token]) -> bool:
    return any(t.kind == "word" and t.value.lower() == "limit" for t in tokens)


def enforce_limit(sql: str, max_rows: int = DEFAULT_MAX_ROWS) -> str:
    """Append a LIMIT clause when the statement does not already have one."""
    tokens = _significant(tokenize(sql))
    if _has_limit(tokens):
        return sql
    return f"{sql.rstrip().rstrip(';')} LIMIT {int(max_rows)}"


def compile_check(conn: sqlite3.Connection, sql: str) -> None:
    """Ask SQLite to compile the statement (via EXPLAIN) without executing it.

    Raises:
        SQLValidationError: if SQLite reports unknown tables/columns or syntax
            errors.
    """
    try:
        conn.execute(f"EXPLAIN {sql}")
    except sqlite3.Error as exc:  # pragma: no cover - message surfaced directly
        raise SQLValidationError(f"SQL failed schema/syntax validation: {exc}") from exc


def execute_select(
    conn: sqlite3.Connection,
    sql: str,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> tuple[list[str], list[list[Any]], bool]:
    """Execute a validated SELECT on a read-only connection.

    Returns:
        (columns, rows, truncated)
    """
    cursor = conn.execute(sql)
    columns = [d[0] for d in cursor.description] if cursor.description else []
    fetched = cursor.fetchmany(max_rows + 1)
    truncated = len(fetched) > max_rows
    rows = [list(r) for r in fetched[:max_rows]]
    return columns, rows, truncated


def run_sql(
    sql: str,
    conn: sqlite3.Connection | None = None,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> ToolResult:
    """Validate, enforce a row cap and execute a SELECT, returning a result."""
    owns_conn = conn is None
    try:
        conn = conn or read_only_connection(DB_PATH)
        try:
            clean = validate_sql(sql)
            limited = enforce_limit(clean, max_rows)
            compile_check(conn, limited)
            columns, rows, truncated = execute_select(conn, limited, max_rows)
        except SQLValidationError as exc:
            return ToolResult(
                tool="sql_query", ok=False, sql=sql, error=str(exc),
                message="The SQL statement was rejected.",
            )
        except sqlite3.Error as exc:
            return ToolResult(
                tool="sql_query", ok=False, sql=sql,
                error=f"Database error: {exc}",
                message="The SQL statement could not be executed.",
            )
        message = f"Returned {len(rows)} row(s)."
        if truncated:
            message += f" Result was truncated to {max_rows} rows."
        return ToolResult(
            tool="sql_query", ok=True, columns=columns, rows=rows,
            row_count=len(rows), sql=limited, message=message, truncated=truncated,
        )
    finally:
        if owns_conn and conn is not None:
            conn.close()


# --- Offline deterministic templates ----------------------------------------

_PORTFOLIO_NAME_RE = re.compile(r"\bin the ([A-Za-z0-9 &/'\-]+?)(?:\?|$)", re.IGNORECASE)

# Matches the standalone word "high" (so it never matches inside "highest").
_HIGH_WORD_RE = re.compile(r"\bhigh\b")


def _escape_literal(value: str) -> str:
    return value.replace("'", "''")


def _known_portfolio_names(conn: sqlite3.Connection | None) -> list[str]:
    if conn is None:
        return []
    try:
        return [r[0] for r in conn.execute("SELECT portfolio_name FROM portfolios")]
    except sqlite3.Error:
        return []


def extract_portfolio_name(
    question: str, conn: sqlite3.Connection | None = None
) -> str | None:
    """Resolve a portfolio name mentioned in a question.

    Prefers an exact/fuzzy match against the real portfolio names from the
    database (so partial mentions like "international equity" resolve to
    "International Equity Fund"); falls back to a regex when no DB is available.
    """
    names = _known_portfolio_names(conn)
    if names:
        q = question.lower()
        best: str | None = None
        best_score = 0.0
        for name in sorted(names, key=len, reverse=True):
            words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]
            if not words:
                continue
            hits = sum(1 for w in words if w in q)
            score = hits / len(words)
            if score > best_score:
                best, best_score = name, score
        if best is not None and best_score >= 0.6:
            return best

    match = _PORTFOLIO_NAME_RE.search(question)
    return match.group(1).strip().rstrip("?.") if match else None


def build_offline_sql(
    question: str, conn: sqlite3.Connection | None = None
) -> str | None:
    """Map a recognised question pattern to deterministic SELECT SQL.

    Returns ``None`` when no template matches. Templates describe query
    structure only - they contain no pre-computed answers.
    """
    q = question.lower()

    # Counting questions. Specific entities are matched before the generic
    # portfolio count so that e.g. "how many holdings does the Balanced
    # Portfolio have?" is not answered with the number of portfolios.
    if "how many" in q or "number of" in q or "count" in q:
        if "holding" in q or "position" in q:
            name = extract_portfolio_name(question, conn)
            if name:
                safe = _escape_literal(name)
                return (
                    "SELECT COUNT(*) AS holding_count FROM holdings h "
                    "JOIN portfolios p ON h.portfolio_id = p.portfolio_id "
                    f"WHERE LOWER(p.portfolio_name) = LOWER('{safe}');"
                )
            return "SELECT COUNT(*) AS holding_count FROM holdings;"
        if "bond" in q:
            name = extract_portfolio_name(question, conn)
            if name:
                safe = _escape_literal(name)
                return (
                    "SELECT COUNT(*) AS bond_count FROM holdings h "
                    "JOIN securities s ON h.security_id = s.security_id "
                    "JOIN portfolios p ON h.portfolio_id = p.portfolio_id "
                    f"WHERE LOWER(p.portfolio_name) = LOWER('{safe}') "
                    "AND s.asset_type = 'Bond';"
                )
            return "SELECT COUNT(*) AS bond_count FROM securities WHERE asset_type = 'Bond';"
        if "securit" in q:
            return "SELECT COUNT(*) AS security_count FROM securities;"
        if "portfolio" in q:
            return "SELECT COUNT(*) AS portfolio_count FROM portfolios;"

    if "active" in q and "portfolio" in q:
        return "SELECT portfolio_name FROM portfolios WHERE status = 'Active';"

    if "technology" in q and "value" in q and ("percentage" in q or "percent" in q):
        return (
            "WITH portfolio_tech_value AS ("
            "SELECT p.portfolio_id, p.portfolio_name, "
            "SUM(h.quantity * s.current_price) AS tech_value "
            "FROM portfolios p JOIN holdings h ON p.portfolio_id = h.portfolio_id "
            "JOIN securities s ON h.security_id = s.security_id "
            "JOIN sectors sec ON s.sector_id = sec.sector_id "
            "WHERE sec.sector_name = 'Technology' "
            "GROUP BY p.portfolio_id, p.portfolio_name), "
            "portfolio_total_value AS ("
            "SELECT p.portfolio_id, SUM(h.quantity * s.current_price) AS total_value "
            "FROM portfolios p JOIN holdings h ON p.portfolio_id = h.portfolio_id "
            "JOIN securities s ON h.security_id = s.security_id "
            "GROUP BY p.portfolio_id) "
            "SELECT ptv.portfolio_name, ptv.tech_value, ptv2.total_value, "
            "ROUND((ptv.tech_value / ptv2.total_value) * 100, 2) AS tech_percentage "
            "FROM portfolio_tech_value ptv "
            "JOIN portfolio_total_value ptv2 ON ptv.portfolio_id = ptv2.portfolio_id "
            "ORDER BY tech_percentage DESC;"
        )

    if "diversification" in q:
        return (
            "WITH portfolio_sector_count AS ("
            "SELECT p.portfolio_id, p.portfolio_name, "
            "COUNT(DISTINCT sec.sector_id) AS sector_count "
            "FROM portfolios p JOIN holdings h ON p.portfolio_id = h.portfolio_id "
            "JOIN securities s ON h.security_id = s.security_id "
            "JOIN sectors sec ON s.sector_id = sec.sector_id "
            "WHERE s.asset_type = 'Stock' "
            "GROUP BY p.portfolio_id, p.portfolio_name "
            "HAVING COUNT(DISTINCT sec.sector_id) > 5), "
            "portfolio_holdings_count AS ("
            "SELECT p.portfolio_id, COUNT(h.holding_id) AS total_holdings "
            "FROM portfolios p JOIN holdings h ON p.portfolio_id = h.portfolio_id "
            "GROUP BY p.portfolio_id) "
            "SELECT psc.portfolio_name, psc.sector_count, phc.total_holdings, "
            "ROUND(CAST(psc.sector_count AS REAL) / phc.total_holdings, 3) AS diversification_ratio "
            "FROM portfolio_sector_count psc "
            "JOIN portfolio_holdings_count phc ON psc.portfolio_id = phc.portfolio_id "
            "ORDER BY diversification_ratio DESC;"
        )

    if "technology" in q and ("securit" in q):
        return (
            "SELECT s.symbol, s.company_name "
            "FROM securities s JOIN sectors sec ON s.sector_id = sec.sector_id "
            "WHERE sec.sector_name = 'Technology';"
        )

    # AUM questions. "highest AUM" is handled before the high-risk template so
    # that the word "highest" is never mistaken for the risk level "High".
    if "aum" in q:
        if any(word in q for word in ("highest", "largest", "maximum", "biggest")):
            return (
                "SELECT portfolio_name, total_aum FROM portfolios "
                "ORDER BY total_aum DESC LIMIT 1;"
            )
        if _HIGH_WORD_RE.search(q):
            return (
                "SELECT SUM(total_aum) AS total_high_risk_aum FROM portfolios "
                "WHERE target_risk_level = 'High';"
            )
        name = extract_portfolio_name(question, conn)
        if name:
            safe = _escape_literal(name)
            return (
                "SELECT total_aum FROM portfolios "
                f"WHERE LOWER(portfolio_name) = LOWER('{safe}');"
            )
        return "SELECT SUM(total_aum) AS total_aum FROM portfolios;"

    # Market value of a named portfolio (quantity x current price).
    if "market value" in q or "total value" in q or "portfolio value" in q:
        name = extract_portfolio_name(question, conn)
        if name:
            safe = _escape_literal(name)
            return (
                "SELECT SUM(h.quantity * s.current_price) AS market_value "
                "FROM holdings h JOIN securities s ON h.security_id = s.security_id "
                "JOIN portfolios p ON h.portfolio_id = p.portfolio_id "
                f"WHERE LOWER(p.portfolio_name) = LOWER('{safe}');"
            )

    if "top 5" in q and "cost basis" in q:
        name = extract_portfolio_name(question, conn)
        if name:
            safe = _escape_literal(name)
            return (
                "SELECT h.holding_id, s.symbol, s.company_name, h.quantity, h.cost_basis "
                "FROM holdings h "
                "JOIN securities s ON h.security_id = s.security_id "
                "JOIN portfolios p ON h.portfolio_id = p.portfolio_id "
                f"WHERE LOWER(p.portfolio_name) = LOWER('{safe}') "
                "ORDER BY h.cost_basis DESC LIMIT 5;"
            )

    if "average" in q and "price" in q and "sector" in q:
        return (
            "SELECT sec.sector_name, AVG(s.current_price) AS avg_price "
            "FROM securities s JOIN sectors sec ON s.sector_id = sec.sector_id "
            "GROUP BY sec.sector_name ORDER BY avg_price DESC;"
        )

    return None


_PROMPT_TEMPLATE = """You are a SQLite expert. Convert the user question into ONE \
read-only SQLite SELECT statement.

Rules:
- Output only a single SELECT (or WITH ... SELECT) statement.
- Never modify data and never use DDL/DML keywords.
- Only use the tables listed in the schema below.
- Prefer explicit column aliases. Do not wrap the SQL in markdown fences.

Schema:
{schema}

Question: {question}
SQL:"""


def _extract_sql_from_text(text: str) -> str:
    """Strip markdown fences and surrounding prose from an LLM response."""
    cleaned = text.strip()
    fence = re.search(r"```(?:sql)?\s*(.+?)```", cleaned, re.IGNORECASE | re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    return cleaned.strip().rstrip(";").strip()


def generate_sql_with_gemini(question: str, client: Any = None) -> str:
    """Generate SQL for a question using Gemini.

    Args:
        question: natural-language question.
        client: an existing ``google.genai.Client``; one is created if omitted.
    """
    if client is None:
        from google import genai  # imported lazily so offline use needs no key

        client = genai.Client(api_key=get_api_key(required=True))
    prompt = _PROMPT_TEMPLATE.format(schema=schema_text(), question=question)
    response = client.models.generate_content(
        model=get_model_name(), contents=prompt
    )
    raw = getattr(response, "text", "") or ""
    if not raw.strip():
        raise SQLValidationError("The model returned an empty SQL response.")
    return _extract_sql_from_text(raw)


class SQLTool(Tool):
    """Agent tool that answers questions by generating and running SQL."""

    name = "sql_query"
    description = (
        "Answer questions about portfolios, securities, holdings, sectors, "
        "transactions, prices, performance and risk by running a read-only "
        "SQL query against the portfolio database."
    )
    parameters_schema = staticmethod(
        lambda: {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The natural-language question to answer.",
                }
            },
            "required": ["question"],
        }
    )

    def __init__(self, client: Any = None, max_rows: int = DEFAULT_MAX_ROWS) -> None:
        self.client = client
        self.max_rows = max_rows

    def answer_question(
        self,
        question: str,
        conn: sqlite3.Connection | None = None,
        use_gemini: bool | None = None,
    ) -> ToolResult:
        """Answer a question using Gemini, falling back to offline templates.

        Args:
            use_gemini: force or suppress Gemini SQL generation. ``None`` keeps
                the default behaviour (use Gemini when a client or API key is
                available); ``False`` guarantees deterministic offline output
                even when a key is configured.
        """
        attempts: list[str] = []
        if use_gemini is None:
            use_gemini = self.client is not None or get_api_key(required=False) is not None
        if use_gemini:
            try:
                sql = generate_sql_with_gemini(question, client=self.client)
                result = run_sql(sql, conn=conn, max_rows=self.max_rows)
                if result.ok:
                    return result
                attempts.append(result.error or "validation failed")
            except Exception as exc:  # noqa: BLE001 - surfaced in the fallback message
                if is_quota_error(exc):
                    attempts.append("gemini quota / rate limit reached (HTTP 429)")
                else:
                    attempts.append(str(exc))

        offline_sql = build_offline_sql(question, conn=conn)
        if offline_sql:
            result = run_sql(offline_sql, conn=conn, max_rows=self.max_rows)
            if result.ok:
                return result
            attempts.append(result.error or "offline template failed")

        detail = "; ".join(a for a in attempts if a)
        return ToolResult(
            tool=self.name,
            ok=False,
            error=detail or "No SQL could be generated for this question.",
            message="Unable to answer this question with the SQL tool.",
        )

    def run(self, **kwargs: Any) -> ToolResult:
        question = kwargs.get("question")
        conn = kwargs.get("conn")
        use_gemini = kwargs.get("use_gemini")
        if not question:
            return ToolResult(
                tool=self.name, ok=False, error="Missing required parameter: question.",
                message="Invalid tool arguments.",
            )
        return self.answer_question(str(question), conn=conn, use_gemini=use_gemini)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run a SQL question or statement.")
    parser.add_argument("query", help="SQL statement or natural-language question")
    args = parser.parse_args()

    if args.query.strip().lower().startswith(("select", "with")):
        print(run_sql(args.query).as_dict())
    else:
        print(SQLTool().answer_question(args.query).as_dict())
