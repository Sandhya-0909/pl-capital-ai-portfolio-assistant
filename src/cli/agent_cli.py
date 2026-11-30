"""Interactive command-line Portfolio Assistant (the original CLI agent).

Usage:
    python -m src.cli.agent_cli                 # interactive session
    python -m src.cli.agent_cli -q "..."        # answer one question and exit
    python -m src.cli.agent_cli --offline       # force deterministic offline mode
    python -m src.cli.agent_cli --gemini        # force Gemini function calling

Type ``help`` for commands, ``exit`` (or Ctrl-D) to quit.
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from src.agent.agent import AgentResponse, PortfolioAgent
from src.agent.llm_client import GeminiClient
from src.agent.router import offline_route
from src.config import DB_PATH, ConfigError
from src.db.connection import read_only_connection

BANNER = """\
============================================================
  PL Capital - AI Portfolio Assistant (CLI)
  Ask questions about portfolios, holdings, sectors, performance,
  risk and equity sector exposure.
  Commands:  help | examples | exit (or 'q')
============================================================"""

EXAMPLES = """\
Examples:
  How many portfolios do we have in total?
  What are the names of all active portfolios?
  Which securities are in the Technology sector?
  What is the total AUM for portfolios with high target risk level?
  Show me the top 5 holdings by cost basis in the Growth Equity Fund
  What are the sector exposures for the Tech Innovation Fund?
  Calculate the sector exposure breakdown for international equity
"""


def _build_agent(args: argparse.Namespace) -> PortfolioAgent:
    """Create the agent according to the requested routing mode."""
    if args.offline:
        return PortfolioAgent(client=None, mode="offline")
    try:
        client = GeminiClient()
    except ConfigError:
        if args.gemini:
            print("GEMINI_API_KEY is not set; falling back to offline mode.\n")
        return PortfolioAgent(client=None, mode="offline")
    return PortfolioAgent(client=client, mode="auto")


def _print_response(response: AgentResponse) -> None:
    """Render an agent response to the terminal."""
    header = f"[mode: {response.mode}]"
    print(f"\n{header}")
    print(response.answer)
    if not response.ok and response.error:
        print(f"\n(error: {response.error})")
    print()


def _print_route(question: str) -> None:
    """Preview the offline route for a question (uses the DB to resolve names)."""
    conn = None
    try:
        conn = read_only_connection(DB_PATH)
    except Exception:  # noqa: BLE001 - preview must never break the CLI
        conn = None
    try:
        decision = offline_route(question, conn)
    finally:
        if conn is not None:
            conn.close()
    calls = ", ".join(f"{c.name}({c.args})" for c in decision.calls)
    print(f"  offline route -> {calls}")


def _interactive(agent: PortfolioAgent) -> int:
    print(BANNER)
    print(f"Routing mode: {agent.mode}\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if not question:
            continue
        command = question.lower()
        if command in {"exit", "quit", "q"}:
            print("Goodbye!")
            return 0
        if command == "help":
            print("Commands: help | examples | exit (or 'q')")
            continue
        if command == "examples":
            print(EXAMPLES)
            continue

        response = agent.answer(question)
        _print_response(response)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI Portfolio Assistant CLI")
    parser.add_argument("-q", "--question", help="answer a single question and exit")
    parser.add_argument(
        "--offline", action="store_true", help="force deterministic offline routing"
    )
    parser.add_argument(
        "--gemini", action="store_true", help="require Gemini function calling"
    )
    parser.add_argument(
        "--show-route", action="store_true", help="print the offline route for a question"
    )
    args = parser.parse_args(argv)

    if args.offline and args.gemini:
        parser.error("--offline and --gemini are mutually exclusive")

    if args.show_route:
        if not args.question:
            parser.error("--show-route requires --question")
        _print_route(args.question)

    agent = _build_agent(args)

    if args.question:
        _print_response(agent.answer(args.question))
        return 0

    return _interactive(agent)


if __name__ == "__main__":
    sys.exit(main())
