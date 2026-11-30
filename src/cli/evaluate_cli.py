"""Deterministic evaluation CLI (Agent Evaluation Center, command-line form).

Usage:
    python -m src.cli.evaluate_cli              # evaluate all 10 questions offline
    python -m src.cli.evaluate_cli --verbose    # include per-question detail
    python -m src.cli.evaluate_cli --json       # machine-readable report
    python -m src.cli.evaluate_cli --gemini     # route via Gemini (falls back offline)

Exit code is 0 when every question passes, otherwise 1.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from src.agent.agent import PortfolioAgent
from src.agent.llm_client import GeminiClient
from src.config import ConfigError
from src.evaluation.evaluator import EvaluationReport, QuestionOutcome, evaluate_all

BANNER = """\
============================================================
  PL Capital - Agent Evaluation Center (CLI)
  Scores the portfolio agent against the ground-truth dataset.
============================================================"""


def _build_agent(args: argparse.Namespace) -> PortfolioAgent:
    """Create the agent used for evaluation (offline unless --gemini)."""
    if args.offline or not args.gemini:
        return PortfolioAgent(client=None, mode="offline")
    try:
        return PortfolioAgent(client=GeminiClient(), mode="auto")
    except ConfigError:
        print("GEMINI_API_KEY is not set; evaluating in offline mode.\n")
        return PortfolioAgent(client=None, mode="offline")


def _status(outcome: QuestionOutcome) -> str:
    return "PASS" if outcome.passed else "FAIL"


def _print_outcome(outcome: QuestionOutcome, verbose: bool) -> None:
    tools = ", ".join(outcome.actual_tools) or "none"
    print(
        f"Q{outcome.question_id:<2} [{_status(outcome)}]  "
        f"{outcome.question_type:<18} tool={tools:<15} "
        f"expected: {outcome.expected_summary}  |  got: {outcome.actual_summary}"
    )
    if verbose or not outcome.passed:
        if outcome.detail:
            print(f"       -> {outcome.detail}")
        print(f"       Q: {outcome.question}")


def _print_summary(report: EvaluationReport) -> None:
    print("-" * 72)
    print("Summary")
    print(f"  Questions evaluated : {report.total}")
    print(f"  Passed              : {report.passed}")
    print(f"  Failed              : {report.failed}")
    print(f"  Overall accuracy    : {report.accuracy * 100:.1f}%")
    print(f"  Tool selection      : {report.tool_selection_accuracy * 100:.1f}%")
    print(f"  Answer correctness  : {report.answer_accuracy * 100:.1f}%")
    by_type = ", ".join(
        f"{name} {b['passed']}/{b['total']} ({b['accuracy'] * 100:.1f}%)"
        for name, b in report.by_type().items()
    )
    print(f"  By type             : {by_type}")
    by_diff = ", ".join(
        f"{name} {b['passed']}/{b['total']}"
        for name, b in report.by_difficulty().items()
    )
    if by_diff:
        print(f"  By difficulty       : {by_diff}")
    failures = report.failures()
    if failures:
        print("\nFailures:")
        for outcome in failures:
            print(f"  Q{outcome.question_id}: {outcome.detail or 'incorrect answer'}")
    print("-" * 72)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Agent Evaluation Center CLI")
    parser.add_argument(
        "--offline", action="store_true", help="force deterministic offline routing"
    )
    parser.add_argument(
        "--gemini", action="store_true", help="route via Gemini function calling"
    )
    parser.add_argument("--json", action="store_true", help="print a JSON report")
    parser.add_argument(
        "--verbose", action="store_true", help="show per-question detail for passes too"
    )
    args = parser.parse_args(argv)

    if args.offline and args.gemini:
        parser.error("--offline and --gemini are mutually exclusive")

    agent = _build_agent(args)
    report = evaluate_all(agent=agent)

    if args.json:
        print(json.dumps(report.as_dict(), indent=2, default=str))
        return 0 if report.failed == 0 else 1

    print(BANNER)
    print(f"Routing mode: {agent.mode}\n")
    for outcome in report.outcomes:
        _print_outcome(outcome, args.verbose)
    print()
    _print_summary(report)
    return 0 if report.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
