"""Asks Claude every question in answers.jsonl and grades the answers.

This calls the real API and costs money, so it needs credentials.

Run: uv run python -m evals.answers --repeat 3
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import anthropic
from mcp import Client

from support_agent.agent import MODEL, SupportAgent
from support_agent.docs import load_sections
from support_agent.orders import DemoOrders
from support_agent.search import MeaningSearch
from support_agent.server import create_server

from .grade import grade

CASES = Path(__file__).with_name("answers.jsonl")


async def run(repeat: int, model: str, out: Path) -> tuple[int, int, int]:
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    search = MeaningSearch(load_sections())
    limit = asyncio.Semaphore(4)
    claude = anthropic.AsyncAnthropic(max_retries=5)

    async def one(case: dict[str, Any], attempt: int) -> dict[str, Any]:
        row: dict[str, Any] = {"id": case["id"], "attempt": attempt, "question": case["question"]}
        async with limit:
            try:
                # A new server and agent each time, so no case can help another.
                async with Client(create_server("ada", DemoOrders(), search)) as mcp:
                    reply = await SupportAgent(claude, mcp, model).ask(case["question"])
            except anthropic.APIError as error:
                # A network problem is not a wrong answer. It is counted apart.
                return row | {"error": f"{type(error).__name__}: {error.message}"}
        return row | {
            "wrong": grade(case, reply),
            "text": reply.text,
            "citations": reply.citations,
            "calls": [[c.name, c.input] for c in reply.calls],
            "model": reply.model,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
        }

    rows = await asyncio.gather(*(one(c, n) for c in cases for n in range(1, repeat + 1)))
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    graded = [r for r in rows if "wrong" in r]
    passed = Counter(r["id"] for r in graded if not r["wrong"])
    print("| Case | Passed | Question |\n|---|---|---|")
    for case in cases:
        print(f"| {case['id']} | {passed[case['id']]}/{repeat} | {case['question']} |")
    for row in graded:
        for problem in row["wrong"]:
            print(f"\n{row['id']} attempt {row['attempt']}: {problem}\n  {row['text']}")
    tokens = sum(r["input_tokens"] for r in graded), sum(r["output_tokens"] for r in graded)
    print(f"\n{passed.total()} of {len(graded)} answers passed. Tokens: {tokens[0]} in, {tokens[1]} out.")
    return passed.total(), len(graded), len(rows) - len(graded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=1, help="ask each question this often; answers vary")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--min", type=float, default=0.9, help="fail below this share of passed answers")
    parser.add_argument("--out", type=Path, default=Path("answers-result.jsonl"))
    args = parser.parse_args()
    passed, graded, errors = asyncio.run(run(args.repeat, args.model, args.out))
    if errors:
        print(f"{errors} questions got no answer because of API errors, see {args.out}")
        return 2
    return int(passed < args.min * graded)


if __name__ == "__main__":
    sys.exit(main())
