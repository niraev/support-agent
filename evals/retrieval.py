"""Measures whether search finds the right help section. Needs no API key.

Run: uv run python -m evals.retrieval
"""

import json
import sys
from pathlib import Path

from support_agent.docs import load_sections
from support_agent.search import HybridSearch, KeywordSearch, MeaningSearch, Searcher

CASES = Path(__file__).with_name("retrieval.jsonl")

SHIPPED = "meaning (embeddings)"  # what the agent uses: the best on the "tune" questions
TOP = 5  # how many sections the agent gets to read

# CI fails below this, on the "test" questions. It is a little under today's
# score, so it catches a real step back and not one unlucky question.
MIN_IN_TOP = 0.85


def positions(searcher: Searcher, cases: list[dict[str, str]]) -> list[int]:
    """Where the expected section landed for each question (1 = first)."""
    return [[s.id for s in searcher.rank(c["question"])].index(c["expected"]) + 1 for c in cases]


def main() -> int:
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    sections = load_sections()
    keyword, meaning = KeywordSearch(sections), MeaningSearch(sections)
    searchers: dict[str, Searcher] = {
        "keyword (BM25)": keyword,
        "meaning (embeddings)": meaning,
        "hybrid (RRF)": HybridSearch([keyword, meaning]),
    }

    failed = False
    for split in ("tune", "test"):
        chosen = [c for c in cases if c["split"] == split]
        n = len(chosen)
        print(f"\n{split}: {n} questions, {len(sections)} sections\n")
        print(f"| Search | Right section first | In the top {TOP} | MRR |\n|---|---|---|---|")
        for name, searcher in searchers.items():
            ranks = positions(searcher, chosen)
            first, top = sum(r == 1 for r in ranks) / n, sum(r <= TOP for r in ranks) / n
            print(f"| {name} | {first:.0%} | {top:.0%} | {sum(1 / r for r in ranks) / n:.2f} |")
            if name == SHIPPED:
                misses = [(r, c["question"]) for c, r in zip(chosen, ranks, strict=True) if r > TOP]
                failed |= split == "test" and top < MIN_IN_TOP
        print(f"\nThe agent uses {SHIPPED}. Not in its top {TOP}:")
        for rank, question in misses:
            print(f"  #{rank}  {question}")

    if failed:
        print(f"\nFAILED: below {MIN_IN_TOP:.0%} on the test questions")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
