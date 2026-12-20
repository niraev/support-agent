"""Three ways to find the right help section for a question."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .docs import Section

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # 384 numbers per text, runs on a CPU


class Searcher(Protocol):
    def rank(self, query: str) -> list[Section]:
        """Every section, best match first."""


# Words that say nothing about the topic. With only 37 sections, BM25 can't
# learn that by itself: "my" appears in few of them and would look important.
STOP_WORDS = frozenset(
    """a an and any are as at be can did do does for from get has have how i if in is it me my no not of on or
    so that the there they this to was we what when where which who why will with you your""".split()  # noqa: SIM905
)


def words(text: str) -> list[str]:
    """Lower-case topic words without a plural "s", so "cards" finds "card"."""
    found = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found if w not in STOP_WORDS]


class KeywordSearch:
    """BM25: counts shared words. Rare words count more, long texts count less.

    Good at exact terms ("HMAC", "Webhook-Id"). Blind to other wording: for
    "penalty" it can't find "late fee".
    """

    K1 = 1.5  # how quickly repeating a word stops helping
    B = 0.75  # how strongly long sections are held back

    def __init__(self, sections: Sequence[Section]) -> None:
        self.sections = list(sections)
        self.counts = [Counter(words(f"{s.title} {s.text}")) for s in self.sections]
        self.lengths = [c.total() for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        self.found_in = Counter(word for c in self.counts for word in c)

    def score(self, query: str, i: int) -> float:
        total = 0.0
        for word in set(words(query)):
            n = self.counts[i][word]
            if n == 0:
                continue
            df = self.found_in[word]
            rarity = math.log(1 + (len(self.sections) - df + 0.5) / (df + 0.5))
            length = 1 - self.B + self.B * self.lengths[i] / self.average
            total += rarity * n * (self.K1 + 1) / (n + self.K1 * length)
        return total

    def rank(self, query: str) -> list[Section]:
        order = sorted(range(len(self.sections)), key=lambda i: -self.score(query, i))
        return [self.sections[i] for i in order]


class MeaningSearch:
    """Embeddings: compares the meaning of texts as vectors.

    The model runs on this computer, so questions aren't sent anywhere.
    """

    def __init__(self, sections: Sequence[Section]) -> None:
        from fastembed import TextEmbedding  # slow import, only when used

        self.sections = list(sections)
        self.model = TextEmbedding(EMBEDDING_MODEL)
        self.vectors = np.array(list(self.model.embed([f"{s.title}. {s.text}" for s in self.sections])))

    def rank(self, query: str) -> list[Section]:
        vector = next(iter(self.model.query_embed(query)))
        # The vectors have length 1, so this product is the cosine similarity.
        # With 37 sections, comparing all of them is faster than any index.
        scores = self.vectors @ vector
        return [self.sections[i] for i in np.argsort(-scores, kind="stable")]


class HybridSearch:
    """Combines rankings with Reciprocal Rank Fusion.

    BM25 scores and cosine similarities have different scales and can't be
    added. RRF ignores the scores and uses only the position in each list.
    """

    K = 60  # the usual value: being 1st instead of 2nd shouldn't decide alone

    def __init__(self, searchers: Sequence[Searcher]) -> None:
        self.searchers = searchers

    def rank(self, query: str) -> list[Section]:
        points: dict[Section, float] = {}
        for searcher in self.searchers:
            for position, section in enumerate(searcher.rank(query), start=1):
                points[section] = points.get(section, 0) + 1 / (self.K + position)
        return sorted(points, key=lambda s: -points[s])
