import re

from support_agent.docs import load_sections
from support_agent.search import HybridSearch, KeywordSearch


def test_every_section_can_be_cited(sections):
    ids = [s.id for s in sections]
    assert len(ids) == len(set(ids)) >= 30
    assert all(re.fullmatch(r"[a-z-]+#[a-z0-9-]+", i) for i in ids)
    assert all(s.text for s in sections)
    assert load_sections() == sections


def test_keyword_search_prefers_rare_words(sections):
    assert KeywordSearch(sections).rank("webhook hmac")[0].id == "webhooks#checking-the-signature"


def test_keyword_search_with_unknown_words_still_returns_every_section(sections):
    assert len(KeywordSearch(sections).rank("zzz")) == len(sections)


def test_fusion_rewards_agreement(sections):
    a, b, c = sections[:3]

    class Fixed:
        def __init__(self, *order):
            self.order = list(order)

        def rank(self, query):
            return self.order

    # b is 2nd in both lists; a and c are 1st in one and last in the other.
    ranked = HybridSearch([Fixed(a, b, c), Fixed(c, b, a)]).rank("")
    assert set(ranked) == {a, b, c}
    assert HybridSearch([Fixed(a, b, c), Fixed(b, c, a)]).rank("")[0] == b
