import json

import pytest

from evals.answers import CASES
from evals.grade import grade
from support_agent.agent import Reply, ToolCall

CASE = {"facts": [r"\$5"], "never": ["free"], "cites": ["late-payments#late-fee"], "handover": False}


def test_a_good_answer_passes():
    assert grade(CASE, Reply("The fee is $5.", ["late-payments#late-fee"])) == []


@pytest.mark.parametrize(
    ("reply", "problem"),
    [
        (Reply("The fee is $7.", ["late-payments#late-fee"]), "missing"),
        (Reply("$5, but free for you.", ["late-payments#late-fee"]), "must not say"),
        (Reply("The fee is $5.", []), "cites"),
        (Reply("The fee is $5.", ["late-payments#late-fee"], handed_over=True), "for no reason"),
        (Reply("...", problem="no answer"), "no answer"),
    ],
)
def test_each_rule_can_fail(reply, problem):
    assert any(problem in wrong for wrong in grade(CASE, reply))


def test_required_tool():
    case = {"tools": ["get_order"], "handover": False}
    assert grade(case, Reply("x")) == ["did not call get_order"]
    assert grade(case, Reply("x", calls=[ToolCall("get_order", {}, [], False)])) == []


def test_the_question_set_is_consistent(sections):
    ids = {s.id for s in sections}
    cases = [json.loads(line) for line in CASES.read_text(encoding="utf-8").splitlines()]
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert set(case.get("cites", [])) <= ids, case["id"]
        assert "handover" in case
