import json

import pytest

from support_agent.agent import MAX_ROUNDS, UNVERIFIED, SupportAgent

pytestmark = pytest.mark.anyio

LATE_FEE = "late-payments#late-fee"


def tool_results(request):
    return [b for b in request["messages"][-1]["content"] if b["type"] == "tool_result"]


async def test_searches_then_answers_with_a_source(claude, mcp):
    claude.calls(("search_help", {"query": "How much is the late fee?"}))
    claude.answers("The late fee is $5.", [LATE_FEE])

    reply = await SupportAgent(claude.client, mcp).ask("What does being late cost?")

    assert reply.text == "The late fee is $5."
    assert reply.citations == [LATE_FEE]
    assert reply.problem is None
    assert (reply.input_tokens, reply.output_tokens) == (200, 20)
    # The second request carried what the search really found.
    assert LATE_FEE in json.dumps(tool_results(claude.requests[1]))


async def test_rejects_a_source_it_never_saw(claude, mcp):
    claude.calls(("search_help", {"query": "How much is the late fee?"}))
    claude.answers("You get 50% off.", ["discounts#students"])

    reply = await SupportAgent(claude.client, mcp).ask("Is there a student discount?")

    assert reply.text == UNVERIFIED
    assert reply.citations == []
    assert "discounts#students" in reply.problem


async def test_rejects_a_real_section_that_was_not_searched(claude, mcp):
    claude.answers("The late fee is $5.", [LATE_FEE])
    reply = await SupportAgent(claude.client, mcp).ask("What does being late cost?")
    assert reply.text == UNVERIFIED


@pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
async def test_no_answer_when_the_model_stops_early(claude, mcp, reason):
    claude.stops(reason)
    reply = await SupportAgent(claude.client, mcp).ask("Hello?")
    assert reply.text == UNVERIFIED
    assert reason in reply.problem


async def test_stops_a_model_that_never_finishes(claude, mcp):
    for _ in range(MAX_ROUNDS + 5):
        claude.calls(("search_help", {"query": "again"}))
    reply = await SupportAgent(claude.client, mcp).ask("Hello?")
    assert len(claude.requests) == MAX_ROUNDS
    assert reply.text == UNVERIFIED


async def test_hands_over_to_a_person(claude, mcp):
    claude.calls(("request_human", {"reason": "order the customer did not make"}))
    claude.answers("A person will look at it.")
    reply = await SupportAgent(claude.client, mcp).ask("I did not buy this!")
    assert reply.handed_over


async def test_a_bad_tool_call_goes_back_to_the_model(claude, mcp):
    claude.calls(("get_order", {"wrong_name": 1}))
    claude.answers("Which order do you mean?")

    reply = await SupportAgent(claude.client, mcp).ask("Where is my order?")

    assert tool_results(claude.requests[1])[0]["is_error"] is True
    assert reply.calls[0].failed
    assert reply.text == "Which order do you mean?"


async def test_remembers_the_conversation_but_not_rejected_answers(claude, mcp):
    agent = SupportAgent(claude.client, mcp)
    claude.answers("Hi! How can I help?")
    claude.answers("Made up.", ["nothing#here"])
    claude.answers("Sure.")
    for question in ("Hello", "Second", "Third"):
        await agent.ask(question)
    assert [m["content"] for m in claude.requests[-1]["messages"]] == [
        "Hello",
        "Hi! How can I help?",
        "Third",
    ]
