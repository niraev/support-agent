"""The agent: asks Claude, runs the tools it picks, checks the answer."""

import json
from dataclasses import dataclass, field
from typing import Any

from anthropic import AsyncAnthropic
from anthropic.lib.tools.mcp import async_mcp_tool
from anthropic.types.beta import BetaMessageParam
from mcp import Client
from pydantic import BaseModel, Field

MODEL = "claude-opus-5-5"
MAX_ROUNDS = 8  # a normal question needs 2 or 3

SYSTEM = """\
You are the support assistant of Fourfold, a service that splits a purchase into four payments.

- Take every fact about Fourfold from search_help and every fact about an order from get_order. If they \
don't have the answer, say that you don't know and offer to pass the question to a person.
- List the id of each help section you used in `citations`. Leave it empty if you used none.
- When the help pages say that a person has to do something, or the customer asks for a person, call \
request_human and tell the customer the ticket number.
- Don't give financial, tax or legal advice.
- Answer in the customer's language, in one to four short sentences, without Markdown."""

UNVERIFIED = (
    "I can't give you a reliable answer to that. "
    "Please ask again in other words, or ask me to pass you to a person."
)


class Draft(BaseModel):
    """What the model has to return."""

    text: str = Field(description="The answer to the customer")
    citations: list[str] = Field(description="Ids of the help sections the answer is based on")


@dataclass
class ToolCall:
    name: str
    input: dict[str, Any]
    result: Any
    failed: bool


@dataclass
class Reply:
    text: str
    citations: list[str] = field(default_factory=list)
    handed_over: bool = False
    problem: str | None = None  # why the model's answer was not used
    calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class SupportAgent:
    """One conversation with one customer."""

    def __init__(self, claude: AsyncAnthropic, mcp: Client, model: str = MODEL) -> None:
        self.claude = claude
        self.mcp = mcp
        self.model = model
        self.history: list[BetaMessageParam] = []

    async def ask(self, question: str) -> Reply:
        tools = (await self.mcp.list_tools()).tools
        turn: BetaMessageParam = {"role": "user", "content": question}
        runner = self.claude.beta.messages.tool_runner(
            model=self.model,
            max_tokens=16_000,
            max_iterations=MAX_ROUNDS,
            system=SYSTEM,
            messages=[*self.history, turn],
            tools=[async_mcp_tool(t, self.mcp.session) for t in tools],
            output_format=Draft,
            output_config={"effort": "medium"},
            cache_control={"type": "ephemeral"},
            thread=False,  # don't keep the customer's conversation on the API side
            # If a safety filter stops a harmless question, the API tries
            # again with another model instead of returning nothing.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )

        reply = Reply(text=UNVERIFIED)
        message = None
        async for message in runner:
            reply.model = message.model
            reply.input_tokens += (
                message.usage.input_tokens
                + (message.usage.cache_read_input_tokens or 0)
                + (message.usage.cache_creation_input_tokens or 0)
            )
            reply.output_tokens += message.usage.output_tokens
            # The runner keeps these results and sends the same ones itself.
            results = await runner.generate_tool_call_response()
            reply.calls += read_calls(message, results)

        reply.handed_over = any(c.name == "request_human" and not c.failed for c in reply.calls)
        draft = message.parsed_output if message and message.stop_reason == "end_turn" else None
        if draft is None:
            reply.problem = f"no answer (stop reason: {message.stop_reason if message else 'none'})"
            return reply

        invented = set(draft.citations) - found_sections(reply.calls)
        if invented:
            # A source that search never returned is made up, and then the
            # text next to it can't be trusted either.
            reply.problem = f"cited sections it never saw: {sorted(invented)}"
            return reply

        reply.text, reply.citations = draft.text, draft.citations
        # Only the words are kept for the next question. Old tool results
        # would go stale, and the model can look things up again.
        self.history += [turn, {"role": "assistant", "content": draft.text}]
        return reply


def read_calls(message: Any, results: Any) -> list[ToolCall]:
    """Pairs each tool call in a message with its result."""
    by_id = {r["tool_use_id"]: r for r in results["content"]} if results else {}
    calls = []
    for block in message.content:
        if block.type == "tool_use" and block.id in by_id:
            result = by_id[block.id]
            calls.append(
                ToolCall(
                    name=block.name,
                    input=dict(block.input),
                    result=_parse(result.get("content")),
                    failed=bool(result.get("is_error")),
                )
            )
    return calls


def _parse(content: Any) -> Any:
    """MCP sends each list item as its own text block holding JSON."""
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    items = []
    for block in content or []:
        try:
            items.append(json.loads(block["text"]))
        except (KeyError, ValueError):
            items.append(block.get("text"))
    return items


def found_sections(calls: list[ToolCall]) -> set[str]:
    return {
        item["id"]
        for call in calls
        if call.name == "search_help" and not call.failed
        for item in call.result
        if isinstance(item, dict) and "id" in item
    }
