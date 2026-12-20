"""A pretend Claude API. The real SDK runs; only the network is replaced."""

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

import anthropic
import httpx2
import pytest
from mcp import Client

from support_agent.docs import Section, load_sections
from support_agent.orders import DemoOrders
from support_agent.search import KeywordSearch
from support_agent.server import create_server


class FakeClaude:
    """Answers each request with the next message of a script and keeps what was sent."""

    def __init__(self) -> None:
        self.script: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.client = anthropic.AsyncAnthropic(
            api_key="test",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self._respond)),
        )

    def _respond(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        return httpx2.Response(200, json=self.script.pop(0))

    def calls(self, *tools: tuple[str, dict[str, Any]]) -> None:
        blocks = [
            {"type": "tool_use", "id": f"toolu_{len(self.script)}_{n}", "name": name, "input": args}
            for n, (name, args) in enumerate(tools)
        ]
        self._add(blocks, "tool_use")

    def answers(self, text: str, citations: Sequence[str] = ()) -> None:
        draft = json.dumps({"text": text, "citations": list(citations)})
        self._add([{"type": "text", "text": draft}], "end_turn")

    def stops(self, reason: str) -> None:
        self._add([], reason)

    def _add(self, content: list[dict[str, Any]], stop_reason: str) -> None:
        self.script.append(
            {
                "id": f"msg_{len(self.script)}",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 10},
            }
        )


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def sections() -> list[Section]:
    return load_sections()


@pytest.fixture
def claude() -> FakeClaude:
    return FakeClaude()


@pytest.fixture
async def mcp(sections: list[Section]) -> AsyncIterator[Client]:
    """The real MCP server, for the signed-in customer "ada"."""
    async with Client(create_server("ada", DemoOrders(), KeywordSearch(sections))) as client:
        yield client
