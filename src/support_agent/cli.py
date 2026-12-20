"""Chat with the agent in a terminal."""

import argparse
import asyncio
import contextlib
import os
import sys
from pathlib import Path

import anthropic
from mcp import Client, StdioServerParameters

from .agent import SupportAgent


def server_process(customer_id: str) -> StdioServerParameters:
    """Starts the MCP server for one customer.

    The server gets only the variables it needs. It never sees the API key.
    """
    keep = ("PATH", "HOME", "ORDERS_API_URL", "HF_HOME", "FASTEMBED_CACHE_PATH")
    env = {name: os.environ[name] for name in keep if name in os.environ}
    return StdioServerParameters(
        command=str(Path(sys.executable)),
        args=["-m", "support_agent.server"],
        env=env | {"CUSTOMER_ID": customer_id},
    )


SIGN_IN = "Run `ant auth login` or set ANTHROPIC_API_KEY."


def explain(error: anthropic.APIError) -> str:
    match error:
        case anthropic.AuthenticationError():
            return f"Claude did not accept the credentials. {SIGN_IN}"
        case anthropic.RateLimitError():
            return "Too many requests right now. Try again in a minute."
        case anthropic.APIConnectionError():
            return "Could not reach the Claude API. Check the connection."
        case _:
            return f"The Claude API answered with an error: {error.message}"


async def chat(customer_id: str, question: str | None, trace: bool) -> None:
    claude = anthropic.AsyncAnthropic()
    if not (claude.api_key or claude.auth_token or claude.credentials):
        sys.exit(f"No Claude credentials found. {SIGN_IN}")
    async with claude, Client(server_process(customer_id)) as mcp:
        agent = SupportAgent(claude, mcp)
        while True:
            text = question or (await asyncio.to_thread(input, "\nYou: ")).strip()
            if not text:
                return
            try:
                reply = await agent.ask(text)
            except anthropic.APIError as error:
                # Caught here, not in main(): leaving the MCP client would
                # wrap the error in an ExceptionGroup.
                print(f"\n{explain(error)}", file=sys.stderr)
                if question:
                    return
                continue
            if trace:
                for call in reply.calls:
                    print(f"  [{call.name} {call.input}]", file=sys.stderr)
                if reply.problem:
                    print(f"  [rejected: {reply.problem}]", file=sys.stderr)
            print(f"\n{reply.text}")
            for source in reply.citations:
                print(f"  Source: {source}")
            if question:
                return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="ask one question instead of starting a chat")
    parser.add_argument("--customer", default="ada", help="the signed-in customer (demo data: ada, ben)")
    parser.add_argument("--trace", action="store_true", help="show the tool calls")
    args = parser.parse_args()
    with contextlib.suppress(EOFError, KeyboardInterrupt):
        asyncio.run(chat(args.customer, args.question, args.trace))


if __name__ == "__main__":
    main()
