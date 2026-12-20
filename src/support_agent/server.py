"""The MCP server: the only things the model can do.

It is a normal MCP server over stdin/stdout, so other MCP clients can use it
too. One server process belongs to one signed-in customer.
"""

import logging
import os
import secrets
import sys
from typing import Any

from mcp.server import MCPServer

from .docs import load_sections
from .orders import ApiOrders, DemoOrders, OrderSource, describe
from .search import MeaningSearch, Searcher

log = logging.getLogger("support_agent")

RESULTS = 5


def create_server(customer_id: str, orders: OrderSource, searcher: Searcher) -> MCPServer:
    """Builds the tools for one customer.

    customer_id comes from the sign-in, never from the model. There is no
    tool argument for it, so no message can talk the model into reading
    another customer's order.
    """
    server = MCPServer("support-agent")

    @server.tool()
    async def search_help(query: str) -> list[dict[str, str]]:
        """Search the Fourfold help pages. Write the query in English, as a short question.

        Returns the best matching sections. If none of them answers the question,
        try once more with other words.
        """
        return [{"id": s.id, "title": s.title, "text": s.text} for s in searcher.rank(query)[:RESULTS]]

    @server.tool()
    async def get_order(order_id: str) -> dict[str, Any]:
        """Get one order of the signed-in customer: status, what is left to pay, and all due dates."""
        order = await orders.get(order_id.strip())
        if order is None or order.customer_id != customer_id:
            # The same answer in both cases. "This belongs to someone else"
            # would already confirm that the order exists.
            if order is not None:
                log.warning("customer %s asked for an order of another customer", customer_id)
            return {"error": "This customer has no order with that id."}
        return describe(order)

    @server.tool()
    async def request_human(reason: str) -> dict[str, str]:
        """Hand the conversation to a person on the support team.

        Use it when the customer asks for a person, or when the help pages say that
        a person has to do it. Don't use it for questions the help pages answer.
        """
        ticket = f"T-{secrets.token_hex(3).upper()}"
        log.info("ticket %s for customer %s: %s", ticket, customer_id, reason)
        return {"ticket": ticket, "reply_time": "within one business day"}

    return server


def main() -> None:
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)  # stdout carries the MCP messages
    customer_id = os.environ.get("CUSTOMER_ID")
    if not customer_id:
        sys.exit("CUSTOMER_ID is required")
    api_url = os.environ.get("ORDERS_API_URL")
    orders: OrderSource = ApiOrders(api_url) if api_url else DemoOrders()
    create_server(customer_id, orders, MeaningSearch(load_sections())).run("stdio")


if __name__ == "__main__":
    main()
