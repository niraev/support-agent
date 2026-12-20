import httpx
import pytest

from support_agent.orders import ApiOrders, DemoOrders, describe

pytestmark = pytest.mark.anyio


async def call(mcp, name, **args):
    result = await mcp.call_tool(name, args)
    assert not result.is_error, result.content
    return result.structured_content


async def test_the_model_cannot_choose_the_customer(mcp):
    tools = {t.name: t for t in (await mcp.list_tools()).tools}
    assert set(tools) == {"search_help", "get_order", "request_human"}
    assert list(tools["get_order"].input_schema["properties"]) == ["order_id"]


async def test_own_order(mcp):
    order = await call(mcp, "get_order", order_id="ord-ada-1")
    assert order["left_to_pay"] == "97.47 USD"
    assert order["next_payment"] == {"amount": "32.49 USD", "due": "2027-01-15"}


async def test_another_customers_order_looks_like_a_missing_one(mcp):
    other = await call(mcp, "get_order", order_id="ord-ben-1")
    missing = await call(mcp, "get_order", order_id="ord-nobody-9")
    assert other == missing == {"error": "This customer has no order with that id."}


async def test_search_returns_ids_to_cite(mcp):
    found = (await call(mcp, "search_help", query="HMAC signature"))["result"]
    assert found[0]["id"] == "webhooks#checking-the-signature"
    assert len(found) == 5


async def test_a_paid_order_has_no_next_payment():
    order = describe(await DemoOrders().get("ord-ada-2"))
    assert (order["status"], order["left_to_pay"], order["next_payment"]) == ("completed", "0.00 USD", None)


def api(handler):
    orders = ApiOrders("http://api")
    orders.http = httpx.AsyncClient(base_url="http://api", transport=httpx.MockTransport(handler))
    return orders


async def test_reads_orders_from_the_api():
    body = {
        "id": "ab12",
        "customer_id": "ada",
        "total_cents": 5000,
        "currency": "CAD",
        "status": "active",
        "created_at": "2027-01-01T10:00:00Z",
        "installments": [
            {"seq": 1, "amount_cents": 5000, "due_date": "2027-01-01T10:00:00.5Z", "status": "pending"}
        ],
    }
    order = await api(lambda request: httpx.Response(200, json=body)).get("ab12")
    assert describe(order)["left_to_pay"] == "50.00 CAD"


async def test_api_errors_are_not_mistaken_for_missing_orders():
    assert await api(lambda request: httpx.Response(404)).get("ab12") is None
    with pytest.raises(httpx.HTTPStatusError):
        await api(lambda request: httpx.Response(500)).get("ab12")


async def test_ids_cannot_reach_other_api_paths():
    def fail(request):
        raise AssertionError(f"must not call {request.url}")

    assert await api(fail).get("../healthz") is None
