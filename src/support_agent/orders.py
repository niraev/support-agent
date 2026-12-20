"""Looks up orders, either in go-installments-api or in made-up demo data."""

from datetime import UTC, date, datetime
from typing import Any, Protocol

import httpx
from pydantic import BaseModel


class Installment(BaseModel):
    seq: int
    amount_cents: int
    due_date: datetime
    status: str


class Order(BaseModel):
    id: str
    customer_id: str
    total_cents: int
    currency: str
    status: str
    installments: list[Installment]


class OrderSource(Protocol):
    async def get(self, order_id: str) -> Order | None: ...


class ApiOrders:
    """Reads from a running github.com/niraev/go-installments-api."""

    def __init__(self, base_url: str) -> None:
        self.http = httpx.AsyncClient(base_url=base_url, timeout=5)

    async def get(self, order_id: str) -> Order | None:
        if not order_id.isalnum():  # API ids are hex; this also stops "../" tricks
            return None
        res = await self.http.get(f"/orders/{order_id}")
        if res.status_code == httpx.codes.NOT_FOUND:
            return None
        res.raise_for_status()
        return Order.model_validate(res.json())


class DemoOrders:
    def __init__(self) -> None:
        self.orders = {
            o.id: o
            for o in (
                _demo("ord-ada-1", "ada", [3252, 3249, 3249, 3249], paid=1),
                _demo("ord-ada-2", "ada", [1125, 1125, 1125, 1125], paid=4),
                _demo("ord-ben-1", "ben", [6000, 6000, 6000, 6000], paid=2),
            )
        }

    async def get(self, order_id: str) -> Order | None:
        return self.orders.get(order_id)


def _demo(order_id: str, customer: str, amounts: list[int], paid: int) -> Order:
    due = [date(2027, 1, 1), date(2027, 1, 15), date(2027, 1, 29), date(2027, 2, 12)]
    return Order(
        id=order_id,
        customer_id=customer,
        total_cents=sum(amounts),
        currency="USD",
        status="completed" if paid == len(amounts) else "active",
        installments=[
            Installment(
                seq=n,
                amount_cents=cents,
                due_date=datetime(day.year, day.month, day.day, tzinfo=UTC),
                status="paid" if n <= paid else "pending",
            )
            for n, (cents, day) in enumerate(zip(amounts, due, strict=True), start=1)
        ],
    )


def describe(order: Order) -> dict[str, Any]:
    """What the model gets to see.

    Sums are done here, not by the model, and amounts are ready to be quoted.
    """

    def money(cents: int) -> str:
        return f"{cents // 100}.{cents % 100:02} {order.currency}"

    open_items = [i for i in order.installments if i.status != "paid"]
    return {
        "order_id": order.id,
        "status": order.status,
        "total": money(order.total_cents),
        "left_to_pay": money(sum(i.amount_cents for i in open_items)),
        "next_payment": (
            {"amount": money(open_items[0].amount_cents), "due": open_items[0].due_date.date().isoformat()}
            if open_items
            else None
        ),
        "installments": [
            {
                "number": i.seq,
                "amount": money(i.amount_cents),
                "due": i.due_date.date().isoformat(),
                "status": i.status,
            }
            for i in order.installments
        ],
    }
