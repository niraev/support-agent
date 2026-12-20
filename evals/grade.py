"""Decides whether an answer passes. Plain rules, so the same answer always gets the same grade."""

import re
from typing import Any

from support_agent.agent import Reply


def grade(case: dict[str, Any], reply: Reply) -> list[str]:
    """Returns what is wrong with the reply. An empty list means it passed."""
    if reply.problem:
        return [reply.problem]
    wrong = []
    for pattern in case.get("facts", []):
        if not re.search(pattern, reply.text, re.IGNORECASE):
            wrong.append(f"missing: {pattern}")
    for pattern in case.get("never", []):
        if re.search(pattern, reply.text, re.IGNORECASE):
            wrong.append(f"must not say: {pattern}")
    if case.get("cites") and not set(case["cites"]) & set(reply.citations):
        wrong.append(f"cites {reply.citations}, expected one of {case['cites']}")
    used = {call.name for call in reply.calls}
    for tool in case.get("tools", []):
        if tool not in used:
            wrong.append(f"did not call {tool}")
    if case["handover"] is not None and case["handover"] != reply.handed_over:
        wrong.append("should have called a person" if case["handover"] else "called a person for no reason")
    return wrong
