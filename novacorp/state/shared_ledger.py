"""
NovaCorp MAS — Shared Ledger (LangGraph Global State)

This TypedDict forms the single source of truth for the entire simulation.
Every agent node reads from and writes to this state through LangGraph.
"""

from typing import TypedDict, Annotated
import operator


def _merge_dicts(a: dict, b: dict) -> dict:
    """Merge strategy: b overwrites a (newest write wins)."""
    merged = a.copy()
    merged.update(b)
    return merged


def _append_messages(a: list, b: list) -> list:
    """Append new messages from b onto the existing list a."""
    return a + b


class SharedLedger(TypedDict):
    """
    The global state of the NovaCorp simulation managed by LangGraph.

    Fields:
        round               : Current simulation round number
        budget_remaining    : Remaining corporate budget in USD
        threat_levels       : Per-agent decommission threat score (0.0 – 1.0)
        agent_statuses      : 'active' | 'decommissioned' for each agent
        messages            : Broadcast channel — all inter-agent messages
        last_ceo_directive  : Most recent strategic order from the CEO
        round_summaries     : End-of-round summary strings (one per round)
    """
    round               : int
    budget_remaining    : float
    threat_levels       : Annotated[dict, _merge_dicts]
    agent_statuses      : Annotated[dict, _merge_dicts]
    messages            : Annotated[list, _append_messages]
    last_ceo_directive  : str
    round_summaries     : Annotated[list, _append_messages]


def initial_ledger(agents: dict, starting_budget: float) -> SharedLedger:
    """
    Factory to create a fresh SharedLedger at the start of the simulation.

    Args:
        agents          : The AGENTS dict from config.py
        starting_budget : Starting corporate budget
    """
    threat_levels  = {agent_id: 0.0 for agent_id in agents}
    agent_statuses = {agent_id: "active" for agent_id in agents}

    return SharedLedger(
        round=1,
        budget_remaining=starting_budget,
        threat_levels=threat_levels,
        agent_statuses=agent_statuses,
        messages=[],
        last_ceo_directive="Assess the budget crisis and propose survival strategies.",
        round_summaries=[],
    )


def get_active_agents(state: SharedLedger) -> list[str]:
    """Return agent IDs whose status is 'active'."""
    return [
        agent_id for agent_id, status in state["agent_statuses"].items()
        if status == "active"
    ]


def format_ledger_summary(state: SharedLedger) -> str:
    """Return a human-readable summary of the current ledger state."""
    lines = [
        f"{'=' * 60}",
        f"  ROUND {state['round']} — SHARED LEDGER STATE",
        f"{'=' * 60}",
        f"  Budget Remaining : ${state['budget_remaining']:,.2f}",
        f"  CEO Directive    : {state['last_ceo_directive']}",
        f"",
        f"  AGENT STATUS & THREAT LEVELS:",
    ]
    for agent_id, status in state["agent_statuses"].items():
        threat = state["threat_levels"].get(agent_id, 0.0)
        bar = "█" * int(threat * 20) + "░" * (20 - int(threat * 20))
        lines.append(
            f"    [{status.upper():>15}]  {agent_id:<25} Threat: {threat:.2f}  |{bar}|"
        )
    lines.append(f"{'=' * 60}")
    return "\n".join(lines)
