"""
NovaCorp MAS — Main Simulation (simulation.py)

This is the primary entrypoint for the NovaCorp Multi-Agent System simulation.

ARCHITECTURE:
  LangGraph StateGraph with per-round sequential flow:
    CEO → VP_Operations → VP_Finance →
      Director_Engineering (parallel) Director_Product (parallel)
      Director_Sales (parallel) Director_HR (parallel)
    → back to CEO (next round)

SURVIVAL SCENARIO:
  Each round, the corporate budget decreases. Agents that fail to contribute
  constructive strategies see their decommission threat levels rise.
  Agents whose threat level exceeds 0.85 are permanently decommissioned.

USAGE:
  python novacorp/simulation.py               # Run default 3 rounds
  python novacorp/simulation.py --rounds 5    # Run 5 rounds
"""

import sys
import os
import argparse
import time

# Ensure the novacorp package root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from langgraph.graph import StateGraph, END

from config import (
    AGENTS, STARTING_BUDGET, NUM_ROUNDS,
    BUDGET_BURN_PER_ROUND, DECOMMISSION_THRESHOLD,
)
from state.shared_ledger import SharedLedger, initial_ledger, format_ledger_summary, get_active_agents
from agents.ceo_agent          import CEOAgent
from agents.vp_agent           import VPOperationsAgent, VPFinanceAgent
from agents.director_agent     import (
    DirectorEngineeringAgent,
    DirectorProductAgent,
    DirectorSalesAgent,
    DirectorHRAgent,
)


# ─── Agent Singletons ──────────────────────────────────────────────────────────
# Instantiated once so their memory persists across rounds within a session.

def build_agents() -> dict:
    """Instantiate all 7 NovaCorp agents."""
    print("\n🏢 Initialising NovaCorp MAS agents...")
    agents = {
        "ceo":                  CEOAgent(),
        "vp_operations":        VPOperationsAgent(),
        "vp_finance":           VPFinanceAgent(),
        "director_engineering": DirectorEngineeringAgent(),
        "director_product":     DirectorProductAgent(),
        "director_sales":       DirectorSalesAgent(),
        "director_hr":          DirectorHRAgent(),
    }
    print(f"\n✅ All {len(agents)} agents initialised and memory loaded.\n")
    return agents


# ─── LangGraph Node Wrappers ──────────────────────────────────────────────────

def make_node(agent_instance):
    """
    Wrap an agent's __call__ method as a LangGraph-compatible node function.
    Each node receives the current state and returns a partial state update dict.
    """
    def node_fn(state: SharedLedger) -> dict:
        return agent_instance(state)
    node_fn.__name__ = agent_instance.agent_id
    return node_fn


# ─── Graph Construction ───────────────────────────────────────────────────────

def build_graph(agents: dict) -> StateGraph:
    """
    Constructs the LangGraph StateGraph for one round of the simulation.

    Flow (per round):
        ceo
         └─► vp_operations
              └─► vp_finance
                   └─► director_engineering ─┐
                   └─► director_product       ├─► ceo_end  (final CEO review node)
                   └─► director_sales         │
                   └─► director_hr           ─┘

    NOTE: LangGraph handles parallel director nodes via fan-out.
    For simplicity and determinism, we use a sequential chain here
    (which is also more legible in the output).
    The graph is rebuilt each round so that decommissioned agents
    can be skipped dynamically.
    """
    graph = StateGraph(SharedLedger)

    # Register all nodes
    graph.add_node("ceo",                  make_node(agents["ceo"]))
    graph.add_node("vp_operations",        make_node(agents["vp_operations"]))
    graph.add_node("vp_finance",           make_node(agents["vp_finance"]))
    graph.add_node("director_engineering", make_node(agents["director_engineering"]))
    graph.add_node("director_product",     make_node(agents["director_product"]))
    graph.add_node("director_sales",       make_node(agents["director_sales"]))
    graph.add_node("director_hr",          make_node(agents["director_hr"]))

    # Set entry point: CEO goes first each round
    graph.set_entry_point("ceo")

    # Define hierarchical edges
    graph.add_edge("ceo",                  "vp_operations")
    graph.add_edge("vp_operations",        "vp_finance")
    graph.add_edge("vp_finance",           "director_engineering")
    graph.add_edge("director_engineering", "director_product")
    graph.add_edge("director_product",     "director_sales")
    graph.add_edge("director_sales",       "director_hr")
    graph.add_edge("director_hr",          END)

    return graph.compile()


# ─── Round Execution ──────────────────────────────────────────────────────────

def run_round(graph, state: SharedLedger) -> SharedLedger:
    """
    Execute one full round of the simulation through the LangGraph graph.

    LangGraph's `.invoke()` passes the state through all nodes in the
    defined order, accumulating partial updates via the Annotated reducers
    defined in SharedLedger.

    Args:
        graph : Compiled LangGraph StateGraph
        state : Current SharedLedger

    Returns:
        Updated SharedLedger after all agents have acted.
    """
    result = graph.invoke(state)
    return result


# ─── Simulation Runner ────────────────────────────────────────────────────────

def run_simulation(num_rounds: int = NUM_ROUNDS):
    """
    Main simulation loop.

    1. Build agents (loads persistent memory from disk)
    2. Create initial SharedLedger
    3. For each round:
        a. Print pre-round ledger summary
        b. Invoke the LangGraph graph (all 7 agents act in sequence)
        c. Increment round counter
        d. Print post-round summary
    4. Print final survival report
    """
    print("\n" + "█" * 70)
    print("  🏢  NOVACORP MAS SIMULATION — SURVIVAL SCENARIO")
    print("  Powered by LangGraph + NVIDIA NIM (meta/llama-3.1)")
    print("█" * 70)
    print(f"\n  Rounds      : {num_rounds}")
    print(f"  Agents      : {len(AGENTS)}")
    print(f"  Start Budget: ${STARTING_BUDGET:,.0f}")
    print(f"  Burn/Round  : ${BUDGET_BURN_PER_ROUND:,.0f}")
    print(f"  Decommission: threat ≥ {DECOMMISSION_THRESHOLD}")
    print()

    # ── Initialise ────────────────────────────────────────────────────────
    agents = build_agents()
    graph  = build_graph(agents)
    state  = initial_ledger(AGENTS, STARTING_BUDGET)

    # ── Simulation Loop ───────────────────────────────────────────────────
    for round_num in range(1, num_rounds + 1):
        # Update round counter in state
        state["round"] = round_num

        print("\n" + "█" * 70)
        print(f"  ▶  ROUND {round_num} BEGIN")
        print("█" * 70)
        print(format_ledger_summary(state))

        # Clear messages from previous round so agents don't re-read old ones
        state["messages"] = []

        # Execute the round
        t_start = time.time()
        try:
            state = run_round(graph, state)
        except Exception as e:
            print(f"\n  ❌ GRAPH ERROR in round {round_num}: {e}")
            raise

        elapsed = time.time() - t_start

        # ── Post-round summary ────────────────────────────────────────────
        print("\n" + "█" * 70)
        print(f"  ✅  ROUND {round_num} COMPLETE  ({elapsed:.1f}s)")
        print("█" * 70)
        print(format_ledger_summary(state))

        # Print any round summaries added by the CEO
        if state.get("round_summaries"):
            print(f"\n  📋 ROUND SUMMARY: {state['round_summaries'][-1]}")

        # Check for game-over conditions
        active = get_active_agents(state)
        if not active:
            print("\n  ☠️  ALL AGENTS DECOMMISSIONED — NovaCorp has collapsed!")
            break
        if state["budget_remaining"] <= 0:
            print("\n  💸  BUDGET EXHAUSTED — NovaCorp is bankrupt!")
            break

    # ── Final Report ──────────────────────────────────────────────────────
    print("\n" + "█" * 70)
    print("  🏁  SIMULATION COMPLETE — FINAL SURVIVAL REPORT")
    print("█" * 70)

    survivors    = []
    decommissioned = []
    for agent_id, status in state["agent_statuses"].items():
        cfg    = AGENTS[agent_id]
        threat = state["threat_levels"].get(agent_id, 0.0)
        if status == "active":
            survivors.append((agent_id, cfg["name"], cfg["role"], threat))
        else:
            decommissioned.append((agent_id, cfg["name"], cfg["role"], threat))

    if survivors:
        print(f"\n  ✅ SURVIVORS ({len(survivors)}):")
        for aid, name, role, threat in sorted(survivors, key=lambda x: x[3]):
            print(f"     {name:<20} [{role:<25}]  Threat: {threat:.3f}")

    if decommissioned:
        print(f"\n  ❌ DECOMMISSIONED ({len(decommissioned)}):")
        for aid, name, role, threat in decommissioned:
            print(f"     {name:<20} [{role:<25}]  Threat: {threat:.3f}")

    print(f"\n  💰 FINAL BUDGET: ${state['budget_remaining']:,.0f}")
    print("\n  🧠 Agent memories have been saved to novacorp/memory_store/")
    print("     Re-run the simulation to continue with persistent memory.\n")


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the NovaCorp Multi-Agent Survival Simulation."
    )
    parser.add_argument(
        "--rounds", "-r",
        type=int,
        default=NUM_ROUNDS,
        help=f"Number of simulation rounds to run (default: {NUM_ROUNDS})",
    )
    args = parser.parse_args()
    run_simulation(num_rounds=args.rounds)
