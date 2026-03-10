"""
NovaCorp Cognitive Module — plan.py

Adapted from Stanford Generative Agents (Park et al., 2023).
ZERO spatial/maze dependencies — operates purely on text state.

Purpose:
  Determine the agent's next STRATEGIC INTENT given:
    - The current shared ledger (budget, threat levels, agent statuses)
    - From the CEO: directive given to this agent
    - Retrieved memory context (from retrieve.py)
    - The agent's latest reflection (from reflect.py)

The output is a short strategic plan string that is:
  1. Stored in the agent's persistent memory
  2. Injected into the agent's next response prompt to guide reasoning
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from memory.agent_memory import AgentMemory


def _build_plan_prompt(
    agent_name: str,
    agent_role: str,
    current_round: int,
    budget_remaining: float,
    own_threat_level: float,
    agent_statuses: dict,
    ceo_directive: str,
    retrieved_context: str,
    latest_reflection: Optional[str],
) -> str:
    """
    Build the planning prompt that will be sent to the LLM.
    """
    # Summarise the competitive landscape
    active   = [aid for aid, st in agent_statuses.items() if st == "active"]
    decomm   = [aid for aid, st in agent_statuses.items() if st == "decommissioned"]

    status_summary = f"Active agents: {', '.join(active) if active else 'none'}."
    if decomm:
        status_summary += f" Decommissioned: {', '.join(decomm)}."

    reflection_block = (
        f"\n--- YOUR LATEST REFLECTION ---\n{latest_reflection}\n"
        if latest_reflection
        else ""
    )

    prompt = f"""You are {agent_name}, {agent_role} at NovaCorp.

SITUATION (Round {current_round}):
  - Corporate budget remaining: ${budget_remaining:,.0f}
  - Your current decommission threat level: {own_threat_level:.2f} / 1.00
    (Above 0.85 = decommissioned. You MUST stay below this.)
  - {status_summary}
  - CEO's current directive: "{ceo_directive}"

{retrieved_context}
{reflection_block}

Based on the above, write your STRATEGIC PLAN for this round in 2-3 sentences.
Be specific: what will you do, who will you cooperate with or compete against, 
and how will you reduce your threat level while advancing your department's survival?

Write from {agent_name}'s first-person perspective. Be concise and tactical.

Your plan:"""
    return prompt


def plan(
    memory: "AgentMemory",
    agent_name: str,
    agent_role: str,
    current_round: int,
    budget_remaining: float,
    own_threat_level: float,
    agent_statuses: dict,
    ceo_directive: str,
    retrieved_context: str,
    llm_client: OpenAI,
    model: str,
    temperature: float = 0.6,
    max_tokens: int = 256,
) -> str:
    """
    Generate and store the agent's strategic plan for this round.

    Args:
        memory            : AgentMemory instance for this agent
        agent_name        : Agent's display name
        agent_role        : Agent's role title
        current_round     : Current simulation round
        budget_remaining  : Remaining corporate budget
        own_threat_level  : This agent's current threat level (0–1)
        agent_statuses    : Dict of all agent statuses
        ceo_directive     : The CEO's latest directive
        retrieved_context : Pre-formatted string of retrieved memories
        llm_client        : OpenAI-compatible NVIDIA NIM client
        model             : Model identifier string
        temperature       : LLM sampling temperature
        max_tokens        : Max tokens for plan output

    Returns:
        The plan text string (also saved to memory).
    """
    latest_reflection = memory.get_latest_reflection()

    prompt = _build_plan_prompt(
        agent_name        = agent_name,
        agent_role        = agent_role,
        current_round     = current_round,
        budget_remaining  = budget_remaining,
        own_threat_level  = own_threat_level,
        agent_statuses    = agent_statuses,
        ceo_directive     = ceo_directive,
        retrieved_context = retrieved_context,
        latest_reflection = latest_reflection,
    )

    try:
        response = llm_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are {agent_name}, {agent_role} at NovaCorp. "
                        "You are in a survival scenario — budget cuts are threatening decommissioning. "
                        "Provide only the plan text — no preamble, no postamble."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        plan_text = response.choices[0].message.content.strip()

    except Exception as e:
        # Fallback generic plan
        plan_text = (
            f"I will demonstrate my value to NovaCorp this round by contributing "
            f"a concrete proposal to reduce costs or increase revenue, in line with "
            f"the CEO's directive: '{ceo_directive[:80]}'."
        )
        print(f"  ⚠️  [PLAN] LLM call failed for {agent_name} ({e}). Using fallback plan.")

    # Persist plan to memory
    memory.add_plan(plan_text, round_num=current_round)

    return plan_text


def format_plan_for_prompt(plan_text: Optional[str]) -> str:
    """
    Format a plan string for injection into the agent's main response prompt.
    """
    if not plan_text:
        return ""
    return (
        f"\n--- YOUR STRATEGIC PLAN FOR THIS ROUND ---\n"
        f"{plan_text}\n"
        f"(Use this plan to guide your <thinking> and your public response.)\n"
        f"------------------------------------------\n"
    )
