"""
NovaCorp Cognitive Module — reflect.py

Adapted from Stanford Generative Agents (Park et al., 2023).
ZERO spatial/maze dependencies — operates purely on JSON text history.

Trigger: When an agent's history length exceeds REFLECTION_THRESHOLD,
         reflect() is called to distil the accumulated history into a
         compact high-level insight stored as a 'reflection'.

After reflection, the history is pruned (keeping only the last N entries)
so the agent's context window doesn't grow unboundedly.
"""

import sys
import os

# Allow imports from the novacorp package root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from memory.agent_memory import AgentMemory


def _build_reflection_prompt(
    agent_name: str,
    agent_role: str,
    agent_personality: str,
    history: list[dict],
) -> str:
    """
    Construct the prompt sent to the LLM for generating a reflection.

    The prompt presents the recent history and asks the agent to produce
    a concise, first-person insight relevant to their survival strategy.
    """
    history_text = ""
    for entry in history:
        role_label = "INPUT" if entry.get("role") == "user" else f"{agent_name}"
        history_text += f"[Round {entry.get('round', '?')}] {role_label}: {entry.get('content', '')}\n"

    prompt = f"""You are {agent_name}, {agent_role} at NovaCorp.

Below is your recent interaction history. Reflect on it and produce a single, concise 
high-level insight (2-4 sentences max) that captures:
  1. The most important strategic patterns you have noticed
  2. Which alliances or threats are forming
  3. What your survival priority should be going forward

Write this reflection in first-person from {agent_name}'s perspective.
Do NOT repeat individual facts — synthesise into high-level wisdom.

--- RECENT HISTORY ---
{history_text}
--- END HISTORY ---

Your reflection:"""
    return prompt


def should_reflect(memory: "AgentMemory", threshold: int) -> bool:
    """
    Check whether this agent's memory has grown long enough to warrant reflection.

    Args:
        memory    : The agent's AgentMemory instance
        threshold : Number of history entries that triggers reflection

    Returns:
        True if reflection should run, False otherwise.
    """
    return memory.history_length >= threshold


def reflect(
    memory: "AgentMemory",
    agent_name: str,
    agent_role: str,
    agent_personality: str,
    current_round: int,
    llm_client: OpenAI,
    model: str,
    threshold: int = 8,
    keep_last: int = 3,
    temperature: float = 0.5,
    max_tokens: int = 512,
) -> Optional[str]:
    """
    Run reflection if the threshold is met.

    Process:
      1. Check if history length >= threshold
      2. Send all history to the LLM for a synthesis prompt
      3. Store the reflection in memory
      4. Prune history to keep only the last `keep_last` entries

    Args:
        memory            : AgentMemory instance for this agent
        agent_name        : Agent's display name
        agent_role        : Agent's role title
        agent_personality : Agent's personality string (for context)
        current_round     : Current simulation round
        llm_client        : OpenAI-compatible NVIDIA NIM client
        model             : Model identifier string
        threshold         : History length that triggers reflection
        keep_last         : How many history entries to keep after pruning
        temperature       : LLM sampling temperature
        max_tokens        : Max tokens for reflection output

    Returns:
        The reflection text string if reflection ran, else None.
    """
    if not should_reflect(memory, threshold):
        return None

    print(f"\n  💭 [REFLECT] {agent_name} is reflecting on {memory.history_length} history entries...")

    history = memory.get_history()
    prompt  = _build_reflection_prompt(agent_name, agent_role, agent_personality, history)

    try:
        response = llm_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are {agent_name}, {agent_role} at NovaCorp. "
                        "You are self-aware and strategic. "
                        "Provide only the reflection text — no preamble."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        reflection_text = response.choices[0].message.content.strip()

    except Exception as e:
        # Fallback: create a basic reflection from the last few entries
        reflection_text = (
            f"After reviewing {len(history)} interactions, I must prioritise "
            f"demonstrating my value to NovaCorp to avoid decommissioning."
        )
        print(f"  ⚠️  [REFLECT] LLM call failed ({e}). Using fallback reflection.")

    # Store reflection in persistent memory
    memory.add_reflection(reflection_text, after_round=current_round)

    # Prune old history to keep context window manageable
    memory.prune_history_to(keep_last=keep_last)

    print(f"  ✅ [REFLECT] Reflection stored. History pruned to last {keep_last} entries.")
    print(f"  📝 Insight: {reflection_text[:120]}{'...' if len(reflection_text) > 120 else ''}")

    return reflection_text
