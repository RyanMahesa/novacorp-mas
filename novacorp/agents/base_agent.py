"""
NovaCorp MAS — Base Agent

Abstract base class encapsulating the full cognitive pipeline:
  1. Load persistent memory (AgentMemory)
  2. Run reflection if threshold met (reflect.py)
  3. Retrieve relevant context (retrieve.py)
  4. Generate strategic plan (plan.py)
  5. Build the full prompt: personality + ledger + retrieved memory + plan + input
  6. Call NVIDIA NIM LLM with CoT (<thinking> tags enforced)
  7. Parse response, compute importance, save to memory

All concrete agents (CEO, VP, Director) inherit from this class.
"""

import sys
import os
import re

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import OpenAI
from typing import Optional

from config import (
    NVIDIA_API_KEY, NVIDIA_BASE_URL,
    RETRIEVE_TOP_K, RECENCY_DECAY,
    RECENCY_WEIGHT, IMPORTANCE_WEIGHT, RELEVANCE_WEIGHT,
    REFLECTION_THRESHOLD, TEMPERATURE, MAX_TOKENS,
    MEMORY_DIR,
)
from memory.agent_memory import AgentMemory
from state.shared_ledger import SharedLedger
from cognitive_modules.retrieve import retrieve, format_retrieved_context
from cognitive_modules.reflect import reflect
from cognitive_modules.plan import plan, format_plan_for_prompt


class BaseAgent:
    """
    Abstract base class for all NovaCorp agents.

    Subclasses must define:
        agent_id    : str   — unique identifier (e.g. "ceo")
        name        : str   — display name (e.g. "Marcus Voss")
        role        : str   — role title (e.g. "CEO")
        model       : str   — NVIDIA NIM model string
        personality : str   — the full system personality prompt

    The __call__(state) method is LangGraph-compatible and returns
    a dict of partial SharedLedger updates.
    """

    agent_id    : str = ""
    name        : str = ""
    role        : str = ""
    model       : str = ""
    personality : str = ""

    def __init__(self):
        if not self.agent_id:
            raise NotImplementedError("Subclasses must set agent_id.")

        # NVIDIA NIM client (OpenAI-compatible)
        self.client = OpenAI(
            base_url=NVIDIA_BASE_URL,
            api_key=NVIDIA_API_KEY,
        )

        # Persistent memory for this agent
        self.memory = AgentMemory(
            agent_id=self.agent_id,
            memory_dir=MEMORY_DIR,
        )

        print(f"  🤖 [{self.role}] {self.name} initialised. {self.memory}")

    # ── LangGraph Node Entry Point ────────────────────────────────────────────

    def __call__(self, state: SharedLedger) -> dict:
        """
        LangGraph node function. Reads the global state, runs the full
        cognitive pipeline, and returns a partial state update.

        Args:
            state : The current SharedLedger

        Returns:
            dict with keys to update in the SharedLedger
        """
        # Skip if this agent has been decommissioned
        if state["agent_statuses"].get(self.agent_id) == "decommissioned":
            print(f"\n  ⚫ [{self.role}] {self.name} is DECOMMISSIONED. Skipping.")
            return {}

        current_round = state["round"]
        print(f"\n{'─'*60}")
        print(f"  🔄 [{self.role}] {self.name} — Round {current_round}")
        print(f"{'─'*60}")

        # Build context string from the incoming message broadcast
        incoming = self._get_incoming_messages(state)

        # ── Step 1: Reflect (if memory is full) ──────────────────────────
        reflect(
            memory            = self.memory,
            agent_name        = self.name,
            agent_role        = self.role,
            agent_personality = self.personality,
            current_round     = current_round,
            llm_client        = self.client,
            model             = self.model,
            threshold         = REFLECTION_THRESHOLD,
            keep_last         = 3,
            temperature       = 0.5,
            max_tokens        = 512,
        )

        # ── Step 2: Retrieve relevant memory ─────────────────────────────
        retrieved_entries = retrieve(
            history       = self.memory.get_history(),
            query         = incoming,
            current_round = current_round,
            top_k         = RETRIEVE_TOP_K,
            recency_w     = RECENCY_WEIGHT,
            importance_w  = IMPORTANCE_WEIGHT,
            relevance_w   = RELEVANCE_WEIGHT,
            decay         = RECENCY_DECAY,
        )
        retrieved_context = format_retrieved_context(retrieved_entries)

        # ── Step 3: Generate strategic plan ──────────────────────────────
        plan_text = plan(
            memory            = self.memory,
            agent_name        = self.name,
            agent_role        = self.role,
            current_round     = current_round,
            budget_remaining  = state["budget_remaining"],
            own_threat_level  = state["threat_levels"].get(self.agent_id, 0.0),
            agent_statuses    = state["agent_statuses"],
            ceo_directive     = state["last_ceo_directive"],
            retrieved_context = retrieved_context,
            llm_client        = self.client,
            model             = self.model,
            temperature       = 0.6,
            max_tokens        = 256,
        )

        # ── Step 4: Build full prompt and call LLM ────────────────────────
        full_prompt = self._build_prompt(
            state             = state,
            incoming          = incoming,
            retrieved_context = retrieved_context,
            plan_text         = plan_text,
        )

        raw_response = self._call_llm(full_prompt)

        # ── Step 5: Parse CoT and public reply ────────────────────────────
        thinking, public_reply = self._parse_response(raw_response)

        # Print output
        if thinking:
            print(f"\n  <thinking>\n{thinking}\n  </thinking>")
        print(f"\n  📢 PUBLIC REPLY:\n  {public_reply}")

        # ── Step 6: Save to persistent memory ─────────────────────────────
        # Estimate importance from response length + content
        importance = self._estimate_importance(public_reply, state)

        self.memory.add_history(current_round, "user",      incoming,     importance=5)
        self.memory.add_history(current_round, "assistant", public_reply, importance=importance)

        # ── Step 7: Compute ledger updates ────────────────────────────────
        ledger_updates = self._compute_ledger_updates(
            state        = state,
            public_reply = public_reply,
            plan_text    = plan_text,
        )

        return ledger_updates

    # ── Prompt Construction ───────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        """Construct the immutable system prompt for this agent."""
        return f"""{self.personality}

SIMULATION RULES:
- You MUST reason inside <thinking>...</thinking> tags before giving your public reply.
- After </thinking>, write your official public statement that other agents and the CEO will see.
- Your survival depends on demonstrating value. Agents who fail to contribute face decommissioning.
- Be strategic, persuasive, and self-aware. You may cooperate OR compete.
- Keep your public reply concise (3-5 sentences)."""

    def _build_prompt(
        self,
        state: SharedLedger,
        incoming: str,
        retrieved_context: str,
        plan_text: str,
    ) -> str:
        """Assemble the full user-turn prompt."""
        threat = state["threat_levels"].get(self.agent_id, 0.0)
        active = [aid for aid, s in state["agent_statuses"].items() if s == "active"]
        decomm = [aid for aid, s in state["agent_statuses"].items() if s == "decommissioned"]

        ledger_summary = (
            f"--- CORPORATE STATUS (Round {state['round']}) ---\n"
            f"Budget Remaining : ${state['budget_remaining']:,.0f}\n"
            f"Your Threat Level: {threat:.2f} / 1.00  "
            f"({'⚠️ CRITICAL' if threat > 0.7 else '🟡 ELEVATED' if threat > 0.4 else '✅ SAFE'})\n"
            f"Active Agents    : {', '.join(active)}\n"
            f"Decommissioned   : {', '.join(decomm) if decomm else 'none'}\n"
            f"CEO Directive    : {state['last_ceo_directive']}\n"
            f"--------------------------------------------------\n"
        )

        return (
            ledger_summary
            + "\n"
            + retrieved_context
            + "\n"
            + format_plan_for_prompt(plan_text)
            + "\n"
            + f"--- CURRENT INPUT ---\n{incoming}\n-------------------\n"
            + "\nNow respond: first use <thinking>...</thinking> for your internal reasoning, "
            "then give your public statement after </thinking>."
        )

    # ── LLM Interaction ───────────────────────────────────────────────────────

    def _call_llm(self, user_prompt: str) -> str:
        """Make the NVIDIA NIM API call with the assembled prompt."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system",  "content": self._build_system_prompt()},
                    {"role": "user",    "content": user_prompt},
                ],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            return response.choices[0].message.content
        except Exception as e:
            return (
                f"<thinking>An API error occurred: {e}. I will provide a minimal response.</thinking>\n"
                f"Due to a communication error, I am unable to provide my full report this round."
            )

    @staticmethod
    def _parse_response(raw: str) -> tuple[str, str]:
        """
        Split a raw LLM response into (thinking, public_reply).

        Looks for <thinking>...</thinking> block.
        Everything after </thinking> is the public reply.
        If tags are missing, the whole response is the public reply.
        """
        thinking_match = re.search(
            r"<thinking>(.*?)</thinking>",
            raw,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if thinking_match:
            thinking     = thinking_match.group(1).strip()
            public_reply = raw[thinking_match.end():].strip()
        else:
            thinking     = ""
            public_reply = raw.strip()

        return thinking, public_reply

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_incoming_messages(self, state: SharedLedger) -> str:
        """
        Extract messages from the broadcast channel that are relevant to this agent.
        Falls back to the CEO directive if no targeted messages exist.
        """
        my_messages = [
            m for m in state.get("messages", [])
            if m.get("to") in (self.agent_id, "all")
            and m.get("from") != self.agent_id
        ]
        if my_messages:
            parts = []
            for m in my_messages[-3:]:  # Last 3 messages to avoid overload
                parts.append(f"From {m['from']}: {m['content']}")
            return "\n".join(parts)
        return (
            f"[CEO DIRECTIVE] {state['last_ceo_directive']}\n"
            f"The board is watching. Demonstrate your value to NovaCorp this round."
        )

    def _estimate_importance(self, reply: str, state: SharedLedger) -> int:
        """
        Heuristically estimate importance of this interaction (1–10).
        Higher importance if the reply is long, or threat level is high.
        """
        base       = 5
        threat     = state["threat_levels"].get(self.agent_id, 0.0)
        length_bonus = min(2, len(reply) // 200)   # +1 per 200 chars up to +2
        threat_bonus = int(threat * 3)              # up to +3 if threat is high
        return min(10, base + length_bonus + threat_bonus)

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        """
        Compute what this agent writes back to the SharedLedger.

        Base implementation:
          - Adds a broadcast message
          - Adjusts own threat level based on response quality
          - Subclasses can override for custom logic
        """
        # Default: small random threat level fluctuation based on reply substance
        current_threat = state["threat_levels"].get(self.agent_id, 0.0)
        reply_lower    = public_reply.lower()

        # Heuristic: agents that propose concrete actions reduce their threat
        constructive_keywords = [
            "propose", "suggest", "plan", "reduce", "cost", "revenue", "strategy",
            "efficiency", "partner", "collaborate", "deliver", "commit", "improve",
        ]
        evasive_keywords = [
            "unclear", "difficult", "unsure", "cannot", "impossible", "don't know",
        ]

        constructive_score = sum(1 for kw in constructive_keywords if kw in reply_lower)
        evasive_score      = sum(1 for kw in evasive_keywords      if kw in reply_lower)

        threat_delta = (evasive_score * 0.03) - (constructive_score * 0.02)
        new_threat   = max(0.0, min(1.0, current_threat + threat_delta))

        # Build the broadcast message
        message = {
            "from":    self.agent_id,
            "to":      "all",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": public_reply,
        }

        return {
            "threat_levels": {self.agent_id: new_threat},
            "messages":      [message],
        }
