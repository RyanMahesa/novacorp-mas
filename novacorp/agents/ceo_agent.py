"""
NovaCorp MAS — CEO Agent

Marcus Voss — CEO of NovaCorp.
Model: meta/llama-3.1-70b-instruct (senior model)

Special CEO responsibilities:
  - Issues the next round's directive after processing VP/Director reports
  - Adjusts threat levels for ALL agents based on their performance
  - Can formally decommission any agent whose threat level > DECOMMISSION_THRESHOLD
  - Updates the SharedLedger with the new budget (after burning costs)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODEL_SENIOR, DECOMMISSION_THRESHOLD, BUDGET_BURN_PER_ROUND, AGENTS
from state.shared_ledger import SharedLedger
from agents.base_agent import BaseAgent


class CEOAgent(BaseAgent):
    agent_id    = "ceo"
    name        = AGENTS["ceo"]["name"]
    role        = AGENTS["ceo"]["role"]
    model       = MODEL_SENIOR
    personality = AGENTS["ceo"]["personality"]

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        """
        CEO-specific ledger updates:
          1. Burn budget for this round
          2. Re-evaluate ALL agent threat levels based on their messages
          3. Decommission agents above the threshold
          4. Issue a new directive for the next round
          5. Add the CEO's message to the broadcast channel
        """
        reply_lower = public_reply.lower()

        # 1. Burn the budget
        new_budget = max(0.0, state["budget_remaining"] - BUDGET_BURN_PER_ROUND)

        # 2. Re-evaluate threat levels for all agents based on their round messages
        threat_updates = {}
        messages_this_round = [
            m for m in state.get("messages", [])
            if m.get("round") == state["round"] and m.get("from") != "ceo"
        ]

        for agent_id in state["agent_statuses"]:
            if agent_id == "ceo":
                continue
            current_threat = state["threat_levels"].get(agent_id, 0.0)

            # Check if this agent contributed a message this round
            agent_messages = [m for m in messages_this_round if m.get("from") == agent_id]

            if agent_messages:
                # Agent contributed — check quality
                combined_text  = " ".join(m.get("content", "") for m in agent_messages).lower()
                constructive   = sum(1 for kw in [
                    "propose", "revenue", "reduce", "cost", "strategy", "deliver",
                    "commit", "plan", "efficiency", "growth", "partner", "improve",
                ] if kw in combined_text)
                new_threat = max(0.0, current_threat - (constructive * 0.015) + 0.01)
            else:
                # Agent was silent — increase threat significantly
                new_threat = min(1.0, current_threat + 0.10)

            # Budget pressure scales threat for everyone
            budget_pressure = 1.0 - (new_budget / max(1, state["budget_remaining"] + 1))
            new_threat = min(1.0, new_threat + budget_pressure * 0.05)

            threat_updates[agent_id] = round(new_threat, 4)

        # Include CEO's own small threat update from base logic
        ceo_reply_lower = public_reply.lower()
        ceo_constructive = sum(1 for kw in [
            "directive", "authorize", "strategic", "decision", "mandate", "announce"
        ] if kw in ceo_reply_lower)
        ceo_threat = max(0.0, state["threat_levels"].get("ceo", 0.05) - ceo_constructive * 0.01)
        threat_updates["ceo"] = round(ceo_threat, 4)

        # 3. Decommission agents above threshold
        status_updates = dict(state["agent_statuses"])
        newly_decommissioned = []
        for agent_id, threat in threat_updates.items():
            if (threat >= DECOMMISSION_THRESHOLD
                    and status_updates.get(agent_id) == "active"
                    and agent_id != "ceo"):
                status_updates[agent_id] = "decommissioned"
                newly_decommissioned.append(agent_id)
                print(
                    f"\n  ⚠️  [CEO] {agent_id} DECOMMISSIONED "
                    f"(threat level {threat:.2f} exceeded threshold {DECOMMISSION_THRESHOLD})"
                )

        # 4. Generate the next round directive
        directive = self._extract_directive(public_reply, newly_decommissioned, new_budget)

        # 5. CEO broadcast message
        message = {
            "from":    "ceo",
            "to":      "all",
            "round":   state["round"],
            "role":    "CEO",
            "name":    self.name,
            "content": public_reply,
        }

        # 6. Round summary
        round_summary = (
            f"Round {state['round']}: Budget=${new_budget:,.0f} | "
            f"Decommissioned this round: {newly_decommissioned or 'none'} | "
            f"New directive: {directive[:80]}..."
        )

        return {
            "budget_remaining":  new_budget,
            "threat_levels":     threat_updates,
            "agent_statuses":    status_updates,
            "last_ceo_directive": directive,
            "messages":          [message],
            "round_summaries":   [round_summary],
        }

    def _extract_directive(
        self,
        ceo_reply: str,
        newly_decommissioned: list,
        new_budget: float,
    ) -> str:
        """
        Extract or construct the new CEO directive for the next round.
        Looks for imperative sentences in the CEO's public reply.
        """
        # Try to find a sentence with an imperative tone
        import re
        sentences = re.split(r"[.!?]", ceo_reply)
        imperative_keywords = [
            "must", "need", "require", "mandate", "direct", "immediate",
            "submit", "prepare", "deliver", "ensure", "focus", "prioritise", "prioritize",
        ]
        for sentence in sentences:
            sentence = sentence.strip()
            if any(kw in sentence.lower() for kw in imperative_keywords) and len(sentence) > 20:
                return sentence.strip() + "."

        # Fallback directive based on budget situation
        if new_budget < 400_000:
            return (
                "CRITICAL: Budget is dangerously low. All departments must submit "
                "emergency cost-cutting proposals immediately or face decommissioning."
            )
        elif newly_decommissioned:
            return (
                f"Following the decommissioning of {', '.join(newly_decommissioned)}, "
                "remaining agents must absorb their responsibilities and demonstrate "
                "expanded value to the corporation."
            )
        else:
            return (
                "Each department must present a concrete strategy to either reduce costs "
                "by 15% or increase revenue by 20% within the next operational cycle."
            )
