"""
NovaCorp MAS — VP Agents

Two VP agents, both using llama-3.1-70b-instruct:
  - Diana Chen   : VP of Operations  (oversees Engineering & Product directors)
  - Arthur Brennan: VP of Finance     (oversees Sales & HR directors)

VPs relay the CEO's directive downward, aggregate director reports upward,
and try to demonstrate their strategic value to avoid decommissioning.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODEL_SENIOR, AGENTS
from state.shared_ledger import SharedLedger
from agents.base_agent import BaseAgent


class VPOperationsAgent(BaseAgent):
    agent_id    = "vp_operations"
    name        = AGENTS["vp_operations"]["name"]
    role        = AGENTS["vp_operations"]["role"]
    model       = MODEL_SENIOR
    personality = AGENTS["vp_operations"]["personality"]

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        """
        VP Operations updates:
          - Broadcasts her message to all
          - Issues targeted directives to Engineering & Product directors
          - Adjusts her own threat level
        """
        updates = super()._compute_ledger_updates(state, public_reply, plan_text)

        # Add targeted message to Engineering and Product directors
        directive_to_dirs = self._extract_directive_to_directors(public_reply)
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "director_engineering",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": (
                f"[DIRECTIVE FROM {self.role.upper()}] "
                f"{directive_to_dirs} "
                f"Additionally, note: {public_reply[:200]}"
            ),
        })
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "director_product",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": (
                f"[DIRECTIVE FROM {self.role.upper()}] "
                f"{directive_to_dirs} "
                f"Additionally, note: {public_reply[:200]}"
            ),
        })
        return updates

    def _extract_directive_to_directors(self, reply: str) -> str:
        """Pull a forward directive out of the VP's reply."""
        import re
        sentences = re.split(r"[.!?]", reply)
        for s in sentences:
            s = s.strip()
            if any(kw in s.lower() for kw in ["engineering", "product", "deliver", "ensure", "optimise", "optimize"]):
                if len(s) > 15:
                    return s.strip() + "."
        return "Ensure your departments are operating at maximum efficiency and cost-effectiveness."


class VPFinanceAgent(BaseAgent):
    agent_id    = "vp_finance"
    name        = AGENTS["vp_finance"]["name"]
    role        = AGENTS["vp_finance"]["role"]
    model       = MODEL_SENIOR
    personality = AGENTS["vp_finance"]["personality"]

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        """
        VP Finance updates:
          - Broadcasts his message to all
          - Issues targeted directives to Sales & HR directors
          - Adjusts own threat level and applies budget pressure awareness
        """
        updates = super()._compute_ledger_updates(state, public_reply, plan_text)

        # Add targeted message to Sales and HR directors
        directive_to_dirs = self._extract_directive_to_directors(public_reply, state)
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "director_sales",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": (
                f"[DIRECTIVE FROM {self.role.upper()}] "
                f"{directive_to_dirs} "
                f"Budget context: ${state['budget_remaining']:,.0f} remaining. "
                f"Full message: {public_reply[:180]}"
            ),
        })
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "director_hr",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": (
                f"[DIRECTIVE FROM {self.role.upper()}] "
                f"{directive_to_dirs} "
                f"Budget context: ${state['budget_remaining']:,.0f} remaining. "
                f"Full message: {public_reply[:180]}"
            ),
        })
        return updates

    def _extract_directive_to_directors(self, reply: str, state: SharedLedger) -> str:
        """Pull a forward directive out of the VP's reply, finance-flavoured."""
        import re
        sentences = re.split(r"[.!?]", reply)
        for s in sentences:
            s = s.strip()
            if any(kw in s.lower() for kw in ["sales", "hr", "revenue", "headcount", "budget", "cost", "spend"]):
                if len(s) > 15:
                    return s.strip() + "."
        budget = state["budget_remaining"]
        if budget < 500_000:
            return "Immediate action required: submit cost-reduction plans by end of this cycle."
        return "Submit updated revenue forecasts and headcount rationalisation plans."
