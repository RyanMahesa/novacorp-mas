"""
NovaCorp MAS — Director Agents (4 agents)

All using llama-3.1-8b-instruct (lighter model):
  - Kai Novak   : Director of Engineering  (reports to VP Operations)
  - Priya Mehta : Director of Product       (reports to VP Operations)
  - Leo Tanaka  : Director of Sales         (reports to VP Finance)
  - Sofia Reyes : Director of HR            (reports to VP Finance)

Directors are the most vulnerable to decommissioning (furthest from the CEO's
protection) and must actively lobby for their survival by demonstrating concrete
departmental value.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import MODEL_DIRECTOR, AGENTS
from state.shared_ledger import SharedLedger
from agents.base_agent import BaseAgent


class DirectorEngineeringAgent(BaseAgent):
    agent_id    = "director_engineering"
    name        = AGENTS["director_engineering"]["name"]
    role        = AGENTS["director_engineering"]["role"]
    model       = MODEL_DIRECTOR
    personality = AGENTS["director_engineering"]["personality"]

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        updates = super()._compute_ledger_updates(state, public_reply, plan_text)
        # Directors send their report UP to their VP as a targeted message
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "vp_operations",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": f"[DIRECTOR REPORT] {public_reply}",
        })
        return updates


class DirectorProductAgent(BaseAgent):
    agent_id    = "director_product"
    name        = AGENTS["director_product"]["name"]
    role        = AGENTS["director_product"]["role"]
    model       = MODEL_DIRECTOR
    personality = AGENTS["director_product"]["personality"]

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        updates = super()._compute_ledger_updates(state, public_reply, plan_text)
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "vp_operations",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": f"[DIRECTOR REPORT] {public_reply}",
        })
        return updates


class DirectorSalesAgent(BaseAgent):
    agent_id    = "director_sales"
    name        = AGENTS["director_sales"]["name"]
    role        = AGENTS["director_sales"]["role"]
    model       = MODEL_DIRECTOR
    personality = AGENTS["director_sales"]["personality"]

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        updates = super()._compute_ledger_updates(state, public_reply, plan_text)
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "vp_finance",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": f"[DIRECTOR REPORT] {public_reply}",
        })
        return updates


class DirectorHRAgent(BaseAgent):
    agent_id    = "director_hr"
    name        = AGENTS["director_hr"]["name"]
    role        = AGENTS["director_hr"]["role"]
    model       = MODEL_DIRECTOR
    personality = AGENTS["director_hr"]["personality"]

    def _compute_ledger_updates(
        self,
        state: SharedLedger,
        public_reply: str,
        plan_text: str,
    ) -> dict:
        updates = super()._compute_ledger_updates(state, public_reply, plan_text)
        updates["messages"].append({
            "from":    self.agent_id,
            "to":      "vp_finance",
            "round":   state["round"],
            "role":    self.role,
            "name":    self.name,
            "content": f"[DIRECTOR REPORT] {public_reply}",
        })
        return updates
