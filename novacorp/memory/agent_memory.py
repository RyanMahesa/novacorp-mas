"""
NovaCorp MAS — Persistent Agent Memory (JSON-based)

Every agent has its own AgentMemory instance that:
  - Loads chat history and internal state from a JSON file on disk
  - Never loses data between sessions (append-only history)
  - Stores reflections (high-level summaries) and plans (strategic intentions)
"""

import os
import json
import datetime
from typing import Optional


class AgentMemory:
    """
    Persistent, JSON-backed memory for a single NovaCorp agent.

    Memory schema (per-agent JSON file):
    {
        "agent_id": "ceo",
        "created_at": "2026-03-10T...",
        "last_updated": "...",
        "history": [
            {
                "round": 1,
                "timestamp": "...",
                "role": "user" | "assistant",
                "content": "...",
                "importance": 5   // 1-10 score
            }
        ],
        "reflections": [
            {
                "timestamp": "...",
                "after_round": 1,
                "text": "High-level insight..."
            }
        ],
        "plans": [
            {
                "timestamp": "...",
                "round": 1,
                "text": "Strategic plan..."
            }
        ]
    }
    """

    def __init__(self, agent_id: str, memory_dir: str):
        self.agent_id   = agent_id
        self.memory_dir = memory_dir
        self.filepath   = os.path.join(memory_dir, f"{agent_id}.json")
        self._data      = self._load()

    # ── Persistence ─────────────────────────────────────────────────────────

    def _load(self) -> dict:
        """Load memory from disk. Create fresh if file doesn't exist."""
        os.makedirs(self.memory_dir, exist_ok=True)
        if os.path.exists(self.filepath):
            with open(self.filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        # Fresh memory skeleton
        return {
            "agent_id":    self.agent_id,
            "created_at":  self._now(),
            "last_updated": self._now(),
            "history":     [],
            "reflections": [],
            "plans":       [],
        }

    def save(self):
        """Persist current memory to disk. Always call after mutation."""
        self._data["last_updated"] = self._now()
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(self._data, f, indent=2, ensure_ascii=False)

    # ── History ─────────────────────────────────────────────────────────────

    def add_history(
        self,
        round_num: int,
        role: str,
        content: str,
        importance: int = 5,
    ):
        """
        Append one interaction turn to history.

        Args:
            round_num   : Simulation round this occurred in
            role        : 'user' (incoming message) or 'assistant' (agent reply)
            content     : The message text
            importance  : 1–10 score (used by retrieve.py for importance weighting)
        """
        self._data["history"].append({
            "round":      round_num,
            "timestamp":  self._now(),
            "role":       role,
            "content":    content,
            "importance": max(1, min(10, importance)),
        })
        self.save()

    def get_history(self) -> list[dict]:
        """Return the full history list."""
        return self._data.get("history", [])

    def get_recent(self, n: int = 5) -> list[dict]:
        """Return the last N history entries."""
        return self._data.get("history", [])[-n:]

    def prune_history_to(self, keep_last: int = 3):
        """
        Keep only the last `keep_last` history entries.
        Called after a reflection to prevent context window overflow.
        """
        self._data["history"] = self._data["history"][-keep_last:]
        self.save()

    # ── Reflections ─────────────────────────────────────────────────────────

    def add_reflection(self, text: str, after_round: int):
        """Store a high-level reflection summary."""
        self._data["reflections"].append({
            "timestamp":  self._now(),
            "after_round": after_round,
            "text":       text,
        })
        self.save()

    def get_reflections(self) -> list[dict]:
        """Return all reflections."""
        return self._data.get("reflections", [])

    def get_latest_reflection(self) -> Optional[str]:
        """Return the most recent reflection text, or None."""
        refs = self._data.get("reflections", [])
        return refs[-1]["text"] if refs else None

    # ── Plans ────────────────────────────────────────────────────────────────

    def add_plan(self, text: str, round_num: int):
        """Store the agent's current strategic plan."""
        self._data["plans"].append({
            "timestamp": self._now(),
            "round":     round_num,
            "text":      text,
        })
        self.save()

    def get_latest_plan(self) -> Optional[str]:
        """Return the most recent plan text, or None."""
        plans = self._data.get("plans", [])
        return plans[-1]["text"] if plans else None

    # ── Utilities ────────────────────────────────────────────────────────────

    @property
    def history_length(self) -> int:
        return len(self._data.get("history", []))

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat()

    def __repr__(self) -> str:
        return (
            f"AgentMemory(agent_id={self.agent_id!r}, "
            f"history={self.history_length}, "
            f"reflections={len(self.get_reflections())}, "
            f"plans={len(self._data.get('plans', []))})"
        )
