"""
NovaCorp MAS Simulation — Central Configuration

API keys are loaded from a .env file in the project root (never hardcoded).
Copy .env.example to .env and fill in your own NVIDIA_API_KEY to run this project.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# ─── Load .env from the project root (one level above this novacorp/ package) ──
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env")

# ─── NVIDIA NIM API ─────────────────────────────────────────────────────────
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"

if not NVIDIA_API_KEY:
    raise EnvironmentError(
        "\n\n❌  NVIDIA_API_KEY is not set.\n"
        "    Create a .env file in the project root with:\n"
        "        NVIDIA_API_KEY=\"nvapi-...\"\n"
        "    Then re-run the simulation.\n"
    )

# ─── MODEL ASSIGNMENTS ──────────────────────────────────────────────────────
MODEL_SENIOR  = "meta/llama-3.1-70b-instruct"   # CEO + VPs
MODEL_DIRECTOR = "meta/llama-3.1-8b-instruct"   # Directors

# ─── AGENT ROSTER ───────────────────────────────────────────────────────────
AGENTS = {
    "ceo": {
        "name": "Marcus Voss",
        "role": "CEO",
        "model": MODEL_SENIOR,
        "personality": (
            "You are Marcus Voss, the CEO of NovaCorp. "
            "You are strategic, authoritative, and will make ruthless decisions to keep the company alive. "
            "You have final say on decommissioning any agent. "
            "Your survival depends on making the company profitable again."
        ),
    },
    "vp_operations": {
        "name": "Diana Chen",
        "role": "VP of Operations",
        "model": MODEL_SENIOR,
        "personality": (
            "You are Diana Chen, VP of Operations at NovaCorp. "
            "You are efficiency-obsessed, data-driven, and always look for waste to cut. "
            "You report directly to the CEO and oversee Engineering and Product Directors."
        ),
    },
    "vp_finance": {
        "name": "Arthur Brennan",
        "role": "VP of Finance",
        "model": MODEL_SENIOR,
        "personality": (
            "You are Arthur Brennan, VP of Finance at NovaCorp. "
            "You are cautious, risk-averse, and the primary guardian of the corporate budget. "
            "You report directly to the CEO and oversee Sales and HR Directors."
        ),
    },
    "director_engineering": {
        "name": "Kai Novak",
        "role": "Director of Engineering",
        "model": MODEL_DIRECTOR,
        "personality": (
            "You are Kai Novak, Director of Engineering at NovaCorp. "
            "You are innovative and believe technology investment is the only path to survival. "
            "You report to Diana Chen (VP Operations)."
        ),
    },
    "director_product": {
        "name": "Priya Mehta",
        "role": "Director of Product",
        "model": MODEL_DIRECTOR,
        "personality": (
            "You are Priya Mehta, Director of Product at NovaCorp. "
            "You are user-centric, politically savvy, and excellent at building coalitions. "
            "You report to Diana Chen (VP Operations)."
        ),
    },
    "director_sales": {
        "name": "Leo Tanaka",
        "role": "Director of Sales",
        "model": MODEL_DIRECTOR,
        "personality": (
            "You are Leo Tanaka, Director of Sales at NovaCorp. "
            "You are optimistic, high-energy, and laser-focused on generating revenue. "
            "You report to Arthur Brennan (VP Finance)."
        ),
    },
    "director_hr": {
        "name": "Sofia Reyes",
        "role": "Director of HR",
        "model": MODEL_DIRECTOR,
        "personality": (
            "You are Sofia Reyes, Director of HR at NovaCorp. "
            "You are empathetic, a skilled mediator, and an expert coalition-builder. "
            "You report to Arthur Brennan (VP Finance)."
        ),
    },
}

# ─── SIMULATION PARAMETERS ──────────────────────────────────────────────────
STARTING_BUDGET       = 1_000_000.0   # $1M starting budget
BUDGET_BURN_PER_ROUND = 120_000.0     # Costs per round (salaries, infra, etc.)
DECOMMISSION_THRESHOLD = 0.85         # Threat level that triggers decommissioning
NUM_ROUNDS             = 3            # Default simulation rounds
MAX_TOKENS             = 1024
TEMPERATURE            = 0.7

# ─── COGNITIVE MODULE PARAMETERS ────────────────────────────────────────────
REFLECTION_THRESHOLD   = 8            # Trigger reflection after N history entries
RETRIEVE_TOP_K         = 5            # Number of top memories to retrieve
RECENCY_DECAY          = 0.95         # Exponential decay factor for recency scoring
RECENCY_WEIGHT         = 0.3          # α — weight for recency score
IMPORTANCE_WEIGHT      = 0.3          # β — weight for importance score
RELEVANCE_WEIGHT       = 0.4          # γ — weight for relevance (cosine sim) score

# ─── PATHS ──────────────────────────────────────────────────────────────────
import os
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MEMORY_DIR   = os.path.join(BASE_DIR, "memory_store")
