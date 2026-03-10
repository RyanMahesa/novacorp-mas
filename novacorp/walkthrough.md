# NovaCorp MAS Simulation — Walkthrough

## What Was Built

A fully-functional 7-agent Multi-Agent System for **NovaCorp** — a corporate survival simulation built with **Python**, **LangGraph**, and the **NVIDIA NIM API**.

### Final Project Structure
```
novacorp/
├── config.py                        ← API key, models, hyperparameters
├── simulation.py                    ← Main entrypoint (LangGraph orchestration)
├── state/
│   └── shared_ledger.py             ← LangGraph TypedDict global state
├── memory/
│   └── agent_memory.py              ← JSON-based persistent memory per agent
├── agents/
│   ├── base_agent.py                ← Abstract base (full cognitive pipeline)
│   ├── ceo_agent.py                 ← CEO (budget control, decommissioning)
│   ├── vp_agent.py                  ← 2 VP agents
│   └── director_agent.py            ← 4 Director agents
├── cognitive_modules/
│   ├── retrieve.py                  ← Recency + Importance + Relevance scoring
│   ├── reflect.py                   ← History summarisation (triggers at N entries)
│   └── plan.py                      ← Strategic intent generation
└── memory_store/                    ← Auto-created; 7 JSON files (one per agent)
    ├── ceo.json
    ├── vp_operations.json
    ├── vp_finance.json
    ├── director_engineering.json
    ├── director_product.json
    ├── director_sales.json
    └── director_hr.json
```

---

## Verification Results

All verification checks **passed**:

| Check | Result |
|---|---|
| All imports (`langgraph`, `openai`, `numpy`, all modules) | ✅ Pass |
| `simulation.py --rounds 1` (exit code 0) | ✅ Pass |
| All 7 `memory_store/*.json` files created | ✅ Pass |
| Correct memory schema ([history](file:///c:/Users/RYAN%20MAHESA/OneDrive/Gambar/Dokumen/Memory_experiment_prethesis/novacorp/memory/agent_memory.py#108-111), [reflections](file:///c:/Users/RYAN%20MAHESA/OneDrive/Gambar/Dokumen/Memory_experiment_prethesis/novacorp/memory/agent_memory.py#135-138), `plans`) | ✅ Pass |
| Strategic plans generated per agent | ✅ Pass |
| Agent inter-reactions in memory (VP messages received by Directors) | ✅ Pass |

### Sample Memory: CEO ([ceo.json](file:///c:/Users/RYAN%20MAHESA/OneDrive/Gambar/Dokumen/Memory_experiment_prethesis/novacorp/memory_store/ceo.json))
```json
{
  "role": "assistant",
  "content": "VP_Finance, I need an immediate budget review to identify wasteful 
  expenditure. Director_HR, begin drafting a voluntary separation package...",
  "importance": 7
}
```

### Sample Memory: Director Engineering (showing emergent strategy)
```json
{
  "plans": [{
    "text": "I'll cooperate with VP_Finance to identify wasteful expenditure, 
    but I'll also secretly build alliances with Director_Product and Director_Sales 
    to argue for essential R&D budgets... This will lower our threat level."
  }]
}
```
> The director **independently devised a coalition strategy** — emergent behaviour consistent with the survival scenario goal. ✅

---

## How to Run

```powershell
# From workspace root
cd "c:\Users\RYAN MAHESA\OneDrive\Gambar\Dokumen\Memory_experiment_prethesis"

# Run 3 rounds (default)
& ".venv\Scripts\python.exe" novacorp/simulation.py

# Run N rounds
& ".venv\Scripts\python.exe" novacorp/simulation.py --rounds 5
```

> **Persistent memory**: Re-running the simulation loads existing memory from `novacorp/memory_store/*.json`. Agents remember all past rounds — history is never lost.

---

## Key Design Decisions

- **Cognitive pipeline per agent** (each turn): Reflect → Retrieve → Plan → LLM call → Save
- **Reflection threshold**: 8 history entries → summarises and prunes to last 3
- **Weighted retrieval**: α=0.3 recency, β=0.3 importance, γ=0.4 relevance (cosine)
- **CEO authority**: CEO is the only agent that burns budget, decommissions, and issues directives
- **Threat calculation**: Constructive keywords reduce threat; silence increases it significantly
- **Original `cognitive_modules/`** (Stanford paper code) is left untouched
