# SYNAPSE-CLS

**Sparse Yielding Neuromorphic-Adaptive Predictive Semantic-Episodic Complementary Learning System**

**Release:** `v5.0.0` Modular Cognitive Package, Daemon CLI & Observatory Desktop

SYNAPSE-CLS is a bio-inspired, model-agnostic long-term memory and continual-learning architecture for AI agents. Instead of relying on static vector databases or naive RAG pipelines, it combines **Complementary Learning Systems (CLS)**, **8,192-bit Sparse Distributed Representations (SDRs)**, **quantum-inspired unitary phasor algebra**, **neuromodulated plasticity**, **source monitoring**, and **4%-guarded synaptic pruning** to enable continual adaptation without catastrophic forgetting or silent hallucinations.

> **Engineering Stance:** SYNAPSE-CLS uses neuroscience and quantum-inspired linear algebra as algorithmic tools, not as a 1:1 biophysical simulation. It is built for **adaptability, sub-5ms sparse retrieval, auditability, and deterministic unlearning**.

---

## What's New in `v5.0.0`

* **Unified Modular Package & CLI (`synapse_cls/`, Python 3.12+):**
  * Clean architecture under `synapse_cls/` with `python -m synapse_cls --mode api|mcp|selftest` and console script `synapse-cls` (`[project.scripts]` in `synapse_cls/pyproject.toml`).
  * Also packaged in `synapse_cls.zip` for offline or standalone distribution.
* **v5.0 Quantum-Inspired Algebra & Offline Semantic SDRs:**
  * Semantic encoder (`core/semantic_encoder.py`) with FastEmbed ONNX backend or deterministic Char 3–5-gram + **Low-Rank MPO/SVD projection** (`low_rank_bond_dim`), mapped into **FlyHash** semantic SDR subspaces (`core/sdr.py`).
  * **Unitary Phasor Binding** (`core/quantum_math.py`), **Online SDR MarginGuard** for calibrated confidence/novelty gating, **QUBO Sleep Replay** subset optimization, and **Continuous-Time Quantum Walk** multi-hop graph reasoning (`core/extensions.py`).
* **Two-Tier Cognitive Hybrid Architecture (RAM Compute Kernel + SQLite WAL):**
  * Sub-millisecond candidate lookup via an in-memory bit-posting `InvertedSDRIndex` paired with incremental **SQLite WAL** persistence (`SQLiteWALManager`, `WriteTransactionContext` savepoint staging, and consistent-snapshot reader pool).
* **Background Idle-Sleep Consolidation & Soft-Delete Purging:**
  * FastAPI `lifespan` automatically initializes `SynapseEngine` and manages `BackgroundSleepScheduler`, performing interleaved sleep replay, safe multi-phase hypothesis distillation (`core/sleep_pipeline.py`), and periodic `purge_expired_soft_deletes()` during idle windows.
* **Observatory Desktop UI (`src/` + Express OS Bridge):**
  * 6 interactive windows (*Main Observatory — Kognition v5.0*, *Live Dashboard*, *Sessions & Agents*, *Log & Terminal*, *Settings*, *Help & Diagnostics*) aligned directly to `synapse_cls/api/app.py`, with adapters for Standalone Desktop, Hermes Desktop, and Claude Desktop / Claude Code.

---

## Architecture Overview

```text
  MCP Clients (Claude Desktop / Code / Hermes)       REST Clients / Observatory UI (Vite + React)
         [python -m synapse_cls --mode mcp]                 [python -m synapse_cls --mode api]
                       │                                               │
                       └───────────────────────┬───────────────────────┘
                                               ▼
                        SynapseEngine (Governance, Rate Limits, Pipeline)
                                               │
          ┌────────────────────────────────────┼────────────────────────────────────┐
          ▼                                    ▼                                    ▼
  SDREncoder (8,192-bit)              RAM Compute Kernel                   SQLiteWALManager
  • Symbol   [0..3072, k=24]          • InvertedSDRIndex (bit postings)    • WAL transactions
  • Semantic [3072..6144, k=24]       • WorkingMemoryBuffer (16 slots)     • WriteTransactionContext
    (ONNX/n-gram + Low-Rank + Fly)    • HippocampalMemorySystem (DG + CA3) • Consistent read pool
  • Context  [6144..8192, k=16]       • NeocorticalSemanticMemory          • Audit log & conflicts
  • Unitary Phasor & MarginGuard      • BasalGangliaProceduralMemory
                                               │
                                               ▼
                     BackgroundSleepScheduler (Interleaved QUBO Replay,
                Hypothesis Sleep Pipeline, 4%-Guarded Pruning & Soft-Delete Purge)
```

---

## Project Structure

```text
.
├── synapse_cls/                         # Primary modular Python package (v5.0.0, Python >=3.12)
│   ├── pyproject.toml                   # Metadata, dependencies, [api,mcp,semantic,llm,dev,all], CLI script
│   ├── synapse_cls/
│   │   ├── __init__.py                  # Public exports (SynapseEngine, SynapseConfig, models)
│   │   ├── __main__.py                  # CLI entrypoint (--mode api|mcp|selftest, --db-path, --static-dir)
│   │   ├── config.py                    # Immutable Pydantic SynapseConfig (SDR, Quantum, CA3, WAL, Pruning)
│   │   ├── models.py                    # TrustBucket, ConfidenceVerdict, SemanticTriple, canonical hashing
│   │   ├── core/
│   │   │   ├── sdr.py                   # FeatureVectorizer, FlyHash projection, SDREncoder, pack/unpack bits
│   │   │   ├── semantic_encoder.py      # CharNGram/FastEmbed semantic vectors + Low-Rank MPO projection
│   │   │   ├── quantum_math.py          # UnitaryPhasorSpace, OnlineMarginGuard, QUBO & Quantum Walk math
│   │   │   ├── index.py                 # Sub-millisecond RAM InvertedSDRIndex with subspace weights
│   │   │   ├── storage.py               # SQLiteWALManager, savepoint WriteTransactionContext, audit log
│   │   │   ├── working_memory.py        # Capacity- and TTL-bounded active WorkingMemoryBuffer
│   │   │   ├── hippocampus.py           # DG pattern separation & CA3 attractor pattern completion
│   │   │   ├── semantic.py              # NeocorticalSemanticMemory (prototypes & relation graph)
│   │   │   ├── procedural.py            # BasalGangliaProceduralMemory (TD updates & policy matching)
│   │   │   ├── temporal_models.py       # Bi-temporal SemanticTriple, Role Presets & MemoryPresetConfig
│   │   │   ├── fast_extractor.py        # Deterministic regex/NLP triple & symbol extraction
│   │   │   ├── sleep_pipeline.py        # SafeMultiPhaseSleepPipeline (compression, anchors, hypotheses)
│   │   │   ├── formatter.py             # Adaptive Markdown / YAML / JSON / TOON context serializer
│   │   │   ├── security.py              # AgentSignatureProvider & governance guards
│   │   │   ├── extensions.py            # Timeline queries, Multi-Hop/Quantum Walk, Conflict Resolution
│   │   │   └── engine.py                # SynapseEngine pipeline, BackgroundSleepScheduler, unlearning
│   │   ├── api/app.py                   # FastAPI application factory (lifespan, CORS, REST endpoints)
│   │   └── mcp/server.py                # 14 FastMCP tools & briefing resource
│   └── tests/                           # 11 pytest suites (WAL, SDR, WM, CLS, v4/v5 quantum, API & MCP)
├── synapse_cls.zip                      # Cleanly packaged distribution archive of synapse_cls/
├── src/                                 # React + TypeScript Observatory UI (Vite)
│   ├── adapters/                        # Platform adapters (Standalone, Hermes Desktop, Claude)
│   ├── components/                      # 6 desktop windows + Cognitive visualizations & Claude Setup Panel
│   ├── engine/                          # API client, local engine mirror, Claude/GitHub setup generator
│   └── server/osBridge.ts               # Express OS bridge (processes, file confinement, diagnostics)
├── installers/                          # Windows 10/11 (.ps1/.bat) & macOS/Linux (.sh) launchers
├── .github/workflows/                   # ci.yml (Python/Frontend CI) & release-exe.yml (Windows EXE)
└── package.json / LICENSE               # MIT License (Project-FJP)
```

> **Legacy Compatibility Scripts:** Root-level v2.1 standalone files (`synapse_cls.py`, `synapse_server.py`, `sqlite_store.py`, `semantic_flyhash.py`, `inverted_index.py`, `test_v3_flyhash.py`, `tests/`) remain temporarily in the repository root for backward compatibility. All new deployments, CI workflows, and Claude/Hermes integrations target `synapse_cls/`.

---

## Quickstart

### 1. Install `synapse_cls` (Python 3.12+)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e "./synapse_cls[api,mcp,dev]"
```

Optional semantic/formatting extras (`fastembed`, `tiktoken`, `pyyaml`):

```bash
pip install -e "./synapse_cls[all,dev]"
```

Run the built-in CLI self-test and pytest suite:

```bash
python -m synapse_cls --mode selftest
pytest synapse_cls/tests -v -m "not benchmark"
```

### 2. Run the FastAPI Daemon or MCP Server

```bash
# Start FastAPI backend on http://127.0.0.1:8000 (auto-starts BackgroundSleepScheduler)
python -m synapse_cls --mode api --host 127.0.0.1 --port 8000 --db-path ./synapse_memory.db

# Or serve prebuilt Vite UI from dist/ alongside the API:
npm run build
python -m synapse_cls --mode api --static-dir ./dist

# Or start FastMCP stdio server for Claude Desktop / Claude Code:
python -m synapse_cls --mode mcp --db-path ./synapse_memory.db
```

To connect **Claude Desktop**, open **Hilfe & Diagnose → Setup-Generator** in the Observatory UI or add this entry to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "synapse-cls": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "synapse_cls", "--mode", "mcp", "--db-path", "/absolute/path/to/synapse_memory.db"]
    }
  }
}
```

### 3. Programmatic Python Usage

```python
from synapse_cls import SynapseConfig, SynapseEngine, SemanticTriple
from synapse_cls.api.app import create_app
from synapse_cls.mcp.server import create_mcp_server

engine = SynapseEngine(db_path="synapse_memory.db", config=SynapseConfig())
engine.initialize(hydrate=True)

engine.encode_episode(
    agent_id="hermes",
    text="Auth service runs on port 9443",
    symbols=["service:auth-service", "port:9443"],
    triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9443")],
    tags=["infra:prod"],
)

recall = engine.retrieve_and_reconstruct(query_text="Which port does Auth-Service use?")
print(recall.verdict, recall.semantic_triples)

api_app = create_app(engine)
mcp_server = create_mcp_server(engine)
```

### 4. Observatory Frontend (Vite + React + Express OS Bridge)

```bash
npm install
npm run dev      # Starts Observatory UI + Express OS-Bridge on http://localhost:3000
npm run lint     # TypeScript typecheck (tsc --noEmit)
npm run build    # Production bundle (dist/)
```

Run the frontend unit tests:

```bash
npx --yes tsx --test src/core/settingsValidator.test.ts src/core/windowManager.test.ts src/engine/synapseEngine.test.ts src/engine/setupGenerator.test.ts src/utils/cognitiveSeed.test.ts src/server/osBridge.test.ts
```

---

## REST API & MCP Reference (`synapse_cls`)

### FastAPI Endpoints (`synapse_cls.api.app.create_app`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Engine version, active preset, semantic backend, scheduler status & memory counts |
| `GET` | `/api/state` | Aggregated cognitive subsystem metrics for Observatory overview |
| `GET` | `/api/episodes/recent` | Lists recent active episodic traces mapped with verification status & triples |
| `POST` | `/remember` | Encodes an episode (`text`, `symbols`, `triples`, `context`, `tags`) under trust governance |
| `POST` | `/recall` | Retrieves & reconstructs memories with `ConfidenceVerdict` and provenance chain |
| `POST` | `/reconsolidate` | Labilizes and updates an episode and resolves linked conflicts (trust-gated) |
| `POST` | `/unlearn` | Deterministic cascade deletion by `tag` with optional WAL checkpoint |
| `POST` | `/sleep` | Triggers interleaved offline replay consolidation |
| `POST` | `/prune` | Executes compression / retention pruning guarded by the 4% error circuit breaker |
| `POST` | `/api/policy/select` | Selects matching `BasalGangliaProceduralMemory` policy for cues & goal |
| `GET` | `/policies/procedural` | Lists distilled procedural policies |
| `GET` | `/conflicts` / `/api/conflicts/detailed` | Lists tracked or detailed open `ConflictLink` records |
| `POST` | `/api/conflicts/resolve` | Resolves an open memory conflict (`keep_existing_quarantine_new`, `accept_new_reconsolidate`, `keep_both_separate`) |
| `GET` | `/audit` | Queries the persistent SHA-256 / governance audit log |
| `GET` / `PUT` | `/agents/{agent_id}/policy` | Reads or updates per-agent trust ceiling, quarantine, permissions, and rate limits |
| `GET` | `/api/timeline` | Queries bi-temporal event records within `[start_ts, end_ts]` and optional location |
| `POST` | `/api/reason` | Performs multi-hop graph traversal and Quantum Walk interference reasoning |
| `GET` / `POST` | `/api/quantum/status` / `/api/quantum/config` | Inspects or updates v5.0 semantic backend, Low-Rank, Phasor, QUBO & MarginGuard flags |
| `GET` / `POST` | `/preset` | Inspects or switches memory behavior presets (`synapse_cls`, `mem0_add_update`, `graphiti_bitemporal`, `letta_sleep`) |
| `GET` / `POST` | `/api/hypotheses` / `/api/hypotheses/{id}/review` | Lists or approves/rejects sleep-distilled semantic hypotheses |
| `GET` | `/api/briefing`, `/api/export/markdown`, `/api/formatted-export` | Exports agent briefings, Markdown knowledge dumps, or TOON/YAML/JSON/Markdown payloads |

### MCP Tools (`synapse_cls.mcp.server`)

* Core Memory: `remember`, `recall`, `recall_formatted`, `reconsolidate`, `unlearn_tag`
* Temporal & Reasoning: `query_timeline`, `reason_multi_hop`, `resolve_memory_conflict`
* Briefing & Governance: `get_agent_briefing`, `export_knowledge_markdown`, `set_memory_preset`, `review_hypothesis`
* v5.0 Quantum & Encoder Telemetry: `get_quantum_status`, `set_quantum_config`

---

## Testing & CI

* **Python Checks & Modular Suite (`.github/workflows/ci.yml`):**
  * `python -m compileall -q synapse_cls/synapse_cls synapse_cls/tests`
  * `ruff check --select E9,F63,F7,F82,F401 synapse_cls`
  * `pytest synapse_cls/tests -v -m "not benchmark"`
* **Windows Executable Release (`.github/workflows/release-exe.yml`):**
  * Builds `dist/` via Vite, tests `synapse_cls/tests`, and packages `synapse-cls.exe` from `synapse_cls/synapse_cls/__main__.py` with `--add-data "dist;dist"`.
* **Frontend Checks:**
  * `npm run lint` (`tsc --noEmit`), `npx --yes tsx --test ...`, and `npm run build`.

---

## License & Attribution

This project is open source under the **MIT License** — see the [LICENSE](LICENSE) file for details.

Contributions, forks, and improvements are welcome! If you use, modify, or build upon **SYNAPSE-CLS**, please credit **Project-FJP**.
