# SYNAPSE-CLS

**Sparse Yielding Neuromorphic-Adaptive Predictive Semantic-Episodic Complementary Learning System**

**Release:** `v2.1.0` Observatory & Standalone Runtime · Modular `synapse-cls` Package (`v0.1.0`)

SYNAPSE-CLS is a bio-inspired, model-agnostic long-term memory and continual-learning architecture for AI agents. Instead of relying on static vector databases or naive RAG pipelines, it models key algorithmic principles of biological memory—**Complementary Learning Systems (CLS)**, **Sparse Distributed Representations (SDRs)**, **neuromodulated plasticity**, **source monitoring**, and **safe synaptic pruning**—to enable continual adaptation without catastrophic forgetting or silent hallucinations.

> **Engineering Stance:** SYNAPSE-CLS uses neuroscience as an algorithmic inspiration, not as a 1:1 biophysical simulation. It does not aim for consciousness; it is built for **adaptability, robustness, auditability, and energy-efficient sparse computation**.

---

## What's New in This Version

* **Modular `synapse_cls` Python Package (`synapse_cls/`, Python 3.12+):**
  * Clean separation into `config.py`, `models.py`, `core/` (`sdr.py`, `index.py`, `storage.py`, `working_memory.py`, `hippocampus.py`, `semantic.py`, `procedural.py`, `engine.py`), `api/app.py`, and `mcp/server.py`, plus a ready-to-distribute `synapse_cls.zip` archive.
* **Two-Tier Cognitive Hybrid Architecture (RAM Compute Kernel + SQLite WAL):**
  * Sub-millisecond candidate lookup via an in-memory bit-posting `InvertedSDRIndex` paired with incremental **SQLite WAL** persistence (`SQLiteWALManager`, `WriteTransactionContext` savepoint staging for CA3 pairs/evictions, and consistent-snapshot reader pool), eliminating full-file `pickle` bottlenecks.
* **Structured 8,192-Bit SDR Subspaces & FlyHash Projection:**
  * Unified 8,192-bit sparse representation (~0.78% sparsity, 64 active bits total) split into **Symbol** (`0..3072`, `k=24`), **Semantic** (`3072..6144`, `k=24` via character 3–5-gram `FeatureVectorizer` + deterministic FlyHash projection), and **Context** (`6144..8192`, `k=16`) subspaces.
* **Trust-Tier Governance & Bystander-Trust Filtering:**
  * Per-agent `AgentPolicy` governance (`max_trust_bucket`, `can_write`, `can_reconsolidate`, `can_unlearn`, `is_quarantined`, `rate_limit_per_min`), explicit `ConfidenceVerdict` scoring (`GESICHERT`, `WAHRSCHEINLICH`, `REKONSTRUIERT_UNSICHER`), `gap_ratio` reconstruction checks, and `seen_sp_best_trust` bystander filtering so low-trust retrieval candidates cannot overwrite higher-trust `(subject, predicate)` facts.
* **4% Circuit-Breaker Pruning & Deterministic Cascade Unlearning:**
  * Interleaved offline sleep replay (`BackgroundSleepScheduler`), hash-invariant compression, validation-anchor pruning guarded by a `4%` recall-error circuit breaker (`pruning_max_error_increase = 0.04`) with automatic rollback, and deterministic `unlearn_tag` cascade deletion across episodic traces, CA3 links, mixed/semantic nodes, procedural policies, working memory, and WAL checkpoints.
* **Observatory UI with Interactive Claude & GitHub Setup Generator:**
  * React/TypeScript Observatory (`src/`) covering *Cognitive Overview*, *Retrieval & Source Audit*, *Consolidation & Pruning*, *Connected AI Agents (MCP)*, *Trace Simulator*, and an interactive *Claude Desktop / Claude Code / GitHub Setup Generator* (`v2.1.0`).

---

## Architecture Overview

```text
  MCP Clients (Claude Desktop / Code / Hermes)       REST Clients / Observatory UI (Vite + React)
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
    (3-5 n-gram + FlyHash)            • HippocampalMemorySystem (DG + CA3) • Consistent read pool
  • Context  [6144..8192, k=16]       • NeocorticalSemanticMemory          • Audit log & conflicts
                                      • BasalGangliaProceduralMemory
                                               │
                                               ▼
                     BackgroundSleepScheduler (Interleaved Replay, Compression,
                               4%-Guarded Pruning & Cascade Unlearning)
```

---

## Project Structure

```text
.
├── synapse_cls/                         # Modular installable Python package (v0.1.0, Python >=3.12)
│   ├── pyproject.toml                   # Package metadata, dependencies & optional [dev,api,mcp] extras
│   ├── synapse_cls/
│   │   ├── __init__.py                  # Public exports (SynapseEngine, SynapseConfig, models)
│   │   ├── config.py                    # Immutable Pydantic SynapseConfig (SDR, CA3, WAL, pruning)
│   │   ├── models.py                    # TrustBucket, ConfidenceVerdict, SemanticTriple, SHA-256 hashing
│   │   ├── core/
│   │   │   ├── sdr.py                   # FeatureVectorizer, FlyHash projection, SDREncoder, pack/unpack bits
│   │   │   ├── index.py                 # Sub-millisecond RAM InvertedSDRIndex with subspace weights
│   │   │   ├── storage.py               # SQLiteWALManager, savepoint WriteTransactionContext, audit log
│   │   │   ├── working_memory.py        # Capacity- and TTL-bounded active WorkingMemoryBuffer
│   │   │   ├── hippocampus.py           # DG pattern separation & CA3 attractor pattern completion
│   │   │   ├── semantic.py              # NeocorticalSemanticMemory (concept prototypes & relation graph)
│   │   │   ├── procedural.py            # BasalGangliaProceduralMemory (TD updates & routine merging)
│   │   │   └── engine.py                # SynapseEngine pipeline, BackgroundSleepScheduler, unlearning
│   │   ├── api/app.py                   # FastAPI application factory (create_app)
│   │   └── mcp/server.py                # Transport-agnostic MCP tools & FastMCP server factory
│   └── tests/                           # 8 pytest suites covering WAL, SDR, index, WM, CLS, API & MCP
├── synapse_cls.zip                      # Packaged archive of the modular synapse_cls/ distribution
├── src/                                 # React + TypeScript Observatory UI (Vite, v2.1.0)
│   ├── components/                      # Overview, RetrievalAudit, ConsolidationPruning, Agents, Simulator, Setup
│   └── engine/                          # Client simulation & interactive Claude/GitHub setup generator
├── synapse_cls.py                       # Standalone v2.1 core script & built-in smoke tests
├── synapse_server.py                    # Standalone persistent FastMCP + FastAPI runtime host
├── semantic_flyhash.py                  # Standalone FlyHash semantic projection module
├── inverted_index.py                    # Standalone RAM inverted SDR index module
├── sqlite_store.py                      # Standalone SQLite WAL persistence adapter
├── tests/                               # Root pytest suites (core, scaling/WAL, API)
├── .github/workflows/ci.yml             # CI for Python checks/pytest + Node/Vite build & tsx unit tests
├── requirements.txt / requirements-dev.txt
├── pytest.ini
├── package.json
└── LICENSE                              # MIT License (Project-FJP)
```

---

## Quickstart

### 1. Modular `synapse_cls` Package (Recommended, Python 3.12+)

```bash
cd synapse_cls
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev,api,mcp]" httpx
pytest -v
```

### 2. Programmatic Engine, FastAPI & MCP Usage

```python
from synapse_cls import SynapseConfig, SynapseEngine, SemanticTriple
from synapse_cls.api.app import create_app
from synapse_cls.mcp.server import create_mcp_server

engine = SynapseEngine(db_path="synapse_memory.db", config=SynapseConfig())
engine.initialize(hydrate=True)

# Encode an episode with structured triples
engine.encode_episode(
    agent_id="hermes",
    text="Auth service runs on port 9443",
    symbols=["service:auth-service", "port:9443"],
    triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9443")],
    tags=["infra:prod"],
)

# Retrieve & verify confidence
recall = engine.retrieve_and_reconstruct(query_text="Which port does Auth-Service use?")
print(recall.verdict, recall.semantic_triples)

# Expose as FastAPI or FastMCP
api_app = create_app(engine)
mcp_server = create_mcp_server(engine)
```

### 3. Observatory Frontend (Vite + React)

```bash
npm install
npm run dev      # Starts Observatory UI on http://localhost:3000
npm run lint     # TypeScript typecheck (tsc --noEmit)
npm run build    # Production bundle
```

Run the frontend unit tests:

```bash
npx --yes tsx --test src/engine/synapseEngine.test.ts src/engine/setupGenerator.test.ts
```

### 4. Standalone Runtime & Claude MCP Integration (`v2.1.0`)

For the root standalone runtime (`synapse_cls.py` + `synapse_server.py`), install root dependencies and verify smoke tests:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 synapse_cls.py
python3 synapse_server.py --mode api
```

To connect **Claude Desktop** or **Claude Code**, open the **Setup Generator** inside the Observatory UI or add `synapse_server.py --mode mcp` to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "synapse-cls": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["/absolute/path/to/synapse_server.py", "--mode", "mcp"]
    }
  }
}
```

---

## REST API & MCP Reference (`synapse_cls`)

### FastAPI Endpoints (`synapse_cls.api.app.create_app`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns index count, working memory slots, CA3 episodes/pairs, semantic nodes, and policies |
| `POST` | `/remember` | Encodes an episode (`text`, `symbols`, `triples`, `context`, `tags`) under agent trust governance |
| `POST` | `/recall` | Retrieves & reconstructs memories with `ConfidenceVerdict` and provenance chain |
| `POST` | `/reconsolidate` | Labilizes and updates an episode and resolves linked conflicts (trust-gated) |
| `POST` | `/unlearn` | Deterministic cascade deletion by `tag` with optional WAL checkpoint |
| `POST` | `/sleep` | Triggers interleaved offline replay consolidation |
| `POST` | `/prune` | Executes compression / retention pruning guarded by the 4% error circuit breaker |
| `GET` | `/conflicts` | Lists tracked `ConflictLink` records (filterable by resolution state) |
| `GET` | `/audit` | Queries the persistent SHA-256 / governance audit log |
| `GET` | `/policies/procedural` | Lists distilled `BasalGangliaProceduralMemory` policies |
| `GET` / `PUT` | `/agents/{agent_id}/policy` | Reads or updates per-agent governance permissions, trust ceiling, quarantine, and rate limits |

### MCP Tools (`synapse_cls.mcp.server`)

* `remember`: Encode text, symbols, triples, tags, and spatio-temporal context into episodic memory.
* `recall`: Perform sparse cue-driven pattern completion and return provenance + confidence verdict.
* `reconsolidate`: Update an existing target episode with new triples/symbols and resolve conflicts.
* `unlearn_tag`: Execute deterministic cascade deletion across all memory layers for a tag.

---

## Testing & CI

The repository includes a GitHub Actions workflow (`.github/workflows/ci.yml`) covering:
* **Python Checks & Tests:** `py_compile`, `ruff`, `python synapse_cls.py`, `unittest test_v3_flyhash.py`, and `pytest`
* **Modular Package Suite:** 8 test suites in `synapse_cls/tests/` (`pytest -v` inside `synapse_cls/`)
* **Frontend Checks:** `npm run lint` (`tsc --noEmit`), `tsx --test` engine/setup generator tests, and `npm run build`

---

## License & Attribution

This project is open source under the **MIT License** — see the [LICENSE](LICENSE) file for details.

Contributions, forks, and improvements are welcome! If you use, modify, or build upon **SYNAPSE-CLS**, please credit **Project-FJP**.
