# SYNAPSE-CLS

**Sparse Yielding Neuromorphic-Adaptive Predictive Semantic-Episodic Complementary Learning System**

SYNAPSE-CLS is a bio-inspired, model-agnostic long-term memory and continual-learning architecture for AI agents. Instead of relying on static vector databases or naive RAG pipelines, it models key algorithmic principles of biological memory—**Complementary Learning Systems (CLS)**, **Sparse Distributed Representations (SDRs)**, **neuromodulated plasticity**, **source monitoring**, and **safe synaptic pruning**—to enable continual adaptation without catastrophic forgetting or silent hallucinations.

> **Engineering Stance:** SYNAPSE-CLS uses neuroscience as an algorithmic inspiration, not as a 1:1 biophysical simulation. It does not aim for consciousness; it is built for **adaptability, robustness, auditability, and energy-efficient sparse computation**.

---

## Key Capabilities

* **Dual-Memory Architecture (CLS):**
  * **Fast Episodic Buffer (`HippocampalMemorySystem`):** One-shot encoding with Dentate Gyrus pattern separation, CA3 attractor pattern completion, and Spatio-Temporal Context (TCM time drift + multi-scale spatial grid codes).
  * **Slow Neocortical & Procedural Stores (`NeocorticalSemanticMemory`, `BasalGangliaProceduralMemory`):** Gradual, interleaved offline "sleep" replay that extracts invariant semantic concepts (`SemanticConceptNode` + `SemanticTriple`) and distills procedural policies without overwriting core knowledge.
* **Identity-Preserving SDRs & Symbolic Bridge:**
  * Unified 8,192-dim sparse space (`6144` content + `2048` context) with `k-WTA` inhibition, paired with a `SymbolCodebook` and `SemanticTriple` layer so consolidated memories remain human- and LLM-readable even after raw payloads are compressed.
* **Source Monitoring & Anti-Misinformation:**
  * Every trace carries `MemoryMetadata` (origin, trust tier, SHA-256 integrity hash, conflict links, and `VerificationStatus`).
  * Retrieval outputs explicit confidence levels (`VERIFIED`, `PROBABLE`, `RECONSTRUCTED_UNCERTAIN`), `reconstructed_gap_ratio`, and full provenance chains—preventing unverified external inputs from poisoning trusted knowledge (`TrustBuckets`).
* **Safe Pruning & Deterministic Machine Unlearning:**
  * Utility-based `RetentionScore` pruning with topological bridge protection, pre-commit validation guards (automatic rollback on recall degradation), and cascade unlearning (`unlearn_tag`) across episodic, semantic, procedural, and working-memory layers.
* **Multi-AI Ready (MCP + REST) & Real-Time Observatory:**
  * Exposes memory tools via **FastMCP** (for Claude Desktop, Cursor, and MCP clients) and **FastAPI** (for ChatGPT Actions / custom agents).
  * Includes a 5-screen dark-mode **Observatory UI** (*Cognitive Overview*, *Retrieval & Source Audit*, *Consolidation & Pruning*, *Connected AI Agents (MCP)*, and *Trace Simulator*) with graceful offline fallback.

---

## Architecture Overview

```text
Perception / LLM / MCP Client
        │
        ▼
SensoryGatingAndEncoder (Predictive Coding + SDR Projection)
        │
        ├──► AmygdalaSalienceEvaluator ──► NeuromodulatoryController (DA / NA / ACh)
        ▼
WorkingMemoryBuffer (Capacity-limited active slots)
        │
        ├──► HippocampalMemorySystem (DG Pattern Separation + CA3 Attractor Index)
        │         │
        │         ▼  (Offline Interleaved Replay & Safe Pruning)
        ├──► NeocorticalSemanticMemory (Concept Graph + Prototypes + Triples)
        ├──► BasalGangliaProceduralMemory (3-Factor RL Policies)
        ▼
RetrievalAndSourceMonitor (Pattern Completion + Confidence & Provenance Audit)
```

---

## Project Structure

```text
.
├── synapse_cls.py      # Core v2.1 memory engine, data structures, and smoke tests
├── synapse_server.py   # Persistent runtime, FastMCP server, and FastAPI REST host
├── src/                # React/TypeScript Observatory UI (Vite)
├── index.html          # Frontend entry point
├── package.json        # Frontend dependencies
├── vite.config.ts      # Vite configuration
├── .env.example        # Environment configuration template
├── requirements.txt    # Python dependencies
└── LICENSE             # MIT License (Project-FJP)
```

---

## Quickstart

### 1. Install Python Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Core Smoke Tests
Verify pattern separation, conflict reconsolidation, misinformation defense, cascade unlearning, and pruning rollback guards:
```bash
python3 synapse_cls.py
```

### 3. Start Backend API & Observatory UI
**Terminal 1 (Python API Server):**
```bash
python3 synapse_server.py --mode api
# or: uvicorn synapse_server:app --host 127.0.0.1 --port 8000
```

**Terminal 2 (Observatory Frontend):**
```bash
npm install
npm run dev
```

### 4. Connect to Claude Desktop / Cursor (MCP)
Add the server to your `claude_desktop_config.json` (pointing `command` to your `.venv` Python binary):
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

## License & Attribution

This project is open source under the **MIT License** — see the [LICENSE](LICENSE) file for details.

Contributions, forks, and improvements are welcome! If you use, modify, or build upon **SYNAPSE-CLS**, please credit **Project-FJP**.
