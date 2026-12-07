from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import pickle
import sqlite3
import threading
from typing import Any

from synapse_cls import (
    SDR,
    TOTAL_DIM,
    BasalGangliaProceduralMemory,
    ConfidenceLevel,
    EpisodicTrace,
    HippocampalIndexEntry,
    HippocampalMemorySystem,
    MemoryMetadata,
    NeocorticalSemanticMemory,
    ProceduralPolicy,
    SemanticConceptNode,
    SemanticEdge,
    SemanticTriple,
    SourceTrustTier,
    SpatioTemporalContextManager,
    SymbolCodebook,
    TrustBuckets,
    WorkingMemoryBuffer,
    WorkingMemorySlot,
)


def _sdr_to_json(sdr: SDR) -> str:
    return json.dumps(
        {
            "d": sdr.dim,
            "i": sorted(sdr.indices),
            "w": {str(k): v for k, v in sdr.weights.items()},
        }
    )


def _json_to_sdr(raw: str) -> SDR:
    obj = json.loads(raw)
    dim = int(obj.get("d", TOTAL_DIM))
    indices = frozenset(int(x) for x in obj.get("i", []))
    raw_w = obj.get("w") or {}
    weights = {int(k): float(v) for k, v in raw_w.items()} if isinstance(raw_w, dict) else {}
    return SDR(indices=indices, dim=dim, weights=weights)


def _meta_to_json(m: MemoryMetadata) -> str:
    return json.dumps(
        {
            "tags": sorted(m.tags),
            "source_trust_tier": m.source_trust_tier.value,
            "salience": m.salience,
            "created_at_ms": m.created_at_ms,
            "last_accessed_ms": m.last_accessed_ms,
            "access_count": m.access_count,
            "conflict_links": list(m.conflict_links),
            "protection_flag": m.protection_flag,
            "labilized": m.labilized,
        }
    )


def _json_to_meta(raw: str) -> MemoryMetadata:
    d = json.loads(raw)
    return MemoryMetadata(
        tags=set(d.get("tags", [])),
        source_trust_tier=SourceTrustTier(d.get("source_trust_tier", SourceTrustTier.TRUSTED_INTERNAL.value)),
        salience=float(d.get("salience", 0.5)),
        created_at_ms=int(d.get("created_at_ms", 0)),
        last_accessed_ms=int(d.get("last_accessed_ms", 0)),
        access_count=int(d.get("access_count", 1)),
        conflict_links=list(d.get("conflict_links", [])),
        protection_flag=bool(d.get("protection_flag", False)),
        labilized=bool(d.get("labilized", False)),
    )


def _triples_to_json(triples: list[SemanticTriple]) -> str:
    return json.dumps([asdict(t) for t in triples])


def _json_to_triples(raw: str) -> list[SemanticTriple]:
    items = json.loads(raw)
    return [
        SemanticTriple(
            subject=str(t["subject"]),
            predicate=str(t["predicate"]),
            object=str(t["object"]),
            source_trace_id=t.get("source_trace_id"),
            confidence=float(t.get("confidence", 1.0)),
        )
        for t in items
    ]


class SQLiteMemoryStore:
    """
    Transaktionssichere SQLite-WAL-Persistenz für SYNAPSE-CLS.
    Speichert Episoden, Hippocampus-Indizes, CA3-Gewichte, Neokortex, Policies,
    Agenten-Governance und Audit-Logs inkrementell.
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_pragmas_and_schema()

    def _init_pragmas_and_schema(self) -> None:
        with self._lock:
            cur = self.conn.cursor()
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute("PRAGMA foreign_keys = ON;")
            cur.execute("PRAGMA busy_timeout = 5000;")

            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodic_traces (
                    trace_id TEXT PRIMARY KEY,
                    created_at_ms INTEGER NOT NULL,
                    dg_sdr_json TEXT NOT NULL,
                    bound_composite_sdr_json TEXT NOT NULL,
                    triples_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    raw_summary_ref TEXT,
                    raw_text TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_traces_created ON episodic_traces(created_at_ms DESC);

                CREATE TABLE IF NOT EXISTS hippocampal_indices (
                    index_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL REFERENCES episodic_traces(trace_id) ON DELETE CASCADE,
                    ca3_attractor_sdr_json TEXT NOT NULL,
                    context_sdr_json TEXT NOT NULL,
                    prev_sequence_index_id TEXT,
                    next_sequence_index_id TEXT,
                    consolidated INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ca3_weights (
                    u INTEGER NOT NULL,
                    v INTEGER NOT NULL,
                    weight REAL NOT NULL,
                    refcount INTEGER NOT NULL,
                    PRIMARY KEY (u, v)
                );

                CREATE TABLE IF NOT EXISTS semantic_nodes (
                    node_id TEXT PRIMARY KEY,
                    prototype_sdr_json TEXT NOT NULL,
                    canonical_triples_json TEXT NOT NULL,
                    supporting_trace_ids_json TEXT NOT NULL,
                    trust_buckets_json TEXT NOT NULL,
                    activation_threshold REAL NOT NULL,
                    validation_samples_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS semantic_edges (
                    edge_idx INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_node_id TEXT NOT NULL REFERENCES semantic_nodes(node_id) ON DELETE CASCADE,
                    target_node_id TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    weight REAL NOT NULL,
                    supporting_trace_ids_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS procedural_policies (
                    policy_id TEXT PRIMARY KEY,
                    trigger_tags_json TEXT NOT NULL,
                    trigger_cues_json TEXT NOT NULL,
                    action_sequence_json TEXT NOT NULL,
                    expected_reward REAL NOT NULL,
                    supporting_trace_ids_json TEXT NOT NULL,
                    usage_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_policies (
                    agent_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    model_label TEXT NOT NULL,
                    icon_key TEXT NOT NULL,
                    source_trust_tier REAL NOT NULL,
                    permissions TEXT NOT NULL,
                    wm_quota_used INTEGER NOT NULL,
                    wm_quota_max INTEGER NOT NULL,
                    quarantined INTEGER NOT NULL,
                    online INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS codebook_entries (
                    role TEXT NOT NULL,
                    value TEXT NOT NULL,
                    sdr_json TEXT NOT NULL,
                    PRIMARY KEY (role, value)
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ms INTEGER NOT NULL,
                    agent_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    trace_id TEXT,
                    audit_status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kv_meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );
                """
            )
            self.conn.commit()

    def has_data(self) -> bool:
        with self._lock:
            row = self.conn.execute("SELECT 1 FROM kv_meta LIMIT 1").fetchone()
            if row is not None:
                return True
            row2 = self.conn.execute("SELECT 1 FROM episodic_traces LIMIT 1").fetchone()
            if row2 is not None:
                return True
            row3 = self.conn.execute("SELECT 1 FROM agent_policies LIMIT 1").fetchone()
            return row3 is not None

    def save_codebook_entries(self, codebook: SymbolCodebook) -> None:
        rows = [
            (role, val, _sdr_to_json(sdr))
            for (role, val), sdr in codebook.registry.items()
        ]
        with self._lock, self.conn:
            self.conn.executemany(
                "INSERT OR IGNORE INTO codebook_entries (role, value, sdr_json) VALUES (?, ?, ?)",
                rows,
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value_json) VALUES (?, ?)",
                ("codebook_bits_per_symbol", json.dumps(codebook.bits_per_symbol)),
            )

    def save_episode_tx(
        self,
        trace: EpisodicTrace,
        index_entry: HippocampalIndexEntry,
        hms: HippocampalMemorySystem,
        ctx_mgr: SpatioTemporalContextManager,
        codebook: SymbolCodebook,
        *,
        raw_text: str | None = None,
        wm: WorkingMemoryBuffer | None = None,
    ) -> None:
        """Schreibt genau eine neue Episode + Index + betroffene CA3-Gewichte atomar."""
        with self._lock, self.conn:
            self.conn.execute(
                """
                INSERT OR REPLACE INTO episodic_traces
                (trace_id, created_at_ms, dg_sdr_json, bound_composite_sdr_json, triples_json, metadata_json, raw_summary_ref, raw_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.metadata.created_at_ms,
                    _sdr_to_json(trace.dg_sdr),
                    _sdr_to_json(trace.bound_composite_sdr),
                    _triples_to_json(trace.semantic_triples),
                    _meta_to_json(trace.metadata),
                    trace.raw_summary_ref,
                    raw_text,
                ),
            )
            # Bestehende Konflikt-Links aktualisierter Partner-Traces sichern
            for cid in trace.metadata.conflict_links:
                partner = hms.traces.get(cid)
                if partner is not None:
                    self.conn.execute(
                        "UPDATE episodic_traces SET metadata_json = ? WHERE trace_id = ?",
                        (_meta_to_json(partner.metadata), cid),
                    )

            self.conn.execute(
                """
                INSERT OR REPLACE INTO hippocampal_indices
                (index_id, trace_id, ca3_attractor_sdr_json, context_sdr_json, prev_sequence_index_id, next_sequence_index_id, consolidated)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    index_entry.index_id,
                    index_entry.trace_id,
                    _sdr_to_json(index_entry.ca3_attractor_sdr),
                    _sdr_to_json(index_entry.context_sdr),
                    index_entry.prev_sequence_index_id,
                    index_entry.next_sequence_index_id,
                    int(index_entry.consolidated),
                ),
            )
            if index_entry.prev_sequence_index_id:
                self.conn.execute(
                    "UPDATE hippocampal_indices SET next_sequence_index_id = ? WHERE index_id = ?",
                    (index_entry.index_id, index_entry.prev_sequence_index_id),
                )

            bits = sorted(index_entry.ca3_attractor_sdr.indices)
            ca3_rows: list[tuple[int, int, float, int]] = []
            for i_idx, u in enumerate(bits):
                row_w = hms.ca3_weights.get(u, {})
                for v in bits[i_idx + 1 :]:
                    if v in row_w:
                        ca3_rows.append(
                            (u, v, float(row_w[v]), int(hms.ca3_pair_refcount.get((u, v), 1)))
                        )
            if ca3_rows:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO ca3_weights (u, v, weight, refcount) VALUES (?, ?, ?, ?)",
                    ca3_rows,
                )

            self._write_meta_unlocked(hms, ctx_mgr, codebook, wm=wm)

    def update_trace_tx(
        self,
        trace: EpisodicTrace,
        hms: HippocampalMemorySystem,
        nsm: NeocorticalSemanticMemory,
        codebook: SymbolCodebook,
    ) -> None:
        """Persistiert Rekonsolidierungs-Updates atomar."""
        with self._lock, self.conn:
            self.conn.execute(
                """
                UPDATE episodic_traces
                SET bound_composite_sdr_json = ?, triples_json = ?, metadata_json = ?
                WHERE trace_id = ?
                """,
                (
                    _sdr_to_json(trace.bound_composite_sdr),
                    _triples_to_json(trace.semantic_triples),
                    _meta_to_json(trace.metadata),
                    trace.trace_id,
                ),
            )
            idx_entry = hms.index_entries.get(f"idx_{trace.trace_id}")
            if idx_entry is not None:
                self.conn.execute(
                    "UPDATE hippocampal_indices SET ca3_attractor_sdr_json = ? WHERE index_id = ?",
                    (_sdr_to_json(idx_entry.ca3_attractor_sdr), idx_entry.index_id),
                )
            self._sync_ca3_table_unlocked(hms)
            self._sync_nsm_unlocked(nsm)
            cb_rows = [(r, v, _sdr_to_json(s)) for (r, v), s in codebook.registry.items()]
            self.conn.executemany(
                "INSERT OR IGNORE INTO codebook_entries (role, value, sdr_json) VALUES (?, ?, ?)",
                cb_rows,
            )

    def sync_semantic_and_policies_tx(
        self,
        nsm: NeocorticalSemanticMemory,
        bgpm: BasalGangliaProceduralMemory,
        hms: HippocampalMemorySystem,
        *,
        ctx_mgr: SpatioTemporalContextManager | None = None,
        codebook: SymbolCodebook | None = None,
        wm: WorkingMemoryBuffer | None = None,
    ) -> None:
        """Synchronisiert nach Konsolidierung/Pruning den aktuellen Kortex-, Policy- & Episoden-Stand atomar."""
        with self._lock, self.conn:
            self._sync_nsm_unlocked(nsm)

            self.conn.execute("DELETE FROM procedural_policies")
            for pol in bgpm.policies.values():
                self.conn.execute(
                    """
                    INSERT INTO procedural_policies
                    (policy_id, trigger_tags_json, trigger_cues_json, action_sequence_json, expected_reward, supporting_trace_ids_json, usage_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pol.policy_id,
                        json.dumps(sorted(pol.trigger_tags)),
                        json.dumps([list(c) for c in pol.trigger_cues]),
                        json.dumps(list(pol.action_sequence)),
                        float(pol.expected_reward),
                        json.dumps(sorted(pol.supporting_trace_ids)),
                        int(pol.usage_count),
                    ),
                )

            # Aktive Traces, Indizes & CA3-Gewichte abgleichen (Kompression / Pruning)
            active_ids = set(hms.traces.keys())
            existing_db_ids = {
                r[0] for r in self.conn.execute("SELECT trace_id FROM episodic_traces")
            }
            for stale_id in existing_db_ids - active_ids:
                self.conn.execute("DELETE FROM episodic_traces WHERE trace_id = ?", (stale_id,))

            for tid, tr in hms.traces.items():
                self.conn.execute(
                    "UPDATE episodic_traces SET raw_summary_ref = ?, metadata_json = ? WHERE trace_id = ?",
                    (tr.raw_summary_ref, _meta_to_json(tr.metadata), tid),
                )
            for idx_id, entry in hms.index_entries.items():
                self.conn.execute(
                    """
                    UPDATE hippocampal_indices
                    SET consolidated = ?, prev_sequence_index_id = ?, next_sequence_index_id = ?
                    WHERE index_id = ?
                    """,
                    (
                        int(entry.consolidated),
                        entry.prev_sequence_index_id,
                        entry.next_sequence_index_id,
                        idx_id,
                    ),
                )

            self._sync_ca3_table_unlocked(hms)
            self._write_meta_unlocked(hms, ctx_mgr, codebook, wm=wm)

    def _sync_nsm_unlocked(self, nsm: NeocorticalSemanticMemory) -> None:
        self.conn.execute("DELETE FROM semantic_edges")
        self.conn.execute("DELETE FROM semantic_nodes")
        for node in nsm.nodes.values():
            tb = {
                "trusted_trace_ids": sorted(node.trust_buckets.trusted_trace_ids),
                "unverified_trace_ids": sorted(node.trust_buckets.unverified_trace_ids),
            }
            val_samples = [
                {"sdr": json.loads(_sdr_to_json(s)), "node_id": nid}
                for s, nid in node.validation_samples
            ]
            self.conn.execute(
                """
                INSERT INTO semantic_nodes
                (node_id, prototype_sdr_json, canonical_triples_json, supporting_trace_ids_json, trust_buckets_json, activation_threshold, validation_samples_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node.node_id,
                    _sdr_to_json(node.prototype_sdr),
                    _triples_to_json(node.canonical_triples),
                    json.dumps(sorted(node.supporting_trace_ids)),
                    json.dumps(tb),
                    float(node.activation_threshold),
                    json.dumps(val_samples),
                ),
            )
        for edge in nsm.edges:
            if edge.source_node_id not in nsm.nodes:
                continue
            self.conn.execute(
                """
                INSERT INTO semantic_edges
                (source_node_id, target_node_id, relation, weight, supporting_trace_ids_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    edge.source_node_id,
                    edge.target_node_id,
                    edge.relation,
                    float(edge.weight),
                    json.dumps(sorted(edge.supporting_trace_ids)),
                ),
            )

    def _sync_ca3_table_unlocked(self, hms: HippocampalMemorySystem) -> None:
        self.conn.execute("DELETE FROM ca3_weights")
        rows: list[tuple[int, int, float, int]] = []
        for (u, v), cnt in hms.ca3_pair_refcount.items():
            w = hms.ca3_weights.get(u, {}).get(v, 1.0)
            rows.append((u, v, float(w), int(cnt)))
        if rows:
            self.conn.executemany(
                "INSERT INTO ca3_weights (u, v, weight, refcount) VALUES (?, ?, ?, ?)",
                rows,
            )

    def _write_meta_unlocked(
        self,
        hms: HippocampalMemorySystem,
        ctx_mgr: SpatioTemporalContextManager | None,
        codebook: SymbolCodebook | None,
        *,
        wm: WorkingMemoryBuffer | None = None,
    ) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO kv_meta (key, value_json) VALUES (?, ?)",
            ("hms_trace_seq", json.dumps(hms._trace_seq)),
        )
        if ctx_mgr is not None:
            self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value_json) VALUES (?, ?)",
                (
                    "ctx_mgr",
                    json.dumps(
                        {
                            "epoch_counter": ctx_mgr.epoch_counter,
                            "last_index_id": ctx_mgr.last_index_id,
                        }
                    ),
                ),
            )
        if codebook is not None:
            cb_rows = [(r, v, _sdr_to_json(s)) for (r, v), s in codebook.registry.items()]
            self.conn.executemany(
                "INSERT OR IGNORE INTO codebook_entries (role, value, sdr_json) VALUES (?, ?, ?)",
                cb_rows,
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value_json) VALUES (?, ?)",
                ("codebook_bits_per_symbol", json.dumps(codebook.bits_per_symbol)),
            )
        if wm is not None:
            wm_data = [
                {
                    "trace_id": s.trace_id,
                    "summary": s.summary,
                    "confidence": s.confidence.value,
                    "salience": s.salience,
                    "timestamp_ms": s.timestamp_ms,
                }
                for s in wm.slots
            ]
            self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value_json) VALUES (?, ?)",
                ("wm_slots", json.dumps(wm_data)),
            )

    def save_agents_tx(self, agents: list[dict[str, Any]]) -> None:
        with self._lock, self.conn:
            for ag in agents:
                self._upsert_agent_unlocked(ag)

    def upsert_agent_tx(self, ag: dict[str, Any]) -> None:
        with self._lock, self.conn:
            self._upsert_agent_unlocked(ag)

    def _upsert_agent_unlocked(self, ag: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO agent_policies
            (agent_id, name, model_label, icon_key, source_trust_tier, permissions, wm_quota_used, wm_quota_max, quarantined, online)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(ag["id"]),
                str(ag.get("name", ag["id"])),
                str(ag.get("model_label", "MCP Client")),
                str(ag.get("icon_key", "bot")),
                float(ag.get("source_trust_tier", 0.8)),
                str(ag.get("permissions", "READ + WRITE")),
                int(ag.get("wm_quota_used", 0)),
                int(ag.get("wm_quota_max", 16)),
                int(bool(ag.get("quarantined", False))),
                int(bool(ag.get("online", True))),
            ),
        )

    def append_audit_event(
        self,
        timestamp_ms: int,
        agent_id: str,
        operation: str,
        trace_id: str | None,
        audit_status: str,
    ) -> None:
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT INTO audit_log (timestamp_ms, agent_id, operation, trace_id, audit_status) VALUES (?, ?, ?, ?, ?)",
                (timestamp_ms, agent_id, operation, trace_id, audit_status),
            )
            self.conn.execute(
                "DELETE FROM audit_log WHERE id NOT IN (SELECT id FROM audit_log ORDER BY id DESC LIMIT 500)"
            )

    def recent_audit_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT timestamp_ms, agent_id, operation, trace_id, audit_status FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def load_runtime_state(self) -> dict[str, Any]:
        """Lädt den gesamten Zustand transaktionskonsistent aus SQLite und baut RAM-Indizes auf."""
        with self._lock:
            meta: dict[str, Any] = {}
            for row in self.conn.execute("SELECT key, value_json FROM kv_meta"):
                meta[row["key"]] = json.loads(row["value_json"])

            codebook = SymbolCodebook(bits_per_symbol=int(meta.get("codebook_bits_per_symbol", 8)))
            for row in self.conn.execute("SELECT role, value, sdr_json FROM codebook_entries"):
                codebook.registry[(row["role"], row["value"])] = _json_to_sdr(row["sdr_json"])

            hms = HippocampalMemorySystem()
            hms._trace_seq = int(meta.get("hms_trace_seq", 0))
            trace_triples: dict[str, list[tuple[str, str, str]]] = {}
            trace_texts: dict[str, str] = {}

            for row in self.conn.execute("SELECT * FROM episodic_traces ORDER BY created_at_ms ASC"):
                tid = row["trace_id"]
                triples = _json_to_triples(row["triples_json"])
                tr = EpisodicTrace(
                    trace_id=tid,
                    dg_sdr=_json_to_sdr(row["dg_sdr_json"]),
                    bound_composite_sdr=_json_to_sdr(row["bound_composite_sdr_json"]),
                    semantic_triples=triples,
                    metadata=_json_to_meta(row["metadata_json"]),
                    raw_summary_ref=row["raw_summary_ref"],
                )
                hms.traces[tid] = tr
                trace_triples[tid] = [(t.subject, t.predicate, t.object) for t in triples]
                if row["raw_text"]:
                    trace_texts[tid] = row["raw_text"]

            for row in self.conn.execute("SELECT * FROM hippocampal_indices"):
                entry = HippocampalIndexEntry(
                    index_id=row["index_id"],
                    trace_id=row["trace_id"],
                    ca3_attractor_sdr=_json_to_sdr(row["ca3_attractor_sdr_json"]),
                    context_sdr=_json_to_sdr(row["context_sdr_json"]),
                    prev_sequence_index_id=row["prev_sequence_index_id"],
                    next_sequence_index_id=row["next_sequence_index_id"],
                    consolidated=bool(row["consolidated"]),
                )
                hms.index_entries[entry.index_id] = entry

            for row in self.conn.execute("SELECT u, v, weight, refcount FROM ca3_weights"):
                u, v, w, cnt = int(row["u"]), int(row["v"]), float(row["weight"]), int(row["refcount"])
                hms.ca3_pair_refcount[(u, v)] = cnt
                hms.ca3_weights.setdefault(u, {})[v] = w
                hms.ca3_weights.setdefault(v, {})[u] = w

            hms.rebuild_indexes()

            nsm = NeocorticalSemanticMemory()
            for row in self.conn.execute("SELECT * FROM semantic_nodes"):
                tb_raw = json.loads(row["trust_buckets_json"])
                val_raw = json.loads(row["validation_samples_json"])
                node = SemanticConceptNode(
                    node_id=row["node_id"],
                    prototype_sdr=_json_to_sdr(row["prototype_sdr_json"]),
                    canonical_triples=_json_to_triples(row["canonical_triples_json"]),
                    supporting_trace_ids=set(json.loads(row["supporting_trace_ids_json"])),
                    trust_buckets=TrustBuckets(
                        trusted_trace_ids=set(tb_raw.get("trusted_trace_ids", [])),
                        unverified_trace_ids=set(tb_raw.get("unverified_trace_ids", [])),
                    ),
                    activation_threshold=float(row["activation_threshold"]),
                    validation_samples=[
                        (_json_to_sdr(json.dumps(vs["sdr"])), str(vs["node_id"]))
                        for vs in val_raw
                    ],
                )
                nsm.nodes[node.node_id] = node

            for row in self.conn.execute("SELECT * FROM semantic_edges ORDER BY edge_idx ASC"):
                nsm.edges.append(
                    SemanticEdge(
                        source_node_id=row["source_node_id"],
                        target_node_id=row["target_node_id"],
                        relation=row["relation"],
                        weight=float(row["weight"]),
                        supporting_trace_ids=set(json.loads(row["supporting_trace_ids_json"])),
                    )
                )
            nsm.rebuild_indexes()

            bgpm = BasalGangliaProceduralMemory()
            for row in self.conn.execute("SELECT * FROM procedural_policies"):
                pol = ProceduralPolicy(
                    policy_id=row["policy_id"],
                    trigger_tags=set(json.loads(row["trigger_tags_json"])),
                    trigger_cues=[(str(a), str(b)) for a, b in json.loads(row["trigger_cues_json"])],
                    action_sequence=list(json.loads(row["action_sequence_json"])),
                    expected_reward=float(row["expected_reward"]),
                    supporting_trace_ids=set(json.loads(row["supporting_trace_ids_json"])),
                    usage_count=int(row["usage_count"]),
                )
                bgpm.policies[pol.policy_id] = pol

            ctx_mgr = SpatioTemporalContextManager()
            ctx_raw = meta.get("ctx_mgr")
            if isinstance(ctx_raw, dict):
                ctx_mgr.epoch_counter = int(ctx_raw.get("epoch_counter", 1))
                ctx_mgr.last_index_id = ctx_raw.get("last_index_id")

            wm = WorkingMemoryBuffer()
            for s in meta.get("wm_slots", []):
                wm.slots.append(
                    WorkingMemorySlot(
                        trace_id=str(s["trace_id"]),
                        summary=str(s.get("summary", "")),
                        confidence=ConfidenceLevel(s["confidence"]),
                        salience=float(s["salience"]),
                        timestamp_ms=int(s["timestamp_ms"]),
                    )
                )

            agents: list[dict[str, Any]] = []
            for row in self.conn.execute("SELECT * FROM agent_policies"):
                agents.append(
                    {
                        "id": row["agent_id"],
                        "name": row["name"],
                        "model_label": row["model_label"],
                        "icon_key": row["icon_key"],
                        "source_trust_tier": float(row["source_trust_tier"]),
                        "permissions": row["permissions"],
                        "wm_quota_used": int(row["wm_quota_used"]),
                        "wm_quota_max": int(row["wm_quota_max"]),
                        "quarantined": bool(row["quarantined"]),
                        "online": bool(row["online"]),
                    }
                )

            return {
                "codebook": codebook,
                "hms": hms,
                "nsm": nsm,
                "bgpm": bgpm,
                "wm": wm,
                "ctx_mgr": ctx_mgr,
                "trace_triples": trace_triples,
                "trace_texts": trace_texts,
                "agents": agents,
            }

    def migrate_from_pickle(self, pickle_path: Path) -> bool:
        """Einmalige Migration eines bestehenden synapse_state.pkl-Snapshots nach SQLite-WAL."""
        pickle_path = Path(pickle_path)
        if self.has_data() or not pickle_path.exists():
            return False

        with pickle_path.open("rb") as f:
            envelope = pickle.load(f)
        if not isinstance(envelope, dict) or "payload" not in envelope:
            return False

        p = envelope["payload"]
        hms: HippocampalMemorySystem = p["hms"]
        nsm: NeocorticalSemanticMemory = p["nsm"]
        bgpm: BasalGangliaProceduralMemory = p["bgpm"]
        wm: WorkingMemoryBuffer = p["wm"]
        ctx_mgr: SpatioTemporalContextManager = p["ctx_mgr"]
        codebook: SymbolCodebook = p["codebook"]
        trace_texts: dict[str, str] = p.get("trace_texts", {})
        agents: list[dict[str, Any]] = p.get("agents", [])

        with self._lock, self.conn:
            for tid, tr in hms.traces.items():
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO episodic_traces
                    (trace_id, created_at_ms, dg_sdr_json, bound_composite_sdr_json, triples_json, metadata_json, raw_summary_ref, raw_text)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        tid,
                        tr.metadata.created_at_ms,
                        _sdr_to_json(tr.dg_sdr),
                        _sdr_to_json(tr.bound_composite_sdr),
                        _triples_to_json(tr.semantic_triples),
                        _meta_to_json(tr.metadata),
                        tr.raw_summary_ref,
                        trace_texts.get(tid),
                    ),
                )
            for idx_id, entry in hms.index_entries.items():
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO hippocampal_indices
                    (index_id, trace_id, ca3_attractor_sdr_json, context_sdr_json, prev_sequence_index_id, next_sequence_index_id, consolidated)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        idx_id,
                        entry.trace_id,
                        _sdr_to_json(entry.ca3_attractor_sdr),
                        _sdr_to_json(entry.context_sdr),
                        entry.prev_sequence_index_id,
                        entry.next_sequence_index_id,
                        int(entry.consolidated),
                    ),
                )
            self._sync_ca3_table_unlocked(hms)
            self._sync_nsm_unlocked(nsm)
            for pol in bgpm.policies.values():
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO procedural_policies
                    (policy_id, trigger_tags_json, trigger_cues_json, action_sequence_json, expected_reward, supporting_trace_ids_json, usage_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pol.policy_id,
                        json.dumps(sorted(pol.trigger_tags)),
                        json.dumps([list(c) for c in pol.trigger_cues]),
                        json.dumps(list(pol.action_sequence)),
                        float(pol.expected_reward),
                        json.dumps(sorted(pol.supporting_trace_ids)),
                        int(pol.usage_count),
                    ),
                )
            for ag in agents:
                self._upsert_agent_unlocked(ag)
            self._write_meta_unlocked(hms, ctx_mgr, codebook, wm=wm)
            self.conn.execute(
                "INSERT OR REPLACE INTO kv_meta (key, value_json) VALUES (?, ?)",
                ("migrated_from_pickle", json.dumps(str(pickle_path))),
            )
        return True

    def close(self) -> None:
        with self._lock:
            self.conn.close()
