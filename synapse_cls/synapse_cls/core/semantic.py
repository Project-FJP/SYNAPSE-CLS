from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass

from synapse_cls.config import SynapseConfig
from synapse_cls.core.index import InvertedSDRIndex
from synapse_cls.core.sdr import unpack_bits
from synapse_cls.models import RecordType, SemanticTriple, TrustBucket


def compute_consensus_prototype(
    weighted_sdrs: Sequence[tuple[tuple[int, ...], float]],
    config: SynapseConfig,
) -> tuple[int, ...]:
    """Berechnet einen deterministischen Subraum-normierten Prototyp-SDR aus Stütz-Episoden."""
    if not weighted_sdrs:
        return ()

    bit_scores: dict[int, float] = {}
    for bits, weight in weighted_sdrs:
        w = max(0.01, float(weight))
        for b in bits:
            bit_scores[b] = bit_scores.get(b, 0.0) + w

    sym_items: list[tuple[int, float]] = []
    sem_items: list[tuple[int, float]] = []
    ctx_items: list[tuple[int, float]] = []

    for b, score in bit_scores.items():
        if b < config.semantic_start:
            sym_items.append((b, score))
        elif b < config.context_start:
            sem_items.append((b, score))
        else:
            ctx_items.append((b, score))

    sym_items.sort(key=lambda kv: (-kv[1], kv[0]))
    sem_items.sort(key=lambda kv: (-kv[1], kv[0]))
    ctx_items.sort(key=lambda kv: (-kv[1], kv[0]))

    chosen = [
        *(b for b, _ in sym_items[: config.symbol_k]),
        *(b for b, _ in sem_items[: config.semantic_k]),
        *(b for b, _ in ctx_items[: config.context_k]),
    ]
    chosen.sort()
    return tuple(chosen)


@dataclass(slots=True)
class SemanticNodeRecord:
    node_id: str
    label: str
    prototype_bits: tuple[int, ...]
    canonical_triples: tuple[SemanticTriple, ...]
    trust_bucket: TrustBucket
    support_count: int
    support_episode_ids: tuple[str, ...]
    is_protected: bool
    retention_score: float
    updated_at: int


@dataclass(slots=True)
class SemanticEdgeRecord:
    edge_id: str
    source_node_id: str
    target_node_id: str
    relation_type: str
    weight: float
    trust_bucket: TrustBucket
    support_episode_ids: tuple[str, ...]
    retention_score: float
    is_protected: bool


class NeocorticalSemanticMemory:
    """In-Memory-Repräsentation des neokortikalen Konzept-Graphen & Predictive-Coding-Erwartungsbasis."""

    def __init__(self, config: SynapseConfig | None = None) -> None:
        self.config = config or SynapseConfig()
        self._lock = threading.RLock()
        self._nodes: dict[str, SemanticNodeRecord] = {}
        self._edges: dict[str, SemanticEdgeRecord] = {}

    def hydrate_from_db(
        self,
        conn: sqlite3.Connection,
        index: InvertedSDRIndex | None = None,
    ) -> int:
        node_rows = conn.execute(
            """
            SELECT node_id, label, prototype_sdr_blob, canonical_triples,
                   trust_bucket, support_count, support_episode_ids,
                   is_protected, retention_score, updated_at
            FROM semantic_nodes
            """
        ).fetchall()

        edge_rows = conn.execute(
            """
            SELECT edge_id, source_node_id, target_node_id, relation_type,
                   weight, trust_bucket, support_episode_ids, retention_score, is_protected
            FROM semantic_edges
            """
        ).fetchall()

        loaded_nodes: dict[str, SemanticNodeRecord] = {}
        index_entries: list[tuple[RecordType, str, tuple[int, ...]]] = []

        for row in node_rows:
            bits = tuple(
                int(b) for b in unpack_bits(bytes(row["prototype_sdr_blob"]), self.config.total_bits)
            )
            triples_raw = json.loads(row["canonical_triples"])
            triples = tuple(SemanticTriple.model_validate(item) for item in triples_raw)
            sup_eps = tuple(str(ep) for ep in json.loads(row["support_episode_ids"]))
            node = SemanticNodeRecord(
                node_id=str(row["node_id"]),
                label=str(row["label"]),
                prototype_bits=bits,
                canonical_triples=triples,
                trust_bucket=TrustBucket(row["trust_bucket"]),
                support_count=int(row["support_count"]),
                support_episode_ids=sup_eps,
                is_protected=bool(row["is_protected"]),
                retention_score=float(row["retention_score"]),
                updated_at=int(row["updated_at"]),
            )
            loaded_nodes[node.node_id] = node
            index_entries.append((RecordType.SEMANTIC, node.node_id, bits))

        loaded_edges: dict[str, SemanticEdgeRecord] = {}
        for row in edge_rows:
            sup_eps = tuple(str(ep) for ep in json.loads(row["support_episode_ids"]))
            edge = SemanticEdgeRecord(
                edge_id=str(row["edge_id"]),
                source_node_id=str(row["source_node_id"]),
                target_node_id=str(row["target_node_id"]),
                relation_type=str(row["relation_type"]),
                weight=float(row["weight"]),
                trust_bucket=TrustBucket(row["trust_bucket"]),
                support_episode_ids=sup_eps,
                retention_score=float(row["retention_score"]),
                is_protected=bool(row["is_protected"]),
            )
            loaded_edges[edge.edge_id] = edge

        with self._lock:
            self._nodes = loaded_nodes
            self._edges = loaded_edges

        if index is not None and index_entries:
            index.bulk_load(index_entries, replace=False)

        return len(loaded_nodes)

    def upsert_node(self, node: SemanticNodeRecord) -> None:
        with self._lock:
            self._nodes[node.node_id] = node

    def remove_node(self, node_id: str) -> bool:
        with self._lock:
            removed = self._nodes.pop(node_id, None) is not None
            dead_edges = [
                eid
                for eid, e in self._edges.items()
                if e.source_node_id == node_id or e.target_node_id == node_id
            ]
            for eid in dead_edges:
                del self._edges[eid]
            return removed

    def get_node(self, node_id: str) -> SemanticNodeRecord | None:
        with self._lock:
            return self._nodes.get(node_id)

    def list_nodes(self) -> list[SemanticNodeRecord]:
        with self._lock:
            return list(self._nodes.values())

    def list_edges(self) -> list[SemanticEdgeRecord]:
        with self._lock:
            return list(self._edges.values())

    def upsert_edge(self, edge: SemanticEdgeRecord) -> None:
        with self._lock:
            self._edges[edge.edge_id] = edge

    def remove_edge(self, edge_id: str) -> bool:
        with self._lock:
            return self._edges.pop(edge_id, None) is not None

    def get_edge(self, edge_id: str) -> SemanticEdgeRecord | None:
        with self._lock:
            return self._edges.get(edge_id)

    def get_edges_for_node(self, node_id: str) -> list[SemanticEdgeRecord]:
        with self._lock:
            return [
                e
                for e in self._edges.values()
                if e.source_node_id == node_id or e.target_node_id == node_id
            ]

    def get_outgoing_edges(self, node_id: str) -> list[SemanticEdgeRecord]:
        with self._lock:
            return [e for e in self._edges.values() if e.source_node_id == node_id]

    def compute_prediction_error(
        self,
        input_bits: tuple[int, ...],
        index: InvertedSDRIndex,
    ) -> tuple[float, str | None]:
        """Berechnet den Predictive-Coding-Fehler S = 1 - |B_input ∩ B_pred| / |B_input|."""
        if not input_bits:
            return 0.0, None

        content_bits = tuple(b for b in input_bits if b < self.config.context_start)
        probe_bits = content_bits if content_bits else input_bits

        with self._lock:
            if not self._nodes:
                return 1.0, None

            candidates = index.query(
                probe_bits,
                top_k=5,
                min_overlap=1,
                record_type=RecordType.SEMANTIC,
            )
            if not candidates:
                return 1.0, None

            probe_set = set(probe_bits)
            best_salience = 1.0
            best_node_id: str | None = None

            for cand in candidates:
                node = self._nodes.get(cand.record_id)
                if node is None:
                    continue
                pred_content = {b for b in node.prototype_bits if b < self.config.context_start}
                if not pred_content:
                    pred_content = set(node.prototype_bits)
                overlap_count = len(probe_set & pred_content)
                salience = 1.0 - (overlap_count / float(len(probe_set)))
                if salience < best_salience:
                    best_salience = salience
                    best_node_id = node.node_id

            return max(0.0, min(1.0, best_salience)), best_node_id
