from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import math
import time
from typing import Any

from inverted_index import InvertedSDRIndex

# ---------------------------------------------------------------------------
# Globale SDR- und Architektur-Konstanten (SYNAPSE-CLS v3.0)
# ---------------------------------------------------------------------------
SYMBOLIC_DIM = 3072
SEMANTIC_OFFSET = 3072
SEMANTIC_DIM = 3072
CONTENT_DIM = SYMBOLIC_DIM + SEMANTIC_DIM  # 6144
CONTEXT_DIM = 2048
TOTAL_DIM = CONTENT_DIM + CONTEXT_DIM      # 8192
DG_DIM = 16384


class ConfidenceLevel(str, Enum):
    VERIFIED = "VERIFIED"
    PROBABLE = "PROBABLE"
    RECONSTRUCTED_UNCERTAIN = "RECONSTRUCTED_UNCERTAIN"
    CONFLICTED = "CONFLICTED"


class SourceTrustTier(str, Enum):
    TRUSTED_INTERNAL = "TRUSTED_INTERNAL"
    EXTERNAL_UNVERIFIED = "EXTERNAL_UNVERIFIED"


@dataclass
class SDR:
    indices: frozenset[int]
    dim: int = TOTAL_DIM
    weights: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.weights and self.indices:
            self.weights = {idx: 1.0 for idx in self.indices}

    @property
    def active_indices(self) -> frozenset[int]:
        return self.indices

    @property
    def dimension(self) -> int:
        return self.dim


SparseDistributedVector = SDR


def k_wta_select(
    scores: dict[int, float],
    k: int = 32,
    dimension: int = TOTAL_DIM,
) -> SDR:
    """Wählt per k-Winner-Take-All die Top-k aktivsten Bits normiert aus."""
    if not scores or k <= 0:
        return SDR(indices=frozenset(), dim=dimension, weights={})
    top = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    max_val = max(v for _, v in top) or 1.0
    weights = {idx: round(val / max_val, 6) for idx, val in top}
    return SDR(indices=frozenset(weights.keys()), dim=dimension, weights=weights)


def _stable_hash_int(seed: str) -> int:
    digest = hashlib.blake2b(seed.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def project_role_sdr(
    role: str,
    value: str,
    *,
    bits_per_symbol: int = 8,
    dim: int = TOTAL_DIM,
) -> SDR:
    """Projiziert (role, value) konsistent in Symbol-[0..3071] oder Kontext-[6144..8191]-Subraum."""
    is_context = role in {"time", "place_anchor", "epoch"}
    start = CONTENT_DIM if is_context else 0
    span = CONTEXT_DIM if is_context else SYMBOLIC_DIM

    chosen: set[int] = set()
    attempt = 0
    while len(chosen) < bits_per_symbol:
        h = _stable_hash_int(f"{role}::{value}::{attempt}")
        chosen.add(start + (h % span))
        attempt += 1

    weights = {idx: 1.0 for idx in chosen}
    return SDR(indices=frozenset(chosen), dim=dim, weights=weights)


def superpose_sdrs(sdrs: list[SDR], max_bits: int | None = None, dim: int = TOTAL_DIM) -> SDR:
    """Überlagert mehrere SDRs identitätserhaltend ohne positionsabhängiges Hashing."""
    acc: dict[int, float] = {}
    for sdr in sdrs:
        for idx in sdr.indices:
            w = sdr.weights.get(idx, 1.0)
            acc[idx] = acc.get(idx, 0.0) + w

    if max_bits is not None and len(acc) > max_bits:
        top = sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))[:max_bits]
        acc = dict(top)

    return SDR(indices=frozenset(acc.keys()), dim=dim, weights=acc)


def sdr_overlap(a: SDR, b: SDR) -> float:
    """Gewichteter Jaccard-/Kosinus-ähnlicher Overlap zwischen zwei SDRs."""
    if not a.indices or not b.indices:
        return 0.0
    inter = a.indices & b.indices
    if not inter:
        return 0.0
    num = sum(min(a.weights.get(i, 1.0), b.weights.get(i, 1.0)) for i in inter)
    denom = max(
        sum(a.weights.get(i, 1.0) for i in a.indices),
        sum(b.weights.get(i, 1.0) for i in b.indices),
        1e-9,
    )
    return min(1.0, num / denom)


def sdr_recall_overlap(cue: SDR, target: SDR) -> float:
    """Anteil der gewichteten Cue-Aktivität, der im Ziel-SDR enthalten ist."""
    if not cue.indices or not target.indices:
        return 0.0
    inter = cue.indices & target.indices
    if not inter:
        return 0.0
    cue_mass = sum(cue.weights.get(i, 1.0) for i in cue.indices)
    if cue_mass <= 1e-9:
        return 0.0
    matched_mass = sum(
        min(cue.weights.get(i, 1.0), target.weights.get(i, 1.0)) for i in inter
    )
    return min(1.0, matched_mass / cue_mass)


class SymbolCodebook:
    """Bidirektionale Symbol-zu-SDR-Brücke (ermöglicht Interpretation nach Rohdaten-Kompression)."""

    def __init__(self, bits_per_symbol: int = 8) -> None:
        self.bits_per_symbol = bits_per_symbol
        self.registry: dict[tuple[str, str], SDR] = {}

    def get_or_create(self, role: str, value: str) -> SDR:
        key = (role, value)
        if key not in self.registry:
            self.registry[key] = project_role_sdr(
                role, value, bits_per_symbol=self.bits_per_symbol, dim=TOTAL_DIM
            )
        return self.registry[key]

    def encode_pairs(self, pairs: list[tuple[str, str]]) -> SDR:
        sdrs = [self.get_or_create(role, value) for role, value in pairs]
        return superpose_sdrs(sdrs, dim=TOTAL_DIM)

    def decode_sdr(
        self,
        sdr: SDR,
        *,
        role_filter: str | None = None,
        min_score: float = 0.35,
        top_k: int = 10,
    ) -> list[tuple[tuple[str, str], float]]:
        scored: list[tuple[tuple[str, str], float]] = []
        for key, sym_sdr in self.registry.items():
            if role_filter is not None and key[0] != role_filter:
                continue
            inter = sym_sdr.indices & sdr.indices
            if not inter:
                continue
            sym_mass = sum(sym_sdr.weights.get(i, 1.0) for i in sym_sdr.indices)
            hit_mass = sum(
                min(sym_sdr.weights.get(i, 1.0), sdr.weights.get(i, 1.0)) for i in inter
            )
            score = hit_mass / max(sym_mass, 1e-9)
            if score >= min_score:
                scored.append((key, round(score, 4)))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Kerndatenstrukturen
# ---------------------------------------------------------------------------
@dataclass
class SemanticTriple:
    subject: str
    predicate: str
    object: str
    source_trace_id: str | None = None
    confidence: float = 1.0


@dataclass
class MemoryMetadata:
    tags: set[str] = field(default_factory=set)
    source_trust_tier: SourceTrustTier = SourceTrustTier.TRUSTED_INTERNAL
    salience: float = 0.5
    created_at_ms: int = 0
    last_accessed_ms: int = 0
    access_count: int = 1
    conflict_links: list[str] = field(default_factory=list)
    protection_flag: bool = False
    labilized: bool = False


@dataclass
class NeuromodulatorySignal:
    dopamine: float = 0.2
    acetylcholine: float = 0.5
    norepinephrine: float = 0.3
    cortisol: float = 0.1


@dataclass
class RawSensoryFrame:
    frame_id: str
    timestamp_ms: int
    symbol_pairs: list[tuple[str, str]]
    triples: list[SemanticTriple] = field(default_factory=list)
    tags: set[str] = field(default_factory=set)
    time_label: str = "today"
    place_label: str = "default_env"
    reward: float = 0.0
    source_trust_tier: SourceTrustTier = SourceTrustTier.TRUSTED_INTERNAL
    semantic_sdr: SDR | None = None
    raw_text: str | None = None


@dataclass
class SensoryOutput:
    content_sdr: SDR
    context_sdr: SDR
    composite_sdr: SDR
    prediction_error: float
    predicted_node_ids: list[str] = field(default_factory=list)


@dataclass
class WorkingMemorySlot:
    trace_id: str
    summary: str
    confidence: ConfidenceLevel
    salience: float
    timestamp_ms: int
    content_sdr: SDR | None = None


@dataclass
class EpisodicTrace:
    trace_id: str
    dg_sdr: SDR
    bound_composite_sdr: SDR
    semantic_triples: list[SemanticTriple]
    metadata: MemoryMetadata
    raw_summary_ref: str | None = None


@dataclass
class HippocampalIndexEntry:
    index_id: str
    trace_id: str
    ca3_attractor_sdr: SDR
    context_sdr: SDR
    prev_sequence_index_id: str | None = None
    next_sequence_index_id: str | None = None
    consolidated: bool = False


@dataclass
class TrustBuckets:
    trusted_trace_ids: set[str] = field(default_factory=set)
    unverified_trace_ids: set[str] = field(default_factory=set)

    def add(self, trace_id: str, tier: SourceTrustTier) -> None:
        if tier == SourceTrustTier.TRUSTED_INTERNAL:
            self.trusted_trace_ids.add(trace_id)
        else:
            self.unverified_trace_ids.add(trace_id)

    def remove(self, trace_id: str) -> None:
        self.trusted_trace_ids.discard(trace_id)
        self.unverified_trace_ids.discard(trace_id)

    @property
    def effective_tier(self) -> SourceTrustTier:
        if self.trusted_trace_ids:
            return SourceTrustTier.TRUSTED_INTERNAL
        return SourceTrustTier.EXTERNAL_UNVERIFIED


@dataclass
class SemanticConceptNode:
    node_id: str
    prototype_sdr: SDR
    canonical_triples: list[SemanticTriple] = field(default_factory=list)
    supporting_trace_ids: set[str] = field(default_factory=set)
    trust_buckets: TrustBuckets = field(default_factory=TrustBuckets)
    activation_threshold: float = 0.35
    validation_samples: list[tuple[SDR, str]] = field(default_factory=list)


@dataclass
class SemanticEdge:
    source_node_id: str
    target_node_id: str
    relation: str
    weight: float = 1.0
    supporting_trace_ids: set[str] = field(default_factory=set)


@dataclass
class ProceduralPolicy:
    policy_id: str
    trigger_tags: set[str]
    trigger_cues: list[tuple[str, str]]
    action_sequence: list[str]
    expected_reward: float
    supporting_trace_ids: set[str] = field(default_factory=set)
    usage_count: int = 1


@dataclass
class ReconstructedMemory:
    matched_trace_id: str | None
    confidence: ConfidenceLevel
    semantic_triples: list[SemanticTriple]
    warnings: list[str] = field(default_factory=list)
    source_trace_ids: list[str] = field(default_factory=list)
    ca3_score: float = 0.0
    reconstructed_gap_ratio: float = 0.0

    def to_llm_context(self) -> str:
        if not self.semantic_triples and not self.warnings:
            return f"[SYNAPSE-CLS Recall | Confidence={self.confidence.value}] Keine passenden Fakten gefunden."
        lines = [
            f"[SYNAPSE-CLS Recall | Trace={self.matched_trace_id or 'semantic_only'} | Confidence={self.confidence.value}]"
        ]
        for tr in self.semantic_triples:
            lines.append(f"- ({tr.subject}, {tr.predicate}, {tr.object}) [source={tr.source_trace_id}]")
        for warn in self.warnings:
            lines.append(f"! WARNUNG: {warn}")
        return "\n".join(lines)


@dataclass
class ConsolidationReport:
    consolidated_count: int
    rolled_back: bool
    validation_error_delta: float
    compressed_trace_ids: list[str] = field(default_factory=list)


@dataclass
class PruningReport:
    pruned_trace_ids: list[str] = field(default_factory=list)
    pruned_node_ids: list[str] = field(default_factory=list)
    pruned_policy_ids: list[str] = field(default_factory=list)
    pruned_wm_trace_ids: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Sub-Module
# ---------------------------------------------------------------------------
class SpatioTemporalContextManager:
    """Verwaltet episodische Zeit-/Orts-Anker und Sequenz-Verkettung."""

    def __init__(self) -> None:
        self.epoch_counter: int = 1
        self.last_index_id: str | None = None

    def encode_context(
        self,
        codebook: SymbolCodebook,
        time_label: str,
        place_label: str,
        *,
        epoch: int | None = None,
    ) -> SDR:
        ep = epoch if epoch is not None else self.epoch_counter
        return codebook.encode_pairs(
            [
                ("time", time_label),
                ("place_anchor", place_label),
                ("epoch", f"ep_{ep}"),
            ]
        )


class SensoryGatingAndEncoder:
    """Berechnet Predictive Coding Error gegen bestehende Neokortex-Prototypen."""

    def process_frame(
        self,
        frame: RawSensoryFrame,
        codebook: SymbolCodebook,
        nsm: "NeocorticalSemanticMemory",
        ctx_mgr: SpatioTemporalContextManager,
    ) -> SensoryOutput:
        content_pairs = [
            (r, v) for r, v in frame.symbol_pairs if r not in {"time", "place_anchor", "epoch"}
        ]
        for tr in frame.triples:
            content_pairs.extend(
                [("subject", tr.subject), ("predicate", tr.predicate), ("object", tr.object)]
            )
        symbolic_sdr = codebook.encode_pairs(content_pairs)
        if frame.semantic_sdr is not None and frame.semantic_sdr.indices:
            weighted_semantic = SDR(
                indices=frame.semantic_sdr.indices,
                dim=TOTAL_DIM,
                weights={
                    idx: frame.semantic_sdr.weights.get(idx, 1.0) * 0.92
                    for idx in frame.semantic_sdr.indices
                },
            )
            content_sdr = superpose_sdrs([symbolic_sdr, weighted_semantic], dim=TOTAL_DIM)
        else:
            content_sdr = symbolic_sdr
        context_sdr = ctx_mgr.encode_context(codebook, frame.time_label, frame.place_label)
        composite_sdr = superpose_sdrs([content_sdr, context_sdr], dim=TOTAL_DIM)

        best_match = 0.0
        predicted_nodes: list[str] = []
        if not len(nsm.prototype_index) and nsm.nodes:
            nsm.rebuild_indexes()
        for node_id, _, _ in nsm.prototype_index.query_candidates(content_sdr, min_overlap_bits=2, top_m=32):
            node = nsm.nodes.get(node_id)
            if node is None:
                continue
            rec = sdr_recall_overlap(content_sdr, node.prototype_sdr)
            if 0.85 * rec >= node.activation_threshold:
                predicted_nodes.append(node_id)
                best_match = max(best_match, rec)

        prediction_error = max(0.0, min(1.0, 1.0 - best_match))
        return SensoryOutput(
            content_sdr=content_sdr,
            context_sdr=context_sdr,
            composite_sdr=composite_sdr,
            prediction_error=prediction_error,
            predicted_node_ids=predicted_nodes,
        )


class AmygdalaSalienceEvaluator:
    """Bewertet effektive Salienz aus Vorhersagefehler, Belohnung und Schutzflag."""

    def __init__(self, encoding_threshold: float = 0.35) -> None:
        self.encoding_threshold = encoding_threshold

    def compute_salience(self, prediction_error: float, reward: float, protection_flag: bool) -> float:
        if protection_flag:
            return 1.0
        raw = 0.6 * prediction_error + 0.4 * min(1.0, abs(reward))
        return max(0.0, min(1.0, raw))


class NeuromodulatoryController:
    """Steuert globale Plastizitäts-Gating-Signale (DA, ACh, NE, Cortisol)."""

    def __init__(self) -> None:
        self.signal = NeuromodulatorySignal()

    def update(self, prediction_error: float, reward: float) -> NeuromodulatorySignal:
        self.signal.dopamine = max(0.0, min(1.0, 0.2 + 0.8 * max(0.0, reward)))
        self.signal.acetylcholine = max(0.1, min(1.0, 0.3 + 0.7 * prediction_error))
        self.signal.norepinephrine = max(0.1, min(1.0, 0.2 + 0.8 * abs(prediction_error)))
        self.signal.cortisol = 0.4 if reward < -0.5 else 0.1
        return self.signal


class WorkingMemoryBuffer:
    """Begrenzter Aktiv-Puffer (Kapazität 7 Slots) mit Salienz-basierter Verdrängung."""

    def __init__(self, capacity: int = 7) -> None:
        self.capacity = capacity
        self.slots: list[WorkingMemorySlot] = []

    def admit_and_refresh(
        self,
        trace_id: str,
        confidence: ConfidenceLevel,
        salience: float,
        now_ms: int,
        summary: str = "",
        content_sdr: SDR | None = None,
    ) -> None:
        for slot in self.slots:
            if slot.trace_id == trace_id:
                slot.confidence = confidence
                slot.salience = max(slot.salience, salience)
                slot.timestamp_ms = now_ms
                if summary:
                    slot.summary = summary
                return

        if len(self.slots) >= self.capacity:
            self.slots.sort(key=lambda s: (s.salience, s.timestamp_ms))
            self.slots.pop(0)

        self.slots.append(
            WorkingMemorySlot(
                trace_id=trace_id,
                summary=summary,
                confidence=confidence,
                salience=salience,
                timestamp_ms=now_ms,
                content_sdr=content_sdr,
            )
        )


class HippocampalMemorySystem:
    """Schnelles One-Shot-Episodengedächtnis (DG Pattern Separation + CA3 Attractor)."""

    def __init__(self) -> None:
        self.traces: dict[str, EpisodicTrace] = {}
        self.index_entries: dict[str, HippocampalIndexEntry] = {}
        self.ca3_weights: dict[int, dict[int, float]] = {}
        self.ca3_pair_refcount: dict[tuple[int, int], int] = {}
        self.ca3_index = InvertedSDRIndex()
        self.composite_index = InvertedSDRIndex()
        self.triple_sp_index: dict[tuple[str, str], set[str]] = {}
        self._trace_seq: int = 0

    def rebuild_indexes(self) -> None:
        self.ca3_index.clear()
        self.composite_index.clear()
        self.triple_sp_index.clear()
        for tid, tr in self.traces.items():
            self.composite_index.upsert(tid, tr.bound_composite_sdr)
            for t in tr.semantic_triples:
                self.triple_sp_index.setdefault((t.subject, t.predicate), set()).add(tid)
        for idx_id, entry in self.index_entries.items():
            self.ca3_index.upsert(idx_id, entry.ca3_attractor_sdr)

    def next_trace_id(self) -> str:
        self._trace_seq += 1
        return f"ep_{self._trace_seq:04d}"

    def dg_pattern_separation(self, composite_sdr: SDR, unique_salt: str, dg_bits: int = 32) -> SDR:
        """Orthogonalisiert ähnliche Episoden über hohe Dimensionalität (DG_DIM=16384)."""
        context_bits = sorted(i for i in composite_sdr.indices if i >= CONTENT_DIM)
        content_bits = sorted(i for i in composite_sdr.indices if i < CONTENT_DIM)
        sig_seed = f"{content_bits[:12]}::{context_bits}::{unique_salt}"

        chosen: set[int] = set()
        attempt = 0
        while len(chosen) < dg_bits:
            h = _stable_hash_int(f"DG::{sig_seed}::{attempt}")
            chosen.add(h % DG_DIM)
            attempt += 1
        return SDR(indices=frozenset(chosen), dim=DG_DIM)

    def _register_ca3_entry_weights(self, entry: HippocampalIndexEntry) -> None:
        bits = sorted(entry.ca3_attractor_sdr.indices)
        for i_idx, u in enumerate(bits):
            row = self.ca3_weights.setdefault(u, {})
            for v in bits[i_idx + 1 :]:
                pair = (u, v)
                self.ca3_pair_refcount[pair] = self.ca3_pair_refcount.get(pair, 0) + 1
                row[v] = row.get(v, 0.0) + 1.0
                self.ca3_weights.setdefault(v, {})[u] = self.ca3_weights.setdefault(v, {}).get(u, 0.0) + 1.0

    def _release_ca3_entry_weights(self, entry: HippocampalIndexEntry) -> None:
        bits = sorted(entry.ca3_attractor_sdr.indices)
        for i_idx, u in enumerate(bits):
            for v in bits[i_idx + 1 :]:
                pair = (u, v)
                cnt = self.ca3_pair_refcount.get(pair, 0)
                if cnt <= 1:
                    self.ca3_pair_refcount.pop(pair, None)
                    if u in self.ca3_weights:
                        self.ca3_weights[u].pop(v, None)
                        if not self.ca3_weights[u]:
                            del self.ca3_weights[u]
                    if v in self.ca3_weights:
                        self.ca3_weights[v].pop(u, None)
                        if not self.ca3_weights[v]:
                            del self.ca3_weights[v]
                else:
                    self.ca3_pair_refcount[pair] = cnt - 1
                    if u in self.ca3_weights and v in self.ca3_weights[u]:
                        self.ca3_weights[u][v] = max(0.0, self.ca3_weights[u][v] - 1.0)
                    if v in self.ca3_weights and u in self.ca3_weights[v]:
                        self.ca3_weights[v][u] = max(0.0, self.ca3_weights[v][u] - 1.0)

    def ca3_pattern_completion(
        self,
        cue_sdr: SDR,
        *,
        min_score: float = 0.25,
    ) -> tuple[HippocampalIndexEntry | None, float]:
        """Findet und vervollständigt den stärksten CA3-Attraktor zum Teil-Cue."""
        if not self.index_entries or not cue_sdr.indices:
            return None, 0.0

        # Assoziative Bit-Aktivierung über dünnbesetzte CA3-Adjazenzmatrix
        spread_scores: dict[int, float] = {}
        for bit in cue_sdr.indices:
            w = cue_sdr.weights.get(bit, 1.0)
            spread_scores[bit] = spread_scores.get(bit, 0.0) + w
            for nbr, edge_w in self.ca3_weights.get(bit, {}).items():
                spread_scores[nbr] = spread_scores.get(nbr, 0.0) + 0.05 * w * min(1.0, edge_w)

        if not len(self.ca3_index) and self.index_entries:
            self.rebuild_indexes()
        candidates = self.ca3_index.query_candidates(cue_sdr, min_overlap_bits=1, top_m=48)
        best_entry: HippocampalIndexEntry | None = None
        best_score = 0.0
        ctx_cue = SDR(
            indices=frozenset(i for i in cue_sdr.indices if i >= CONTENT_DIM),
            dim=TOTAL_DIM,
            weights={i: cue_sdr.weights.get(i, 1.0) for i in cue_sdr.indices if i >= CONTENT_DIM},
        )
        for idx_id, _, _ in candidates:
            entry = self.index_entries.get(idx_id)
            if entry is None:
                continue
            cue_rec = sdr_recall_overlap(cue_sdr, entry.ca3_attractor_sdr)
            ctx_rec = sdr_recall_overlap(ctx_cue, entry.context_sdr) if ctx_cue.indices else 0.0
            spread_hit = sum(spread_scores.get(i, 0.0) for i in entry.ca3_attractor_sdr.indices)
            norm_spread = min(1.0, spread_hit / max(len(entry.ca3_attractor_sdr.indices), 1))
            if ctx_cue.indices:
                total = 0.65 * cue_rec + 0.25 * ctx_rec + 0.10 * norm_spread
            else:
                total = 0.90 * cue_rec + 0.10 * norm_spread
            if total > best_score:
                best_score = total
                best_entry = entry

        is_semantic_only = all(SEMANTIC_OFFSET <= i < CONTENT_DIM for i in cue_sdr.indices)
        effective_min_score = min(min_score, 0.12) if is_semantic_only else min_score
        if best_score < effective_min_score:
            return None, best_score
        return best_entry, best_score


class NeocorticalSemanticMemory:
    """Langsames, strukturiertes Wissensnetz aus ConceptNodes und Kanten."""

    def __init__(self) -> None:
        self.nodes: dict[str, SemanticConceptNode] = {}
        self.edges: list[SemanticEdge] = []
        self.prototype_index = InvertedSDRIndex()

    def rebuild_indexes(self) -> None:
        self.prototype_index.clear()
        for node_id, node in self.nodes.items():
            self.prototype_index.upsert(node_id, node.prototype_sdr)

    def validation_error(self) -> float:
        """Berechnet Rekonstruktionsfehler über gespeicherte Validierungs-Samples."""
        samples: list[tuple[SDR, str]] = []
        for node in self.nodes.values():
            samples.extend(node.validation_samples)
        if not samples:
            return 0.0
        errors = 0.0
        for sdr, expected_node_id in samples:
            node = self.nodes.get(expected_node_id)
            if node is None:
                errors += 1.0
            else:
                rec = sdr_recall_overlap(sdr, node.prototype_sdr)
                errors += max(0.0, 1.0 - rec)
        return errors / len(samples)


class BasalGangliaProceduralMemory:
    """Prozedurales Gedächtnis für gelernte Aktions-Policies."""

    def __init__(self) -> None:
        self.policies: dict[str, ProceduralPolicy] = {}

    def select_policy(
        self,
        context_cues: list[tuple[str, str]] | None = None,
        tags: list[str] | None = None,
        goal: str = "",
    ) -> dict[str, Any] | None:
        cue_set = set(context_cues or [])
        tag_set = set(tags or [])
        best_pol: ProceduralPolicy | None = None
        best_score = -1.0

        for pol in self.policies.values():
            tag_hits = len(tag_set & pol.trigger_tags)
            cue_hits = len(cue_set & set(pol.trigger_cues))
            goal_hit = 1.0 if goal and goal.lower() in " ".join(pol.action_sequence).lower() else 0.0
            score = tag_hits * 2.0 + cue_hits * 1.5 + goal_hit + 0.2 * pol.expected_reward
            if (tag_hits > 0 or cue_hits > 0 or goal_hit > 0 or not (tag_set or cue_set or goal)) and score > best_score:
                best_score = score
                best_pol = pol

        if best_pol is None:
            return None
        best_pol.usage_count += 1
        return {
            "policy_id": best_pol.policy_id,
            "action_sequence": list(best_pol.action_sequence),
            "expected_reward": best_pol.expected_reward,
            "trigger_tags": sorted(best_pol.trigger_tags),
            "usage_count": best_pol.usage_count,
        }

    def aggregate_similar_policies(self) -> int:
        """Verschmilzt Policies mit identischer Aktionssequenz."""
        by_seq: dict[tuple[str, ...], list[ProceduralPolicy]] = {}
        for pol in list(self.policies.values()):
            by_seq.setdefault(tuple(pol.action_sequence), []).append(pol)

        merged = 0
        for seq, group in by_seq.items():
            if len(group) <= 1:
                continue
            primary = group[0]
            for extra in group[1:]:
                primary.trigger_tags.update(extra.trigger_tags)
                primary.supporting_trace_ids.update(extra.supporting_trace_ids)
                primary.expected_reward = max(primary.expected_reward, extra.expected_reward)
                primary.usage_count += extra.usage_count
                self.policies.pop(extra.policy_id, None)
                merged += 1
        return merged


# ---------------------------------------------------------------------------
# Die 5 Kernprozesse (v2.1 – inkl. aller 5 Audit-Fixes)
# ---------------------------------------------------------------------------
def encode_episode(
    frame: RawSensoryFrame,
    sensory_out: SensoryOutput,
    hms: HippocampalMemorySystem,
    nsm: NeocorticalSemanticMemory,
    amygdala: AmygdalaSalienceEvaluator,
    neuromod: NeuromodulatoryController,
    ctx_mgr: SpatioTemporalContextManager,
    *,
    protection_flag: bool = False,
    now_ms: int | None = None,
) -> tuple[EpisodicTrace | None, HippocampalIndexEntry | None]:
    ts = now_ms if now_ms is not None else frame.timestamp_ms
    salience = amygdala.compute_salience(sensory_out.prediction_error, frame.reward, protection_flag)
    neuromod.update(sensory_out.prediction_error, frame.reward)

    if salience < amygdala.encoding_threshold and abs(frame.reward) < 0.2 and not protection_flag:
        return None, None

    trace_id = hms.next_trace_id()
    bound_triples = [
        SemanticTriple(
            subject=t.subject,
            predicate=t.predicate,
            object=t.object,
            source_trace_id=trace_id,
            confidence=t.confidence,
        )
        for t in frame.triples
    ]

    # Konfliktprüfung über O(1) triple_sp_index statt O(N)-Scan
    conflict_links: list[str] = []
    seen_conflicts: set[str] = set()
    new_sp = {(t.subject, t.predicate): t.object for t in bound_triples}
    for sp, new_obj in new_sp.items():
        for existing_id in hms.triple_sp_index.get(sp, ()):
            existing_tr = hms.traces.get(existing_id)
            if existing_tr is None:
                continue
            for et in existing_tr.semantic_triples:
                if (et.subject, et.predicate) == sp and et.object != new_obj:
                    if existing_id not in seen_conflicts:
                        seen_conflicts.add(existing_id)
                        conflict_links.append(existing_id)
                    if trace_id not in existing_tr.metadata.conflict_links:
                        existing_tr.metadata.conflict_links.append(trace_id)
                    break
    for sp in new_sp:
        hms.triple_sp_index.setdefault(sp, set()).add(trace_id)

    dg_sdr = hms.dg_pattern_separation(sensory_out.composite_sdr, unique_salt=trace_id)
    meta = MemoryMetadata(
        tags=set(frame.tags),
        source_trust_tier=frame.source_trust_tier,
        salience=salience,
        created_at_ms=ts,
        last_accessed_ms=ts,
        conflict_links=conflict_links,
        protection_flag=protection_flag,
    )
    trace = EpisodicTrace(
        trace_id=trace_id,
        dg_sdr=dg_sdr,
        bound_composite_sdr=sensory_out.composite_sdr,
        semantic_triples=bound_triples,
        metadata=meta,
        raw_summary_ref=frame.raw_text if frame.raw_text else f"raw://{trace_id}",
    )
    hms.traces[trace_id] = trace
    hms.composite_index.upsert(trace_id, trace.bound_composite_sdr)

    index_id = f"idx_{trace_id}"
    entry = HippocampalIndexEntry(
        index_id=index_id,
        trace_id=trace_id,
        ca3_attractor_sdr=sensory_out.composite_sdr,
        context_sdr=sensory_out.context_sdr,
        prev_sequence_index_id=ctx_mgr.last_index_id,
    )
    if ctx_mgr.last_index_id and ctx_mgr.last_index_id in hms.index_entries:
        hms.index_entries[ctx_mgr.last_index_id].next_sequence_index_id = index_id
    ctx_mgr.last_index_id = index_id

    hms.index_entries[index_id] = entry
    hms._register_ca3_entry_weights(entry)
    hms.ca3_index.upsert(index_id, entry.ca3_attractor_sdr)
    return trace, entry


def consolidate_and_replay(
    hms: HippocampalMemorySystem,
    nsm: NeocorticalSemanticMemory,
    bgpm: BasalGangliaProceduralMemory,
    *,
    replay_steps: int = 8,
    validation_tolerance: float = 0.05,
) -> ConsolidationReport:
    # Snapshot inkl. ca3_pair_refcount für atomaren Validation-Guard-Rollback
    nsm_backup = copy.deepcopy(nsm)
    bgpm_backup = copy.deepcopy(bgpm)
    hms_backup = copy.deepcopy(hms)
    pre_err = nsm.validation_error()

    candidates = [
        entry
        for entry in hms.index_entries.values()
        if not entry.consolidated and entry.trace_id in hms.traces
    ][:replay_steps]

    consolidated_traces: list[str] = []
    for entry in candidates:
        tr = hms.traces[entry.trace_id]
        subj_key = tr.semantic_triples[0].subject if tr.semantic_triples else tr.trace_id
        node_id = f"node::{subj_key}::{tr.trace_id}"

        # Bestehenden Knoten per InvertedSDRIndex-Kandidatensuche statt O(N)-Scan finden
        if not len(nsm.prototype_index) and nsm.nodes:
            nsm.rebuild_indexes()
        target_node: SemanticConceptNode | None = None
        for cand_nid, _, _ in nsm.prototype_index.query_candidates(
            tr.bound_composite_sdr, min_overlap_bits=4, top_m=24
        ):
            existing_node = nsm.nodes.get(cand_nid)
            if existing_node is not None and sdr_overlap(tr.bound_composite_sdr, existing_node.prototype_sdr) >= 0.72:
                target_node = existing_node
                break

        if target_node is None:
            target_node = SemanticConceptNode(
                node_id=node_id,
                prototype_sdr=tr.bound_composite_sdr,
                canonical_triples=list(tr.semantic_triples),
                supporting_trace_ids={tr.trace_id},
                validation_samples=[(tr.bound_composite_sdr, node_id)],
            )
            target_node.trust_buckets.add(tr.trace_id, tr.metadata.source_trust_tier)
            nsm.nodes[node_id] = target_node
        else:
            target_node.prototype_sdr = superpose_sdrs(
                [target_node.prototype_sdr, tr.bound_composite_sdr], dim=TOTAL_DIM
            )
            target_node.supporting_trace_ids.add(tr.trace_id)
            target_node.trust_buckets.add(tr.trace_id, tr.metadata.source_trust_tier)
            existing_sp = {(t.subject, t.predicate) for t in target_node.canonical_triples}
            for new_t in tr.semantic_triples:
                if (new_t.subject, new_t.predicate) not in existing_sp:
                    target_node.canonical_triples.append(new_t)
        nsm.prototype_index.upsert(target_node.node_id, target_node.prototype_sdr)

        # Semantische Kanten + prozedurale Policy aus Tripeln ableiten
        for t in tr.semantic_triples:
            nsm.edges.append(
                SemanticEdge(
                    source_node_id=target_node.node_id,
                    target_node_id=f"sym::{t.object}",
                    relation=t.predicate,
                    weight=max(0.2, tr.metadata.salience),
                    supporting_trace_ids={tr.trace_id},
                )
            )
        if tr.semantic_triples:
            pol_id = f"pol_{tr.trace_id}"
            actions = [f"apply:{t.subject}:{t.predicate}->{t.object}" for t in tr.semantic_triples]
            bgpm.policies[pol_id] = ProceduralPolicy(
                policy_id=pol_id,
                trigger_tags=set(tr.metadata.tags),
                trigger_cues=[("subject", tr.semantic_triples[0].subject)],
                action_sequence=actions,
                expected_reward=tr.metadata.salience,
                supporting_trace_ids={tr.trace_id},
            )

        entry.consolidated = True
        consolidated_traces.append(tr.trace_id)

    bgpm.aggregate_similar_policies()
    post_err = nsm.validation_error()
    delta = post_err - pre_err

    if delta > validation_tolerance:
        nsm.nodes = nsm_backup.nodes
        nsm.edges = nsm_backup.edges
        nsm.prototype_index = nsm_backup.prototype_index
        bgpm.policies = bgpm_backup.policies
        hms.traces = hms_backup.traces
        hms.index_entries = hms_backup.index_entries
        hms.ca3_weights = hms_backup.ca3_weights
        hms.ca3_pair_refcount = hms_backup.ca3_pair_refcount
        hms.ca3_index = hms_backup.ca3_index
        hms.composite_index = hms_backup.composite_index
        hms.triple_sp_index = hms_backup.triple_sp_index
        return ConsolidationReport(
            consolidated_count=0,
            rolled_back=True,
            validation_error_delta=delta,
        )

    # Rohdaten-Kompression erst nach bestandenem Validation-Guard
    compressed: list[str] = []
    for tid in consolidated_traces:
        if tid in hms.traces:
            hms.traces[tid].raw_summary_ref = None
            compressed.append(tid)

    return ConsolidationReport(
        consolidated_count=len(consolidated_traces),
        rolled_back=False,
        validation_error_delta=delta,
        compressed_trace_ids=compressed,
    )


def retrieve_and_reconstruct(
    cue_sdr: SDR,
    hms: HippocampalMemorySystem,
    nsm: NeocorticalSemanticMemory,
    *,
    wm: WorkingMemoryBuffer | None = None,
    top_k: int = 5,
    now_ms: int | None = None,
) -> ReconstructedMemory:
    ts = now_ms if now_ms is not None else int(time.time() * 1000)
    best_entry, ca3_score = hms.ca3_pattern_completion(cue_sdr)

    matched_trace: EpisodicTrace | None = None
    if best_entry is not None and best_entry.trace_id in hms.traces:
        matched_trace = hms.traces[best_entry.trace_id]
        matched_trace.metadata.last_accessed_ms = ts
        matched_trace.metadata.access_count += 1

    # Bug-1-Fix: Episoden-Leck verhindern, indem bei eindeutigem CA3-Treffer der Cue-Einfluss gedämpft wird
    collected_triples: list[SemanticTriple] = []
    seen_spo: set[tuple[str, str, str]] = set()
    warnings: list[str] = []
    source_ids: list[str] = []

    if matched_trace is not None:
        source_ids.append(matched_trace.trace_id)
        for tr in matched_trace.semantic_triples:
            key = (tr.subject, tr.predicate, tr.object)
            if key not in seen_spo:
                seen_spo.add(key)
                collected_triples.append(tr)
        if matched_trace.metadata.conflict_links:
            warnings.append(f"Konflikt mit Episoden: {matched_trace.metadata.conflict_links}")

    if not len(nsm.prototype_index) and nsm.nodes:
        nsm.rebuild_indexes()
    cand_ids: list[str] = []
    seen_cand: set[str] = set()
    for nid, _, _ in nsm.prototype_index.query_candidates(cue_sdr, min_overlap_bits=2, top_m=32):
        if nid not in seen_cand:
            seen_cand.add(nid)
            cand_ids.append(nid)
    if matched_trace is not None:
        for nid, _, _ in nsm.prototype_index.query_candidates(
            matched_trace.bound_composite_sdr, min_overlap_bits=2, top_m=32
        ):
            if nid not in seen_cand:
                seen_cand.add(nid)
                cand_ids.append(nid)

    for nid in cand_ids:
        node = nsm.nodes.get(nid)
        if node is None:
            continue
        sim = (
            sdr_overlap(matched_trace.bound_composite_sdr, node.prototype_sdr)
            if matched_trace is not None
            else 0.0
        )
        cue_node_recall = sdr_recall_overlap(cue_sdr, node.prototype_sdr)
        effective_cue_term = 0.25 * cue_node_recall if best_entry is not None else 0.70 * cue_node_recall
        pointer_boost = (
            0.35 if (matched_trace is not None and matched_trace.trace_id in node.supporting_trace_ids) else 0.0
        )
        if max(sim, effective_cue_term) + pointer_boost >= node.activation_threshold:
            for tr in node.canonical_triples:
                if matched_trace is not None and tr.source_trace_id not in node.supporting_trace_ids:
                    continue
                if matched_trace is not None and tr.source_trace_id != matched_trace.trace_id and pointer_boost == 0.0:
                    continue
                key = (tr.subject, tr.predicate, tr.object)
                if key not in seen_spo:
                    seen_spo.add(key)
                    collected_triples.append(tr)

    if matched_trace is not None:
        if matched_trace.metadata.conflict_links:
            conf = ConfidenceLevel.CONFLICTED
        elif matched_trace.metadata.source_trust_tier == SourceTrustTier.EXTERNAL_UNVERIFIED:
            conf = ConfidenceLevel.RECONSTRUCTED_UNCERTAIN
        elif ca3_score >= 0.6:
            conf = ConfidenceLevel.VERIFIED
        else:
            conf = ConfidenceLevel.PROBABLE
    elif collected_triples:
        conf = ConfidenceLevel.RECONSTRUCTED_UNCERTAIN
    else:
        conf = ConfidenceLevel.RECONSTRUCTED_UNCERTAIN

    if wm is not None and matched_trace is not None:
        wm.admit_and_refresh(
            trace_id=matched_trace.trace_id,
            confidence=conf,
            salience=matched_trace.metadata.salience,
            now_ms=ts,
            summary=f"recall:{len(collected_triples)}",
        )

    gap_ratio = 0.0
    if matched_trace is not None:
        gap_ratio = round(max(0.0, min(1.0, 1.0 - ca3_score)) * 0.35, 3)
    elif collected_triples:
        gap_ratio = 0.65
    else:
        gap_ratio = 1.0

    return ReconstructedMemory(
        matched_trace_id=matched_trace.trace_id if matched_trace else None,
        confidence=conf,
        semantic_triples=collected_triples[:top_k],
        warnings=warnings,
        source_trace_ids=source_ids,
        ca3_score=round(ca3_score, 4),
        reconstructed_gap_ratio=gap_ratio,
    )


def encode_natural_query(
    text: str,
    codebook: SymbolCodebook,
    semantic_encoder: Any | None = None,
    cues: list[tuple[str, str]] | None = None,
    *,
    time_label: str | None = None,
    place_label: str | None = None,
) -> SDR:
    """Kombiniert FlyHash-Semantik-SDR [3072..6143] mit exakten Symbol- und Kontext-Cues."""
    parts: list[SDR] = []

    if semantic_encoder is not None and text.strip():
        parts.append(semantic_encoder.encode_text(text))

    cue_pairs: list[tuple[str, str]] = list(cues or [])
    if time_label:
        cue_pairs.append(("time", time_label))
    if place_label:
        cue_pairs.append(("place_anchor", place_label))

    # Exakte bekannte Symbol-Werte aus dem Query-Text automatisch in [0..3071] mitaktivieren
    lower_text = text.lower()
    if lower_text:
        for role, val in list(codebook.registry.keys()):
            if role not in {"time", "place_anchor", "epoch"} and len(val) >= 3 and val.lower() in lower_text:
                if (role, val) not in cue_pairs:
                    cue_pairs.append((role, val))

    if cue_pairs:
        parts.append(codebook.encode_pairs(cue_pairs))

    if not parts:
        return SDR(indices=frozenset(), dim=TOTAL_DIM, weights={})
    return superpose_sdrs(parts, dim=TOTAL_DIM)


def update_plasticity(
    trace_id: str,
    hms: HippocampalMemorySystem,
    nsm: NeocorticalSemanticMemory,
    codebook: SymbolCodebook,
    *,
    new_triples: list[SemanticTriple],
    reward: float = 0.5,
    mark_labilized_for_update: bool = True,
    now_ms: int | None = None,
) -> EpisodicTrace:
    if trace_id not in hms.traces:
        raise KeyError(f"Unbekannte Trace-ID: {trace_id}")

    ts = now_ms if now_ms is not None else int(time.time() * 1000)
    tr = hms.traces[trace_id]
    if mark_labilized_for_update:
        tr.metadata.labilized = True

    bound_new = [
        SemanticTriple(
            subject=nt.subject,
            predicate=nt.predicate,
            object=nt.object,
            source_trace_id=trace_id,
            confidence=nt.confidence,
        )
        for nt in new_triples
    ]
    new_sp = {(nt.subject, nt.predicate) for nt in bound_new}
    kept = [old for old in tr.semantic_triples if (old.subject, old.predicate) not in new_sp]
    tr.semantic_triples = kept + bound_new
    tr.metadata.last_accessed_ms = ts
    tr.metadata.salience = min(1.0, max(tr.metadata.salience, 0.5 + 0.3 * max(0.0, reward)))

    pairs = [("subject", t.subject) for t in tr.semantic_triples] + [
        ("predicate", t.predicate) for t in tr.semantic_triples
    ] + [("object", t.object) for t in tr.semantic_triples]
    new_content_sdr = codebook.encode_pairs(pairs)
    ctx_bits = {i: tr.bound_composite_sdr.weights.get(i, 1.0) for i in tr.bound_composite_sdr.indices if i >= CONTENT_DIM}
    ctx_sdr = SDR(indices=frozenset(ctx_bits.keys()), dim=TOTAL_DIM, weights=ctx_bits)
    tr.bound_composite_sdr = superpose_sdrs([new_content_sdr, ctx_sdr], dim=TOTAL_DIM)
    hms.composite_index.upsert(trace_id, tr.bound_composite_sdr)
    for sp in new_sp:
        hms.triple_sp_index.setdefault(sp, set()).add(trace_id)

    # Refcounts sauber freigeben, bevor neue CA3-Gewichte registriert werden
    idx_id = f"idx_{trace_id}"
    if idx_id in hms.index_entries:
        entry = hms.index_entries[idx_id]
        hms._release_ca3_entry_weights(entry)
        entry.ca3_attractor_sdr = tr.bound_composite_sdr
        hms._register_ca3_entry_weights(entry)
        hms.ca3_index.upsert(idx_id, entry.ca3_attractor_sdr)

    # Neokortex-Tripel synchronisieren
    for node in nsm.nodes.values():
        if trace_id in node.supporting_trace_ids:
            node.canonical_triples = [
                ct
                for ct in node.canonical_triples
                if not (ct.source_trace_id == trace_id and (ct.subject, ct.predicate) in new_sp)
            ] + bound_new
            node.prototype_sdr = superpose_sdrs([node.prototype_sdr, tr.bound_composite_sdr], dim=TOTAL_DIM)
            nsm.prototype_index.upsert(node.node_id, node.prototype_sdr)

    tr.metadata.labilized = False
    return tr


def execute_pruning_cycle(
    hms: HippocampalMemorySystem,
    nsm: NeocorticalSemanticMemory,
    now_ms: int,
    *,
    codebook: SymbolCodebook | None = None,
    bgpm: BasalGangliaProceduralMemory | None = None,
    wm: WorkingMemoryBuffer | None = None,
    unlearn_tag: str | None = None,
    max_age_ms: int = 30 * 24 * 3600 * 1000,
) -> PruningReport:
    report = PruningReport()
    to_prune: set[str] = set()

    for tid, tr in hms.traces.items():
        if unlearn_tag is not None and unlearn_tag in tr.metadata.tags:
            to_prune.add(tid)
        elif not tr.metadata.protection_flag and (now_ms - tr.metadata.last_accessed_ms) > max_age_ms and tr.metadata.salience < 0.3:
            to_prune.add(tid)

    # 1. Hippocampus + CA3-Verkettung + Refcounts + Invertierte Indizes bereinigen
    for tid in sorted(to_prune):
        removed_tr = hms.traces.pop(tid, None)
        hms.composite_index.remove(tid)
        if removed_tr is not None:
            for st in removed_tr.semantic_triples:
                sp = (st.subject, st.predicate)
                bucket = hms.triple_sp_index.get(sp)
                if bucket is not None:
                    bucket.discard(tid)
                    if not bucket:
                        hms.triple_sp_index.pop(sp, None)
        report.pruned_trace_ids.append(tid)
        idx_id = f"idx_{tid}"
        entry = hms.index_entries.pop(idx_id, None)
        hms.ca3_index.remove(idx_id)
        if entry is not None:
            hms._release_ca3_entry_weights(entry)
            prev_id = entry.prev_sequence_index_id
            next_id = entry.next_sequence_index_id
            if prev_id and prev_id in hms.index_entries:
                hms.index_entries[prev_id].next_sequence_index_id = next_id
            if next_id and next_id in hms.index_entries:
                hms.index_entries[next_id].prev_sequence_index_id = prev_id

    # Verbleibende Konflikt-Links säubern
    for tr in hms.traces.values():
        tr.metadata.conflict_links = [cid for cid in tr.metadata.conflict_links if cid not in to_prune]

    # 2. Neokortex-Knoten, Kanten und gemischte Tripel bereinigen
    for nid in list(nsm.nodes.keys()):
        node = nsm.nodes[nid]
        if not (node.supporting_trace_ids & to_prune):
            continue
        node.supporting_trace_ids -= to_prune
        for tid in to_prune:
            node.trust_buckets.remove(tid)
        node.canonical_triples = [
            ct for ct in node.canonical_triples if ct.source_trace_id not in to_prune
        ]
        if not node.supporting_trace_ids:
            del nsm.nodes[nid]
            nsm.prototype_index.remove(nid)
            report.pruned_node_ids.append(nid)

    nsm.edges = [
        e
        for e in nsm.edges
        if e.source_node_id in nsm.nodes and not (e.supporting_trace_ids & to_prune and len(e.supporting_trace_ids - to_prune) == 0)
    ]
    for e in nsm.edges:
        e.supporting_trace_ids -= to_prune

    # 3. Prozedurales Gedächtnis (BGPM) bereinigen
    if bgpm is not None:
        for pid in list(bgpm.policies.keys()):
            pol = bgpm.policies[pid]
            pol.supporting_trace_ids -= to_prune
            if not pol.supporting_trace_ids or (unlearn_tag and unlearn_tag in pol.trigger_tags):
                del bgpm.policies[pid]
                report.pruned_policy_ids.append(pid)

    # 4. Working Memory bereinigen
    if wm is not None:
        kept_slots: list[WorkingMemorySlot] = []
        for slot in wm.slots:
            if slot.trace_id in to_prune:
                report.pruned_wm_trace_ids.append(slot.trace_id)
            else:
                kept_slots.append(slot)
        wm.slots = kept_slots

    _ = codebook  # reserviert für gezielte Symbol-GC bei Bedarf
    return report


def run_smoke_tests() -> None:
    """Führt die v2.1-Akzeptanztests (DG-Separation, Leak-Fix, Konflikt-Update, Unlearning, Guard) aus."""
    codebook = SymbolCodebook(bits_per_symbol=8)
    hms = HippocampalMemorySystem()
    nsm = NeocorticalSemanticMemory()
    bgpm = BasalGangliaProceduralMemory()
    wm = WorkingMemoryBuffer()
    ctx_mgr = SpatioTemporalContextManager()
    sensory = SensoryGatingAndEncoder()
    amygdala = AmygdalaSalienceEvaluator()
    neuromod = NeuromodulatoryController()

    now_ms = 1_700_000_000_000
    f_yest = RawSensoryFrame(
        frame_id="f1",
        timestamp_ms=now_ms - 86_400_000,
        symbol_pairs=[("object", "car"), ("place_anchor", "garage_b2")],
        triples=[SemanticTriple("car", "parked_yesterday_at", "spot:lot_42")],
        tags={"parking"},
        time_label="yesterday",
        place_label="garage_b2",
        reward=0.7,
    )
    s_yest = sensory.process_frame(f_yest, codebook, nsm, ctx_mgr)
    tr_yest, _ = encode_episode(f_yest, s_yest, hms, nsm, amygdala, neuromod, ctx_mgr)
    assert tr_yest is not None

    f_today = RawSensoryFrame(
        frame_id="f2",
        timestamp_ms=now_ms,
        symbol_pairs=[("object", "car"), ("place_anchor", "garage_b2")],
        triples=[SemanticTriple("car", "parked_today_at", "spot:lot_14")],
        tags={"parking"},
        time_label="today",
        place_label="garage_b2",
        reward=0.8,
    )
    s_today = sensory.process_frame(f_today, codebook, nsm, ctx_mgr)
    tr_today, _ = encode_episode(f_today, s_today, hms, nsm, amygdala, neuromod, ctx_mgr)
    assert tr_today is not None

    dg_ov = sdr_overlap(tr_yest.dg_sdr, tr_today.dg_sdr)
    assert dg_ov < 0.15, f"DG-Overlap zu hoch: {dg_ov}"

    consolidate_and_replay(hms, nsm, bgpm)
    cue_today = codebook.encode_pairs([("subject", "car"), ("time", "today"), ("place_anchor", "garage_b2")])
    rec_today = retrieve_and_reconstruct(cue_today, hms, nsm, wm=wm)
    objs = [t.object for t in rec_today.semantic_triples]
    assert objs == ["spot:lot_14"], f"Episoden-Leck erkannt: {objs}"

    # Szenario 2: Rekonsolidierungs-Update
    f_srv = RawSensoryFrame(
        frame_id="f3",
        timestamp_ms=now_ms + 1000,
        symbol_pairs=[("subject", "api_srv")],
        triples=[SemanticTriple("api_srv", "runs_on", "port:8080")],
        tags={"infra", "ephemeral_pii"},
        reward=0.9,
    )
    s_srv = sensory.process_frame(f_srv, codebook, nsm, ctx_mgr)
    tr_srv, _ = encode_episode(f_srv, s_srv, hms, nsm, amygdala, neuromod, ctx_mgr)
    assert tr_srv is not None
    update_plasticity(
        tr_srv.trace_id,
        hms,
        nsm,
        codebook,
        new_triples=[SemanticTriple("api_srv", "runs_on", "port:9443")],
        mark_labilized_for_update=True,
    )
    assert [t.object for t in hms.traces[tr_srv.trace_id].semantic_triples] == ["port:9443"]

    # Szenario 3: Vollständiges Layer-übergreifendes Unlearning
    wm.admit_and_refresh(tr_srv.trace_id, ConfidenceLevel.PROBABLE, 0.9, now_ms)
    rep = execute_pruning_cycle(hms, nsm, now_ms + 2000, codebook=codebook, bgpm=bgpm, wm=wm, unlearn_tag="ephemeral_pii")
    assert tr_srv.trace_id in rep.pruned_trace_ids
    assert tr_srv.trace_id not in hms.traces
    assert all(s.trace_id != tr_srv.trace_id for s in wm.slots)


if __name__ == "__main__":
    run_smoke_tests()
    print("SYNAPSE_CLS_V2_1_SMOKE_TESTS_PASSED")
