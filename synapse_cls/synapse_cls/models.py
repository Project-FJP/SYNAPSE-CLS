from __future__ import annotations

import hashlib
import json
import struct
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from synapse_cls.core.security import AgentSignatureProvider


class TrustBucket(str, Enum):
    """Monotone Vertrauenshierarchie für Akteure, Knoten und Rekonsolidierung."""

    UNVERIFIED_CHAT = "UNVERIFIED_CHAT"
    VERIFIED_AGENT = "VERIFIED_AGENT"
    SYSTEM_UI = "SYSTEM_UI"
    TRUSTED_INTERNAL = "TRUSTED_INTERNAL"

    @property
    def rank(self) -> int:
        return _TRUST_RANK[self]

    @property
    def default_ca3_weight(self) -> float:
        return _TRUST_CA3_WEIGHT[self]

    def can_override(self, existing: TrustBucket) -> bool:
        return self.rank >= existing.rank


_TRUST_RANK: dict[TrustBucket, int] = {
    TrustBucket.UNVERIFIED_CHAT: 1,
    TrustBucket.VERIFIED_AGENT: 2,
    TrustBucket.SYSTEM_UI: 3,
    TrustBucket.TRUSTED_INTERNAL: 4,
}

_TRUST_CA3_WEIGHT: dict[TrustBucket, float] = {
    TrustBucket.UNVERIFIED_CHAT: 0.40,
    TrustBucket.VERIFIED_AGENT: 0.75,
    TrustBucket.SYSTEM_UI: 0.85,
    TrustBucket.TRUSTED_INTERNAL: 1.00,
}


class EpisodeStatus(str, Enum):
    ACTIVE = "ACTIVE"
    QUARANTINED = "QUARANTINED"
    CORRUPTED = "CORRUPTED"


class ConflictResolutionState(str, Enum):
    OPEN = "OPEN"
    RECONSOLIDATED = "RECONSOLIDATED"
    REJECTED = "REJECTED"


class ConfidenceVerdict(str, Enum):
    GESICHERT = "gesichert"
    WAHRSCHEINLICH = "wahrscheinlich"
    REKONSTRUIERT_UNSICHER = "rekonstruiert/unsicher"


class RecordType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"


class AuditOperation(str, Enum):
    REMEMBER = "REMEMBER"
    RECALL = "RECALL"
    SLEEP = "SLEEP"
    RECONSOLIDATE = "RECONSOLIDATE"
    PRUNE = "PRUNE"
    PRUNE_ROLLBACK = "PRUNE_ROLLBACK"
    UNLEARN = "UNLEARN"
    CORRUPTION_DETECTED = "CORRUPTION_DETECTED"
    GOVERNANCE_DENIED = "GOVERNANCE_DENIED"
    POLICY_UPDATED = "POLICY_UPDATED"


class SemanticTriple(BaseModel):
    model_config = ConfigDict(frozen=True)

    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    object: str = Field(min_length=1)
    source_episode_ids: tuple[str, ...] = Field(default_factory=tuple)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ContextMetadata(BaseModel):
    model_config = ConfigDict(frozen=True)

    timestamp: int | None = None
    location: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class SDREncodingResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    sdr_blob: bytes
    active_bits: tuple[int, ...]
    symbol_bits: tuple[int, ...]
    semantic_bits: tuple[int, ...]
    context_bits: tuple[int, ...]

    @field_validator("sdr_blob")
    @classmethod
    def _validate_blob_size(cls, value: bytes) -> bytes:
        if len(value) != 1024:
            raise ValueError(f"sdr_blob muss exakt 1024 Bytes lang sein, erhalten: {len(value)}")
        return value


class IndexCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    record_type: RecordType
    record_id: str
    score: float
    raw_overlap: int
    symbol_overlap: int
    semantic_overlap: int
    context_overlap: int


class AgentPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    agent_id: str
    max_trust_bucket: TrustBucket
    can_write: bool = True
    can_reconsolidate: bool = False
    can_unlearn: bool = False
    is_quarantined: bool = False
    rate_limit_per_min: int = Field(default=120, ge=0)
    updated_at: int


class ConflictLink(BaseModel):
    model_config = ConfigDict(frozen=True)

    conflict_id: str
    new_episode_id: str
    existing_target_id: str
    conflict_reason: str
    resolution_state: ConflictResolutionState = ConflictResolutionState.OPEN
    created_at: int


class ProvenanceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    record_type: RecordType
    record_id: str
    agent_id: str | None = None
    created_at: int | None = None
    trust_bucket: TrustBucket
    conflict_ids: tuple[str, ...] = Field(default_factory=tuple)


class RememberResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    accepted: bool
    episode_id: str | None = None
    dropped_by_predictive_coding: bool = False
    salience: float = Field(ge=0.0, le=1.0)
    trust_bucket: TrustBucket | None = None
    content_hash: str | None = None
    dg_separated: bool = False
    conflict_ids: tuple[str, ...] = Field(default_factory=tuple)


class RecallResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    semantic_triples: tuple[SemanticTriple, ...]
    reconstructed_gap_ratio: float = Field(ge=0.0, le=1.0)
    verdict: ConfidenceVerdict
    provenance: tuple[ProvenanceRecord, ...]
    completed_bits: tuple[int, ...] = Field(default_factory=tuple)
    corrupted_ids_detected: tuple[str, ...] = Field(default_factory=tuple)
    latency_ms: float = Field(ge=0.0)
    formatted_output: dict[str, Any] | None = None


class ConsolidationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    cycles_run: int = Field(ge=0)
    episodes_replayed: int = Field(ge=0)
    interleaved_semantic_nodes: int = Field(ge=0)
    nodes_upserted: int = Field(ge=0)
    edges_upserted: int = Field(ge=0)
    policies_created: int = Field(ge=0)
    policies_merged: int = Field(ge=0)
    trust_downgrades_blocked: int = Field(ge=0)
    corrupted_detected: int = Field(ge=0)
    sleep_cycle: dict[str, Any] | None = None


class ReconsolidateResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    episode_id: str
    new_content_hash: str
    trust_bucket: TrustBucket
    conflicts_resolved: tuple[str, ...] = Field(default_factory=tuple)
    semantic_nodes_updated: tuple[str, ...] = Field(default_factory=tuple)


class PruningResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    compressed_episodes: int = Field(ge=0)
    pruned_hippocampal_indices: int = Field(ge=0)
    pruned_semantic_edges: int = Field(ge=0)
    rolled_back: bool = False
    rollback_reason: str | None = None
    baseline_error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    post_prune_error_rate: float = Field(default=0.0, ge=0.0, le=1.0)


class UnlearnResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    tag: str
    deleted_episodes: int = Field(ge=0)
    deleted_semantic_nodes: int = Field(ge=0)
    cleaned_mixed_nodes: int = Field(ge=0)
    deleted_semantic_edges: int = Field(ge=0)
    cleaned_procedural_policies: int = Field(ge=0)
    wal_checkpoint_pages: tuple[int, int, int] = (0, 0, 0)


class ProceduralPolicySummary(BaseModel):
    model_config = ConfigDict(frozen=True)

    policy_id: str
    action_plan: list[dict[str, Any]]
    q_value: float
    success_rate: float
    execution_count: int
    stiffness: float
    source_episode_ids: tuple[str, ...]
    updated_at: int


class TemporalEventRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    episode_id: str
    agent_id: str
    event_timestamp: int
    created_at: int
    location: str | None = None
    session_id: str | None = None
    trust_bucket: TrustBucket
    status: EpisodeStatus = EpisodeStatus.ACTIVE
    summary: str | None = None
    triples: tuple[SemanticTriple, ...] = Field(default_factory=tuple)
    temporal_triples: tuple[dict[str, Any], ...] = Field(default_factory=tuple)
    prev_episode_id: str | None = None
    next_episode_id: str | None = None
    sequence_chain: tuple[str, ...] = Field(default_factory=tuple)


class ReasoningPathRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    seed_node_id: str
    node_ids: tuple[str, ...]
    node_labels: tuple[str, ...]
    relations: tuple[str, ...]
    edge_weights: tuple[float, ...]
    hops: int = Field(ge=0)
    path_score: float = Field(ge=0.0)
    min_trust_bucket: TrustBucket
    chain_text: str
    end_triples: tuple[SemanticTriple, ...] = Field(default_factory=tuple)

    @property
    def readable_chain(self) -> str:
        return self.chain_text


class QuantumWalkHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    node_id: str
    concept_label: str
    probability: float = Field(ge=0.0, le=1.0)
    trust_bucket: TrustBucket


class MultiHopReasoningResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    query_text: str | None = None
    seed_node_ids: tuple[str, ...] = Field(default_factory=tuple)
    paths: tuple[ReasoningPathRecord, ...] = Field(default_factory=tuple)
    quantum_walk_discoveries: tuple[QuantumWalkHit, ...] = Field(default_factory=tuple)
    visited_node_count: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)


class OpenConflictDetail(BaseModel):
    model_config = ConfigDict(frozen=True)

    conflict_id: str
    conflict_reason: str
    resolution_state: ConflictResolutionState
    created_at: int
    new_episode_id: str
    new_agent_id: str | None = None
    new_trust_bucket: TrustBucket
    new_summary: str | None = None
    new_location: str | None = None
    new_triples: tuple[SemanticTriple, ...] = Field(default_factory=tuple)
    existing_target_id: str
    existing_target_type: RecordType
    existing_trust_bucket: TrustBucket | None = None
    existing_summary: str | None = None
    existing_location: str | None = None
    existing_triples: tuple[SemanticTriple, ...] = Field(default_factory=tuple)


class ConflictResolutionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    conflict_id: str
    decision: str
    resolution_state: ConflictResolutionState
    quarantined_episode_id: str | None = None
    reconsolidated_target_id: str | None = None
    affected_triple_ids: tuple[str, ...] = Field(default_factory=tuple)
    audit_log_id: int | None = None


def canonical_json(data: Any) -> str:
    """Deterministische JSON-Serialisierung ohne Whitespace- oder Key-Order-Varianz."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_episode_content_hash(
    episode_id: str,
    sdr_blob: bytes,
    canonical_triples: list[SemanticTriple] | list[dict[str, Any]],
    agent_id: str,
    trust_bucket: TrustBucket | str,
    created_at: int,
    context_meta: ContextMetadata | dict[str, Any],
    algorithm: str = "sha256",
) -> str:
    """Berechnet den kanonischen Content-Hash (Standard: SHA-256) mit längenpräfigiertem Framing."""
    triples_payload = [
        t.model_dump(mode="json") if isinstance(t, SemanticTriple) else t
        for t in canonical_triples
    ]
    ctx_payload = (
        context_meta.model_dump(mode="json")
        if isinstance(context_meta, ContextMetadata)
        else context_meta
    )
    trust_str = trust_bucket.value if isinstance(trust_bucket, TrustBucket) else str(trust_bucket)

    frames: list[bytes] = [
        episode_id.encode("utf-8"),
        sdr_blob,
        canonical_json(triples_payload).encode("utf-8"),
        agent_id.encode("utf-8"),
        trust_str.encode("ascii"),
        str(created_at).encode("ascii"),
        canonical_json(ctx_payload).encode("utf-8"),
    ]

    algo = algorithm.strip().lower()
    if algo == "sha256":
        hasher = hashlib.sha256()
    elif algo == "sha3_256":
        hasher = hashlib.sha3_256()
    elif algo == "blake2b":
        hasher = hashlib.blake2b(digest_size=32)
    else:
        raise ValueError(f"Nicht unterstützter Hash-Algorithmus: {algorithm!r}")

    for frame in frames:
        hasher.update(struct.pack(">I", len(frame)))
        hasher.update(frame)
    return hasher.hexdigest()
