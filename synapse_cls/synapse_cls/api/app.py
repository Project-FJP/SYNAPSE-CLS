from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from synapse_cls.core.engine import (
    EpisodeNotFoundError,
    GovernanceDeniedError,
    RateLimitExceededError,
    SynapseEngine,
)
from synapse_cls.models import (
    AgentPolicy,
    AuditOperation,
    ConflictLink,
    ConflictResolutionState,
    ConsolidationResult,
    ContextMetadata,
    ProceduralPolicySummary,
    PruningResult,
    RecallResult,
    ReconsolidateResult,
    RememberResult,
    SemanticTriple,
    TrustBucket,
    UnlearnResult,
)


class RememberRequest(BaseModel):
    agent_id: str
    text: str | None = None
    symbols: list[str] | dict[str, Any] | None = None
    triples: list[SemanticTriple] | None = None
    context: ContextMetadata | None = None
    tags: list[str] | None = None
    requested_trust: TrustBucket | None = None
    episode_id: str | None = None
    prev_episode_id: str | None = None
    replay_priority: float = 0.5
    is_protected: bool = False


class RecallRequest(BaseModel):
    query_text: str | None = None
    symbols: list[str] | dict[str, Any] | None = None
    triples: list[SemanticTriple] | None = None
    context: ContextMetadata | None = None
    top_k: int = Field(default=5, ge=1, le=100)


class ReconsolidateRequest(BaseModel):
    agent_id: str
    target_episode_id: str
    new_triples: list[SemanticTriple]
    new_text: str | None = None
    new_symbols: list[str] | dict[str, Any] | None = None
    new_context: ContextMetadata | None = None
    conflict_id: str | None = None


class UnlearnRequest(BaseModel):
    agent_id: str
    tag: str = Field(min_length=1)
    checkpoint_wal: bool = True


class SleepRequest(BaseModel):
    batch_size: int = Field(default=50, ge=1, le=1000)
    consolidation_step: float = Field(default=0.5, gt=0.0, le=1.0)
    cycles: int = Field(default=1, ge=1, le=20)


class PruneRequest(BaseModel):
    agent_id: str = "system_admin"
    retention_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    compress_only: bool = False


class AgentPolicyUpdateRequest(BaseModel):
    admin_agent_id: str = "system_admin"
    max_trust_bucket: TrustBucket | None = None
    can_write: bool | None = None
    can_reconsolidate: bool | None = None
    can_unlearn: bool | None = None
    is_quarantined: bool | None = None
    rate_limit_per_min: int | None = Field(default=None, ge=0)


def create_app(engine: SynapseEngine) -> FastAPI:
    app = FastAPI(title="SYNAPSE-CLS API", version="0.1.0")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "indexed_entries": len(engine.index),
            "working_memory_slots": len(engine.working_memory),
            "ca3_active_episodes": engine.hippocampus.active_episode_count(),
            "ca3_pairs": engine.hippocampus.ca3_pair_count(),
            "semantic_nodes": len(engine.semantic_memory.list_nodes()),
            "procedural_policies": len(engine.procedural_memory),
        }

    @app.post("/remember", response_model=RememberResult)
    def remember(req: RememberRequest) -> RememberResult:
        try:
            return engine.encode_episode(
                agent_id=req.agent_id,
                text=req.text,
                symbols=req.symbols,
                triples=req.triples,
                context=req.context,
                tags=req.tags,
                requested_trust=req.requested_trust,
                episode_id=req.episode_id,
                prev_episode_id=req.prev_episode_id,
                replay_priority=req.replay_priority,
                is_protected=req.is_protected,
            )
        except RateLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/recall", response_model=RecallResult)
    def recall(req: RecallRequest) -> RecallResult:
        return engine.retrieve_and_reconstruct(
            query_text=req.query_text,
            symbols=req.symbols,
            triples=req.triples,
            context=req.context,
            top_k=req.top_k,
        )

    @app.post("/reconsolidate", response_model=ReconsolidateResult)
    def reconsolidate(req: ReconsolidateRequest) -> ReconsolidateResult:
        try:
            return engine.reconsolidate(
                agent_id=req.agent_id,
                target_episode_id=req.target_episode_id,
                new_triples=req.new_triples,
                new_text=req.new_text,
                new_symbols=req.new_symbols,
                new_context=req.new_context,
                conflict_id=req.conflict_id,
            )
        except EpisodeNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/unlearn", response_model=UnlearnResult)
    def unlearn(req: UnlearnRequest) -> UnlearnResult:
        try:
            return engine.unlearn_tag(
                agent_id=req.agent_id,
                tag=req.tag,
                checkpoint_wal=req.checkpoint_wal,
            )
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/sleep", response_model=ConsolidationResult)
    def sleep(req: SleepRequest) -> ConsolidationResult:
        return engine.consolidate_and_replay(
            batch_size=req.batch_size,
            consolidation_step=req.consolidation_step,
            cycles=req.cycles,
        )

    @app.post("/prune", response_model=PruningResult)
    def prune(req: PruneRequest) -> PruningResult:
        try:
            return engine.execute_pruning_cycle(
                agent_id=req.agent_id,
                retention_threshold=req.retention_threshold,
                compress_only=req.compress_only,
            )
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/conflicts", response_model=list[ConflictLink])
    def conflicts(
        state: ConflictResolutionState | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[ConflictLink]:
        return engine.list_conflicts(state=state, limit=limit)

    @app.get("/audit")
    def audit(
        operation: AuditOperation | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        return engine.list_audit_log(limit=limit, operation=operation)

    @app.get("/policies/procedural", response_model=list[ProceduralPolicySummary])
    def procedural_policies() -> list[ProceduralPolicySummary]:
        return [p.to_summary() for p in engine.procedural_memory.list_policies()]

    @app.get("/agents/{agent_id}/policy", response_model=AgentPolicy)
    def get_policy(agent_id: str) -> AgentPolicy:
        pol = engine.get_agent_policy(agent_id)
        if pol is None:
            raise HTTPException(status_code=404, detail=f"Agent {agent_id!r} nicht gefunden.")
        return pol

    @app.put("/agents/{agent_id}/policy", response_model=AgentPolicy)
    def put_policy(agent_id: str, req: AgentPolicyUpdateRequest) -> AgentPolicy:
        try:
            return engine.update_agent_policy(
                admin_agent_id=req.admin_agent_id,
                target_agent_id=agent_id,
                max_trust_bucket=req.max_trust_bucket,
                can_write=req.can_write,
                can_reconsolidate=req.can_reconsolidate,
                can_unlearn=req.can_unlearn,
                is_quarantined=req.is_quarantined,
                rate_limit_per_min=req.rate_limit_per_min,
            )
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    return app
