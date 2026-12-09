from __future__ import annotations

import hmac
import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from synapse_cls.core.engine import (
    EpisodeNotFoundError,
    GovernanceDeniedError,
    RateLimitExceededError,
    SynapseEngine,
)
from synapse_cls.core.extensions import (
    build_agent_briefing,
    export_knowledge_markdown,
    list_open_conflicts_detailed,
    multi_hop_reason,
    recall_temporal_window,
    resolve_conflict,
)
from synapse_cls.core.formatter import format_memory_output
from synapse_cls.core.temporal_models import (
    AgentRolePreset,
    MemoryPresetConfig,
    TemporalSemanticTriple,
)
from synapse_cls.models import (
    AgentPolicy,
    AuditOperation,
    ConflictLink,
    ConflictResolutionResult,
    ConflictResolutionState,
    ConsolidationResult,
    ContextMetadata,
    MultiHopReasoningResult,
    OpenConflictDetail,
    ProceduralPolicySummary,
    PruningResult,
    RecallResult,
    ReconsolidateResult,
    RememberResult,
    SemanticTriple,
    TemporalEventRecord,
    TrustBucket,
    UnlearnResult,
)
from synapse_cls.ops import sync_obsidian_vault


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
    auto_extract: bool = True
    ttl_seconds: float | None = Field(default=None, gt=0.0)
    role_preset: AgentRolePreset | str | None = None


class RecallRequest(BaseModel):
    query_text: str | None = None
    symbols: list[str] | dict[str, Any] | None = None
    triples: list[SemanticTriple] | None = None
    context: ContextMetadata | None = None
    top_k: int = Field(default=5, ge=1, le=100)
    include_history: bool = False
    output_format: Literal["auto", "markdown", "yaml", "json", "toon"] | None = None
    format_purpose: str = "rules_or_briefing"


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


class MultiHopReasonRequest(BaseModel):
    query_text: str | None = None
    symbols: list[str] | None = None
    max_hops: int = Field(default=3, ge=1, le=5)
    min_edge_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    max_paths: int = Field(default=10, ge=1, le=50)
    use_quantum_walk: bool | None = None
    evolution_time: float = Field(default=1.5, gt=0.0, le=50.0)


class QuantumConfigUpdateRequest(BaseModel):
    agent_id: str = "system_admin"
    semantic_backend: Literal["auto", "onnx", "ngram"] | None = None
    semantic_model_name: str | None = None
    semantic_local_files_only: bool | None = None
    use_low_rank_projection: bool | None = None
    low_rank_bond_dim: int | None = Field(default=None, ge=4, le=128)
    use_phasor_binding: bool | None = None
    phasor_dim: int | None = Field(default=None, ge=64, le=4096)
    use_qubo_replay: bool | None = None
    qubo_redundancy_weight: float | None = Field(default=None, ge=0.0, le=2.0)
    use_quantum_walk_reasoning: bool | None = None
    quantum_walk_max_subgraph: int | None = Field(default=None, ge=8, le=128)
    use_sdr_margin_guard: bool | None = None
    margin_guard_threshold: float | None = None
    hash_algorithm: Literal["sha256", "sha3_256", "blake2b"] | None = None


class ConflictResolveRequest(BaseModel):
    agent_id: str
    conflict_id: str
    decision: Literal[
        "keep_existing_quarantine_new",
        "accept_new_reconsolidate",
        "keep_both_separate",
    ]
    confirmed_triples: list[SemanticTriple] | None = None


class PresetUpdateRequest(BaseModel):
    preset_name: Literal["synapse_cls", "mem0_add_update", "graphiti_bitemporal", "letta_sleep"]
    auto_supersede_functional: bool | None = None
    keep_invalidated_history: bool | None = None
    recency_half_life_hours: float | None = Field(default=None, gt=0.0)
    enable_sleep_llm: bool | None = None
    sleep_idle_seconds: int | None = Field(default=None, ge=1)
    soft_delete_grace_hours: float | None = Field(default=None, ge=0.0)
    output_format: Literal["auto", "markdown", "yaml", "json", "toon"] | None = None


class HypothesisReviewRequest(BaseModel):
    agent_id: str
    approve: bool = True


class PolicySelectRequest(BaseModel):
    context_cues: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    goal: str = ""
    top_k: int = Field(default=1, ge=1, le=20)


def _build_quantum_status_payload(engine: SynapseEngine) -> dict[str, Any]:
    sem_enc = engine.encoder.semantic_encoder
    return {
        "semantic_backend": sem_enc.backend_name,
        "low_rank_enabled": sem_enc.low_rank_enabled,
        "low_rank_compression_ratio": round(sem_enc.compression_ratio, 4),
        "embedding_cache_size": sem_enc.cache_size,
        "phasor_active": engine.phasor_space is not None,
        "phasor_dim": (
            engine.phasor_space.dim
            if engine.phasor_space is not None
            else engine.config.quantum.phasor_dim
        ),
        "margin_guard": {
            "enabled": engine.margin_guard is not None,
            "ready": engine.margin_guard.is_ready if engine.margin_guard is not None else False,
            "pos_updates": engine.margin_guard.pos_updates if engine.margin_guard is not None else 0,
            "neg_updates": engine.margin_guard.neg_updates if engine.margin_guard is not None else 0,
        },
        "config": engine.config.quantum.model_dump(mode="json"),
    }


def _extract_bearer_token(auth_header: str | None) -> str | None:
    if not auth_header:
        return None
    parts = auth_header.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def create_app(
    engine: SynapseEngine,
    *,
    api_token: str | None = None,
    require_auth: bool = False,
    vault_dir: Path | str | None = None,
) -> FastAPI:
    raw_token = api_token if api_token is not None else os.environ.get("SYNAPSE_API_TOKEN", "")
    effective_token = raw_token.strip() or None
    if require_auth and not effective_token:
        raise ValueError("SYNAPSE_API_TOKEN ist erforderlich, wenn API-Authentifizierung aktiv ist.")
    auth_enabled = effective_token is not None or require_auth

    env_vault = os.environ.get("SYNAPSE_VAULT_DIR", "").strip()
    configured_vault: Path | None = (
        Path(vault_dir).expanduser().resolve()
        if vault_dir is not None
        else (Path(env_vault).expanduser().resolve() if env_vault else None)
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if not engine._initialized:
            engine.initialize(hydrate=True)
        engine.start_sleep_scheduler(poll_interval_seconds=1.0)
        try:
            yield
        finally:
            engine.stop_sleep_scheduler()

    app = FastAPI(title="SYNAPSE-CLS API", version="5.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if auth_enabled:

        @app.middleware("http")
        async def _bearer_auth_middleware(request: Request, call_next: Any) -> Response:
            if request.method == "OPTIONS" or request.url.path == "/health":
                return await call_next(request)
            provided = _extract_bearer_token(request.headers.get("authorization"))
            if (
                effective_token is None
                or provided is None
                or not hmac.compare_digest(
                    provided.encode("utf-8"),
                    effective_token.encode("utf-8"),
                )
            ):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized"},
                    headers={"WWW-Authenticate": "Bearer"},
                )
            return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, Any]:
        if auth_enabled:
            return {"status": "ok"}
        return {
            "status": "ok",
            "version": "5.0.0",
            "preset": engine.config.preset.name,
            "semantic_backend": engine.encoder.semantic_encoder.backend_name,
            "sleep_scheduler_running": bool(
                engine._sleep_scheduler is not None and engine._sleep_scheduler.is_running
            ),
            "indexed_entries": len(engine.index),
            "working_memory_slots": len(engine.working_memory),
            "ca3_active_episodes": engine.hippocampus.active_episode_count(),
            "ca3_pairs": engine.hippocampus.ca3_pair_count(),
            "semantic_nodes": len(engine.semantic_memory.list_nodes()),
            "procedural_policies": len(engine.procedural_memory),
        }

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        open_conflicts = engine.list_conflicts(state=ConflictResolutionState.OPEN, limit=500)
        return {
            "semantic_backend": engine.encoder.semantic_encoder.backend_name,
            "hms_trace_count": engine.hippocampus.active_episode_count(),
            "ca3_pair_refcount_size": engine.hippocampus.ca3_pair_count(),
            "nsm_node_count": len(engine.semantic_memory.list_nodes()),
            "nsm_edge_count": len(engine.semantic_memory.list_edges()),
            "bgpm_policy_count": len(engine.procedural_memory),
            "wm_slot_count": len(engine.working_memory),
            "conflict_trace_count": len(open_conflicts),
            "indexed_entries": len(engine.index),
            "preset": engine.config.preset.name,
        }

    @app.get("/api/episodes/recent")
    def api_recent_episodes(limit: int = Query(default=20, ge=1, le=200)) -> dict[str, Any]:
        if not engine._initialized:
            engine.initialize(hydrate=True)
        now_iso = engine._now_iso()
        open_conflict_targets = {
            c.new_episode_id for c in engine.list_conflicts(state=ConflictResolutionState.OPEN, limit=500)
        }
        episodes: list[dict[str, Any]] = []
        with engine.storage.read_connection(consistent_snapshot=True) as rconn:
            rows = rconn.execute(
                """
                SELECT episode_id, agent_id, created_at, trust_bucket, status,
                       raw_text, triples_json, tags_json, replay_priority, consolidation_stage
                FROM episodic_traces
                WHERE soft_deleted_at_iso IS NULL
                  AND (expires_at_iso IS NULL OR expires_at_iso > ?)
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (now_iso, limit),
            ).fetchall()
            for r in rows:
                ep_id = str(r["episode_id"])
                ep_status = str(r["status"])
                if ep_status in ("QUARANTINED", "CORRUPTED"):
                    ver_status = "QUARANTINED"
                elif ep_id in open_conflict_targets:
                    ver_status = "CONFLICTING"
                else:
                    tb = TrustBucket(str(r["trust_bucket"]))
                    ver_status = "VERIFIED" if tb.rank >= TrustBucket.VERIFIED_AGENT.rank else "UNVERIFIED"
                triples_raw = json.loads(r["triples_json"]) if r["triples_json"] else []
                tags_raw = json.loads(r["tags_json"]) if r["tags_json"] else []
                created_sec = int(r["created_at"])
                episodes.append(
                    {
                        "trace_id": ep_id,
                        "created_at_ms": created_sec * 1000 if created_sec < 10_000_000_000 else created_sec,
                        "source_origin": str(r["agent_id"]),
                        "verification_status": ver_status,
                        "source_trust_tier": TrustBucket(str(r["trust_bucket"])).default_ca3_weight,
                        "summary": str(r["raw_text"] or ""),
                        "triples": [
                            {
                                "subject": str(t.get("subject", "")),
                                "predicate": str(t.get("predicate", "")),
                                "object": str(t.get("object", "")),
                                "source_trace_id": ep_id,
                            }
                            for t in triples_raw
                            if isinstance(t, dict)
                        ],
                        "tags": [str(tag) for tag in tags_raw],
                        "salience": float(r["replay_priority"]),
                        "consolidated": float(r["consolidation_stage"]) > 0.0,
                    }
                )
        return {"episodes": episodes}

    @app.post("/api/policy/select")
    def api_select_policy(req: PolicySelectRequest) -> dict[str, Any]:
        cues = [*req.context_cues, *req.tags]
        query_text = req.goal.strip() or (" ".join(cues) if cues else None)
        if not query_text and not cues:
            return {"policy": None}
        sdr = engine.encoder.encode(text=query_text, symbols=cues or None)
        matches = engine.procedural_memory.match_policies(
            sdr.active_bits,
            min_overlap=1,
            top_k=req.top_k,
        )
        if not matches:
            return {"policy": None}
        best_pol, _score = matches[0]
        summary = best_pol.to_summary()
        action_seq = [
            json.dumps(step, ensure_ascii=False) if isinstance(step, dict) else str(step)
            for step in summary.action_plan
        ]
        return {
            "policy": {
                "policy_id": summary.policy_id,
                "expected_reward": summary.q_value,
                "action_sequence": action_seq,
                "trigger_tags": list(summary.source_episode_ids),
            }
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
                auto_extract=req.auto_extract,
                ttl_seconds=req.ttl_seconds,
                role_preset=req.role_preset,
            )
        except RateLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/recall", response_model=RecallResult)
    def recall(req: RecallRequest) -> RecallResult:
        return engine.retrieve_and_reconstruct(
            query_text=req.query_text,
            symbols=req.symbols,
            triples=req.triples,
            context=req.context,
            top_k=req.top_k,
            include_history=req.include_history,
            output_format=req.output_format,
            format_purpose=req.format_purpose,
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
            res = engine.unlearn_tag(
                agent_id=req.agent_id,
                tag=req.tag,
                checkpoint_wal=req.checkpoint_wal,
            )
            if configured_vault is not None:
                sync_obsidian_vault(engine, configured_vault)
            return res
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/sleep", response_model=ConsolidationResult)
    def sleep(req: SleepRequest) -> ConsolidationResult:
        res = engine.consolidate_and_replay(
            batch_size=req.batch_size,
            consolidation_step=req.consolidation_step,
            cycles=req.cycles,
        )
        if configured_vault is not None:
            sync_obsidian_vault(engine, configured_vault)
        return res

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

    # ------------------------------------------------------------------
    # v4.0 Kognitive Erweiterungen & Adaptiver Formatter
    # ------------------------------------------------------------------

    @app.get("/api/timeline", response_model=list[TemporalEventRecord])
    def timeline(
        start_ts: int = Query(...),
        end_ts: int = Query(...),
        location: str | None = Query(default=None),
        include_quarantined: bool = Query(default=False),
        limit: int = Query(default=25, ge=1, le=250),
    ) -> list[TemporalEventRecord]:
        return recall_temporal_window(
            engine,
            start_ts=start_ts,
            end_ts=end_ts,
            location=location,
            include_quarantined=include_quarantined,
            limit=limit,
        )

    @app.post("/api/reason", response_model=MultiHopReasoningResult)
    def reason(req: MultiHopReasonRequest) -> MultiHopReasoningResult:
        return multi_hop_reason(
            engine,
            query_text=req.query_text,
            symbols=req.symbols,
            max_hops=req.max_hops,
            min_edge_weight=req.min_edge_weight,
            max_paths=req.max_paths,
            use_quantum_walk=req.use_quantum_walk,
            evolution_time=req.evolution_time,
        )

    @app.get("/api/quantum/status")
    def get_quantum_status() -> dict[str, Any]:
        return _build_quantum_status_payload(engine)

    @app.post("/api/quantum/config")
    def update_quantum_config(req: QuantumConfigUpdateRequest) -> dict[str, Any]:
        policy = engine.get_agent_policy(req.agent_id)
        if (
            policy is None
            or policy.is_quarantined
            or policy.max_trust_bucket.rank < TrustBucket.SYSTEM_UI.rank
        ):
            engine._log_governance_denial(
                req.agent_id,
                "QUANTUM_CONFIG_UPDATE",
                "INSUFFICIENT_PRIVILEGES",
            )
            raise HTTPException(
                status_code=403,
                detail=f"{req.agent_id!r} besitzt keine Berechtigung zur Änderung der Quantum-Konfiguration.",
            )
        updates = req.model_dump(exclude={"agent_id"}, exclude_none=True)
        try:
            engine.set_quantum_config(updates)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _build_quantum_status_payload(engine)

    @app.get("/api/conflicts/detailed", response_model=list[OpenConflictDetail])
    def conflicts_detailed(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[OpenConflictDetail]:
        return list_open_conflicts_detailed(engine, limit=limit)

    @app.post("/api/conflicts/resolve", response_model=ConflictResolutionResult)
    def resolve_memory_conflict(req: ConflictResolveRequest) -> ConflictResolutionResult:
        try:
            return resolve_conflict(
                engine,
                agent_id=req.agent_id,
                conflict_id=req.conflict_id,
                decision=req.decision,
                confirmed_triples=req.confirmed_triples,
            )
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except EpisodeNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/briefing", response_class=PlainTextResponse)
    def briefing(max_chars: int = Query(default=2400, ge=64, le=32000)) -> PlainTextResponse:
        return PlainTextResponse(build_agent_briefing(engine, max_chars=max_chars))

    @app.get("/api/export/markdown")
    def export_markdown() -> Response:
        md = export_knowledge_markdown(engine)
        return Response(
            content=md,
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="synapse_knowledge.md"'},
        )

    @app.get("/preset", response_model=MemoryPresetConfig)
    def get_preset() -> MemoryPresetConfig:
        return engine.config.preset

    @app.post("/preset", response_model=MemoryPresetConfig)
    def set_preset(req: PresetUpdateRequest) -> MemoryPresetConfig:
        try:
            return engine.set_memory_preset(
                req.preset_name,
                auto_supersede_functional=req.auto_supersede_functional,
                keep_invalidated_history=req.keep_invalidated_history,
                recency_half_life_hours=req.recency_half_life_hours,
                enable_sleep_llm=req.enable_sleep_llm,
                sleep_idle_seconds=req.sleep_idle_seconds,
                soft_delete_grace_hours=req.soft_delete_grace_hours,
                output_format=req.output_format,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/hypotheses", response_model=list[TemporalSemanticTriple])
    def list_hypotheses(
        status: str | None = Query(default="hypothesis"),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[TemporalSemanticTriple]:
        return engine.list_hypotheses(status=status, limit=limit)

    @app.post("/api/hypotheses/{triple_id}/review", response_model=TemporalSemanticTriple)
    def review_hypothesis(triple_id: str, req: HypothesisReviewRequest) -> TemporalSemanticTriple:
        try:
            return engine.approve_hypothesis(
                agent_id=req.agent_id,
                triple_id=triple_id,
                approve=req.approve,
            )
        except GovernanceDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except EpisodeNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/formatted-export")
    def formatted_export(
        format: Literal["auto", "markdown", "yaml", "json", "toon"] = Query(default="auto"),
        purpose: str = Query(default="rules_or_briefing"),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        if not engine._initialized:
            engine.initialize(hydrate=True)
        now_iso = engine._now_iso()
        triples: list[TemporalSemanticTriple] = []
        with engine.storage.read_connection(consistent_snapshot=True) as rconn:
            rows = rconn.execute(
                """
                SELECT triple_id, subject, predicate, object, tags_json, functional, negated,
                       created_at_iso, last_verified_iso, valid_from_iso, valid_to_iso,
                       expires_at_iso, soft_deleted_at_iso, trust_tier, provenance,
                       source_episode_id, superseded_by_id, status
                FROM temporal_triples
                WHERE status = 'active'
                  AND soft_deleted_at_iso IS NULL
                  AND (expires_at_iso IS NULL OR expires_at_iso > ?)
                ORDER BY valid_from_iso DESC
                LIMIT ?
                """,
                (now_iso, limit),
            ).fetchall()
            for r in rows:
                triples.append(
                    TemporalSemanticTriple(
                        triple_id=str(r["triple_id"]),
                        subject=str(r["subject"]),
                        predicate=str(r["predicate"]),
                        obj=str(r["object"]),
                        tags=tuple(str(x) for x in json.loads(r["tags_json"])),
                        functional=bool(r["functional"]),
                        negated=bool(r["negated"]),
                        created_at_iso=str(r["created_at_iso"]),
                        last_verified_iso=str(r["last_verified_iso"]),
                        valid_from_iso=str(r["valid_from_iso"]),
                        valid_to_iso=r["valid_to_iso"],
                        expires_at_iso=r["expires_at_iso"],
                        soft_deleted_at_iso=r["soft_deleted_at_iso"],
                        trust_tier=float(r["trust_tier"]),
                        provenance=str(r["provenance"]),
                        source_trace_id=str(r["source_episode_id"]),
                        superseded_by_id=r["superseded_by_id"],
                        status=str(r["status"]),  # type: ignore[arg-type]
                    )
                )
        if not triples:
            fallback: list[SemanticTriple] = []
            for node in engine.semantic_memory.list_nodes():
                fallback.extend(node.canonical_triples)
            return format_memory_output(fallback[:limit], mode=format, purpose=purpose)
        return format_memory_output(triples, mode=format, purpose=purpose)

    @app.post("/api/obsidian/sync")
    def obsidian_sync() -> dict[str, Any]:
        if configured_vault is None:
            raise HTTPException(
                status_code=400,
                detail="Kein Obsidian-Vault konfiguriert (SYNAPSE_VAULT_DIR setzen).",
            )
        summary = sync_obsidian_vault(engine, configured_vault)
        return {"status": "ok", **summary}

    return app
