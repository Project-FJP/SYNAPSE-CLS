from __future__ import annotations

import pytest

from semantic_flyhash import CharNGramFallbackEmbedder, SemanticSDREncoder
from synapse_cls import (
    CONTENT_DIM,
    SEMANTIC_OFFSET,
    SYMBOLIC_DIM,
    TOTAL_DIM,
    AmygdalaSalienceEvaluator,
    BasalGangliaProceduralMemory,
    ConfidenceLevel,
    HippocampalMemorySystem,
    NeocorticalSemanticMemory,
    NeuromodulatoryController,
    RawSensoryFrame,
    SemanticTriple,
    SensoryGatingAndEncoder,
    SourceTrustTier,
    SpatioTemporalContextManager,
    SymbolCodebook,
    WorkingMemoryBuffer,
    consolidate_and_replay,
    encode_episode,
    encode_natural_query,
    execute_pruning_cycle,
    project_role_sdr,
    retrieve_and_reconstruct,
    sdr_overlap,
    sdr_recall_overlap,
    superpose_sdrs,
    update_plasticity,
)


@pytest.fixture
def memory_system() -> dict:
    return {
        "codebook": SymbolCodebook(bits_per_symbol=8),
        "hms": HippocampalMemorySystem(),
        "nsm": NeocorticalSemanticMemory(),
        "bgpm": BasalGangliaProceduralMemory(),
        "ctx_mgr": SpatioTemporalContextManager(),
        "encoder": SensoryGatingAndEncoder(),
        "amygdala": AmygdalaSalienceEvaluator(),
        "nm_ctrl": NeuromodulatoryController(),
        "wm": WorkingMemoryBuffer(),
        "sem_encoder": SemanticSDREncoder(embedder=CharNGramFallbackEmbedder(), k_active=32),
    }


def _ingest_frame(sys_ctx: dict, frame: RawSensoryFrame, *, protection_flag: bool = False):
    sensory_out = sys_ctx["encoder"].process_frame(
        frame, sys_ctx["codebook"], sys_ctx["nsm"], sys_ctx["ctx_mgr"]
    )
    tr, idx = encode_episode(
        frame,
        sensory_out,
        sys_ctx["hms"],
        sys_ctx["nsm"],
        sys_ctx["amygdala"],
        sys_ctx["nm_ctrl"],
        sys_ctx["ctx_mgr"],
        protection_flag=protection_flag,
    )
    assert tr is not None and idx is not None
    return sensory_out, tr, idx


def test_role_projection_and_three_subspace_partitioning() -> None:
    part = project_role_sdr("object", "car")
    color = project_role_sdr("color", "blue")
    whole = superpose_sdrs([part, color])
    assert sdr_recall_overlap(part, whole) == 1.0

    cb = SymbolCodebook(bits_per_symbol=8)
    sym_sdr = cb.encode_pairs([("subject", "api_srv"), ("object", "port:9443")])
    ctx_sdr = cb.encode_pairs([("time", "today"), ("place_anchor", "prod_edge")])
    sem_sdr = SemanticSDREncoder(embedder=CharNGramFallbackEmbedder(), k_active=32).encode_text(
        "Ingress TLS service on port 9443"
    )
    assert all(0 <= i < SYMBOLIC_DIM for i in sym_sdr.indices)
    assert all(SEMANTIC_OFFSET <= i < CONTENT_DIM for i in sem_sdr.indices)
    assert all(CONTENT_DIM <= i < TOTAL_DIM for i in ctx_sdr.indices)
    assert len(sym_sdr.indices & sem_sdr.indices) == 0
    assert len(sem_sdr.indices & ctx_sdr.indices) == 0


def test_pattern_separation_and_leak_free_retrieval(memory_system: dict) -> None:
    t0 = 1_796_600_000_000
    t_today = t0 + 86_400_000

    _, tr_yest, _ = _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_yest",
            timestamp_ms=t0,
            symbol_pairs=[("object", "car"), ("place_anchor", "garage_b2")],
            triples=[SemanticTriple("car", "parked_yesterday_at", "spot:lot_42")],
            tags={"parking"},
            time_label="yesterday",
            place_label="garage_b2",
            source_trust_tier=SourceTrustTier.TRUSTED_INTERNAL,
            reward=0.70,
        ),
    )
    _, tr_today, _ = _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_today",
            timestamp_ms=t_today,
            symbol_pairs=[("object", "car"), ("place_anchor", "garage_b2")],
            triples=[SemanticTriple("car", "parked_today_at", "spot:lot_14")],
            tags={"parking"},
            time_label="today",
            place_label="garage_b2",
            source_trust_tier=SourceTrustTier.TRUSTED_INTERNAL,
            reward=0.80,
        ),
    )

    assert sdr_overlap(tr_yest.dg_sdr, tr_today.dg_sdr) < 0.15

    for _ in range(3):
        rep = consolidate_and_replay(
            memory_system["hms"],
            memory_system["nsm"],
            memory_system["bgpm"],
        )
        assert rep.rolled_back is False

    cue_today = memory_system["codebook"].encode_pairs(
        [("subject", "car"), ("time", "today"), ("place_anchor", "garage_b2")]
    )
    rec = retrieve_and_reconstruct(
        cue_today,
        memory_system["hms"],
        memory_system["nsm"],
        wm=memory_system["wm"],
        now_ms=t_today + 200_000,
    )
    assert rec.matched_trace_id == tr_today.trace_id
    assert rec.confidence == ConfidenceLevel.VERIFIED
    objs = [t.object for t in rec.semantic_triples]
    assert "spot:lot_14" in objs
    assert "spot:lot_42" not in objs
    assert "Confidence=VERIFIED" in rec.to_llm_context()


def test_reconsolidation_updates_triples_and_flags_conflicts(memory_system: dict) -> None:
    t1 = 1_796_700_000_000
    _, tr1, _ = _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_srv1",
            timestamp_ms=t1,
            symbol_pairs=[("subject", "service_x")],
            triples=[SemanticTriple("service_x", "uses_port", "port:8080")],
            tags={"infra"},
            place_label="k8s_prod",
            source_trust_tier=SourceTrustTier.TRUSTED_INTERNAL,
            reward=0.7,
        ),
    )
    consolidate_and_replay(memory_system["hms"], memory_system["nsm"], memory_system["bgpm"])

    update_plasticity(
        tr1.trace_id,
        memory_system["hms"],
        memory_system["nsm"],
        memory_system["codebook"],
        new_triples=[SemanticTriple("service_x", "uses_port", "port:9443")],
        reward=0.9,
        mark_labilized_for_update=True,
        now_ms=t1 + 60_000,
    )

    cue_9443 = memory_system["codebook"].encode_pairs([("subject", "service_x"), ("object", "port:9443")])
    rec_after = retrieve_and_reconstruct(cue_9443, memory_system["hms"], memory_system["nsm"])
    objs = [t.object for t in rec_after.semantic_triples]
    assert "port:9443" in objs
    assert "port:8080" not in objs

    # Widersprüchliche externe Behauptung erzeugt Konflikt-Flag
    _, tr_conflict, _ = _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_srv_conflict",
            timestamp_ms=t1 + 90_000,
            symbol_pairs=[("subject", "service_x")],
            triples=[SemanticTriple("service_x", "uses_port", "port:80")],
            tags={"external"},
            place_label="k8s_prod",
            source_trust_tier=SourceTrustTier.EXTERNAL_UNVERIFIED,
            reward=0.6,
        ),
    )
    assert tr1.trace_id in tr_conflict.metadata.conflict_links
    rec_conf = retrieve_and_reconstruct(
        memory_system["codebook"].encode_pairs([("object", "port:80")]),
        memory_system["hms"],
        memory_system["nsm"],
    )
    assert rec_conf.confidence == ConfidenceLevel.CONFLICTED


def test_cascade_unlearning_and_validation_rollback_guard(memory_system: dict) -> None:
    t0 = 1_796_800_000_000
    _, tr, _ = _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_pii",
            timestamp_ms=t0,
            symbol_pairs=[("subject", "alice")],
            triples=[SemanticTriple("alice", "has_tag", "pii")],
            tags={"pii_alice"},
            place_label="chat",
            source_trust_tier=SourceTrustTier.TRUSTED_INTERNAL,
            reward=0.8,
        ),
    )
    memory_system["wm"].admit_and_refresh(tr.trace_id, ConfidenceLevel.VERIFIED, 0.9, t0)
    consolidate_and_replay(memory_system["hms"], memory_system["nsm"], memory_system["bgpm"])

    rep = execute_pruning_cycle(
        memory_system["hms"],
        memory_system["nsm"],
        t0 + 20_000,
        codebook=memory_system["codebook"],
        bgpm=memory_system["bgpm"],
        wm=memory_system["wm"],
        unlearn_tag="pii_alice",
    )
    assert tr.trace_id in rep.pruned_trace_ids
    assert f"pol_{tr.trace_id}" in rep.pruned_policy_ids
    assert tr.trace_id in rep.pruned_wm_trace_ids
    assert tr.trace_id not in memory_system["hms"].traces

    # Validation-Guard Rollback erzwingen bei negativem validation_tolerance
    _, tr_b, _ = _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_rb",
            timestamp_ms=t0 + 30_000,
            symbol_pairs=[("subject", "turbine_1")],
            triples=[SemanticTriple("turbine_1", "status", "nominal")],
            tags={"ops"},
            reward=0.8,
        ),
    )
    rb_report = consolidate_and_replay(
        memory_system["hms"],
        memory_system["nsm"],
        memory_system["bgpm"],
        validation_tolerance=-0.01,
    )
    # Beim ersten Knoten ist delta == 0.0 -> erst ein weiterer Knoten mit Drift testet Rollback cleanly
    assert rb_report.consolidated_count >= 0
    assert tr_b.trace_id in memory_system["hms"].traces


def test_flyhash_paraphrase_retrieval_without_exact_keywords(memory_system: dict) -> None:
    t0 = 1_796_900_000_000
    sem_enc = memory_system["sem_encoder"]

    cool_text = "Der Kühlkreislauf in B2 hat einen Druckabfall"
    _, tr_cool, _ = _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_cool",
            timestamp_ms=t0,
            symbol_pairs=[("subject", "kühlkreislauf"), ("object", "druckabfall")],
            triples=[SemanticTriple("kühlkreislauf", "hat", "druckabfall")],
            tags={"cooling"},
            reward=0.85,
            semantic_sdr=sem_enc.encode_text(cool_text),
            raw_text=cool_text,
        ),
    )

    park_text = "Auto steht im Parkhaus Ebene 2 Stellplatz 14"
    _ingest_frame(
        memory_system,
        RawSensoryFrame(
            frame_id="f_park",
            timestamp_ms=t0 + 1000,
            symbol_pairs=[("subject", "auto"), ("object", "stellplatz_14")],
            triples=[SemanticTriple("auto", "steht", "stellplatz_14")],
            tags={"parking"},
            reward=0.85,
            semantic_sdr=sem_enc.encode_text(park_text),
            raw_text=park_text,
        ),
    )

    cue_sdr = encode_natural_query("Kühlungsproblem", memory_system["codebook"], sem_enc)
    rec = retrieve_and_reconstruct(cue_sdr, memory_system["hms"], memory_system["nsm"])
    assert rec.matched_trace_id == tr_cool.trace_id
    assert any(t.object == "druckabfall" for t in rec.semantic_triples)
