from __future__ import annotations

import json
from pathlib import Path

import pytest

from synapse_cls.config import SynapseConfig
from synapse_cls.core.engine import (
    BackgroundSleepScheduler,
    GovernanceDeniedError,
    SynapseEngine,
)
from synapse_cls.models import (
    ConfidenceVerdict,
    ContextMetadata,
    RecordType,
    SemanticTriple,
    TrustBucket,
)


def _create_engine(tmp_path: Path, **cfg_kwargs: object) -> tuple[SynapseEngine, list[float]]:
    clock = [1796673600.0]
    cfg = SynapseConfig(**cfg_kwargs)  # type: ignore[arg-type]
    engine = SynapseEngine(tmp_path / "synapse.db", config=cfg, time_fn=lambda: clock[0])
    engine.initialize(hydrate=True)
    return engine, clock


def test_intra_transaction_ca3_ref_count_consistency(tmp_path: Path) -> None:
    engine, _ = _create_engine(tmp_path)
    try:
        shared_bits = [10, 20, 30, 40]
        with engine.storage.write_transaction() as tx:
            engine.hippocampus.record_episode_weights(tx, "ep_a", shared_bits, 1.0)
            engine.hippocampus.record_episode_weights(tx, "ep_b", shared_bits + [50], 0.75)

        assert engine.hippocampus.get_pair_state(10, 20) == (1.75, 2)
        assert engine.hippocampus.get_pair_state(40, 50) == (0.75, 1)

        with engine.storage.write_transaction() as tx:
            engine.hippocampus.remove_episode_weights(tx, "ep_a", shared_bits, 1.0)
            engine.hippocampus.remove_episode_weights(tx, "ep_b", shared_bits + [50], 0.75)

            with pytest.raises(RuntimeError):
                with tx.savepoint("revert_add"):
                    engine.hippocampus.record_episode_weights(tx, "ep_temp", [10, 20], 1.0)
                    assert tx.ca3_staged_pairs[(10, 20)] == (1.0, 1)
                    raise RuntimeError("abort inner")

        assert engine.hippocampus.ca3_pair_count() == 0
        with engine.storage.read_connection() as rconn:
            assert rconn.execute("SELECT COUNT(*) FROM ca3_weights").fetchone()[0] == 0
    finally:
        engine.close()


def test_sleep_consolidation_interleaving_trust_protection_and_procedural_distillation(
    tmp_path: Path,
) -> None:
    engine, clock = _create_engine(tmp_path, idle_sleep_seconds=300)
    try:
        r_auth = engine.remember(
            agent_id="hermes",
            episode_id="ep_auth_8080",
            text="Auth-Service läuft auf port:8080 im Cluster",
            symbols=["port:8080", "service:auth-service"],
            triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="8080")],
        )
        assert r_auth.accepted

        r_q = engine.remember(
            agent_id="chatgpt",
            episode_id="ep_quarantined",
            text="Verdächtiger Eintrag port:6666 für service:evil",
            symbols=["port:6666", "service:evil"],
            triples=[SemanticTriple(subject="Evil-Service", predicate="uses_port", object="6666")],
        )
        assert r_q.accepted
        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE episodic_traces SET status = 'QUARANTINED' WHERE episode_id = 'ep_quarantined'"
            )

        res1 = engine.consolidate_and_replay(consolidation_step=0.5, cycles=1)
        assert res1.episodes_replayed == 1
        auth_node = engine.semantic_memory.get_node(engine._semantic_node_id("Auth-Service"))
        assert auth_node is not None
        assert auth_node.trust_bucket == TrustBucket.TRUSTED_INTERNAL
        assert engine.semantic_memory.get_node(engine._semantic_node_id("Evil-Service")) is None

        clock[0] += 10.0
        engine.remember(
            agent_id="chatgpt",
            episode_id="ep_chat_fake_port",
            text="Auth-Service nutzt angeblich port:9999",
            symbols=["port:9999", "service:auth-service"],
            triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9999")],
        )
        res2 = engine.consolidate_and_replay(consolidation_step=0.5, cycles=1)
        assert res2.trust_downgrades_blocked >= 1
        auth_node_after = engine.semantic_memory.get_node(engine._semantic_node_id("Auth-Service"))
        assert auth_node_after is not None
        assert auth_node_after.trust_bucket == TrustBucket.TRUSTED_INTERNAL
        assert all(t.object == "8080" for t in auth_node_after.canonical_triples)

        clock[0] += 10.0
        engine.remember(
            agent_id="hermes",
            episode_id="ep_wf1_a",
            text="Alert: Latenz steigt auf service:checkout",
            symbols=["alert:latency", "service:checkout"],
            triples=[SemanticTriple(subject="checkout", predicate="status", object="high_latency")],
        )
        engine.remember(
            agent_id="hermes",
            episode_id="ep_wf1_b",
            text="Skaliere Replicas für service:checkout auf count:4",
            symbols=["action:scale", "service:checkout"],
            triples=[SemanticTriple(subject="checkout", predicate="replicas", object="4")],
            prev_episode_id="ep_wf1_a",
            context=ContextMetadata(
                timestamp=int(clock[0]),
                agent_id="hermes",
                extra={"action": "scale_up", "reward": 1.0},
            ),
        )

        clock[0] += 86400.0
        engine.remember(
            agent_id="hermes",
            episode_id="ep_wf2_a",
            text="Alert: Latenz steigt auf service:checkout",
            symbols=["alert:latency", "service:checkout"],
            triples=[SemanticTriple(subject="checkout", predicate="status", object="high_latency")],
        )
        engine.remember(
            agent_id="hermes",
            episode_id="ep_wf2_b",
            text="Skaliere Replicas für service:checkout auf count:4",
            symbols=["action:scale", "service:checkout"],
            triples=[SemanticTriple(subject="checkout", predicate="replicas", object="4")],
            prev_episode_id="ep_wf2_a",
            context=ContextMetadata(
                timestamp=int(clock[0]),
                agent_id="hermes",
                extra={"action": "scale_up", "reward": 1.0},
            ),
        )

        scheduler = BackgroundSleepScheduler(engine, poll_interval_seconds=0.05)
        assert scheduler.check_once() is None
        clock[0] += 305.0
        auto_res = scheduler.check_once()
        assert auto_res is not None
        assert auto_res.policies_created >= 1
        assert auto_res.policies_merged >= 1

        policies = engine.procedural_memory.list_policies()
        assert len(policies) == 1
        assert policies[0].execution_count == 2
        assert policies[0].stiffness > 0.10
        assert policies[0].q_value > 0.0
    finally:
        engine.close()


def test_reconsolidate_port_8080_to_9443_and_trust_gate(tmp_path: Path) -> None:
    engine, clock = _create_engine(tmp_path)
    try:
        engine.remember(
            agent_id="hermes",
            episode_id="ep_auth",
            text="Auth-Service läuft auf port:8080",
            symbols=["port:8080", "service:auth-service"],
            triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="8080")],
            tags=["infra_prod"],
        )
        engine.consolidate_and_replay(consolidation_step=0.9, cycles=1)

        clock[0] += 30.0
        cfl_res = engine.remember(
            agent_id="chatgpt",
            episode_id="ep_chat_cfl",
            text="Auth-Service port:9999?",
            symbols=["port:9999", "service:auth-service"],
            triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9999")],
        )
        assert len(cfl_res.conflict_ids) == 1
        cfl_id = cfl_res.conflict_ids[0]

        for bad_agent in ("claude", "chatgpt"):
            with pytest.raises(GovernanceDeniedError):
                engine.reconsolidate(
                    agent_id=bad_agent,
                    target_episode_id="ep_auth",
                    new_triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9443")],
                )
            with engine.storage.read_connection() as rconn:
                lab = rconn.execute(
                    "SELECT is_labilized FROM episodic_traces WHERE episode_id = 'ep_auth'"
                ).fetchone()[0]
                assert lab == 0

        old_bits = set(engine.index.get_active_bits(RecordType.EPISODIC, "ep_auth") or ())
        recons = engine.reconsolidate(
            agent_id="hermes",
            target_episode_id="ep_auth",
            new_triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9443")],
            new_text="Auth-Service läuft jetzt auf port:9443",
            new_symbols=["port:9443", "service:auth-service"],
            conflict_id=cfl_id,
        )
        assert cfl_id in recons.conflicts_resolved
        new_bits = set(engine.index.get_active_bits(RecordType.EPISODIC, "ep_auth") or ())
        assert old_bits != new_bits

        with engine.storage.read_connection() as rconn:
            st = rconn.execute(
                "SELECT resolution_state FROM conflict_links WHERE conflict_id = ?", (cfl_id,)
            ).fetchone()[0]
            assert st == "RECONSOLIDATED"
            lab = rconn.execute(
                "SELECT is_labilized FROM episodic_traces WHERE episode_id = 'ep_auth'"
            ).fetchone()[0]
            assert lab == 0

        rec = engine.recall(query_text="Wo läuft der Auth-Service?")
        assert rec.verdict == ConfidenceVerdict.GESICHERT
        assert any(t.object == "9443" for t in rec.semantic_triples)
        assert all(t.object not in ("8080", "9999") for t in rec.semantic_triples)
    finally:
        engine.close()


def test_compression_hash_invariance_and_pruning_4pct_circuit_breaker(tmp_path: Path) -> None:
    engine, clock = _create_engine(tmp_path, retention_prune_threshold=0.25, pruning_max_error_increase=0.04)
    try:
        for i in range(10):
            ep_id = f"ep_anchor_{i}"
            svc = f"Service{i}"
            port = str(8100 + i)
            engine.remember(
                agent_id="hermes",
                episode_id=ep_id,
                text=f"{svc} produktiv auf port:{port} mit unique_tok_{i}",
                symbols=[f"port:{port}", f"svc:{svc}"],
                triples=[SemanticTriple(subject=svc, predicate="uses_port", object=port)],
                is_protected=(i == 0),
            )
            engine.register_validation_anchor(
                anchor_id=f"anc_{i}",
                query_text=f"{svc} unique_tok_{i}",
                query_symbols=[f"port:{port}"],
                expected_target_id=ep_id,
                min_confidence=0.5,
                is_protected_fact=(i == 0),
            )
            clock[0] += 1.0

        engine.consolidate_and_replay(consolidation_step=0.90, cycles=1)

        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE hippocampal_indices SET retention_score = 0.05 WHERE episode_id = 'ep_anchor_5'"
            )

        prune_res = engine.execute_pruning_cycle(agent_id="system_admin")
        assert prune_res.compressed_episodes == 10
        assert prune_res.rolled_back is True
        assert prune_res.pruned_hippocampal_indices == 0
        assert prune_res.post_prune_error_rate > prune_res.baseline_error_rate

        with engine.storage.read_connection() as rconn:
            raw_ref = rconn.execute(
                "SELECT raw_summary_ref FROM episodic_traces WHERE episode_id = 'ep_anchor_0'"
            ).fetchone()[0]
            assert raw_ref is None
            assert rconn.execute("SELECT COUNT(*) FROM hippocampal_indices").fetchone()[0] == 10

        rec = engine.recall(query_text="Service0 unique_tok_0", symbols=["port:8100"])
        assert rec.verdict == ConfidenceVerdict.GESICHERT
        assert rec.corrupted_ids_detected == ()

        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE hippocampal_indices SET retention_score = 1.0 WHERE episode_id = 'ep_anchor_5'"
            )
            tx.conn.execute(
                """
                INSERT INTO semantic_edges (
                    edge_id, source_node_id, target_node_id, relation_type,
                    weight, trust_bucket, support_episode_ids, retention_score, is_protected
                ) VALUES ('edge_stale', ?, ?, 'stale_rel', 0.1, 'VERIFIED_AGENT', '[]', 0.05, 0)
                """,
                (engine._semantic_node_id("Service1"), engine._semantic_node_id("8101")),
            )

        prune_ok = engine.execute_pruning_cycle(agent_id="system_admin")
        assert prune_ok.rolled_back is False
        assert prune_ok.pruned_semantic_edges == 1
    finally:
        engine.close()


def test_deterministic_unlearn_tag_including_mischknoten_and_procedural(tmp_path: Path) -> None:
    engine, clock = _create_engine(tmp_path)
    try:
        engine.remember(
            agent_id="hermes",
            episode_id="ep_alpha",
            text="Auth-Service gehört TeamAlpha und läuft im Umfeld env:prod",
            symbols=["owner:teamalpha", "service:auth-service"],
            triples=[
                SemanticTriple(subject="Auth-Service", predicate="owner", object="TeamAlpha"),
                SemanticTriple(subject="Auth-Service", predicate="env", object="prod"),
            ],
            tags=["gdpr:user_42"],
        )
        clock[0] += 5.0
        engine.remember(
            agent_id="hermes",
            episode_id="ep_alpha_step2",
            text="TeamAlpha benachrichtigt über secret_user_42",
            symbols=["notify:teamalpha"],
            triples=[SemanticTriple(subject="TeamAlpha", predicate="notified", object="user_42")],
            tags=["gdpr:user_42"],
            prev_episode_id="ep_alpha",
            context=ContextMetadata(
                timestamp=int(clock[0]),
                agent_id="hermes",
                extra={"action": "notify_gdpr", "reward": 1.0},
            ),
        )
        clock[0] += 5.0
        engine.remember(
            agent_id="hermes",
            episode_id="ep_beta",
            text="Auth-Service läuft auf port:9443 im Umfeld env:prod",
            symbols=["port:9443", "service:auth-service"],
            triples=[
                SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9443"),
                SemanticTriple(subject="Auth-Service", predicate="env", object="prod"),
            ],
            tags=["infra:core"],
        )

        engine.consolidate_and_replay(consolidation_step=0.5, cycles=2)
        auth_id = engine._semantic_node_id("Auth-Service")
        team_id = engine._semantic_node_id("TeamAlpha")
        assert engine.semantic_memory.get_node(auth_id) is not None
        assert engine.semantic_memory.get_node(auth_id).support_count == 2  # type: ignore[union-attr]
        assert engine.semantic_memory.get_node(team_id) is not None
        assert len(engine.procedural_memory) == 1

        with pytest.raises(GovernanceDeniedError):
            engine.unlearn_tag(agent_id="claude", tag="gdpr:user_42")

        unlearn_res = engine.unlearn_tag(agent_id="system_admin", tag="gdpr:user_42")
        assert unlearn_res.deleted_episodes == 2
        assert unlearn_res.deleted_semantic_nodes >= 1
        assert unlearn_res.cleaned_mixed_nodes >= 1
        assert unlearn_res.cleaned_procedural_policies == 1
        assert len(engine.procedural_memory) == 0

        assert engine.working_memory.get("ep_alpha") is None
        assert engine.working_memory.get("ep_alpha_step2") is None
        assert engine.index.get_active_bits(RecordType.EPISODIC, "ep_alpha") is None
        assert engine.index.get_active_bits(RecordType.EPISODIC, "ep_alpha_step2") is None
        assert engine.index.get_active_bits(RecordType.SEMANTIC, team_id) is None
        assert engine.semantic_memory.get_node(team_id) is None

        auth_after = engine.semantic_memory.get_node(auth_id)
        assert auth_after is not None
        assert auth_after.support_count == 1
        assert auth_after.support_episode_ids == ("ep_beta",)
        assert all(t.predicate != "owner" for t in auth_after.canonical_triples)
        assert any(t.predicate == "uses_port" and t.object == "9443" for t in auth_after.canonical_triples)
        assert set(auth_after.prototype_bits) == set(
            engine.index.get_active_bits(RecordType.EPISODIC, "ep_beta") or ()
        )

        with engine.storage.read_connection() as rconn:
            assert rconn.execute("SELECT COUNT(*) FROM episodic_traces").fetchone()[0] == 1
            assert rconn.execute("SELECT COUNT(*) FROM hippocampal_indices").fetchone()[0] == 1
            assert rconn.execute("SELECT COUNT(*) FROM procedural_policies").fetchone()[0] == 0
            assert (
                rconn.execute(
                    "SELECT COUNT(*) FROM semantic_node_provenance WHERE episode_id IN ('ep_alpha', 'ep_alpha_step2')"
                ).fetchone()[0]
                == 0
            )
            audit_rows = engine.list_audit_log(limit=10)
            unlearn_logs = [a for a in audit_rows if a["operation"] == "UNLEARN"]
            assert len(unlearn_logs) == 1
            assert "gdpr:user_42" not in json.dumps(unlearn_logs[0])

        rec_deleted = engine.recall(query_text="TeamAlpha secret_user_42", symbols=["notify:teamalpha"])
        assert all(t.subject != "TeamAlpha" for t in rec_deleted.semantic_triples)

        rec_kept = engine.recall(query_text="Auth-Service", symbols=["port:9443"])
        assert rec_kept.verdict == ConfidenceVerdict.GESICHERT
        assert any(t.object == "9443" for t in rec_kept.semantic_triples)
    finally:
        engine.close()
