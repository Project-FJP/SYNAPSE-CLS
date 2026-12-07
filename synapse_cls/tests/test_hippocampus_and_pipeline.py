from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from synapse_cls.config import SynapseConfig
from synapse_cls.core.engine import GovernanceDeniedError, RateLimitExceededError, SynapseEngine
from synapse_cls.core.sdr import SDREncoder
from synapse_cls.models import (
    ConfidenceVerdict,
    ContextMetadata,
    EpisodeStatus,
    RecordType,
    SemanticTriple,
    TrustBucket,
    canonical_json,
)


def _create_engine(tmp_path: Path, **cfg_kwargs: object) -> tuple[SynapseEngine, list[float]]:
    clock = [1796673600.0]
    cfg = SynapseConfig(**cfg_kwargs)  # type: ignore[arg-type]
    engine = SynapseEngine(tmp_path / "synapse.db", config=cfg, time_fn=lambda: clock[0])
    engine.initialize(hydrate=True)
    return engine, clock


def test_predictive_coding_early_exit_drops_redundant_input(tmp_path: Path) -> None:
    engine, _ = _create_engine(tmp_path)
    try:
        enc = SDREncoder(engine.config)
        known_text = "Auth-Service läuft Produktiv auf port:8080 im EU-Cluster"
        known_triples = [SemanticTriple(subject="Auth-Service", predicate="uses_port", object="8080")]
        known_sdr = enc.encode(text=known_text, symbols=["port:8080"], triples=known_triples)

        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                """
                INSERT INTO semantic_nodes (
                    node_id, label, prototype_sdr_blob, canonical_triples,
                    trust_bucket, support_count, support_episode_ids,
                    is_protected, retention_score, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "node_auth",
                    "Auth-Service",
                    known_sdr.sdr_blob,
                    canonical_json([t.model_dump(mode="json") for t in known_triples]),
                    TrustBucket.TRUSTED_INTERNAL.value,
                    5,
                    "[]",
                    1,
                    1.0,
                    1796673600,
                ),
            )
        engine.hydrate()

        res = engine.encode_episode(
            agent_id="hermes", text=known_text, symbols=["port:8080"], triples=known_triples
        )
        assert res.accepted is False
        assert res.dropped_by_predictive_coding is True
        assert res.episode_id is None
        assert res.salience < engine.config.salience_threshold

        with engine.storage.read_connection() as rconn:
            assert rconn.execute("SELECT COUNT(*) FROM episodic_traces").fetchone()[0] == 0
        assert len(engine.working_memory) == 0
    finally:
        engine.close()


def test_dg_pattern_separation_yesterday_vs_today(tmp_path: Path) -> None:
    engine, clock = _create_engine(tmp_path, dg_max_overlap_ratio=0.45)
    try:
        yesterday = 1796587200
        today = 1796673600

        r_yest = engine.remember(
            agent_id="hermes",
            episode_id="ep_car_yesterday",
            text="Mein Auto steht heute im großen Parkhaus am Hauptbahnhof",
            triples=[SemanticTriple(subject="Auto", predicate="parked_at", object="Parkhaus_Ebene_2")],
            context=ContextMetadata(timestamp=yesterday, location="stadt/mitte", session_id="s_yest", agent_id="hermes"),
        )
        assert r_yest.accepted is True
        assert r_yest.dg_separated is False

        clock[0] = float(today)
        r_today = engine.remember(
            agent_id="hermes",
            episode_id="ep_car_today",
            text="Mein Auto steht heute im großen Parkhaus am Hauptbahnhof",
            triples=[SemanticTriple(subject="Auto", predicate="parked_at", object="Parkhaus_Ebene_4")],
            context=ContextMetadata(timestamp=today, location="stadt/mitte", session_id="s_today", agent_id="hermes"),
        )
        assert r_today.accepted is True
        assert r_today.dg_separated is True

        with engine.storage.read_connection() as rconn:
            rows = {
                row["episode_id"]: set(json.loads(row["dg_separated_bits"]))
                for row in rconn.execute("SELECT episode_id, dg_separated_bits FROM hippocampal_indices").fetchall()
            }
        overlap_ratio = len(rows["ep_car_yesterday"] & rows["ep_car_today"]) / float(len(rows["ep_car_today"]))
        assert overlap_ratio <= engine.config.dg_max_overlap_ratio

        rec_y = engine.recall(
            query_text="Wo steht mein Auto im Parkhaus?",
            context=ContextMetadata(timestamp=yesterday, location="stadt/mitte", session_id="s_yest", agent_id="hermes"),
            top_k=2,
        )
        assert rec_y.provenance[0].record_id == "ep_car_yesterday"

        rec_t = engine.recall(
            query_text="Wo steht mein Auto im Parkhaus?",
            context=ContextMetadata(timestamp=today, location="stadt/mitte", session_id="s_today", agent_id="hermes"),
            top_k=2,
        )
        assert rec_t.provenance[0].record_id == "ep_car_today"
    finally:
        engine.close()


def test_incomplete_query_ca3_completion_and_secured_verdict(tmp_path: Path) -> None:
    engine, _ = _create_engine(tmp_path)
    try:
        res = engine.remember(
            agent_id="hermes",
            episode_id="ep_auth_prod",
            text="Auth-Service läuft Produktiv auf port:9443 im EU-Cluster",
            symbols=["port:9443", "service:auth-service"],
            triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9443")],
            tags=["infra_prod"],
        )
        assert res.accepted is True
        assert engine.hippocampus.ca3_pair_count() > 0

        rec = engine.recall(query_text="Wo läuft der Auth-Service im Cluster?")
        assert rec.verdict == ConfidenceVerdict.GESICHERT
        assert rec.reconstructed_gap_ratio <= engine.config.gap_ratio_secured_max
        assert any(t.object == "9443" and t.predicate == "uses_port" for t in rec.semantic_triples)
        assert rec.provenance[0].record_id == "ep_auth_prod"
        assert rec.provenance[0].trust_bucket == TrustBucket.TRUSTED_INTERNAL

        stored_symbol_bits = {
            b
            for b in (engine.index.get_active_bits(RecordType.EPISODIC, "ep_auth_prod") or ())
            if b < engine.config.semantic_start
        }
        assert stored_symbol_bits.issubset(set(rec.completed_bits))

        engine.close()
        engine2 = SynapseEngine(tmp_path / "synapse.db")
        stats = engine2.hydrate()
        try:
            assert stats["episodic_indexed"] == 1
            assert stats["ca3_pairs"] > 0
            rec2 = engine2.recall(query_text="Wo läuft der Auth-Service im Cluster?")
            assert rec2.verdict == ConfidenceVerdict.GESICHERT
            assert any(t.object == "9443" for t in rec2.semantic_triples)
        finally:
            engine2.close()
    finally:
        engine.close()


def test_conflict_links_on_contradiction_and_untrusted_source(tmp_path: Path) -> None:
    engine, clock = _create_engine(tmp_path)
    try:
        r1 = engine.remember(
            agent_id="hermes",
            episode_id="ep_port_8080",
            text="Auth-Service läuft auf port:8080",
            symbols=["port:8080", "service:auth-service"],
            triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="8080")],
        )
        assert r1.accepted is True

        clock[0] += 60.0
        r2 = engine.remember(
            agent_id="chatgpt",
            episode_id="ep_port_9999_chat",
            text="Auth-Service läuft angeblich auf port:9999",
            symbols=["port:9999", "service:auth-service"],
            triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9999")],
        )
        assert r2.accepted is True
        assert len(r2.conflict_ids) == 1

        with engine.storage.read_connection() as rconn:
            row = rconn.execute(
                "SELECT existing_target_id, conflict_reason, resolution_state FROM conflict_links"
            ).fetchone()
            assert row is not None
            assert row["existing_target_id"] == "ep_port_8080"
            assert "8080" in row["conflict_reason"]
            assert row["resolution_state"] == "OPEN"

        rec = engine.recall(symbols=["port:8080", "service:auth-service"], top_k=2)
        assert rec.verdict == ConfidenceVerdict.REKONSTRUIERT_UNSICHER
        assert len(rec.provenance[0].conflict_ids) == 1
    finally:
        engine.close()


def test_tampered_db_row_triggers_corrupted_quarantine_and_ca3_cleanup(tmp_path: Path) -> None:
    engine, _ = _create_engine(tmp_path)
    try:
        res = engine.remember(
            agent_id="hermes",
            episode_id="ep_integrity",
            text="Datenbank-Passwort rotiert für service:billing auf port:5432",
            symbols=["port:5432", "service:billing"],
            triples=[SemanticTriple(subject="billing", predicate="uses_port", object="5432")],
        )
        assert res.accepted is True
        assert engine.hippocampus.ca3_pair_count() > 0

        raw_conn = sqlite3.connect(str(tmp_path / "synapse.db"))
        try:
            forged = canonical_json(
                [SemanticTriple(subject="billing", predicate="uses_port", object="6666").model_dump(mode="json")]
            )
            raw_conn.execute(
                "UPDATE episodic_traces SET canonical_triples = ? WHERE episode_id = 'ep_integrity'",
                (forged,),
            )
            raw_conn.commit()
        finally:
            raw_conn.close()

        rec = engine.recall(symbols=["port:5432", "service:billing"])
        assert "ep_integrity" in rec.corrupted_ids_detected
        assert rec.semantic_triples == ()
        assert rec.verdict == ConfidenceVerdict.REKONSTRUIERT_UNSICHER

        with engine.storage.read_connection() as rconn:
            row = rconn.execute(
                "SELECT status FROM episodic_traces WHERE episode_id = 'ep_integrity'"
            ).fetchone()
            assert row is not None
            assert row["status"] == EpisodeStatus.CORRUPTED.value
            audit = rconn.execute(
                "SELECT operation, target_id FROM audit_log WHERE operation = 'CORRUPTION_DETECTED'"
            ).fetchone()
            assert audit is not None
            assert audit["target_id"] == "ep_integrity"

        assert engine.index.get_active_bits(RecordType.EPISODIC, "ep_integrity") is None
        assert engine.working_memory.get("ep_integrity") is None
        assert engine.hippocampus.ca3_pair_count() == 0
    finally:
        engine.close()


def test_governance_quarantine_and_rate_limit(tmp_path: Path) -> None:
    engine, _ = _create_engine(tmp_path)
    try:
        with pytest.raises(GovernanceDeniedError):
            engine.remember(agent_id="dashboard_ui", text="Test")

        with pytest.raises(GovernanceDeniedError):
            engine.remember(agent_id="rogue_bot", text="Test")

        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE agent_policies SET rate_limit_per_min = 1 WHERE agent_id = 'chatgpt'"
            )
        ok = engine.remember(agent_id="chatgpt", text="Erster Chat-Eintrag über port:1234")
        assert ok.accepted is True
        with pytest.raises(RateLimitExceededError):
            engine.remember(agent_id="chatgpt", text="Zweiter Chat-Eintrag über port:5678")

        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE episodic_traces SET status = 'QUARANTINED' WHERE episode_id = ?",
                (ok.episode_id,),
            )
        rec = engine.recall(symbols=["port:1234"])
        assert rec.provenance == ()
        assert rec.semantic_triples == ()
    finally:
        engine.close()
