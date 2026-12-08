from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from synapse_cls.core.engine import GovernanceDeniedError, SynapseEngine
from synapse_cls.core.extensions import (
    build_agent_briefing,
    export_knowledge_markdown,
    list_open_conflicts_detailed,
    multi_hop_reason,
    recall_temporal_window,
    resolve_conflict,
)
from synapse_cls.core.semantic import SemanticEdgeRecord, SemanticNodeRecord
from synapse_cls.mcp.server import SynapseMCPTools, create_mcp_server
from synapse_cls.models import (
    ConfidenceVerdict,
    ConflictResolutionState,
    ContextMetadata,
    RecordType,
    SemanticTriple,
    TrustBucket,
)


def _ts(days_offset: int, hour: int) -> int:
    base = dt.datetime(2026, 5, 10, hour, 0, 0, tzinfo=dt.timezone.utc) + dt.timedelta(
        days=days_offset
    )
    return int(base.timestamp())


def test_recall_temporal_window_filtering_sequence_and_corruption(tmp_path: Path) -> None:
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        t_yest_17 = _ts(-1, 17)
        t_yest_20 = _ts(-1, 20)
        t_today_08 = _ts(0, 8)
        t_today_11 = _ts(0, 11)

        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_t1",
            text="Kühlkreislauf A gestartet in datacenter_b2 port:7001",
            triples=[SemanticTriple(subject="CoolingA", predicate="has_status", object="started")],
            context=ContextMetadata(timestamp=t_yest_17, location="datacenter_b2"),
        )
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_t2",
            text="Druckabfall im Kühlkreislauf A gemeldet in datacenter_b2",
            triples=[SemanticTriple(subject="CoolingA", predicate="has_status", object="pressure_drop")],
            context=ContextMetadata(timestamp=t_yest_20, location="datacenter_b2"),
            prev_episode_id="ep_t1",
        )
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_t3",
            text="Routinecheck in datacenter_a1 port:7002",
            triples=[SemanticTriple(subject="CoolingB", predicate="has_status", object="ok")],
            context=ContextMetadata(timestamp=t_today_08, location="datacenter_a1"),
        )
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_t4",
            text="Notabschaltung in datacenter_b2 ausgelöst",
            triples=[SemanticTriple(subject="CoolingA", predicate="has_status", object="halted")],
            context=ContextMetadata(timestamp=t_today_11, location="datacenter_b2"),
            prev_episode_id="ep_t2",
        )

        events = recall_temporal_window(
            engine,
            start_ts=t_yest_17,
            end_ts=t_today_11,
            location="datacenter_b2",
            limit=25,
        )
        assert [e.episode_id for e in events] == ["ep_t1", "ep_t2", "ep_t4"]
        assert events[1].sequence_chain == ("ep_t1", "ep_t2", "ep_t4")
        assert any(t.object == "pressure_drop" for t in events[1].triples)

        # Manipulation direkt in SQLite -> beim nächsten Temporal-Recall automatisch als CORRUPTED gesperrt
        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE episodic_traces SET canonical_triples = ? WHERE episode_id = 'ep_t2'",
                (json.dumps([{"subject": "Tampered", "predicate": "has_status", "object": "evil", "confidence": 1.0}]),),
            )

        clean_events = recall_temporal_window(
            engine,
            start_ts=t_yest_17,
            end_ts=t_today_11,
            location="datacenter_b2",
        )
        assert [e.episode_id for e in clean_events] == ["ep_t1", "ep_t4"]

        with engine.storage.read_connection() as rconn:
            row = rconn.execute(
                "SELECT status FROM episodic_traces WHERE episode_id = 'ep_t2'"
            ).fetchone()
            assert row is not None and row["status"] == "CORRUPTED"
    finally:
        engine.close()


def test_multi_hop_reason_cycle_detection_and_min_trust(tmp_path: Path) -> None:
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        labels = [
            "Firmware-Update",
            "Druckabfall",
            "Notabschaltung",
            "Ticket_4711",
            "Gerücht_Forum",
        ]
        node_ids = {lbl: engine._semantic_node_id(lbl) for lbl in labels}

        with engine.storage.write_transaction() as tx:
            for lbl in labels:
                tb = (
                    TrustBucket.UNVERIFIED_CHAT
                    if lbl == "Gerücht_Forum"
                    else TrustBucket.TRUSTED_INTERNAL
                )
                sdr = engine.encoder.encode(text=lbl, symbols=[f"concept:{lbl.lower()}"])
                node = SemanticNodeRecord(
                    node_id=node_ids[lbl],
                    label=lbl,
                    prototype_bits=sdr.active_bits,
                    canonical_triples=(
                        SemanticTriple(
                            subject=lbl,
                            predicate="has_status",
                            object="tracked",
                            source_episode_ids=(),
                            confidence=tb.default_ca3_weight,
                        ),
                    ),
                    trust_bucket=tb,
                    support_count=2,
                    support_episode_ids=(),
                    is_protected=False,
                    retention_score=1.0,
                    updated_at=1000,
                )
                engine._persist_semantic_node(tx, node)

            edges = [
                ("Firmware-Update", "Druckabfall", "causes", 0.92, TrustBucket.TRUSTED_INTERNAL),
                ("Druckabfall", "Notabschaltung", "causes", 0.88, TrustBucket.VERIFIED_AGENT),
                ("Notabschaltung", "Ticket_4711", "references_ticket", 0.90, TrustBucket.TRUSTED_INTERNAL),
                ("Ticket_4711", "Firmware-Update", "related_to", 0.75, TrustBucket.TRUSTED_INTERNAL),  # Zyklus!
                ("Druckabfall", "Gerücht_Forum", "related_to", 0.65, TrustBucket.UNVERIFIED_CHAT),
            ]
            for src_lbl, tgt_lbl, rel, weight, tb in edges:
                eid = engine._semantic_edge_id(node_ids[src_lbl], rel, node_ids[tgt_lbl])
                engine._persist_semantic_edge(
                    tx,
                    SemanticEdgeRecord(
                        edge_id=eid,
                        source_node_id=node_ids[src_lbl],
                        target_node_id=node_ids[tgt_lbl],
                        relation_type=rel,
                        weight=weight,
                        trust_bucket=tb,
                        support_episode_ids=(),
                        retention_score=1.0,
                        is_protected=False,
                    ),
                )

        res = multi_hop_reason(
            engine,
            query_text="Firmware-Update",
            symbols=["concept:firmware-update"],
            max_hops=5,
            min_edge_weight=0.25,
            max_paths=12,
        )
        assert res.seed_node_ids
        assert any("Firmware-Update" in p.node_labels and "Ticket_4711" in p.node_labels for p in res.paths)
        target_path = next(
            p for p in res.paths if p.node_labels[-1] == "Ticket_4711"
        )
        assert target_path.hops == 3
        assert "--[causes" in target_path.readable_chain
        assert target_path.min_trust_bucket is TrustBucket.VERIFIED_AGENT

        # Zyklus bricht ab: kein Pfad besucht denselben Knoten zweimal
        for p in res.paths:
            assert len(set(p.node_ids)) == len(p.node_ids)

        rumor_path = next(
            p for p in res.paths if p.node_labels[-1] == "Gerücht_Forum"
        )
        assert rumor_path.min_trust_bucket is TrustBucket.UNVERIFIED_CHAT
    finally:
        engine.close()


def test_conflict_resolution_all_three_decisions_and_governance(tmp_path: Path) -> None:
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        # 1. accept_new_reconsolidate inkl. GovernanceDeniedError für chatgpt & Erfolg für system_admin
        engine.encode_episode(
            agent_id="system_admin",
            episode_id="ep_base_1",
            text="GatewayA nutzt port:8080",
            symbols=["service:gatewaya", "port:8080"],
            triples=[SemanticTriple(subject="GatewayA", predicate="uses_port", object="8080")],
            tags=["core"],
        )
        # Niedrigerer Agent schlägt abweichenden Port vor -> OPEN-Konflikt entsteht
        res_new = engine.encode_episode(
            agent_id="claude",
            episode_id="ep_challenger_1",
            text="GatewayA nutzt port:9443",
            symbols=["service:gatewaya", "port:9443"],
            triples=[SemanticTriple(subject="GatewayA", predicate="uses_port", object="9443")],
        )
        assert res_new.conflict_ids
        c1_id = res_new.conflict_ids[0]

        detailed = list_open_conflicts_detailed(engine)
        assert any(d.conflict_id == c1_id for d in detailed)

        with pytest.raises(GovernanceDeniedError):
            resolve_conflict(
                engine,
                agent_id="chatgpt",
                conflict_id=c1_id,
                decision="accept_new_reconsolidate",
            )

        with engine.storage.read_connection() as rconn:
            old_hash = str(
                rconn.execute(
                    "SELECT content_hash FROM episodic_traces WHERE episode_id = 'ep_base_1'"
                ).fetchone()["content_hash"]
            )

        resolved_1 = resolve_conflict(
            engine,
            agent_id="system_admin",
            conflict_id=c1_id,
            decision="accept_new_reconsolidate",
            confirmed_triples=[
                SemanticTriple(subject="GatewayA", predicate="uses_port", object="9443")
            ],
        )
        assert resolved_1.resolution_state is ConflictResolutionState.RECONSOLIDATED

        with engine.storage.read_connection() as rconn:
            new_hash = str(
                rconn.execute(
                    "SELECT content_hash FROM episodic_traces WHERE episode_id = 'ep_base_1'"
                ).fetchone()["content_hash"]
            )
        assert new_hash != old_hash

        rec = engine.retrieve_and_reconstruct(
            query_text="GatewayA", symbols=["service:gatewaya", "port:9443"]
        )
        assert rec.verdict is ConfidenceVerdict.GESICHERT
        assert any(t.object == "9443" for t in rec.semantic_triples)

        # 2. keep_existing_quarantine_new
        engine.encode_episode(
            agent_id="system_admin",
            episode_id="ep_base_2",
            text="WorkerB nutzt port:5000",
            symbols=["service:workerb", "port:5000"],
            triples=[SemanticTriple(subject="WorkerB", predicate="uses_port", object="5000")],
        )
        res_chal_2 = engine.encode_episode(
            agent_id="chatgpt",
            episode_id="ep_challenger_2",
            text="WorkerB nutzt port:6000",
            symbols=["service:workerb", "port:6000"],
            triples=[SemanticTriple(subject="WorkerB", predicate="uses_port", object="6000")],
        )
        assert res_chal_2.conflict_ids
        c2_id = res_chal_2.conflict_ids[0]
        resolved_2 = resolve_conflict(
            engine,
            agent_id="system_admin",
            conflict_id=c2_id,
            decision="keep_existing_quarantine_new",
        )
        assert resolved_2.resolution_state is ConflictResolutionState.REJECTED

        with engine.storage.read_connection() as rconn:
            r_ep2 = rconn.execute(
                "SELECT status FROM episodic_traces WHERE episode_id = 'ep_challenger_2'"
            ).fetchone()
            assert r_ep2 is not None and r_ep2["status"] == "QUARANTINED"
            r_h2 = rconn.execute(
                "SELECT replay_priority FROM hippocampal_indices WHERE episode_id = 'ep_challenger_2'"
            ).fetchone()
            assert r_h2 is not None and float(r_h2["replay_priority"]) == 0.0
            r_tt2 = rconn.execute(
                "SELECT status FROM temporal_triples WHERE source_episode_id = 'ep_challenger_2'"
            ).fetchall()
            assert r_tt2 and all(r["status"] == "quarantined" for r in r_tt2)
        assert engine.index.get_active_bits(RecordType.EPISODIC, "ep_challenger_2") is None

        # 3. keep_both_separate
        engine.encode_episode(
            agent_id="system_admin",
            episode_id="ep_base_3",
            text="BrokerC nutzt port:9092",
            symbols=["service:brokerc", "port:9092"],
            triples=[SemanticTriple(subject="BrokerC", predicate="uses_port", object="9092")],
        )
        res_chal_3 = engine.encode_episode(
            agent_id="claude",
            episode_id="ep_challenger_3",
            text="BrokerC nutzt port:9093",
            symbols=["service:brokerc", "port:9093"],
            triples=[SemanticTriple(subject="BrokerC", predicate="uses_port", object="9093")],
        )
        assert res_chal_3.conflict_ids
        c3_id = res_chal_3.conflict_ids[0]
        resolved_3 = resolve_conflict(
            engine,
            agent_id="system_admin",
            conflict_id=c3_id,
            decision="keep_both_separate",
        )
        assert resolved_3.resolution_state is ConflictResolutionState.RECONSOLIDATED
        with engine.storage.read_connection() as rconn:
            st_rows = rconn.execute(
                "SELECT episode_id, status FROM episodic_traces WHERE episode_id IN ('ep_base_3', 'ep_challenger_3')"
            ).fetchall()
            assert len(st_rows) == 2
            assert all(r["status"] == "ACTIVE" for r in st_rows)
    finally:
        engine.close()


def test_briefing_markdown_export_fastapi_and_mcp_extensions(tmp_path: Path) -> None:
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        engine.encode_episode(
            agent_id="system_admin",
            episode_id="ep_brief_1",
            text="Vault-Service läuft auf port:8200 in eu-central-1",
            triples=[
                SemanticTriple(subject="Vault-Service", predicate="uses_port", object="8200"),
                SemanticTriple(subject="Vault-Service", predicate="located_in", object="eu-central-1"),
            ],
            context=ContextMetadata(timestamp=1_700_000_000, location="eu-central-1"),
        )
        engine.consolidate_and_replay(cycles=1)

        briefing = build_agent_briefing(engine, max_chars=500)
        assert len(briefing) <= 500
        assert "SYNAPSE-CLS Briefing" in briefing

        md = export_knowledge_markdown(engine)
        assert "[[" in md and "]]" in md
        assert "Vault-Service" in md

        tools = SynapseMCPTools(engine)
        t_events = tools.query_timeline(start_ts=1_699_999_000, end_ts=1_700_001_000)
        assert len(t_events) == 1
        r_hop = tools.reason_multi_hop(query_text="Vault-Service", max_hops=2)
        assert "paths" in r_hop
        r_fmt = tools.recall_formatted(query_text="Vault-Service", output_format="yaml")
        assert r_fmt["formatted_output"]["format"] == "yaml"
        preset_res = tools.set_memory_preset("graphiti_bitemporal")
        assert preset_res["name"] == "graphiti_bitemporal"
        assert "[[Vault-Service]]" in tools.export_knowledge_markdown()
        assert len(tools.get_agent_briefing(max_chars=300)) <= 300

        try:
            import fastapi  # noqa: F401
            import httpx  # noqa: F401
        except ImportError:
            fastapi_available = False
        else:
            fastapi_available = True

        if fastapi_available:
            from fastapi.testclient import TestClient
            from synapse_cls.api.app import create_app

            client = TestClient(create_app(engine))
            assert client.get("/preset").json()["name"] == "graphiti_bitemporal"
            assert client.post("/preset", json={"preset_name": "synapse_cls"}).status_code == 200
            r_tl = client.get(
                "/api/timeline",
                params={"start_ts": 1_699_999_000, "end_ts": 1_700_001_000, "location": "eu-central-1"},
            )
            assert r_tl.status_code == 200 and len(r_tl.json()) == 1
            assert client.post("/api/reason", json={"query_text": "Vault-Service", "max_hops": 2}).status_code == 200
            assert client.get("/api/conflicts/detailed").status_code == 200
            r_br = client.get("/api/briefing", params={"max_chars": 500})
            assert r_br.status_code == 200 and len(r_br.text) <= 500
            r_md = client.get("/api/export/markdown")
            assert r_md.status_code == 200 and "synapse_knowledge.md" in r_md.headers.get("content-disposition", "")
            r_rec = client.post("/recall", json={"query_text": "Vault-Service", "output_format": "yaml"})
            assert r_rec.status_code == 200 and r_rec.json()["formatted_output"]["format"] == "yaml"
            assert client.get("/api/hypotheses").status_code == 200
            assert client.get("/api/formatted-export", params={"format": "markdown"}).status_code == 200

        pytest.importorskip("mcp")
        mcp_server = create_mcp_server(engine)
        assert mcp_server is not None
    finally:
        engine.close()
