from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pickle
import sqlite3
import time

import pytest

import synapse_server
from synapse_cls import (
    AmygdalaSalienceEvaluator,
    BasalGangliaProceduralMemory,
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
    retrieve_and_reconstruct,
)


def test_inverted_index_retrieval_scaling_over_2500_traces() -> None:
    codebook = SymbolCodebook(bits_per_symbol=8)
    hms = HippocampalMemorySystem()
    nsm = NeocorticalSemanticMemory()
    bgpm = BasalGangliaProceduralMemory()
    ctx_mgr = SpatioTemporalContextManager()
    sensory = SensoryGatingAndEncoder()
    amygdala = AmygdalaSalienceEvaluator()
    nm_ctrl = NeuromodulatoryController()

    t_base = 1_797_000_000_000
    target_trace_id: str | None = None
    total_traces = 2500

    for i in range(total_traces):
        subj = f"node_svc_{i}"
        obj = f"port:{10000 + i}"
        frame = RawSensoryFrame(
            frame_id=f"f_{i}",
            timestamp_ms=t_base + i * 10,
            symbol_pairs=[("subject", subj), ("object", obj)],
            triples=[SemanticTriple(subj, "listens_on", obj)],
            tags={f"shard_{i % 25}"},
            time_label="today" if i == 1777 else f"t_{i % 50}",
            place_label=f"rack_{i % 40}",
            reward=0.85,
            source_trust_tier=SourceTrustTier.TRUSTED_INTERNAL,
        )
        sout = sensory.process_frame(frame, codebook, nsm, ctx_mgr)
        tr, _ = encode_episode(
            frame,
            sout,
            hms,
            nsm,
            amygdala,
            nm_ctrl,
            ctx_mgr,
            now_ms=t_base + i * 10,
        )
        assert tr is not None
        if i == 1777:
            target_trace_id = tr.trace_id

    assert target_trace_id is not None
    assert len(hms.traces) == total_traces
    assert len(hms.ca3_index) == total_traces
    assert len(hms.composite_index) == total_traces

    consolidate_and_replay(hms, nsm, bgpm, replay_steps=5)
    assert len(nsm.prototype_index) == len(nsm.nodes)

    cue_sdr = codebook.encode_pairs(
        [("subject", "node_svc_1777"), ("object", "port:11777"), ("time", "today")]
    )
    t_start = time.perf_counter()
    rec = retrieve_and_reconstruct(cue_sdr, hms, nsm, now_ms=t_base + 50_000)
    elapsed_ms = (time.perf_counter() - t_start) * 1000.0

    assert rec.matched_trace_id == target_trace_id
    assert any(t.object == "port:11777" for t in rec.semantic_triples)
    assert elapsed_ms < 250.0


def test_sqlite_wal_persistence_across_runtime_restart(tmp_path: Path) -> None:
    db_file = tmp_path / "synapse_wal_test.db"

    rt1 = synapse_server.SynapseRuntime(db_path=db_file)
    try:
        r1 = rt1.remember(
            synapse_server.RememberRequest(
                facts=[synapse_server.FactTripleInput(subject="gateway_alpha", predicate="uses_port", object="port:9443")],
                tags=["edge_prod"],
                place_label="eu_central",
                reward=0.9,
                trusted_internal=True,
            )
        )
        assert r1["status"] == "stored"

        r2 = rt1.remember_text(
            synapse_server.RememberTextRequest(
                text="Der Kühlkreislauf in B2 hat einen Druckabfall",
                tags=["b2_ops"],
                trusted_internal=True,
                prefer_llm=False,
            )
        )
        assert r2["status"] == "stored"
        text_tid = r2["memory_result"]["trace_id"]

        slp = rt1.sleep_consolidate(synapse_server.SleepCycleRequest(replay_steps=8))
        assert slp["rolled_back"] is False

        ag = rt1.upsert_agent(
            synapse_server.AgentUpdateRequest(agent_id="claude", source_trust_tier=0.96, quarantined=False)
        )
        assert ag["source_trust_tier"] == 0.96

        state1 = rt1.dashboard_state()
        assert state1["storage_backend"] == "sqlite-wal"
        assert state1["hms_trace_count"] == 2
        assert state1["nsm_node_count"] >= 1
    finally:
        rt1.close()

    assert db_file.exists()

    # Neustart einer frischen Runtime-Instanz aus derselben SQLite-WAL-Datei
    rt2 = synapse_server.SynapseRuntime(db_path=db_file)
    try:
        state2 = rt2.dashboard_state()
        assert state2["hms_trace_count"] == 2
        assert state2["nsm_node_count"] == state1["nsm_node_count"]
        assert state2["bgpm_policy_count"] == state1["bgpm_policy_count"]

        rec_sym = rt2.recall(
            synapse_server.RecallRequest(
                cues=[synapse_server.CuePairInput(role="subject", value="gateway_alpha")],
                place_label="eu_central",
            )
        )
        assert any(t["object"] == "port:9443" for t in rec_sym["semantic_triples"])

        rec_txt = rt2.recall_text(synapse_server.RecallTextRequest(text="Kühlungsproblem"))
        assert rec_txt["matched_trace_id"] == text_tid

        agents = {a["id"]: a for a in rt2.list_agents()}
        assert agents["claude"]["source_trust_tier"] == 0.96
    finally:
        rt2.close()


def test_legacy_pickle_migration_to_sqlite_wal(tmp_path: Path) -> None:
    legacy_pkl = tmp_path / "legacy_synapse.pkl"

    codebook = SymbolCodebook(bits_per_symbol=8)
    hms = HippocampalMemorySystem()
    nsm = NeocorticalSemanticMemory()
    bgpm = BasalGangliaProceduralMemory()
    wm = WorkingMemoryBuffer()
    ctx_mgr = SpatioTemporalContextManager()
    sensory = SensoryGatingAndEncoder()
    amygdala = AmygdalaSalienceEvaluator()
    nm_ctrl = NeuromodulatoryController()

    frame = RawSensoryFrame(
        frame_id="f_mig",
        timestamp_ms=1_797_100_000_000,
        symbol_pairs=[("subject", "vault_db"), ("object", "port:5432")],
        triples=[SemanticTriple("vault_db", "runs_on", "port:5432")],
        tags={"migration"},
        reward=0.85,
        source_trust_tier=SourceTrustTier.TRUSTED_INTERNAL,
    )
    sout = sensory.process_frame(frame, codebook, nsm, ctx_mgr)
    tr, _ = encode_episode(frame, sout, hms, nsm, amygdala, nm_ctrl, ctx_mgr)
    assert tr is not None
    consolidate_and_replay(hms, nsm, bgpm, replay_steps=4)

    envelope = {
        "schema_version": "3.0",
        "saved_at_ms": 1_797_100_000_000,
        "payload": {
            "codebook": codebook,
            "hms": hms,
            "nsm": nsm,
            "bgpm": bgpm,
            "wm": wm,
            "ctx_mgr": ctx_mgr,
            "sensory": sensory,
            "amygdala": amygdala,
            "neuromod": nm_ctrl,
            "trace_triples": {tr.trace_id: [("vault_db", "runs_on", "port:5432")]},
            "trace_texts": {},
            "agents": synapse_server._default_agents(),
        },
    }
    with legacy_pkl.open("wb") as f:
        pickle.dump(envelope, f)

    rt = synapse_server.SynapseRuntime(state_path=legacy_pkl)
    try:
        assert rt.db_path == tmp_path / "legacy_synapse.db"
        assert rt.db_path.exists()
        assert rt.dashboard_state()["hms_trace_count"] == 1
        rec = rt.recall(
            synapse_server.RecallRequest(
                cues=[synapse_server.CuePairInput(role="subject", value="vault_db")]
            )
        )
        assert rec["matched_trace_id"] == tr.trace_id
    finally:
        rt.close()


def test_concurrent_sqlite_wal_reads_and_writes(tmp_path: Path) -> None:
    db_file = tmp_path / "concurrent_wal.db"
    rt = synapse_server.SynapseRuntime(db_path=db_file)

    try:
        # WAL-Modus prüfen
        mode_row = rt.store.conn.execute("PRAGMA journal_mode;").fetchone()
        assert mode_row is not None and str(mode_row[0]).lower() == "wal"

        errors: list[Exception] = []

        def writer(idx: int) -> None:
            try:
                res = rt.remember(
                    synapse_server.RememberRequest(
                        facts=[
                            synapse_server.FactTripleInput(
                                subject=f"worker_service_{idx}",
                                predicate="assigned_slot",
                                object=f"slot_{idx}",
                            )
                        ],
                        tags=["concurrency"],
                        place_label="cluster_wal",
                        reward=0.85,
                        trusted_internal=True,
                    )
                )
                assert res["status"] == "stored"
            except Exception as exc:
                errors.append(exc)

        def reader(idx: int) -> None:
            try:
                rt.recall(
                    synapse_server.RecallRequest(
                        cues=[synapse_server.CuePairInput(role="subject", value=f"worker_service_{idx % 5}")],
                        place_label="cluster_wal",
                    )
                )
                rt.recent_episodes(limit=10)
                rt.dashboard_state()
                # Zweite SQLite-Verbindung simuliert parallelen Daemon-/Analyse-Reader im WAL-Modus
                ro_conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=5.0)
                try:
                    ro_conn.execute("SELECT COUNT(*) FROM episodic_traces").fetchone()
                finally:
                    ro_conn.close()
            except Exception as exc:
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = []
            for i in range(24):
                futures.append(pool.submit(writer, i))
                futures.append(pool.submit(reader, i))
            for fut in futures:
                fut.result()

        assert not errors, f"Concurrency errors occurred: {errors}"
        assert rt.dashboard_state()["hms_trace_count"] == 24
    finally:
        rt.close()
