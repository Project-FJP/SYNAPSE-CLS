from __future__ import annotations

import math
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from synapse_cls.config import QuantumMathConfig, SynapseConfig
from synapse_cls.core.engine import SynapseEngine
from synapse_cls.core.extensions import multi_hop_reason, resolve_conflict
from synapse_cls.core.formatter import format_memory_output
from synapse_cls.core.quantum_math import (
    LowRankTensorProjector,
    QuantumWalkGraphReasoner,
    UnitaryPhasorSpace,
    qubo_select_diverse_replay_batch,
)
from synapse_cls.core.semantic_encoder import HybridSemanticSDREncoder
from synapse_cls.models import ContextMetadata, SemanticTriple


def test_phasor_prevents_role_confusion(tmp_path: Path) -> None:
    space = UnitaryPhasorSpace(dim=512, seed=42)
    p_ab = space.encode_triple("Service-A", "replaces", "Legacy-B")
    p_ba = space.encode_triple("Legacy-B", "replaces", "Service-A")

    # Vektor-Summe / Bag-of-Words hätte gleiche Tokens; Phasor trennt Rollen orthogonal
    role_swap_fid = space.fidelity_kernel(p_ab, p_ba)
    assert role_swap_fid < 0.25

    role_subj = space.encode_symbol("role:subject")
    unbound_subj = space.unbind(p_ab, role_subj)
    assert space.fidelity_kernel(unbound_subj, space.encode_symbol("Service-A")) > 0.70
    assert space.fidelity_kernel(unbound_subj, space.encode_symbol("Legacy-B")) < 0.25

    angles = space.to_phase_angles(p_ab)
    restored = space.from_phase_angles(angles)
    assert space.fidelity_kernel(p_ab, restored) > 0.999

    cfg = SynapseConfig(quantum=QuantumMathConfig(use_phasor_binding=True))
    engine = SynapseEngine(tmp_path / "phasor.db", config=cfg)
    engine.initialize(hydrate=True)
    try:
        r1 = engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_ph_1",
            text="AuthProxy replaces LegacyAuth",
            symbols=["service:authproxy", "service:legacyauth"],
            triples=[SemanticTriple(subject="AuthProxy", predicate="replaces", object="LegacyAuth")],
        )
        assert r1.accepted is True

        r2 = engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_ph_2",
            text="LegacyAuth replaces AuthProxy",
            symbols=["service:authproxy", "service:legacyauth"],
            triples=[SemanticTriple(subject="LegacyAuth", predicate="replaces", object="AuthProxy")],
        )
        assert r2.accepted is True
        assert len(r2.conflict_ids) >= 1

        conflicts = engine.list_conflicts()
        assert any("PHASOR_ROLE_INVERSION" in c.conflict_reason for c in conflicts)
    finally:
        engine.close()


def test_qubo_beats_greedy_on_redundant_cluster(tmp_path: Path) -> None:
    # 8 stark redundante Cluster-Episoden mit leicht höherer Einzelrelevanz + 4 orthogonale Themen
    n = 12
    relevances = np.array(
        [0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.89, 0.88, 0.85, 0.84, 0.83, 0.82],
        dtype=np.float64,
    )
    sim = np.eye(n, dtype=np.float64)
    for i in range(8):
        for j in range(i + 1, 8):
            sim[i, j] = 0.92
            sim[j, i] = 0.92

    batch_size = 5
    selected = qubo_select_diverse_replay_batch(
        relevances=relevances,
        similarity_matrix=sim,
        batch_size=batch_size,
        redundancy_weight=0.75,
        seed=42,
    )
    assert len(selected) == batch_size
    assert len(set(selected)) == batch_size

    greedy = sorted(range(n), key=lambda i: -relevances[i])[:batch_size]

    def _pair_sim(idxs: list[int]) -> float:
        total = 0.0
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                total += float(sim[idxs[a_i], idxs[b_i]])
        return total

    assert _pair_sim(selected) < _pair_sim(greedy)
    # Mindestens 3 der 4 orthogonalen Themen {8,9,10,11} müssen im Replay vertreten sein
    assert len(set(selected) & {8, 9, 10, 11}) >= 3

    cfg = SynapseConfig(quantum=QuantumMathConfig(use_qubo_replay=True, qubo_redundancy_weight=0.75))
    engine = SynapseEngine(tmp_path / "qubo.db", config=cfg)
    engine.initialize(hydrate=True)
    try:
        for idx in range(5):
            engine.encode_episode(
                agent_id="hermes",
                episode_id=f"ep_dup_{idx}",
                text=f"Payment-Worker Node-{idx} nutzt TLS Zertifikat Bundle Alpha",
                symbols=["service:payment", "tls:alpha"],
                triples=[SemanticTriple(subject="PaymentWorker", predicate=f"cert_{idx}", object="alpha")],
                replay_priority=0.95 - idx * 0.01,
            )
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_orth_k8s",
            text="Kubernetes Control-Plane nutzt etcd Snapshot Encryption",
            symbols=["service:k8s", "store:etcd"],
            triples=[SemanticTriple(subject="Kubernetes", predicate="uses_store", object="etcd")],
            replay_priority=0.80,
        )
        res = engine.consolidate_and_replay(batch_size=3, cycles=1)
        assert res.episodes_replayed == 3
    finally:
        engine.close()


def test_quantum_walk_hub_discovery_and_probability_conservation(tmp_path: Path) -> None:
    nodes = ["seed_a", "side_1", "side_2", "hub", "target_leaf", "quarantined_leaf"]
    edges = [
        ("seed_a", "side_1", 0.9),
        ("seed_a", "side_2", 0.9),
        ("side_1", "hub", 0.95),
        ("side_2", "hub", 0.95),
        ("hub", "target_leaf", 0.85),
        ("hub", "quarantined_leaf", 0.80),
    ]
    reasoner = QuantumWalkGraphReasoner(gamma=1.0)
    qw = reasoner.propagate(
        nodes=nodes,
        edges=edges,
        seed_nodes=["seed_a"],
        evolution_time=1.8,
        top_k=5,
        exclude_seeds=True,
        blocked_nodes={"quarantined_leaf"},
    )
    assert math.isclose(sum(qw.full_distribution.values()), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert "quarantined_leaf" not in qw.full_distribution
    assert qw.top_nodes
    assert all(nid != "seed_a" and nid != "quarantined_leaf" for nid, _ in qw.top_nodes)

    cfg = SynapseConfig(quantum=QuantumMathConfig(use_quantum_walk_reasoning=True))
    engine = SynapseEngine(tmp_path / "qwalk.db", config=cfg)
    engine.initialize(hydrate=True)
    try:
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_qw_1",
            text="FirmwareUpdate causes PressureDrop",
            symbols=["node:firmware", "node:pressure"],
            triples=[SemanticTriple(subject="FirmwareUpdate", predicate="causes", object="PressureDrop")],
        )
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_qw_2",
            text="PressureDrop triggers EmergencyStop",
            symbols=["node:pressure", "node:stop"],
            triples=[SemanticTriple(subject="PressureDrop", predicate="triggers", object="EmergencyStop")],
        )
        engine.consolidate_and_replay(batch_size=10, cycles=2)

        res = multi_hop_reason(
            engine,
            query_text="FirmwareUpdate",
            max_hops=3,
            min_edge_weight=0.2,
            use_quantum_walk=True,
            evolution_time=1.5,
        )
        assert len(res.paths) >= 1
        assert len(res.quantum_walk_discoveries) >= 1
        discovered_labels = {hit.label for hit in res.quantum_walk_discoveries}
        assert "PressureDrop" in discovered_labels or "EmergencyStop" in discovered_labels
        assert all(0.0 <= hit.probability <= 1.0 for hit in res.quantum_walk_discoveries)
    finally:
        engine.close()


def test_online_sdr_margin_guard_continual_adaptation(tmp_path: Path) -> None:
    cfg = SynapseConfig(
        quantum=QuantumMathConfig(
            use_sdr_margin_guard=True,
            margin_guard_threshold=-0.15,
        )
    )
    engine = SynapseEngine(tmp_path / "margin.db", config=cfg)
    engine.initialize(hydrate=True)
    try:
        # 1. Positives Training via COMMIT-gebundene TRUSTED_INTERNAL Episode
        r_good = engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_good_1",
            text="CoreRouter läuft stabil mit BGP ASN 65010 im Rechenzentrum Frankfurt",
            symbols=["service:corerouter", "asn:65010"],
            triples=[SemanticTriple(subject="CoreRouter", predicate="uses_asn", object="65010")],
            context=ContextMetadata(location="eu/fra", agent_id="hermes"),
        )
        assert r_good.accepted is True
        assert engine.margin_guard is not None
        assert engine.margin_guard.pos_updates >= 1

        # 2. Widersprüchliche Gift-Episode durch unverified Agent -> Konflikt ablehnen -> Negativ-Update
        r_poison = engine.encode_episode(
            agent_id="chatgpt",
            episode_id="ep_poison_1",
            text="CoreRouter nutzt angeblich ASN 99999 und Schatten-Tunnel",
            symbols=["service:corerouter", "asn:99999"],
            triples=[SemanticTriple(subject="CoreRouter", predicate="uses_asn", object="99999")],
        )
        assert r_poison.accepted is True
        assert len(r_poison.conflict_ids) >= 1

        res_cfl = resolve_conflict(
            engine,
            agent_id="system_admin",
            conflict_id=r_poison.conflict_ids[0],
            decision="keep_existing_quarantine_new",
        )
        assert res_cfl.quarantined_episode_id == "ep_poison_1"
        assert engine.margin_guard.neg_updates >= 1
        assert engine.margin_guard.is_ready is True

        # 3. Erneute Einspeisung des identischen Gift-Musters muss vom Guard quarantänisiert werden
        r_repeat_poison = engine.encode_episode(
            agent_id="chatgpt",
            episode_id="ep_poison_2",
            text="CoreRouter nutzt angeblich ASN 99999 und Schatten-Tunnel",
            symbols=["service:corerouter", "asn:99999"],
            triples=[SemanticTriple(subject="CoreRouter", predicate="uses_asn", object="99999")],
        )
        assert r_repeat_poison.accepted is True

        with engine.storage.read_connection() as rconn:
            row = rconn.execute(
                "SELECT status FROM episodic_traces WHERE episode_id = ?",
                ("ep_poison_2",),
            ).fetchone()
            assert row is not None
            assert row["status"] == "QUARANTINED"

        rec = engine.retrieve_and_reconstruct(query_text="CoreRouter ASN 99999 Schatten-Tunnel")
        assert all("99999" not in t.object for t in rec.semantic_triples)
    finally:
        engine.close()


def test_low_rank_tensor_compression() -> None:
    proj = LowRankTensorProjector(in_dim=384, out_dim=3072, bond_rank=24, seed=7)
    assert proj.compression_ratio > 5.0
    assert proj._u.shape == (384, 24)
    assert proj._v.shape == (3072, 24)

    rng = np.random.Generator(np.random.PCG64(99))
    a = rng.standard_normal(384).astype(np.float32)
    a_close = (a + 0.08 * rng.standard_normal(384)).astype(np.float32)
    b_far = rng.standard_normal(384).astype(np.float32)

    pa = proj.project(a)
    pa_close = proj.project(a_close)
    pb = proj.project(b_far)

    def _cos(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    assert _cos(pa, pa_close) > _cos(pa, pb)


def test_semantic_encoder_paraphrase_and_fallback() -> None:
    enc = HybridSemanticSDREncoder(
        semantic_backend="auto",
        semantic_local_files_only=True,
        use_low_rank_projection=False,
        out_dim=3072,
        k_active=24,
        bit_offset=3072,
    )
    assert enc.backend_name in {"char_ngram_fallback", "onnx"}

    b1 = enc.encode("Datenbank Kühlkreislauf Sensor Check in Frankfurt")
    b1_repeat = enc.encode("Datenbank Kühlkreislauf Sensor Check in Frankfurt")
    assert np.array_equal(b1, b1_repeat)
    assert b1.shape == (24,)
    assert np.all((b1 >= 3072) & (b1 < 6144))
    assert enc.cache_size >= 1

    b_para = enc.encode("Database Cooling Sensor Check Frankfurt")
    b_unrel = enc.encode("Schokoladenkuchen Rezept mit frischen Erdbeeren und Vanille")

    ov_para = len(set(b1.tolist()) & set(b_para.tolist()))
    ov_unrel = len(set(b1.tolist()) & set(b_unrel.tolist()))
    assert ov_para > ov_unrel


def test_runtime_flag_toggle_and_cache_invalidation(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from synapse_cls.api.app import create_app

    engine = SynapseEngine(tmp_path / "runtime_flags.db")
    engine.initialize(hydrate=True)
    try:
        # Cache vorab befüllen
        _ = engine.encoder.encode(text="TestCache Kubernetes Ingress Controller")
        assert engine.encoder.semantic_encoder.cache_size >= 1

        client = TestClient(create_app(engine))

        st0 = client.get("/api/quantum/status")
        assert st0.status_code == 200
        j0 = st0.json()
        assert j0["config"]["use_low_rank_projection"] is False
        assert j0["phasor_active"] is False

        # Unberechtigter Agent darf Quantum-Konfiguration nicht umstellen
        r_denied = client.post(
            "/api/quantum/config",
            json={"agent_id": "chatgpt", "use_sdr_margin_guard": False, "hash_algorithm": "blake2b"},
        )
        assert r_denied.status_code == 403

        # Berechtigter Admin schaltet alle v5-Flags zur Laufzeit ein
        r_ok = client.post(
            "/api/quantum/config",
            json={
                "agent_id": "system_admin",
                "semantic_backend": "ngram",
                "use_low_rank_projection": True,
                "use_phasor_binding": True,
                "use_qubo_replay": True,
                "use_quantum_walk_reasoning": True,
                "use_sdr_margin_guard": True,
                "hash_algorithm": "blake2b",
            },
        )
        assert r_ok.status_code == 200
        j1 = r_ok.json()
        assert j1["low_rank_enabled"] is True
        assert j1["low_rank_compression_ratio"] > 5.0
        assert j1["embedding_cache_size"] == 0
        assert j1["phasor_active"] is True
        assert j1["margin_guard"]["enabled"] is True
        assert j1["config"]["hash_algorithm"] == "blake2b"

        r_rem = client.post(
            "/remember",
            json={
                "agent_id": "hermes",
                "episode_id": "ep_rt_1",
                "text": "IngressGateway nutzt port:8443",
                "symbols": ["service:ingress", "port:8443"],
                "triples": [{"subject": "IngressGateway", "predicate": "uses_port", "object": "8443"}],
            },
        )
        assert r_rem.status_code == 200
        assert r_rem.json()["accepted"] is True

        r_reason = client.post(
            "/api/reason",
            json={"query_text": "IngressGateway", "use_quantum_walk": True, "evolution_time": 1.5},
        )
        assert r_reason.status_code == 200
        assert "quantum_walk_discoveries" in r_reason.json()
    finally:
        engine.close()


def run_benchmarks(tmp_dir: Path | None = None) -> dict[str, Any]:
    import tempfile

    cleanup_dir: tempfile.TemporaryDirectory[str] | None = None
    if tmp_dir is None:
        cleanup_dir = tempfile.TemporaryDirectory(prefix="synapse_v5_bench_")
        work_dir = Path(cleanup_dir.name)
    else:
        work_dir = tmp_dir

    try:
        cfg = SynapseConfig(
            quantum=QuantumMathConfig(
                use_low_rank_projection=True,
                use_phasor_binding=True,
                use_qubo_replay=True,
                use_quantum_walk_reasoning=True,
            )
        )
        engine = SynapseEngine(work_dir / "bench.db", config=cfg)
        engine.initialize(hydrate=True)
        try:
            write_latencies: list[float] = []
            for i in range(1000):
                t0 = time.perf_counter()
                engine.encode_episode(
                    agent_id="hermes",
                    episode_id=f"bench_ep_{i}",
                    text=f"Microservice Node-{i} in Cluster-{i % 12} uses port:{8000 + (i % 50)}",
                    symbols=[f"svc:node_{i}", f"cluster:{i % 12}", f"port:{8000 + (i % 50)}"],
                    triples=[
                        SemanticTriple(
                            subject=f"Node-{i}",
                            predicate="uses_port",
                            object=str(8000 + (i % 50)),
                        )
                    ],
                )
                write_latencies.append((time.perf_counter() - t0) * 1000.0)

            recall_latencies: list[float] = []
            for i in range(0, 1000, 10):
                t0 = time.perf_counter()
                engine.retrieve_and_reconstruct(
                    query_text=f"Microservice Node-{i} Cluster-{i % 12}",
                    symbols=[f"svc:node_{i}"],
                    top_k=5,
                )
                recall_latencies.append((time.perf_counter() - t0) * 1000.0)
        finally:
            engine.close()

        # QUBO N=100, B=16
        rng = np.random.Generator(np.random.PCG64(123))
        rel = rng.uniform(0.3, 1.0, size=100)
        raw_sim = rng.uniform(0.0, 0.4, size=(100, 100))
        sim = 0.5 * (raw_sim + raw_sim.T)
        np.fill_diagonal(sim, 1.0)
        t_q0 = time.perf_counter()
        qubo_sel = qubo_select_diverse_replay_batch(rel, sim, batch_size=16, redundancy_weight=0.5)
        qubo_ms = (time.perf_counter() - t_q0) * 1000.0

        # Quantum Walk m=64
        qw_nodes = [f"n_{i}" for i in range(64)]
        qw_edges = [(f"n_{i}", f"n_{(i + 1) % 64}", 0.8) for i in range(64)] + [
            (f"n_{i}", f"n_{(i + 7) % 64}", 0.5) for i in range(0, 64, 4)
        ]
        t_w0 = time.perf_counter()
        qw_res = QuantumWalkGraphReasoner().propagate(qw_nodes, qw_edges, ["n_0"], evolution_time=1.5)
        qw_ms = (time.perf_counter() - t_w0) * 1000.0

        # Token comparison across Markdown / YAML / JSON / TOON
        sample_triples = [
            SemanticTriple(subject=f"Service-{i}", predicate="uses_port", object=str(8000 + i))
            for i in range(12)
        ]
        fmt_md = format_memory_output(sample_triples, mode="markdown")
        fmt_yaml = format_memory_output(sample_triples, mode="yaml")
        fmt_json = format_memory_output(sample_triples, mode="json")
        fmt_toon = format_memory_output(sample_triples, mode="toon")

        def _pct(vals: list[float], p: float) -> float:
            s = sorted(vals)
            idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
            return round(s[idx], 3)

        report = {
            "sqlite_wal_n1000_write_ms": {
                "mean": round(statistics.fmean(write_latencies), 3),
                "p50": _pct(write_latencies, 50),
                "p95": _pct(write_latencies, 95),
            },
            "sqlite_wal_n1000_recall_ms": {
                "mean": round(statistics.fmean(recall_latencies), 3),
                "p50": _pct(recall_latencies, 50),
                "p95": _pct(recall_latencies, 95),
            },
            "qubo_n100_b16_ms": round(qubo_ms, 3),
            "qubo_selected_len": len(qubo_sel),
            "quantum_walk_m64_ms": round(qw_ms, 3),
            "quantum_walk_prob_sum": round(sum(qw_res.full_distribution.values()), 6),
            "tokens": {
                "json": fmt_json["tokens"],
                "markdown": fmt_md["tokens"],
                "yaml": fmt_yaml["tokens"],
                "toon": fmt_toon["tokens"],
            },
        }
        return report
    finally:
        if cleanup_dir is not None:
            cleanup_dir.cleanup()


@pytest.mark.benchmark
def test_performance_benchmarks(tmp_path: Path) -> None:
    report = run_benchmarks(tmp_path)
    assert report["qubo_selected_len"] == 16
    assert math.isclose(report["quantum_walk_prob_sum"], 1.0, rel_tol=1e-5)
    assert report["sqlite_wal_n1000_recall_ms"]["p95"] < 250.0


if __name__ == "__main__":
    import json

    print(json.dumps(run_benchmarks(), indent=2))
