from __future__ import annotations

import gc
import statistics
import time

import numpy as np

from synapse_cls.config import SynapseConfig
from synapse_cls.core.index import InvertedSDRIndex
from synapse_cls.core.sdr import SDREncoder
from synapse_cls.models import ContextMetadata, RecordType


def test_index_crud_and_exact_equivalence_to_naive_scan() -> None:
    cfg = SynapseConfig(min_candidate_overlap=2)
    index = InvertedSDRIndex(cfg)
    rng = np.random.default_rng(12345)

    ground_truth: dict[tuple[RecordType, str], set[int]] = {}
    for i in range(250):
        rtype = RecordType.EPISODIC if i % 2 == 0 else RecordType.SEMANTIC
        rid = f"rec_{i}"
        bits = rng.choice(cfg.total_bits, size=48, replace=False)
        index.add(rtype, rid, bits)
        ground_truth[(rtype, rid)] = {int(b) for b in bits}

    index.add(RecordType.EPISODIC, "rec_0", [10, 20, 30, 40])
    ground_truth[(RecordType.EPISODIC, "rec_0")] = {10, 20, 30, 40}
    assert index.get_active_bits(RecordType.EPISODIC, "rec_0") == (10, 20, 30, 40)
    assert index.remove(RecordType.SEMANTIC, "rec_1") is True
    del ground_truth[(RecordType.SEMANTIC, "rec_1")]
    assert index.remove(RecordType.SEMANTIC, "rec_1") is False
    assert len(index) == 249

    query_bits = [10, 20, 30, 40, *rng.choice(cfg.total_bits, size=20, replace=False).tolist()]
    q_set = set(query_bits)

    results = index.query(query_bits, top_k=10, min_overlap=2)
    assert results[0].record_id == "rec_0"
    assert results[0].raw_overlap == 4

    expected_best = max(
        ground_truth.items(),
        key=lambda kv: (
            cfg.symbol_weight * sum(1 for b in (kv[1] & q_set) if b < cfg.semantic_start)
            + cfg.semantic_weight * sum(1 for b in (kv[1] & q_set) if cfg.semantic_start <= b < cfg.context_start)
            + cfg.context_weight * sum(1 for b in (kv[1] & q_set) if b >= cfg.context_start)
        ),
    )
    assert (results[0].record_type, results[0].record_id) == expected_best[0]

    sem_only = index.query(query_bits, top_k=10, min_overlap=2, record_type=RecordType.SEMANTIC)
    assert all(cand.record_type == RecordType.SEMANTIC for cand in sem_only)


def test_sub_2ms_benchmark_at_100k_entries() -> None:
    cfg = SynapseConfig()
    index = InvertedSDRIndex(cfg)
    encoder = SDREncoder(cfg)

    n_entries = 100_000
    rng = np.random.default_rng(20261207)

    sym_mat = rng.integers(0, cfg.semantic_start, size=(n_entries, cfg.symbol_k), dtype=np.uint16)
    sem_mat = rng.integers(cfg.semantic_start, cfg.context_start, size=(n_entries, cfg.semantic_k), dtype=np.uint16)
    ctx_mat = rng.integers(cfg.context_start, cfg.total_bits, size=(n_entries, cfg.context_k), dtype=np.uint16)
    all_mat = np.hstack([sym_mat, sem_mat, ctx_mat])

    entries = [(RecordType.EPISODIC, f"ep_{i}", all_mat[i]) for i in range(n_entries)]
    loaded = index.bulk_load(entries)
    assert loaded == n_entries

    target_sdr = encoder.encode(
        text="Auth-Service läuft Produktiv auf port:9443 im EU-Cluster",
        symbols=["port:9443", "service:auth-service"],
        context=ContextMetadata(timestamp=1796673600, location="prod/eu", agent_id="hermes"),
    )
    index.add(RecordType.EPISODIC, "ep_target_auth", target_sdr.active_bits)
    assert len(index) == n_entries + 1

    query_sdr = encoder.encode(text="Wo läuft der Auth-Service?", symbols=["port:9443"])
    warm = index.query(query_sdr.active_bits, top_k=10, min_overlap=4)
    assert warm[0].record_id == "ep_target_auth"

    gc.collect()
    latencies_ms: list[float] = []
    for _ in range(50):
        t0 = time.perf_counter()
        res = index.query(query_sdr.active_bits, top_k=10, min_overlap=4)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)
        assert res[0].record_id == "ep_target_auth"

    median_ms = statistics.median(latencies_ms)
    p95_ms = float(np.percentile(latencies_ms, 95))
    assert median_ms < 2.0, f"Median zu langsam: {median_ms:.3f} ms"
    assert p95_ms < 2.0, f"p95 zu langsam: {p95_ms:.3f} ms"
