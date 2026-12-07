from __future__ import annotations

import numpy as np

from synapse_cls.config import SynapseConfig
from synapse_cls.core.sdr import SDREncoder, pack_bits, unpack_bits
from synapse_cls.models import ContextMetadata, SemanticTriple


def test_pack_unpack_roundtrip() -> None:
    bits = [0, 17, 3071, 3072, 6143, 6144, 8191]
    blob = pack_bits(bits)
    assert len(blob) == 1024
    unpacked = unpack_bits(blob)
    assert unpacked.tolist() == bits


def test_subspace_isolation_long_text_does_not_evict_symbols_or_context() -> None:
    cfg = SynapseConfig()
    enc = SDREncoder(cfg)

    long_text = " ".join(["distributed telemetry metrics kubernetes cluster observability"] * 120)
    res_long = enc.encode(
        text=long_text,
        symbols=["port:9443", "service:auth"],
        context=ContextMetadata(timestamp=1796673600, location="prod/eu", agent_id="hermes"),
    )
    res_sym_only = enc.encode(symbols=["port:9443", "service:auth"])

    assert len(res_long.symbol_bits) <= cfg.symbol_k
    assert len(res_long.semantic_bits) == cfg.semantic_k
    assert len(res_long.context_bits) <= cfg.context_k
    assert all(0 <= b < 3072 for b in res_long.symbol_bits)
    assert all(3072 <= b < 6144 for b in res_long.semantic_bits)
    assert all(6144 <= b < 8192 for b in res_long.context_bits)
    assert res_long.symbol_bits == res_sym_only.symbol_bits


def test_flyhash_preserves_semantic_locality_and_determinism() -> None:
    enc1 = SDREncoder()
    enc2 = SDREncoder()

    s1 = enc1.encode_semantic("Der Auth-Service läuft auf dem Produktiv-Cluster und prüft Tokens")
    s1_repeat = enc2.encode_semantic("Der Auth-Service läuft auf dem Produktiv-Cluster und prüft Tokens")
    assert np.array_equal(s1, s1_repeat)

    s_similar = enc1.encode_semantic("Der Auth-Service läuft auf dem Cluster zur Token-Prüfung")
    s_unrelated = enc1.encode_semantic("Rezept für schokoladigen Kuchen mit frischen Erdbeeren")

    overlap_sim = len(set(s1.tolist()) & set(s_similar.tolist()))
    overlap_unrel = len(set(s1.tolist()) & set(s_unrelated.tolist()))
    assert overlap_sim > overlap_unrel


def test_context_separates_yesterday_vs_today_and_handles_partial_inputs() -> None:
    enc = SDREncoder()

    ctx_day1 = ContextMetadata(timestamp=1796587200, location="prod/eu", session_id="s1", agent_id="hermes")
    ctx_day2 = ContextMetadata(timestamp=1796673600, location="prod/eu", session_id="s1", agent_id="hermes")

    r1 = enc.encode(
        text="Auth-Service läuft auf port:8080",
        triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="8080")],
        context=ctx_day1,
    )
    r2 = enc.encode(
        text="Auth-Service läuft auf port:8080",
        triples=[SemanticTriple(subject="Auth-Service", predicate="uses_port", object="8080")],
        context=ctx_day2,
    )

    assert r1.symbol_bits == r2.symbol_bits
    assert r1.semantic_bits == r2.semantic_bits
    assert r1.context_bits != r2.context_bits

    partial = enc.encode(symbols=["port:9443"])
    assert len(partial.symbol_bits) > 0
    assert partial.semantic_bits == ()
    assert partial.context_bits == ()
