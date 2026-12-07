from __future__ import annotations

import pytest

from synapse_cls.config import SynapseConfig
from synapse_cls.core.sdr import pack_bits
from synapse_cls.models import (
    ContextMetadata,
    SemanticTriple,
    TrustBucket,
    compute_episode_content_hash,
)


def test_config_layout_validation() -> None:
    cfg = SynapseConfig()
    assert cfg.total_bits == 8192
    assert cfg.sdr_byte_length == 1024
    assert cfg.symbol_start + cfg.symbol_size == cfg.semantic_start
    assert cfg.semantic_start + cfg.semantic_size == cfg.context_start
    assert cfg.context_start + cfg.context_size == cfg.total_bits

    with pytest.raises(ValueError):
        SynapseConfig(symbol_size=1000)

    with pytest.raises(ValueError):
        SynapseConfig(gap_ratio_secured_max=0.5, gap_ratio_probable_max=0.4)


def test_trust_bucket_monotonicity() -> None:
    assert TrustBucket.TRUSTED_INTERNAL.can_override(TrustBucket.SYSTEM_UI)
    assert TrustBucket.TRUSTED_INTERNAL.can_override(TrustBucket.VERIFIED_AGENT)
    assert TrustBucket.TRUSTED_INTERNAL.can_override(TrustBucket.UNVERIFIED_CHAT)
    assert not TrustBucket.UNVERIFIED_CHAT.can_override(TrustBucket.VERIFIED_AGENT)
    assert not TrustBucket.VERIFIED_AGENT.can_override(TrustBucket.TRUSTED_INTERNAL)


def test_content_hash_determinism_and_tamper_sensitivity() -> None:
    blob = pack_bits([1, 42, 3075, 6200])
    triples = [SemanticTriple(subject="Auth-Service", predicate="uses_port", object="8080")]
    ctx = ContextMetadata(timestamp=1796673600, location="prod/eu", session_id="s1", agent_id="hermes")

    h1 = compute_episode_content_hash(
        "ep_1", blob, triples, "hermes", TrustBucket.TRUSTED_INTERNAL, 1796673600, ctx
    )
    h2 = compute_episode_content_hash(
        "ep_1",
        blob,
        [{"object": "8080", "confidence": 1.0, "predicate": "uses_port", "source_episode_ids": [], "subject": "Auth-Service"}],
        "hermes",
        "TRUSTED_INTERNAL",
        1796673600,
        {"agent_id": "hermes", "extra": {}, "location": "prod/eu", "session_id": "s1", "timestamp": 1796673600},
    )
    assert len(h1) == 64
    assert h1 == h2

    assert compute_episode_content_hash(
        "ep_2", blob, triples, "hermes", TrustBucket.TRUSTED_INTERNAL, 1796673600, ctx
    ) != h1
    assert compute_episode_content_hash(
        "ep_1", blob, triples, "hermes", TrustBucket.UNVERIFIED_CHAT, 1796673600, ctx
    ) != h1
    assert compute_episode_content_hash(
        "ep_1",
        blob,
        [SemanticTriple(subject="Auth-Service", predicate="uses_port", object="9443")],
        "hermes",
        TrustBucket.TRUSTED_INTERNAL,
        1796673600,
        ctx,
    ) != h1
