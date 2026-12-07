from __future__ import annotations

from synapse_cls.config import SynapseConfig
from synapse_cls.core.working_memory import WorkingMemoryBuffer
from synapse_cls.models import SemanticTriple, TrustBucket


def test_working_memory_capacity_eviction_and_labilization_protection() -> None:
    now = 1000.0
    cfg = SynapseConfig(working_memory_capacity=3, working_memory_ttl_seconds=60)
    wm = WorkingMemoryBuffer(cfg, time_fn=lambda: now)

    tr = (SemanticTriple(subject="s", predicate="p", object="o"),)
    wm.put("ep_1", (1, 2), tr, TrustBucket.TRUSTED_INTERNAL, "hermes", is_labilized=True)
    now += 1.0
    wm.put("ep_2", (3, 4), tr, TrustBucket.VERIFIED_AGENT, "hermes")
    now += 1.0
    wm.put("ep_3", (5, 6), tr, TrustBucket.VERIFIED_AGENT, "hermes")
    assert len(wm) == 3

    now += 1.0
    assert wm.get("ep_2") is not None
    now += 1.0
    wm.put("ep_4", (7, 8), tr, TrustBucket.VERIFIED_AGENT, "hermes")

    active_ids = {slot.episode_id for slot in wm.list_active()}
    assert active_ids == {"ep_1", "ep_2", "ep_4"}


def test_working_memory_ttl_decay_and_evict() -> None:
    now = 5000.0
    cfg = SynapseConfig(working_memory_capacity=4, working_memory_ttl_seconds=30)
    wm = WorkingMemoryBuffer(cfg, time_fn=lambda: now)
    tr = (SemanticTriple(subject="a", predicate="b", object="c"),)

    wm.put("ep_a", (10, 11), tr, TrustBucket.VERIFIED_AGENT, "claude", session_id="s1")
    now += 20.0
    wm.put("ep_b", (12, 13), tr, TrustBucket.VERIFIED_AGENT, "claude", session_id="s1")

    assert len(wm.list_active(session_id="s1")) == 2
    assert wm.get_context_bits(session_id="s1") == (10, 11, 12, 13)

    now += 15.0
    assert wm.get("ep_a") is None
    assert wm.get("ep_b") is not None
    assert wm.evict("ep_b") is True
    assert len(wm) == 0
