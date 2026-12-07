from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from synapse_cls.config import SynapseConfig
from synapse_cls.models import SemanticTriple, TrustBucket


@dataclass(slots=True)
class WorkingMemorySlot:
    episode_id: str
    active_bits: tuple[int, ...]
    triples: tuple[SemanticTriple, ...]
    trust_bucket: TrustBucket
    agent_id: str
    session_id: str | None
    created_at: float
    last_accessed_at: float
    access_count: int = 1
    base_activation: float = 1.0
    is_labilized: bool = False


class WorkingMemoryBuffer:
    """Kapazitätsbegrenzter Kurzzeit-Kontext mit TTL-Decay und Labilisierungs-Status."""

    def __init__(
        self,
        config: SynapseConfig | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or SynapseConfig()
        self._time_fn = time_fn or time.time
        self._lock = threading.RLock()
        self._slots: dict[str, WorkingMemorySlot] = {}

    def __len__(self) -> int:
        with self._lock:
            self._purge_expired_locked(self._time_fn())
            return len(self._slots)

    def _effective_activation(self, slot: WorkingMemorySlot, now: float) -> float:
        ttl = float(self.config.working_memory_ttl_seconds)
        age = max(0.0, now - slot.last_accessed_at)
        if age >= ttl:
            return 0.0
        decay = 1.0 - (age / ttl)
        recency_boost = 1.0 + 0.1 * min(slot.access_count, 10)
        return slot.base_activation * decay * recency_boost

    def _purge_expired_locked(self, now: float) -> int:
        ttl = float(self.config.working_memory_ttl_seconds)
        expired_ids = [
            ep_id for ep_id, slot in self._slots.items() if (now - slot.last_accessed_at) >= ttl
        ]
        for ep_id in expired_ids:
            del self._slots[ep_id]
        return len(expired_ids)

    def _evict_lowest_locked(self, now: float) -> None:
        if not self._slots:
            return
        victim_id = min(
            self._slots.keys(),
            key=lambda ep_id: (
                1 if self._slots[ep_id].is_labilized else 0,
                self._effective_activation(self._slots[ep_id], now),
                self._slots[ep_id].last_accessed_at,
                ep_id,
            ),
        )
        del self._slots[victim_id]

    def put(
        self,
        episode_id: str,
        active_bits: tuple[int, ...],
        triples: tuple[SemanticTriple, ...],
        trust_bucket: TrustBucket,
        agent_id: str,
        session_id: str | None = None,
        base_activation: float = 1.0,
        is_labilized: bool = False,
    ) -> WorkingMemorySlot:
        now = self._time_fn()
        with self._lock:
            self._purge_expired_locked(now)
            existing = self._slots.get(episode_id)
            if existing is not None:
                existing.active_bits = active_bits
                existing.triples = triples
                existing.trust_bucket = trust_bucket
                existing.agent_id = agent_id
                existing.session_id = session_id
                existing.last_accessed_at = now
                existing.access_count += 1
                existing.base_activation = max(existing.base_activation, base_activation)
                existing.is_labilized = is_labilized
                return existing

            while len(self._slots) >= self.config.working_memory_capacity:
                self._evict_lowest_locked(now)

            slot = WorkingMemorySlot(
                episode_id=episode_id,
                active_bits=active_bits,
                triples=triples,
                trust_bucket=trust_bucket,
                agent_id=agent_id,
                session_id=session_id,
                created_at=now,
                last_accessed_at=now,
                access_count=1,
                base_activation=base_activation,
                is_labilized=is_labilized,
            )
            self._slots[episode_id] = slot
            return slot

    def get(self, episode_id: str, touch: bool = True) -> WorkingMemorySlot | None:
        now = self._time_fn()
        with self._lock:
            self._purge_expired_locked(now)
            slot = self._slots.get(episode_id)
            if slot is None:
                return None
            if touch:
                slot.last_accessed_at = now
                slot.access_count += 1
            return slot

    def set_labilized(self, episode_id: str, labilized: bool) -> bool:
        now = self._time_fn()
        with self._lock:
            self._purge_expired_locked(now)
            slot = self._slots.get(episode_id)
            if slot is None:
                return False
            slot.is_labilized = labilized
            slot.last_accessed_at = now
            return True

    def evict(self, episode_id: str) -> bool:
        with self._lock:
            return self._slots.pop(episode_id, None) is not None

    def list_active(
        self,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> list[WorkingMemorySlot]:
        now = self._time_fn()
        with self._lock:
            self._purge_expired_locked(now)
            items = [
                slot
                for slot in self._slots.values()
                if (agent_id is None or slot.agent_id == agent_id)
                and (session_id is None or slot.session_id == session_id)
            ]
            items.sort(key=lambda s: -self._effective_activation(s, now))
            return items

    def get_context_bits(
        self,
        agent_id: str | None = None,
        session_id: str | None = None,
        max_slots: int = 4,
    ) -> tuple[int, ...]:
        active = self.list_active(agent_id=agent_id, session_id=session_id)[:max_slots]
        merged: set[int] = set()
        for slot in active:
            merged.update(slot.active_bits)
        return tuple(sorted(merged))

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()
