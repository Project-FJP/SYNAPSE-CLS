from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import re
import sqlite3
import threading
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse_cls.config import QuantumMathConfig, SynapseConfig
from synapse_cls.core.fast_extractor import DeterministicExtractor, expand_aliases
from synapse_cls.core.formatter import format_memory_output
from synapse_cls.core.hippocampus import HippocampalMemorySystem
from synapse_cls.core.index import InvertedSDRIndex
from synapse_cls.core.procedural import BasalGangliaProceduralMemory
from synapse_cls.core.quantum_math import (
    OnlineSDRMarginGuard,
    UnitaryPhasorSpace,
    qubo_select_diverse_replay_batch,
)
from synapse_cls.core.sdr import (
    FeatureVectorizer,
    SDREncoder,
    pack_bits,
    unpack_bits,
)
from synapse_cls.core.semantic import (
    NeocorticalSemanticMemory,
    SemanticEdgeRecord,
    SemanticNodeRecord,
    compute_consensus_prototype,
)
from synapse_cls.core.sleep_pipeline import (
    SLEEP_OUTPUT_SCHEMA,
    SafeMultiPhaseSleepPipeline,
    SleepCycleResult,
    SleepEpisodeInput,
    SleepLLMClient,
)
from synapse_cls.core.storage import SQLiteWALManager, WriteTransactionContext
from synapse_cls.core.temporal_models import (
    AgentRolePreset,
    MemoryPresetConfig,
    TemporalSemanticTriple,
    iso_after_seconds,
    map_role_preset_to_trust,
    parse_iso_ms,
    recency_weight,
)
from synapse_cls.core.working_memory import WorkingMemoryBuffer
from synapse_cls.models import (
    AgentPolicy,
    AuditOperation,
    ConfidenceVerdict,
    ConflictLink,
    ConflictResolutionState,
    ConsolidationResult,
    ContextMetadata,
    EpisodeStatus,
    ProvenanceRecord,
    PruningResult,
    RecallResult,
    ReconsolidateResult,
    RecordType,
    RememberResult,
    SemanticTriple,
    TrustBucket,
    UnlearnResult,
    canonical_json,
    compute_episode_content_hash,
)

_KV_PAIR_RE = re.compile(r"\b([a-zA-Z0-9_\-]{1,32}):([a-zA-Z0-9_\-\./@]{1,64})\b")
_SUBJECT_HINT_RE = re.compile(r"\b([A-Z][a-zA-Z0-9_\-]{2,})\b")


class GovernanceDeniedError(PermissionError):
    """Ausgelöst bei fehlenden Aktionsrechten, Trust-Verstoß oder aktiver Quarantäne."""


class RateLimitExceededError(GovernanceDeniedError):
    """Ausgelöst bei Überschreitung von `agent_policies.rate_limit_per_min`."""


class EpisodeNotFoundError(LookupError):
    """Ausgelöst, wenn eine Ziel-Episode nicht existiert."""


class _PruningCircuitBreakerTripped(Exception):
    def __init__(self, reason: str, post_error_rate: float) -> None:
        super().__init__(reason)
        self.reason = reason
        self.post_error_rate = post_error_rate


class BackgroundSleepScheduler:
    """Automatischer Hintergrund-Scheduler für Schlaf-Konsolidierung nach `idle_sleep_seconds`."""

    def __init__(self, engine: SynapseEngine, poll_interval_seconds: float = 1.0) -> None:
        self._engine = engine
        self._poll_interval = max(0.05, float(poll_interval_seconds))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_consolidated_activity_ts: float = -1.0
        self._last_purge_ts: float = 0.0

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="synapse-sleep-scheduler", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def check_once(self) -> ConsolidationResult | None:
        now = self._engine._time_fn()
        last_activity = self._engine.last_activity_ts
        idle_elapsed = now - last_activity
        result: ConsolidationResult | None = None
        if (
            last_activity > self._last_consolidated_activity_ts
            and idle_elapsed >= float(self._engine.config.idle_sleep_seconds)
        ):
            self._last_consolidated_activity_ts = last_activity
            result = self._engine.consolidate_and_replay()
            try:
                self._engine.purge_expired_soft_deletes()
                self._last_purge_ts = now
            except Exception:
                pass
        elif (
            idle_elapsed >= float(self._engine.config.idle_sleep_seconds)
            and (now - self._last_purge_ts) >= max(60.0, float(self._engine.config.idle_sleep_seconds))
        ):
            self._last_purge_ts = now
            try:
                self._engine.purge_expired_soft_deletes()
            except Exception:
                pass
        return result

    def _run_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._poll_interval):
            try:
                self.check_once()
            except Exception:
                continue


class SynapseEngine:
    """Zentraler Koordinator für alle 5 Verarbeitungsstufen von SYNAPSE-CLS."""

    def __init__(
        self,
        db_path: str | Path,
        config: SynapseConfig | None = None,
        vectorizer: FeatureVectorizer | None = None,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or SynapseConfig()
        self._time_fn = time_fn or time.time
        self.storage = SQLiteWALManager(db_path, config=self.config)
        self.encoder = SDREncoder(config=self.config, vectorizer=vectorizer)
        self.extractor = DeterministicExtractor()
        self.index = InvertedSDRIndex(config=self.config)
        self.working_memory = WorkingMemoryBuffer(config=self.config, time_fn=self._time_fn)
        self.hippocampus = HippocampalMemorySystem(config=self.config)
        self.semantic_memory = NeocorticalSemanticMemory(config=self.config)
        self.procedural_memory = BasalGangliaProceduralMemory(config=self.config)

        self._rate_windows: dict[str, deque[float]] = defaultdict(deque)
        self._initialized = False
        self.last_activity_ts: float = self._time_fn()
        self._sleep_scheduler: BackgroundSleepScheduler | None = None
        self.last_sleep_cycle_result: SleepCycleResult | None = None
        self.phasor_space: UnitaryPhasorSpace | None = None
        self.margin_guard: OnlineSDRMarginGuard | None = None
        self.sync_quantum_components()

    def _hydrate_margin_guard_from_db(self, conn: sqlite3.Connection) -> None:
        if self.margin_guard is None:
            return
        row = conn.execute(
            "SELECT value_json FROM system_kv_state WHERE key = 'online_sdr_margin_guard'"
        ).fetchone()
        if row is not None:
            try:
                state = json.loads(str(row["value_json"]))
                if isinstance(state, dict) and int(state.get("dim", 0)) == self.margin_guard.dim:
                    self.margin_guard.load_state(state)
            except Exception:
                pass

    def _persist_margin_guard_locked(self) -> None:
        if not self._initialized or self.margin_guard is None or self.storage._closed:
            return
        state_json = canonical_json(self.margin_guard.get_state())
        now_int = int(self._time_fn())
        with self.storage.write_transaction() as tx:
            tx.conn.execute(
                """
                INSERT INTO system_kv_state (key, value_json, updated_at)
                VALUES ('online_sdr_margin_guard', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (state_json, now_int),
            )

    def sync_quantum_components(self) -> None:
        """Initialisiert/aktualisiert PhasorSpace, MarginGuard & Hybrid-Semantik-Encoder aus self.config.quantum."""
        qcfg = self.config.quantum
        self.encoder.configure_semantic(self.config)

        if qcfg.use_phasor_binding:
            if self.phasor_space is None or self.phasor_space.dim != qcfg.phasor_dim:
                self.phasor_space = UnitaryPhasorSpace(dim=qcfg.phasor_dim, seed=42)
        else:
            self.phasor_space = None

        if qcfg.use_sdr_margin_guard:
            if self.margin_guard is None or self.margin_guard.dim != self.config.total_bits:
                self.margin_guard = OnlineSDRMarginGuard(dim=self.config.total_bits, c_reg=0.5)
            if self._initialized and (self.margin_guard.pos_updates == 0 and self.margin_guard.neg_updates == 0):
                with self.storage.read_connection(consistent_snapshot=False) as rconn:
                    self._hydrate_margin_guard_from_db(rconn)
        else:
            self.margin_guard = None

    def set_quantum_config(self, updates: Mapping[str, Any] | QuantumMathConfig) -> QuantumMathConfig:
        """Validiert und übernimmt v5.0 Quantum-/Mathematik-Konfiguration atomar zur Laufzeit."""
        if isinstance(updates, QuantumMathConfig):
            new_qcfg = updates
        else:
            merged = self.config.quantum.model_dump()
            for key, val in updates.items():
                if val is not None:
                    merged[key] = val
            new_qcfg = QuantumMathConfig.model_validate(merged)

        new_config = self.config.model_copy(update={"quantum": new_qcfg})
        self.config = new_config
        self.storage.config = new_config
        self.encoder.config = new_config
        self.index.config = new_config
        self.working_memory.config = new_config
        self.hippocampus.config = new_config
        self.semantic_memory.config = new_config
        self.procedural_memory.config = new_config
        self.sync_quantum_components()
        return new_qcfg

    def _compute_phasor_blob(self, triples: Sequence[SemanticTriple]) -> bytes | None:
        if not self.config.quantum.use_phasor_binding or self.phasor_space is None or not triples:
            return None
        primary = triples[0]
        phasor = self.phasor_space.encode_triple(primary.subject, primary.predicate, primary.object)
        angles = self.phasor_space.to_phase_angles(phasor).astype(np.float32, copy=False)
        return angles.tobytes()

    def _verify_episode_hash(
        self,
        *,
        episode_id: str,
        sdr_blob: bytes,
        canonical_triples: Any,
        agent_id: str,
        trust_bucket: TrustBucket,
        created_at: int,
        context_meta: Any,
        stored_hash: str,
    ) -> tuple[bool, str]:
        algo = self.config.quantum.hash_algorithm
        expected = compute_episode_content_hash(
            episode_id=episode_id,
            sdr_blob=sdr_blob,
            canonical_triples=canonical_triples,
            agent_id=agent_id,
            trust_bucket=trust_bucket,
            created_at=created_at,
            context_meta=context_meta,
            algorithm=algo,
        )
        if hmac.compare_digest(expected, stored_hash):
            return True, expected
        if algo != "sha256":
            legacy_expected = compute_episode_content_hash(
                episode_id=episode_id,
                sdr_blob=sdr_blob,
                canonical_triples=canonical_triples,
                agent_id=agent_id,
                trust_bucket=trust_bucket,
                created_at=created_at,
                context_meta=context_meta,
                algorithm="sha256",
            )
            if hmac.compare_digest(legacy_expected, stored_hash):
                return True, legacy_expected
        return False, expected

    def _now_iso(self, ts: float | None = None) -> str:
        eff_ts = self._time_fn() if ts is None else ts
        return dt.datetime.fromtimestamp(eff_ts, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")

    def _now_ms(self, ts: float | None = None) -> int:
        eff_ts = self._time_fn() if ts is None else ts
        return int(eff_ts * 1000)

    def initialize(self, hydrate: bool = True) -> None:
        self.storage.initialize()
        self._initialized = True
        if hydrate:
            self.hydrate()

    def hydrate(self) -> dict[str, int]:
        if not self._initialized:
            self.storage.initialize()
            self._initialized = True

        now_iso = self._now_iso()
        with self.storage.read_connection(consistent_snapshot=True) as rconn:
            ep_rows = rconn.execute(
                """
                SELECT episode_id, sdr_blob
                FROM episodic_traces
                WHERE status = 'ACTIVE'
                  AND soft_deleted_at_iso IS NULL
                  AND (expires_at_iso IS NULL OR expires_at_iso > ?)
                """,
                (now_iso,),
            ).fetchall()
            ep_entries: list[tuple[RecordType, str, tuple[int, ...]]] = [
                (
                    RecordType.EPISODIC,
                    str(row["episode_id"]),
                    tuple(int(b) for b in unpack_bits(bytes(row["sdr_blob"]), self.config.total_bits)),
                )
                for row in ep_rows
            ]
            self.index.bulk_load(ep_entries, replace=True)
            sem_count = self.semantic_memory.hydrate_from_db(rconn, index=self.index)
            ca3_count = self.hippocampus.hydrate_from_db(rconn)
            proc_count = self.procedural_memory.hydrate_from_db(rconn)
            if self.margin_guard is not None:
                self._hydrate_margin_guard_from_db(rconn)

        return {
            "episodic_indexed": len(ep_entries),
            "semantic_nodes": sem_count,
            "ca3_pairs": ca3_count,
            "procedural_policies": proc_count,
        }

    def start_sleep_scheduler(self, poll_interval_seconds: float = 1.0) -> BackgroundSleepScheduler:
        if self._sleep_scheduler is None:
            self._sleep_scheduler = BackgroundSleepScheduler(
                self, poll_interval_seconds=poll_interval_seconds
            )
        self._sleep_scheduler.start()
        return self._sleep_scheduler

    def stop_sleep_scheduler(self) -> None:
        if self._sleep_scheduler is not None:
            self._sleep_scheduler.stop()

    def close(self) -> None:
        self.stop_sleep_scheduler()
        if self._initialized and self.margin_guard is not None and not self.storage._closed:
            try:
                self._persist_margin_guard_locked()
            except Exception:
                pass
        self.storage.close()

    def set_memory_preset(self, preset_name: str, **overrides: Any) -> MemoryPresetConfig:
        """Schaltet das aktive Memory-Preset atomar für Engine und alle Subsysteme um."""
        clean_overrides = {k: v for k, v in overrides.items() if v is not None}
        new_preset = MemoryPresetConfig.from_preset(preset_name, **clean_overrides)
        new_config = self.config.model_copy(
            update={
                "preset": new_preset,
                "idle_sleep_seconds": new_preset.sleep_idle_seconds,
                "soft_delete_grace_hours": new_preset.soft_delete_grace_hours,
                "recency_half_life_hours": new_preset.recency_half_life_hours,
                "default_output_format": new_preset.output_format,
            }
        )
        self.config = new_config
        self.storage.config = new_config
        self.encoder.config = new_config
        self.index.config = new_config
        self.working_memory.config = new_config
        self.hippocampus.config = new_config
        self.semantic_memory.config = new_config
        self.procedural_memory.config = new_config
        self.sync_quantum_components()
        return new_preset

    @staticmethod
    def _normalize_str(value: str) -> str:
        return " ".join(value.strip().lower().split())

    @classmethod
    def _semantic_node_id(cls, label: str) -> str:
        norm = cls._normalize_str(label)
        return f"node_{hashlib.sha256(norm.encode('utf-8')).hexdigest()[:16]}"

    @classmethod
    def _semantic_edge_id(cls, source_node_id: str, relation_type: str, target_node_id: str) -> str:
        key = f"{source_node_id}|{cls._normalize_str(relation_type)}|{target_node_id}"
        return f"edge_{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}"

    def get_agent_policy(self, agent_id: str) -> AgentPolicy | None:
        with self.storage.read_connection() as rconn:
            row = rconn.execute(
                """
                SELECT agent_id, max_trust_bucket, can_write, can_reconsolidate,
                       can_unlearn, is_quarantined, rate_limit_per_min, updated_at
                FROM agent_policies WHERE agent_id = ?
                """,
                (agent_id,),
            ).fetchone()
            if row is None:
                return None
            return AgentPolicy(
                agent_id=str(row["agent_id"]),
                max_trust_bucket=TrustBucket(row["max_trust_bucket"]),
                can_write=bool(row["can_write"]),
                can_reconsolidate=bool(row["can_reconsolidate"]),
                can_unlearn=bool(row["can_unlearn"]),
                is_quarantined=bool(row["is_quarantined"]),
                rate_limit_per_min=int(row["rate_limit_per_min"]),
                updated_at=int(row["updated_at"]),
            )

    def update_agent_policy(
        self,
        admin_agent_id: str,
        target_agent_id: str,
        max_trust_bucket: TrustBucket | None = None,
        can_write: bool | None = None,
        can_reconsolidate: bool | None = None,
        can_unlearn: bool | None = None,
        is_quarantined: bool | None = None,
        rate_limit_per_min: int | None = None,
    ) -> AgentPolicy:
        admin_policy = self.get_agent_policy(admin_agent_id)
        if (
            admin_policy is None
            or admin_policy.is_quarantined
            or admin_policy.max_trust_bucket.rank < TrustBucket.SYSTEM_UI.rank
        ):
            self._log_governance_denial(admin_agent_id, "POLICY_UPDATED", f"DENIED_FOR:{target_agent_id}")
            raise GovernanceDeniedError(f"{admin_agent_id!r} darf keine Agent-Policies ändern.")

        existing = self.get_agent_policy(target_agent_id)
        now_int = int(self._time_fn())
        new_policy = AgentPolicy(
            agent_id=target_agent_id,
            max_trust_bucket=max_trust_bucket
            or (existing.max_trust_bucket if existing else TrustBucket.UNVERIFIED_CHAT),
            can_write=can_write if can_write is not None else (existing.can_write if existing else True),
            can_reconsolidate=can_reconsolidate
            if can_reconsolidate is not None
            else (existing.can_reconsolidate if existing else False),
            can_unlearn=can_unlearn
            if can_unlearn is not None
            else (existing.can_unlearn if existing else False),
            is_quarantined=is_quarantined
            if is_quarantined is not None
            else (existing.is_quarantined if existing else False),
            rate_limit_per_min=rate_limit_per_min
            if rate_limit_per_min is not None
            else (existing.rate_limit_per_min if existing else 120),
            updated_at=now_int,
        )

        with self.storage.write_transaction() as tx:
            tx.conn.execute(
                """
                INSERT INTO agent_policies (
                    agent_id, max_trust_bucket, can_write, can_reconsolidate,
                    can_unlearn, is_quarantined, rate_limit_per_min, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_id) DO UPDATE SET
                    max_trust_bucket = excluded.max_trust_bucket,
                    can_write = excluded.can_write,
                    can_reconsolidate = excluded.can_reconsolidate,
                    can_unlearn = excluded.can_unlearn,
                    is_quarantined = excluded.is_quarantined,
                    rate_limit_per_min = excluded.rate_limit_per_min,
                    updated_at = excluded.updated_at
                """,
                (
                    new_policy.agent_id,
                    new_policy.max_trust_bucket.value,
                    1 if new_policy.can_write else 0,
                    1 if new_policy.can_reconsolidate else 0,
                    1 if new_policy.can_unlearn else 0,
                    1 if new_policy.is_quarantined else 0,
                    new_policy.rate_limit_per_min,
                    new_policy.updated_at,
                ),
            )
            self.storage.append_audit_log(
                tx.conn,
                agent_id=admin_agent_id,
                operation=AuditOperation.POLICY_UPDATED,
                target_id=target_agent_id,
                details=new_policy.model_dump(mode="json"),
                timestamp=now_int,
            )
        return new_policy

    def register_validation_anchor(
        self,
        anchor_id: str,
        query_text: str,
        expected_target_id: str,
        query_symbols: Sequence[str] = (),
        min_confidence: float = 0.75,
        is_protected_fact: bool = True,
    ) -> None:
        if not self._initialized:
            self.initialize(hydrate=True)
        now_int = int(self._time_fn())
        with self.storage.write_transaction() as tx:
            tx.conn.execute(
                """
                INSERT INTO validation_anchors (
                    anchor_id, query_text, query_symbols_json,
                    expected_target_id, min_confidence, is_protected_fact, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(anchor_id) DO UPDATE SET
                    query_text = excluded.query_text,
                    query_symbols_json = excluded.query_symbols_json,
                    expected_target_id = excluded.expected_target_id,
                    min_confidence = excluded.min_confidence,
                    is_protected_fact = excluded.is_protected_fact
                """,
                (
                    anchor_id,
                    query_text,
                    canonical_json(list(query_symbols)),
                    expected_target_id,
                    float(min_confidence),
                    1 if is_protected_fact else 0,
                    now_int,
                ),
            )

    def _log_governance_denial(
        self, agent_id: str, action: str, reason: str, target_id: str | None = None
    ) -> None:
        now_int = int(self._time_fn())
        with self.storage.write_transaction() as tx:
            self.storage.append_audit_log(
                tx.conn,
                agent_id=agent_id,
                operation=AuditOperation.GOVERNANCE_DENIED,
                target_id=target_id or agent_id,
                details={"action": action, "reason": reason},
                timestamp=now_int,
            )

    def _enforce_write_policy(self, agent_id: str) -> AgentPolicy:
        policy = self.get_agent_policy(agent_id)
        if policy is None:
            self._log_governance_denial(agent_id, "REMEMBER", "UNKNOWN_AGENT")
            raise GovernanceDeniedError(f"Unbekannter Agent ohne Policy: {agent_id!r}")
        if policy.is_quarantined:
            self._log_governance_denial(agent_id, "REMEMBER", "AGENT_QUARANTINED")
            raise GovernanceDeniedError(f"Agent {agent_id!r} befindet sich in Quarantäne.")
        if not policy.can_write:
            self._log_governance_denial(agent_id, "REMEMBER", "WRITE_DISABLED")
            raise GovernanceDeniedError(f"Agent {agent_id!r} besitzt keine Schreibberechtigung.")

        now = self._time_fn()
        window = self._rate_windows[agent_id]
        cutoff = now - 60.0
        while window and window[0] < cutoff:
            window.popleft()
        if len(window) >= policy.rate_limit_per_min:
            self._log_governance_denial(
                agent_id, "REMEMBER", f"RATE_LIMIT_EXCEEDED:{policy.rate_limit_per_min}/min"
            )
            raise RateLimitExceededError(
                f"Rate-Limit für {agent_id!r} überschritten ({policy.rate_limit_per_min}/min)."
            )
        window.append(now)
        return policy

    def _derive_triples(
        self,
        episode_id: str,
        text: str | None,
        symbols: Sequence[str] | Mapping[str, Any] | None,
        explicit_triples: Sequence[SemanticTriple] | None,
    ) -> list[SemanticTriple]:
        if explicit_triples is not None:
            return [
                SemanticTriple(
                    subject=t.subject,
                    predicate=t.predicate,
                    object=t.object,
                    source_episode_ids=t.source_episode_ids or (episode_id,),
                    confidence=t.confidence,
                )
                for t in explicit_triples
            ]

        derived: list[SemanticTriple] = []
        subject_hint = episode_id
        if text:
            m = _SUBJECT_HINT_RE.search(text)
            if m:
                subject_hint = m.group(1)

        kv_pairs: list[tuple[str, str]] = []
        if isinstance(symbols, Mapping):
            kv_pairs.extend((str(k), str(v)) for k, v in symbols.items())
        elif symbols is not None:
            for item in symbols:
                if ":" in item:
                    k, v = item.split(":", 1)
                    kv_pairs.append((k, v))

        if text:
            for k, v in _KV_PAIR_RE.findall(text):
                if k.lower() != "tag":
                    kv_pairs.append((k, v))

        seen: set[tuple[str, str, str]] = set()
        for k, v in kv_pairs:
            k_norm = k.strip()
            v_norm = v.strip()
            if not k_norm or not v_norm:
                continue
            key = (subject_hint.lower(), k_norm.lower(), v_norm.lower())
            if key not in seen:
                seen.add(key)
                derived.append(
                    SemanticTriple(
                        subject=subject_hint,
                        predicate=k_norm,
                        object=v_norm,
                        source_episode_ids=(episode_id,),
                        confidence=1.0,
                    )
                )
        return derived

    def _detect_conflicts(
        self,
        episode_id: str,
        sdr_bits: tuple[int, ...],
        symbol_bits: tuple[int, ...],
        new_triples: Sequence[SemanticTriple],
        created_at: int,
    ) -> list[ConflictLink]:
        if not new_triples:
            return []
        probe = symbol_bits if len(symbol_bits) >= 2 else sdr_bits
        if not probe:
            return []

        candidates = self.index.query(probe, top_k=20, min_overlap=min(2, len(probe)))
        if not candidates:
            return []

        ep_ids = [c.record_id for c in candidates if c.record_type is RecordType.EPISODIC]
        sem_ids = [c.record_id for c in candidates if c.record_type is RecordType.SEMANTIC]
        target_records: list[tuple[str, TrustBucket, list[SemanticTriple], bytes | None]] = []

        if ep_ids:
            placeholders = ",".join("?" for _ in ep_ids)
            with self.storage.read_connection() as rconn:
                rows = rconn.execute(
                    f"""
                    SELECT episode_id, trust_bucket, canonical_triples, phasor_angles_blob
                    FROM episodic_traces
                    WHERE status = 'ACTIVE' AND episode_id IN ({placeholders})
                    """,
                    ep_ids,
                ).fetchall()
                for row in rows:
                    tb = TrustBucket(row["trust_bucket"])
                    if tb.rank < TrustBucket.VERIFIED_AGENT.rank:
                        continue
                    t_list = [
                        SemanticTriple.model_validate(item)
                        for item in json.loads(row["canonical_triples"])
                    ]
                    raw_blob = row["phasor_angles_blob"]
                    target_records.append(
                        (
                            str(row["episode_id"]),
                            tb,
                            t_list,
                            bytes(raw_blob) if raw_blob is not None else None,
                        )
                    )

        for nid in sem_ids:
            node = self.semantic_memory.get_node(nid)
            if node is not None and node.trust_bucket.rank >= TrustBucket.VERIFIED_AGENT.rank:
                target_records.append((node.node_id, node.trust_bucket, list(node.canonical_triples), None))

        new_sp_map: dict[tuple[str, str], str] = {
            (self._normalize_str(t.subject), self._normalize_str(t.predicate)): self._normalize_str(t.object)
            for t in new_triples
        }
        use_phasor = self.config.quantum.use_phasor_binding and self.phasor_space is not None

        conflicts: list[ConflictLink] = []
        flagged_targets: set[str] = set()
        for target_id, _tb, existing_triples, ex_phasor_blob in target_records:
            if target_id == episode_id or target_id in flagged_targets:
                continue
            for ex in existing_triples:
                sp = (self._normalize_str(ex.subject), self._normalize_str(ex.predicate))
                if sp in new_sp_map:
                    new_obj = new_sp_map[sp]
                    if new_obj != self._normalize_str(ex.object):
                        flagged_targets.add(target_id)
                        conflicts.append(
                            ConflictLink(
                                conflict_id=f"cfl_{uuid.uuid4().hex[:16]}",
                                new_episode_id=episode_id,
                                existing_target_id=target_id,
                                conflict_reason=f"SYMBOL_CONTRADICTION: {ex.subject}.{ex.predicate}={ex.object} vs {new_obj}",
                                resolution_state=ConflictResolutionState.OPEN,
                                created_at=created_at,
                            )
                        )
                        break

                if use_phasor and self.phasor_space is not None:
                    ex_s_norm = self._normalize_str(ex.subject)
                    ex_p_norm = self._normalize_str(ex.predicate)
                    ex_o_norm = self._normalize_str(ex.object)
                    for nt in new_triples:
                        nt_s = self._normalize_str(nt.subject)
                        nt_p = self._normalize_str(nt.predicate)
                        nt_o = self._normalize_str(nt.object)
                        if (
                            ex_p_norm == nt_p
                            and ex_s_norm != ex_o_norm
                            and nt_s == ex_o_norm
                            and nt_o == ex_s_norm
                        ):
                            new_ph = self.phasor_space.encode_triple(nt.subject, nt.predicate, nt.object)
                            if ex_phasor_blob is not None and len(ex_phasor_blob) == self.phasor_space.dim * 4:
                                ex_angles = np.frombuffer(ex_phasor_blob, dtype=np.float32)
                                ex_ph = self.phasor_space.from_phase_angles(ex_angles)
                            else:
                                ex_ph = self.phasor_space.encode_triple(ex.subject, ex.predicate, ex.object)
                            new_subj_role = self.phasor_space.unbind(
                                new_ph, self.phasor_space.encode_symbol("role:subject")
                            )
                            ex_subj_role = self.phasor_space.unbind(
                                ex_ph, self.phasor_space.encode_symbol("role:subject")
                            )
                            role_fid = self.phasor_space.fidelity_kernel(new_subj_role, ex_subj_role)
                            if role_fid < 0.35:
                                flagged_targets.add(target_id)
                                conflicts.append(
                                    ConflictLink(
                                        conflict_id=f"cfl_{uuid.uuid4().hex[:16]}",
                                        new_episode_id=episode_id,
                                        existing_target_id=target_id,
                                        conflict_reason=(
                                            f"PHASOR_ROLE_INVERSION (fid={role_fid:.3f}): "
                                            f"{ex.subject} {ex.predicate} {ex.object} vs {nt.subject} {nt.predicate} {nt.object}"
                                        ),
                                        resolution_state=ConflictResolutionState.OPEN,
                                        created_at=created_at,
                                    )
                                )
                                break
                    if target_id in flagged_targets:
                        break
        return conflicts

    def _persist_temporal_triples(
        self,
        tx: WriteTransactionContext,
        episode_id: str,
        triples: Sequence[TemporalSemanticTriple],
        now_iso: str,
        now_int: int,
        *,
        allow_supersede: bool,
        superseded_hints: Sequence[tuple[str, str, str]] = (),
    ) -> list[str]:
        """Persistiert TemporalSemanticTriples und führt optional bi-temporales Auto-Supersede aus."""
        superseded_episode_ids: set[str] = set()

        for tt in triples:
            tx.conn.execute(
                """
                INSERT INTO temporal_triples (
                    triple_id, subject, predicate, object, tags_json,
                    functional, negated, created_at_iso, last_verified_iso,
                    valid_from_iso, valid_to_iso, expires_at_iso, soft_deleted_at_iso,
                    trust_tier, provenance, source_episode_id, superseded_by_id, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(triple_id) DO UPDATE SET
                    last_verified_iso = excluded.last_verified_iso,
                    valid_to_iso = excluded.valid_to_iso,
                    soft_deleted_at_iso = excluded.soft_deleted_at_iso,
                    superseded_by_id = excluded.superseded_by_id,
                    status = excluded.status
                """,
                (
                    tt.triple_id,
                    tt.subject,
                    tt.predicate,
                    tt.obj,
                    canonical_json(list(tt.tags)),
                    1 if tt.functional else 0,
                    1 if tt.negated else 0,
                    tt.created_at_iso,
                    tt.last_verified_iso,
                    tt.valid_from_iso,
                    tt.valid_to_iso,
                    tt.expires_at_iso,
                    tt.soft_deleted_at_iso,
                    float(tt.trust_tier),
                    tt.provenance,
                    tt.source_trace_id or episode_id,
                    tt.superseded_by_id,
                    tt.status,
                ),
            )

            if allow_supersede and self.config.preset.auto_supersede_functional and tt.functional and not tt.negated and tt.status == "active":
                old_rows = tx.conn.execute(
                    """
                    SELECT triple_id, source_episode_id, trust_tier
                    FROM temporal_triples
                    WHERE status = 'active'
                      AND soft_deleted_at_iso IS NULL
                      AND triple_id != ?
                      AND LOWER(subject) = LOWER(?)
                      AND LOWER(predicate) = LOWER(?)
                      AND LOWER(object) != LOWER(?)
                      AND trust_tier <= ?
                    """,
                    (tt.triple_id, tt.subject, tt.predicate, tt.obj, float(tt.trust_tier) + 1e-9),
                ).fetchall()
                for old_r in old_rows:
                    old_tid = str(old_r["triple_id"])
                    old_ep = str(old_r["source_episode_id"])
                    soft_del = None if self.config.preset.keep_invalidated_history else now_iso
                    tx.conn.execute(
                        """
                        UPDATE temporal_triples
                        SET status = 'superseded',
                            valid_to_iso = ?,
                            soft_deleted_at_iso = COALESCE(soft_deleted_at_iso, ?),
                            superseded_by_id = ?
                        WHERE triple_id = ?
                        """,
                        (now_iso, soft_del, tt.triple_id, old_tid),
                    )
                    if old_ep != episode_id:
                        superseded_episode_ids.add(old_ep)

        if allow_supersede and superseded_hints:
            by_sp = {(t.subject.casefold(), t.predicate.casefold()): t for t in triples if not t.negated}
            for h_subj, h_pred, h_old_obj in superseded_hints:
                rep = by_sp.get((h_subj.casefold(), h_pred.casefold()))
                rep_id = rep.triple_id if rep is not None else None
                rep_tier = float(rep.trust_tier) if rep is not None else 1.0
                soft_del = None if self.config.preset.keep_invalidated_history else now_iso
                hint_rows = tx.conn.execute(
                    """
                    SELECT triple_id, source_episode_id
                    FROM temporal_triples
                    WHERE status = 'active'
                      AND soft_deleted_at_iso IS NULL
                      AND LOWER(subject) = LOWER(?)
                      AND LOWER(predicate) = LOWER(?)
                      AND LOWER(object) = LOWER(?)
                      AND trust_tier <= ?
                      AND source_episode_id != ?
                    """,
                    (h_subj, h_pred, h_old_obj, rep_tier + 1e-9, episode_id),
                ).fetchall()
                for hr in hint_rows:
                    tx.conn.execute(
                        """
                        UPDATE temporal_triples
                        SET status = 'superseded',
                            valid_to_iso = ?,
                            soft_deleted_at_iso = COALESCE(soft_deleted_at_iso, ?),
                            superseded_by_id = ?
                        WHERE triple_id = ?
                        """,
                        (now_iso, soft_del, rep_id, str(hr["triple_id"])),
                    )
                    superseded_episode_ids.add(str(hr["source_episode_id"]))

        for sup_ep in superseded_episode_ids:
            tx.conn.execute(
                "UPDATE episodic_traces SET version = version + 1, updated_at = ? WHERE episode_id = ?",
                (now_int, sup_ep),
            )
        return sorted(superseded_episode_ids)

    # ------------------------------------------------------------------
    # Stufe 1: Aufnahme & Filterung (remember / encode_episode)
    # ------------------------------------------------------------------

    def encode_episode(
        self,
        agent_id: str,
        text: str | None = None,
        symbols: Sequence[str] | Mapping[str, Any] | None = None,
        triples: Sequence[SemanticTriple] | None = None,
        context: ContextMetadata | None = None,
        tags: Sequence[str] | None = None,
        requested_trust: TrustBucket | None = None,
        episode_id: str | None = None,
        raw_summary_ref: str | None = None,
        replay_priority: float = 0.5,
        is_protected: bool = False,
        prev_episode_id: str | None = None,
        auto_extract: bool = True,
        ttl_seconds: float | None = None,
        role_preset: AgentRolePreset | str | None = None,
    ) -> RememberResult:
        if not self._initialized:
            self.initialize(hydrate=True)

        policy = self._enforce_write_policy(agent_id)
        now_float = self._time_fn()
        now_int = int(now_float)
        now_iso = self._now_iso(now_float)
        ep_id = episode_id or f"ep_{uuid.uuid4().hex[:16]}"
        clean_tags = tuple(sorted(set(tags or ())))

        eff_trust = policy.max_trust_bucket
        if requested_trust is not None and requested_trust.rank < eff_trust.rank:
            eff_trust = requested_trust

        role_name = "worker"
        force_quarantine = False
        if role_preset is not None:
            role_enum = (
                AgentRolePreset(role_preset.strip().lower())
                if isinstance(role_preset, str)
                else role_preset
            )
            role_cfg = map_role_preset_to_trust(role_enum)
            role_name = role_enum.value
            preset_bucket: TrustBucket = role_cfg["trust_bucket"]
            if preset_bucket.rank < eff_trust.rank:
                eff_trust = preset_bucket
            force_quarantine = bool(role_cfg.get("force_quarantine", False))

        if force_quarantine:
            eff_trust = TrustBucket.UNVERIFIED_CHAT
            ep_status = EpisodeStatus.QUARANTINED
            triple_status: str = "quarantined"
        else:
            ep_status = EpisodeStatus.ACTIVE
            triple_status = "active"

        expires_at_iso = (
            iso_after_seconds(ttl_seconds, base_iso=now_iso)
            if ttl_seconds is not None
            else None
        )

        eff_context = context or ContextMetadata(timestamp=now_int, agent_id=agent_id)
        if eff_context.timestamp is None or eff_context.agent_id is None:
            eff_context = ContextMetadata(
                timestamp=eff_context.timestamp if eff_context.timestamp is not None else now_int,
                location=eff_context.location,
                session_id=eff_context.session_id,
                agent_id=eff_context.agent_id or agent_id,
                extra=eff_context.extra,
            )

        extracted = None
        if auto_extract and triples is None and text and text.strip():
            extracted = self.extractor.extract(
                text,
                trust_tier=eff_trust.default_ca3_weight,
                provenance=f"system1:{agent_id}",
                tags=clean_tags,
                ttl_seconds=ttl_seconds,
                source_trace_id=ep_id,
                status=triple_status,
                now_iso=now_iso,
            )

        if extracted is not None:
            temporal_triples: list[TemporalSemanticTriple] = list(extracted.triples)
            seen_tt = {
                (t.subject.casefold(), t.predicate.casefold(), t.obj.casefold())
                for t in temporal_triples
            }
            sym_triples = self._derive_triples(
                episode_id=ep_id, text=None, symbols=symbols, explicit_triples=None
            )
            for st in sym_triples:
                k_sp = (st.subject.casefold(), st.predicate.casefold(), st.object.casefold())
                if k_sp not in seen_tt:
                    seen_tt.add(k_sp)
                    temporal_triples.append(
                        TemporalSemanticTriple.from_semantic_triple(
                            st,
                            source_trace_id=ep_id,
                            trust_tier=eff_trust.default_ca3_weight,
                            provenance=f"system1:{agent_id}",
                            tags=clean_tags,
                            expires_at_iso=expires_at_iso,
                            status=triple_status,  # type: ignore[arg-type]
                            valid_from_iso=now_iso,
                        )
                    )
            derived_triples = [t.to_semantic_triple() for t in temporal_triples]
            eff_symbols: Sequence[str] | Mapping[str, Any] | None = (
                symbols if symbols is not None else (extracted.symbols or None)
            )
            eff_aliases: tuple[str, ...] | None = extracted.aliases or None
            superseded_hints = extracted.superseded_hints
        else:
            derived_triples = self._derive_triples(
                episode_id=ep_id, text=text, symbols=symbols, explicit_triples=triples
            )
            temporal_triples = [
                TemporalSemanticTriple.from_semantic_triple(
                    t,
                    source_trace_id=ep_id,
                    trust_tier=eff_trust.default_ca3_weight,
                    provenance="explicit" if triples is not None else f"system1:{agent_id}",
                    tags=clean_tags,
                    expires_at_iso=expires_at_iso,
                    status=triple_status,  # type: ignore[arg-type]
                    valid_from_iso=now_iso,
                )
                for t in derived_triples
            ]
            eff_symbols = symbols
            eff_aliases = None
            superseded_hints = ()

        sdr = self.encoder.encode(
            text=text,
            symbols=eff_symbols,
            triples=derived_triples,
            context=eff_context,
            aliases=eff_aliases,
        )
        if not sdr.active_bits:
            return RememberResult(accepted=False, dropped_by_predictive_coding=True, salience=0.0)

        salience, _ = self.semantic_memory.compute_prediction_error(sdr.active_bits, self.index)
        if not force_quarantine and salience < self.config.salience_threshold:
            return RememberResult(accepted=False, dropped_by_predictive_coding=True, salience=salience)

        guard_quarantined = False
        margin_score: float | None = None
        if (
            self.config.quantum.use_sdr_margin_guard
            and self.margin_guard is not None
            and self.margin_guard.is_ready
            and not force_quarantine
        ):
            margin_score = self.margin_guard.decision_score(sdr.active_bits)
            if margin_score < self.config.quantum.margin_guard_threshold:
                guard_quarantined = True
                force_quarantine = True
                ep_status = EpisodeStatus.QUARANTINED
                triple_status = "quarantined"
                temporal_triples = [
                    tt.model_copy(update={"status": "quarantined"}) for tt in temporal_triples
                ]

        neighbor_min_ov = max(2, min(self.config.min_candidate_overlap, len(sdr.active_bits) // 3))
        ep_neighbors = self.index.query(
            sdr.active_bits, top_k=10, min_overlap=neighbor_min_ov, record_type=RecordType.EPISODIC
        )
        neighbor_bits_map: dict[str, tuple[int, ...]] = {}
        for cand in ep_neighbors:
            if cand.record_id == ep_id:
                continue
            nbits = self.index.get_active_bits(RecordType.EPISODIC, cand.record_id)
            if nbits is not None:
                neighbor_bits_map[cand.record_id] = nbits

        context_salt = (
            f"{eff_context.timestamp}|{eff_context.location or ''}|"
            f"{eff_context.session_id or ''}|{eff_context.agent_id or ''}"
        )
        dg_bits, dg_separated = self.hippocampus.separate_pattern(
            episode_id=ep_id, raw_sdr=sdr, neighbor_bits_map=neighbor_bits_map, context_salt=context_salt
        )

        raw_conflicts = (
            []
            if force_quarantine
            else self._detect_conflicts(
                episode_id=ep_id,
                sdr_bits=sdr.active_bits,
                symbol_bits=sdr.symbol_bits,
                new_triples=derived_triples,
                created_at=now_int,
            )
        )

        # Konflikte unterdrücken, wenn ein vertrauenswürdigerer/gleichwertiger Agent ein funktionales Faktum sauber ablöst
        superseded_by_auto: set[str] = set()
        if raw_conflicts and self.config.preset.auto_supersede_functional and not force_quarantine:
            func_sps = {
                (t.subject.casefold(), t.predicate.casefold())
                for t in temporal_triples
                if t.functional and not t.negated
            }
            if func_sps:
                with self.storage.read_connection() as rconn:
                    for cfl in raw_conflicts:
                        tgt = cfl.existing_target_id
                        rows = rconn.execute(
                            """
                            SELECT subject, predicate, trust_tier
                            FROM temporal_triples
                            WHERE source_episode_id = ? AND status = 'active'
                            """,
                            (tgt,),
                        ).fetchall()
                        if rows and all(
                            (str(r["subject"]).casefold(), str(r["predicate"]).casefold()) in func_sps
                            and float(r["trust_tier"]) <= eff_trust.default_ca3_weight + 1e-9
                            for r in rows
                        ):
                            superseded_by_auto.add(cfl.conflict_id)

        conflicts = [c for c in raw_conflicts if c.conflict_id not in superseded_by_auto]

        triples_json_list = [t.model_dump(mode="json") for t in derived_triples]
        ctx_json_dict = eff_context.model_dump(mode="json")
        content_hash = compute_episode_content_hash(
            episode_id=ep_id,
            sdr_blob=sdr.sdr_blob,
            canonical_triples=triples_json_list,
            agent_id=agent_id,
            trust_bucket=eff_trust,
            created_at=now_int,
            context_meta=ctx_json_dict,
            algorithm=self.config.quantum.hash_algorithm,
        )
        phasor_angles_blob = self._compute_phasor_blob(derived_triples)

        with self.storage.write_transaction() as tx:
            tx.conn.execute(
                """
                INSERT INTO episodic_traces (
                    episode_id, agent_id, sdr_blob, active_bits_json, context_meta_json,
                    canonical_triples, raw_summary_ref, trust_bucket, consolidation_stage,
                    is_labilized, status, tags_json, content_hash, created_at, updated_at,
                    version, expires_at_iso, soft_deleted_at_iso, role_preset, phasor_angles_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0, ?, ?, ?, ?, ?, 1, ?, NULL, ?, ?)
                """,
                (
                    ep_id,
                    agent_id,
                    sdr.sdr_blob,
                    json.dumps(list(sdr.active_bits)),
                    canonical_json(ctx_json_dict),
                    canonical_json(triples_json_list),
                    raw_summary_ref if raw_summary_ref is not None else text,
                    eff_trust.value,
                    ep_status.value,
                    canonical_json(list(clean_tags)),
                    content_hash,
                    now_int,
                    now_int,
                    expires_at_iso,
                    role_name,
                    phasor_angles_blob,
                ),
            )
            tx.conn.execute(
                """
                INSERT INTO hippocampal_indices (
                    episode_id, dg_separated_bits, ca3_attractor_seed,
                    prev_episode_id, replay_priority, retention_score, is_protected
                ) VALUES (?, ?, ?, ?, ?, 1.0, ?)
                """,
                (
                    ep_id,
                    json.dumps(list(dg_bits)),
                    json.dumps(list(dg_bits)),
                    prev_episode_id,
                    0.0 if force_quarantine else float(max(replay_priority, salience)),
                    1 if is_protected else 0,
                ),
            )
            if prev_episode_id is not None:
                tx.conn.execute(
                    "UPDATE hippocampal_indices SET next_episode_id = ? WHERE episode_id = ?",
                    (ep_id, prev_episode_id),
                )

            if not force_quarantine:
                self.hippocampus.record_episode_weights(
                    tx=tx, episode_id=ep_id, ca3_bits=dg_bits, trust_weight=eff_trust.default_ca3_weight
                )

            self._persist_temporal_triples(
                tx=tx,
                episode_id=ep_id,
                triples=temporal_triples,
                now_iso=now_iso,
                now_int=now_int,
                allow_supersede=not force_quarantine,
                superseded_hints=superseded_hints,
            )

            for cfl in conflicts:
                tx.conn.execute(
                    """
                    INSERT INTO conflict_links (
                        conflict_id, new_episode_id, existing_target_id,
                        conflict_reason, resolution_state, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cfl.conflict_id,
                        cfl.new_episode_id,
                        cfl.existing_target_id,
                        cfl.conflict_reason,
                        cfl.resolution_state.value,
                        cfl.created_at,
                    ),
                )

            audit_details: dict[str, Any] = {
                "salience": round(salience, 4),
                "dg_separated": dg_separated,
                "trust_bucket": eff_trust.value,
                "status": ep_status.value,
                "role_preset": role_name,
                "conflicts": [c.conflict_id for c in conflicts],
            }
            if guard_quarantined:
                audit_details["margin_guard_quarantined"] = True
                audit_details["margin_score"] = round(float(margin_score or 0.0), 4)

            self.storage.append_audit_log(
                tx.conn,
                agent_id=agent_id,
                operation=AuditOperation.REMEMBER,
                target_id=ep_id,
                details=audit_details,
                timestamp=now_int,
            )

            if not force_quarantine:
                tx.after_commit(lambda: self.index.add(RecordType.EPISODIC, ep_id, sdr.active_bits))
                tx.after_commit(
                    lambda: self.working_memory.put(
                        episode_id=ep_id,
                        active_bits=sdr.active_bits,
                        triples=tuple(derived_triples),
                        trust_bucket=eff_trust,
                        agent_id=agent_id,
                        session_id=eff_context.session_id,
                        base_activation=max(0.5, salience),
                    )
                )
                if (
                    self.config.quantum.use_sdr_margin_guard
                    and self.margin_guard is not None
                    and eff_trust is TrustBucket.TRUSTED_INTERNAL
                ):
                    guard_ref = self.margin_guard
                    bits_ref = sdr.active_bits
                    tx.after_commit(lambda g=guard_ref, b=bits_ref: g.update(b, 1))

        self.last_activity_ts = now_float
        return RememberResult(
            accepted=True,
            episode_id=ep_id,
            dropped_by_predictive_coding=False,
            salience=salience,
            trust_bucket=eff_trust,
            content_hash=content_hash,
            dg_separated=dg_separated,
            conflict_ids=tuple(c.conflict_id for c in conflicts),
        )

    def remember(
        self,
        agent_id: str,
        text: str | None = None,
        symbols: Sequence[str] | Mapping[str, Any] | None = None,
        triples: Sequence[SemanticTriple] | None = None,
        context: ContextMetadata | None = None,
        tags: Sequence[str] | None = None,
        requested_trust: TrustBucket | None = None,
        episode_id: str | None = None,
        raw_summary_ref: str | None = None,
        replay_priority: float = 0.5,
        is_protected: bool = False,
        prev_episode_id: str | None = None,
        auto_extract: bool = True,
        ttl_seconds: float | None = None,
        role_preset: AgentRolePreset | str | None = None,
    ) -> RememberResult:
        return self.encode_episode(
            agent_id=agent_id,
            text=text,
            symbols=symbols,
            triples=triples,
            context=context,
            tags=tags,
            requested_trust=requested_trust,
            episode_id=episode_id,
            raw_summary_ref=raw_summary_ref,
            replay_priority=replay_priority,
            is_protected=is_protected,
            prev_episode_id=prev_episode_id,
            auto_extract=auto_extract,
            ttl_seconds=ttl_seconds,
            role_preset=role_preset,
        )

    # ------------------------------------------------------------------
    # Stufe 2: Abruf & Rekonstruktion (recall / retrieve_and_reconstruct)
    # ------------------------------------------------------------------

    def _quarantine_corrupted_episodes(
        self, corrupted_items: list[tuple[str, str, str, str, TrustBucket]]
    ) -> None:
        if not corrupted_items:
            return
        now_int = int(self._time_fn())
        with self.storage.write_transaction() as tx:
            for ep_id, expected_hash, stored_hash, dg_bits_json, tb in corrupted_items:
                tx.conn.execute(
                    "UPDATE episodic_traces SET status = 'CORRUPTED', updated_at = ? WHERE episode_id = ?",
                    (now_int, ep_id),
                )
                ca3_bits = [int(b) for b in json.loads(dg_bits_json)] if dg_bits_json else []
                if ca3_bits:
                    self.hippocampus.remove_episode_weights(
                        tx=tx, episode_id=ep_id, ca3_bits=ca3_bits, trust_weight=tb.default_ca3_weight
                    )
                self.storage.append_audit_log(
                    tx.conn,
                    agent_id="system_integrity",
                    operation=AuditOperation.CORRUPTION_DETECTED,
                    target_id=ep_id,
                    details={"expected_sha256": expected_hash, "stored_sha256": stored_hash},
                    timestamp=now_int,
                )
                tx.after_commit(lambda eid=ep_id: self.index.remove(RecordType.EPISODIC, eid))
                tx.after_commit(lambda eid=ep_id: self.working_memory.evict(eid))

    def retrieve_and_reconstruct(
        self,
        query_text: str | None = None,
        symbols: Sequence[str] | Mapping[str, Any] | None = None,
        triples: Sequence[SemanticTriple] | None = None,
        context: ContextMetadata | None = None,
        top_k: int = 5,
        include_history: bool = False,
        output_format: Literal["auto", "markdown", "yaml", "json", "toon"] | None = None,
        format_purpose: str = "rules_or_briefing",
    ) -> RecallResult:
        if not self._initialized:
            self.initialize(hydrate=True)

        t0 = time.perf_counter()
        now_float = self._time_fn()
        now_ms = self._now_ms(now_float)
        now_iso = self._now_iso(now_float)

        query_aliases: Sequence[str] | None = None
        if symbols is None and query_text:
            q_tokens = re.findall(r"[\w\-]+", query_text)
            q_al = expand_aliases(q_tokens)
            if q_al:
                query_aliases = q_al

        query_sdr = self.encoder.encode(
            text=query_text,
            symbols=symbols,
            triples=triples,
            context=context,
            aliases=query_aliases,
        )
        query_bits = query_sdr.active_bits
        if not query_bits:
            return RecallResult(
                semantic_triples=(),
                reconstructed_gap_ratio=1.0,
                verdict=ConfidenceVerdict.REKONSTRUIERT_UNSICHER,
                provenance=(),
                completed_bits=(),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                formatted_output=(
                    format_memory_output((), mode=output_format, purpose=format_purpose)
                    if output_format is not None
                    else None
                ),
            )

        initial_min_ov = (
            self.config.min_candidate_overlap
            if len(query_bits) >= 8
            else min(self.config.min_candidate_overlap, max(1, len(query_bits) // 2))
        )
        direct_candidates = self.index.query(
            query_bits, top_k=max(top_k, 10), min_overlap=initial_min_ov
        )

        completed_bits = self.hippocampus.complete_pattern(query_bits)
        completed_min_ov = (
            self.config.min_candidate_overlap
            if len(completed_bits) >= 8
            else min(self.config.min_candidate_overlap, max(1, len(completed_bits) // 2))
        )
        completed_candidates = self.index.query(
            completed_bits, top_k=max(top_k, 10), min_overlap=completed_min_ov
        )

        merged_scores: dict[tuple[RecordType, str], float] = {}
        for c in direct_candidates:
            merged_scores[(c.record_type, c.record_id)] = max(
                merged_scores.get((c.record_type, c.record_id), 0.0), c.score * 1.15
            )
        for c in completed_candidates:
            merged_scores[(c.record_type, c.record_id)] = max(
                merged_scores.get((c.record_type, c.record_id), 0.0), c.score
            )

        ranked_keys = sorted(
            merged_scores.items(), key=lambda kv: (-kv[1], kv[0][0].value, kv[0][1])
        )[: max(top_k * 3, 15)]

        ep_ids = [rid for (rtype, rid), _ in ranked_keys if rtype is RecordType.EPISODIC]
        sem_ids = [rid for (rtype, rid), _ in ranked_keys if rtype is RecordType.SEMANTIC]

        corrupted_to_lock: list[tuple[str, str, str, str, TrustBucket]] = []
        verified_episodes: dict[str, dict[str, Any]] = {}
        open_conflicts_by_target: dict[str, list[str]] = defaultdict(list)
        blocked_sem_triples: set[tuple[str, str, str]] = set()

        if ep_ids or sem_ids:
            with self.storage.read_connection(consistent_snapshot=True) as rconn:
                tt_by_ep: dict[str, list[sqlite3.Row]] = defaultdict(list)
                if ep_ids:
                    placeholders = ",".join("?" for _ in ep_ids)
                    rows = rconn.execute(
                        f"""
                        SELECT e.episode_id, e.agent_id, e.sdr_blob, e.context_meta_json,
                               e.canonical_triples, e.trust_bucket, e.status,
                               e.content_hash, e.created_at,
                               e.expires_at_iso, e.soft_deleted_at_iso,
                               COALESCE(h.ca3_attractor_seed, '[]') AS ca3_seed
                        FROM episodic_traces e
                        LEFT JOIN hippocampal_indices h ON h.episode_id = e.episode_id
                        WHERE e.episode_id IN ({placeholders})
                        """,
                        ep_ids,
                    ).fetchall()

                    tt_rows = rconn.execute(
                        f"""
                        SELECT triple_id, subject, predicate, object, expires_at_iso,
                               soft_deleted_at_iso, trust_tier, source_episode_id, status
                        FROM temporal_triples
                        WHERE source_episode_id IN ({placeholders})
                        ORDER BY valid_from_iso DESC
                        """,
                        ep_ids,
                    ).fetchall()
                    for tr_row in tt_rows:
                        tt_by_ep[str(tr_row["source_episode_id"])].append(tr_row)

                    for row in rows:
                        ep_id = str(row["episode_id"])
                        status = EpisodeStatus(row["status"])
                        if status in (EpisodeStatus.QUARANTINED, EpisodeStatus.CORRUPTED):
                            continue
                        if row["soft_deleted_at_iso"] is not None:
                            continue
                        ep_exp = row["expires_at_iso"]
                        if ep_exp is not None and str(ep_exp) <= now_iso:
                            continue

                        triples_raw = json.loads(row["canonical_triples"])
                        ctx_raw = json.loads(row["context_meta_json"])
                        tb = TrustBucket(row["trust_bucket"])
                        sdr_bytes = bytes(row["sdr_blob"])
                        stored_hash = str(row["content_hash"])
                        hash_ok, expected_hash = self._verify_episode_hash(
                            episode_id=ep_id,
                            sdr_blob=sdr_bytes,
                            canonical_triples=triples_raw,
                            agent_id=str(row["agent_id"]),
                            trust_bucket=tb,
                            created_at=int(row["created_at"]),
                            context_meta=ctx_raw,
                            stored_hash=stored_hash,
                        )
                        if not hash_ok:
                            corrupted_to_lock.append(
                                (ep_id, expected_hash, stored_hash, str(row["ca3_seed"]), tb)
                            )
                            continue

                        ep_tt_rows = tt_by_ep.get(ep_id, [])
                        if ep_tt_rows:
                            allowed_statuses = (
                                {"active", "superseded"} if include_history else {"active"}
                            )
                            filtered_triples: list[SemanticTriple] = []
                            for ttr in ep_tt_rows:
                                t_status = str(ttr["status"])
                                t_soft = ttr["soft_deleted_at_iso"]
                                t_exp = ttr["expires_at_iso"]
                                if t_soft is not None:
                                    continue
                                if t_exp is not None and str(t_exp) <= now_iso:
                                    continue
                                if t_status not in allowed_statuses:
                                    blocked_sem_triples.add(
                                        (
                                            self._normalize_str(str(ttr["subject"])),
                                            self._normalize_str(str(ttr["predicate"])),
                                            self._normalize_str(str(ttr["object"])),
                                        )
                                    )
                                    continue
                                filtered_triples.append(
                                    SemanticTriple(
                                        subject=str(ttr["subject"]),
                                        predicate=str(ttr["predicate"]),
                                        object=str(ttr["object"]),
                                        source_episode_ids=(ep_id,),
                                        confidence=float(ttr["trust_tier"]),
                                    )
                                )
                            ep_triples_tuple = tuple(filtered_triples)
                        else:
                            ep_triples_tuple = tuple(
                                SemanticTriple.model_validate(item) for item in triples_raw
                            )

                        verified_episodes[ep_id] = {
                            "episode_id": ep_id,
                            "agent_id": str(row["agent_id"]),
                            "created_at": int(row["created_at"]),
                            "trust_bucket": tb,
                            "triples": ep_triples_tuple,
                            "bits": {int(b) for b in unpack_bits(sdr_bytes, self.config.total_bits)},
                            "session_id": ctx_raw.get("session_id"),
                        }

                all_target_ids = list(verified_episodes.keys()) + sem_ids
                if all_target_ids:
                    t_placeholders = ",".join("?" for _ in all_target_ids)
                    c_rows = rconn.execute(
                        f"""
                        SELECT conflict_id, new_episode_id, existing_target_id
                        FROM conflict_links
                        WHERE resolution_state = 'OPEN'
                          AND (existing_target_id IN ({t_placeholders})
                               OR new_episode_id IN ({t_placeholders}))
                        """,
                        [*all_target_ids, *all_target_ids],
                    ).fetchall()
                    for crow in c_rows:
                        cid = str(crow["conflict_id"])
                        open_conflicts_by_target[str(crow["existing_target_id"])].append(cid)
                        open_conflicts_by_target[str(crow["new_episode_id"])].append(cid)

        if corrupted_to_lock:
            self._quarantine_corrupted_episodes(corrupted_to_lock)

        # Recency-Decay auf die verifizierten Kandidaten anwenden
        half_life = self.config.preset.recency_half_life_hours
        weighted_ranked: list[tuple[tuple[RecordType, str], float]] = []
        for (rtype, rid), base_score in ranked_keys:
            if rtype is RecordType.EPISODIC:
                ep = verified_episodes.get(rid)
                if ep is None:
                    continue
                rw = recency_weight(int(ep["created_at"]) * 1000, now_ms, half_life_hours=half_life)
                weighted_ranked.append(((rtype, rid), base_score * rw))
            else:
                node = self.semantic_memory.get_node(rid)
                if node is None:
                    continue
                rw = recency_weight(int(node.updated_at) * 1000, now_ms, half_life_hours=half_life)
                weighted_ranked.append(((rtype, rid), base_score * rw))

        weighted_ranked.sort(key=lambda kv: (-kv[1], kv[0][0].value, kv[0][1]))

        collected_triples: list[SemanticTriple] = []
        provenance_list: list[ProvenanceRecord] = []
        seen_triple_keys: set[tuple[str, str, str]] = set()
        seen_sp_best_trust: dict[tuple[str, str], int] = {}

        primary_episode: dict[str, Any] | None = None
        primary_semantic: SemanticNodeRecord | None = None

        for (rtype, rid), _score in weighted_ranked:
            if len(provenance_list) >= top_k:
                break
            if rtype is RecordType.EPISODIC:
                ep = verified_episodes.get(rid)
                if ep is None:
                    continue
                if primary_episode is None:
                    primary_episode = ep
                cids = tuple(sorted(set(open_conflicts_by_target.get(rid, ()))))
                tb = ep["trust_bucket"]
                provenance_list.append(
                    ProvenanceRecord(
                        record_type=RecordType.EPISODIC,
                        record_id=rid,
                        agent_id=ep["agent_id"],
                        created_at=ep["created_at"],
                        trust_bucket=tb,
                        conflict_ids=cids,
                    )
                )
                for tr in ep["triples"]:
                    sp_key = (self._normalize_str(tr.subject), self._normalize_str(tr.predicate))
                    t_key = (*sp_key, self._normalize_str(tr.object))
                    best_rank = seen_sp_best_trust.get(sp_key, 0)
                    if tb.rank < best_rank:
                        continue
                    if tb.rank > best_rank:
                        seen_sp_best_trust[sp_key] = tb.rank
                    if t_key not in seen_triple_keys:
                        seen_triple_keys.add(t_key)
                        collected_triples.append(tr)

                self.working_memory.put(
                    episode_id=rid,
                    active_bits=tuple(sorted(ep["bits"])),
                    triples=ep["triples"],
                    trust_bucket=tb,
                    agent_id=ep["agent_id"],
                    session_id=ep["session_id"],
                )
            else:
                node = self.semantic_memory.get_node(rid)
                if node is None:
                    continue
                if primary_semantic is None:
                    primary_semantic = node
                cids = tuple(sorted(set(open_conflicts_by_target.get(rid, ()))))
                provenance_list.append(
                    ProvenanceRecord(
                        record_type=RecordType.SEMANTIC,
                        record_id=rid,
                        agent_id=None,
                        created_at=node.updated_at,
                        trust_bucket=node.trust_bucket,
                        conflict_ids=cids,
                    )
                )
                for tr in node.canonical_triples:
                    sp_key = (self._normalize_str(tr.subject), self._normalize_str(tr.predicate))
                    t_key = (*sp_key, self._normalize_str(tr.object))
                    if not include_history and t_key in blocked_sem_triples:
                        continue
                    best_rank = seen_sp_best_trust.get(sp_key, 0)
                    if node.trust_bucket.rank < best_rank:
                        continue
                    if node.trust_bucket.rank > best_rank:
                        seen_sp_best_trust[sp_key] = node.trust_bucket.rank
                    if t_key not in seen_triple_keys:
                        seen_triple_keys.add(t_key)
                        collected_triples.append(tr)

        completed_set = set(completed_bits)
        query_set = set(query_bits)
        denom = max(1, len(completed_set))

        if primary_episode is not None:
            b_ep: set[int] = primary_episode["bits"]
            # Nach bestandenem SHA-256-Check gilt b_ep_verified == b_ep (unverified_ep == 0).
            interpolated = len(completed_set - b_ep)
            gap_ratio = min(1.0, interpolated / float(denom))
            derived_from_semantic_only = False
            primary_trust_rank = primary_episode["trust_bucket"].rank
            primary_has_open_conflict = bool(
                open_conflicts_by_target.get(primary_episode["episode_id"])
            )
        elif primary_semantic is not None:
            b_node = set(primary_semantic.prototype_bits)
            interpolated = len(completed_set - (query_set | b_node))
            gap_ratio = min(1.0, max(0.20, interpolated / float(denom)))
            derived_from_semantic_only = True
            primary_trust_rank = primary_semantic.trust_bucket.rank
            primary_has_open_conflict = bool(
                open_conflicts_by_target.get(primary_semantic.node_id)
            )
        else:
            gap_ratio = 1.0
            derived_from_semantic_only = False
            primary_trust_rank = TrustBucket.UNVERIFIED_CHAT.rank
            primary_has_open_conflict = False

        if not provenance_list:
            verdict = ConfidenceVerdict.REKONSTRUIERT_UNSICHER
        elif (
            primary_has_open_conflict
            or primary_trust_rank <= TrustBucket.UNVERIFIED_CHAT.rank
            or gap_ratio > self.config.gap_ratio_probable_max
        ):
            verdict = ConfidenceVerdict.REKONSTRUIERT_UNSICHER
        elif (
            not derived_from_semantic_only
            and gap_ratio <= self.config.gap_ratio_secured_max
        ):
            verdict = ConfidenceVerdict.GESICHERT
        else:
            verdict = ConfidenceVerdict.WAHRSCHEINLICH

        formatted_out = (
            format_memory_output(collected_triples, mode=output_format, purpose=format_purpose)
            if output_format is not None
            else None
        )

        return RecallResult(
            semantic_triples=tuple(collected_triples),
            reconstructed_gap_ratio=round(gap_ratio, 6),
            verdict=verdict,
            provenance=tuple(provenance_list),
            completed_bits=completed_bits,
            corrupted_ids_detected=tuple(item[0] for item in corrupted_to_lock),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            formatted_output=formatted_out,
        )

    def recall(
        self,
        query_text: str | None = None,
        symbols: Sequence[str] | Mapping[str, Any] | None = None,
        triples: Sequence[SemanticTriple] | None = None,
        context: ContextMetadata | None = None,
        top_k: int = 5,
        include_history: bool = False,
        output_format: Literal["auto", "markdown", "yaml", "json", "toon"] | None = None,
        format_purpose: str = "rules_or_briefing",
    ) -> RecallResult:
        return self.retrieve_and_reconstruct(
            query_text=query_text,
            symbols=symbols,
            triples=triples,
            context=context,
            top_k=top_k,
            include_history=include_history,
            output_format=output_format,
            format_purpose=format_purpose,
        )

    # ------------------------------------------------------------------
    # Stufe 3: Hintergrund-Konsolidierung („Schlaf“: consolidate_and_replay)
    # ------------------------------------------------------------------

    def _load_active_episode_sdr_map(
        self, conn: sqlite3.Connection, episode_ids: Sequence[str]
    ) -> dict[str, tuple[tuple[int, ...], float]]:
        if not episode_ids:
            return {}
        unique_ids = list(dict.fromkeys(episode_ids))
        placeholders = ",".join("?" for _ in unique_ids)
        rows = conn.execute(
            f"""
            SELECT episode_id, sdr_blob, trust_bucket
            FROM episodic_traces
            WHERE status = 'ACTIVE' AND episode_id IN ({placeholders})
            """,
            unique_ids,
        ).fetchall()
        result: dict[str, tuple[tuple[int, ...], float]] = {}
        for row in rows:
            bits = tuple(int(b) for b in unpack_bits(bytes(row["sdr_blob"]), self.config.total_bits))
            tb = TrustBucket(row["trust_bucket"])
            result[str(row["episode_id"])] = (bits, tb.default_ca3_weight)
        return result

    def _upsert_semantic_node_from_episode(
        self,
        tx: WriteTransactionContext,
        node_label: str,
        ep_id: str,
        ep_trust: TrustBucket,
        ep_bits: tuple[int, ...],
        triple_to_attach: SemanticTriple | None,
        staged_nodes: dict[str, SemanticNodeRecord],
        now_int: int,
    ) -> tuple[SemanticNodeRecord | None, bool, bool]:
        node_id = self._semantic_node_id(node_label)
        existing = staged_nodes.get(node_id)

        if existing is None:
            triples_tuple = (
                (
                    SemanticTriple(
                        subject=triple_to_attach.subject,
                        predicate=triple_to_attach.predicate,
                        object=triple_to_attach.object,
                        source_episode_ids=(ep_id,),
                        confidence=triple_to_attach.confidence,
                    ),
                )
                if triple_to_attach is not None
                else ()
            )
            new_node = SemanticNodeRecord(
                node_id=node_id,
                label=node_label,
                prototype_bits=ep_bits,
                canonical_triples=triples_tuple,
                trust_bucket=ep_trust,
                support_count=1,
                support_episode_ids=(ep_id,),
                is_protected=False,
                retention_score=1.0,
                updated_at=now_int,
            )
            self._persist_semantic_node(tx, new_node, add_provenance_ep_ids=(ep_id,))
            staged_nodes[node_id] = new_node
            return new_node, True, False

        if triple_to_attach is not None and ep_trust.rank < existing.trust_bucket.rank:
            sp_new = (
                self._normalize_str(triple_to_attach.subject),
                self._normalize_str(triple_to_attach.predicate),
            )
            obj_new = self._normalize_str(triple_to_attach.object)
            for ex_tr in existing.canonical_triples:
                sp_ex = (self._normalize_str(ex_tr.subject), self._normalize_str(ex_tr.predicate))
                if sp_ex == sp_new and self._normalize_str(ex_tr.object) != obj_new:
                    return existing, False, True

        new_trust = ep_trust if ep_trust.rank > existing.trust_bucket.rank else existing.trust_bucket
        merged_ep_ids = tuple(sorted(set(existing.support_episode_ids) | {ep_id}))

        merged_triples_map: dict[tuple[str, str, str], SemanticTriple] = {}
        for tr in existing.canonical_triples:
            key = (
                self._normalize_str(tr.subject),
                self._normalize_str(tr.predicate),
                self._normalize_str(tr.object),
            )
            merged_triples_map[key] = tr

        if triple_to_attach is not None:
            tr_key = (
                self._normalize_str(triple_to_attach.subject),
                self._normalize_str(triple_to_attach.predicate),
                self._normalize_str(triple_to_attach.object),
            )
            if tr_key in merged_triples_map:
                old_tr = merged_triples_map[tr_key]
                merged_triples_map[tr_key] = SemanticTriple(
                    subject=old_tr.subject,
                    predicate=old_tr.predicate,
                    object=old_tr.object,
                    source_episode_ids=tuple(sorted(set(old_tr.source_episode_ids) | {ep_id})),
                    confidence=max(old_tr.confidence, triple_to_attach.confidence),
                )
            else:
                merged_triples_map[tr_key] = SemanticTriple(
                    subject=triple_to_attach.subject,
                    predicate=triple_to_attach.predicate,
                    object=triple_to_attach.object,
                    source_episode_ids=(ep_id,),
                    confidence=triple_to_attach.confidence,
                )

        if ep_trust.rank >= existing.trust_bucket.rank:
            sdr_map = self._load_active_episode_sdr_map(tx.conn, merged_ep_ids)
            weighted_sdrs = [sdr_map[eid] for eid in merged_ep_ids if eid in sdr_map]
            proto_bits = (
                compute_consensus_prototype(weighted_sdrs, self.config)
                if weighted_sdrs
                else existing.prototype_bits
            )
        else:
            proto_bits = existing.prototype_bits

        updated_node = SemanticNodeRecord(
            node_id=node_id,
            label=existing.label,
            prototype_bits=proto_bits,
            canonical_triples=tuple(merged_triples_map.values()),
            trust_bucket=new_trust,
            support_count=len(merged_ep_ids),
            support_episode_ids=merged_ep_ids,
            is_protected=existing.is_protected,
            retention_score=max(existing.retention_score, 1.0),
            updated_at=now_int,
        )
        self._persist_semantic_node(tx, updated_node, add_provenance_ep_ids=(ep_id,))
        staged_nodes[node_id] = updated_node
        return updated_node, True, False

    def _persist_semantic_node(
        self,
        tx: WriteTransactionContext,
        node: SemanticNodeRecord,
        add_provenance_ep_ids: Sequence[str] = (),
    ) -> None:
        blob = pack_bits(node.prototype_bits, self.config.total_bits)
        triples_json = canonical_json([t.model_dump(mode="json") for t in node.canonical_triples])
        sup_eps_json = canonical_json(list(node.support_episode_ids))
        tx.conn.execute(
            """
            INSERT INTO semantic_nodes (
                node_id, label, prototype_sdr_blob, canonical_triples,
                trust_bucket, support_count, support_episode_ids,
                is_protected, retention_score, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(node_id) DO UPDATE SET
                label = excluded.label,
                prototype_sdr_blob = excluded.prototype_sdr_blob,
                canonical_triples = excluded.canonical_triples,
                trust_bucket = excluded.trust_bucket,
                support_count = excluded.support_count,
                support_episode_ids = excluded.support_episode_ids,
                is_protected = excluded.is_protected,
                retention_score = excluded.retention_score,
                updated_at = excluded.updated_at
            """,
            (
                node.node_id,
                node.label,
                blob,
                triples_json,
                node.trust_bucket.value,
                node.support_count,
                sup_eps_json,
                1 if node.is_protected else 0,
                node.retention_score,
                node.updated_at,
            ),
        )
        if add_provenance_ep_ids:
            tx.conn.executemany(
                "INSERT OR IGNORE INTO semantic_node_provenance (node_id, episode_id) VALUES (?, ?)",
                [(node.node_id, eid) for eid in add_provenance_ep_ids],
            )
        tx.after_commit(lambda n=node: self.semantic_memory.upsert_node(n))
        tx.after_commit(lambda n=node: self.index.add(RecordType.SEMANTIC, n.node_id, n.prototype_bits))

    def _persist_semantic_edge(
        self,
        tx: WriteTransactionContext,
        edge: SemanticEdgeRecord,
        add_provenance_ep_ids: Sequence[str] = (),
    ) -> None:
        tx.conn.execute(
            """
            INSERT INTO semantic_edges (
                edge_id, source_node_id, target_node_id, relation_type,
                weight, trust_bucket, support_episode_ids, retention_score, is_protected
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(edge_id) DO UPDATE SET
                weight = excluded.weight,
                trust_bucket = excluded.trust_bucket,
                support_episode_ids = excluded.support_episode_ids,
                retention_score = excluded.retention_score,
                is_protected = excluded.is_protected
            """,
            (
                edge.edge_id,
                edge.source_node_id,
                edge.target_node_id,
                edge.relation_type,
                edge.weight,
                edge.trust_bucket.value,
                canonical_json(list(edge.support_episode_ids)),
                edge.retention_score,
                1 if edge.is_protected else 0,
            ),
        )
        if add_provenance_ep_ids:
            tx.conn.executemany(
                "INSERT OR IGNORE INTO semantic_edge_provenance (edge_id, episode_id) VALUES (?, ?)",
                [(edge.edge_id, eid) for eid in add_provenance_ep_ids],
            )
        tx.after_commit(lambda e=edge: self.semantic_memory.upsert_edge(e))

    def _extract_active_sequence_chains(self, conn: sqlite3.Connection) -> list[list[dict[str, Any]]]:
        rows = conn.execute(
            """
            SELECT e.episode_id, e.sdr_blob, e.canonical_triples, e.context_meta_json,
                   h.prev_episode_id, h.next_episode_id
            FROM hippocampal_indices h
            JOIN episodic_traces e ON e.episode_id = h.episode_id
            WHERE e.status = 'ACTIVE'
              AND (h.prev_episode_id IS NOT NULL OR h.next_episode_id IS NOT NULL)
            ORDER BY e.created_at ASC
            """
        ).fetchall()
        if not rows:
            return []

        by_id: dict[str, dict[str, Any]] = {}
        for row in rows:
            ctx = json.loads(row["context_meta_json"])
            by_id[str(row["episode_id"])] = {
                "episode_id": str(row["episode_id"]),
                "active_bits": tuple(
                    int(b) for b in unpack_bits(bytes(row["sdr_blob"]), self.config.total_bits)
                ),
                "triples": [SemanticTriple.model_validate(item) for item in json.loads(row["canonical_triples"])],
                "context_extra": ctx.get("extra", {}),
                "prev_episode_id": row["prev_episode_id"],
                "next_episode_id": row["next_episode_id"],
            }

        chains: list[list[dict[str, Any]]] = []
        visited: set[str] = set()
        heads = [
            ep_id
            for ep_id, info in by_id.items()
            if info["prev_episode_id"] is None or info["prev_episode_id"] not in by_id
        ]
        for head in heads:
            if head in visited:
                continue
            chain: list[dict[str, Any]] = []
            curr: str | None = head
            while curr is not None and curr in by_id and curr not in visited:
                visited.add(curr)
                chain.append(by_id[curr])
                curr = by_id[curr]["next_episode_id"]
            if len(chain) >= 2:
                chains.append(chain)
        return chains

    def consolidate_and_replay(
        self,
        batch_size: int = 50,
        consolidation_step: float = 0.5,
        cycles: int = 1,
        sleep_llm: SleepLLMClient | None = None,
        measure_error_fn: Callable[[sqlite3.Connection], float] | None = None,
    ) -> ConsolidationResult:
        if not self._initialized:
            self.initialize(hydrate=True)

        total_replayed = 0
        total_interleaved = 0
        total_nodes_upserted = 0
        total_edges_upserted = 0
        total_pol_created = 0
        total_pol_merged = 0
        total_downgrades_blocked = 0
        total_corrupted = 0
        last_sleep_res: SleepCycleResult | None = None

        for _cycle in range(max(1, cycles)):
            now_float = self._time_fn()
            now_int = int(now_float)
            now_iso = self._now_iso(now_float)
            candidate_limit = (
                max(batch_size, min(120, batch_size * 4))
                if self.config.quantum.use_qubo_replay
                else batch_size
            )
            with self.storage.read_connection(consistent_snapshot=True) as rconn:
                ep_rows = rconn.execute(
                    """
                    SELECT e.episode_id, e.agent_id, e.sdr_blob, e.context_meta_json,
                           e.canonical_triples, e.raw_summary_ref, e.trust_bucket,
                           e.consolidation_stage, e.status, e.content_hash, e.created_at,
                           e.tags_json, COALESCE(e.version, 1) AS version,
                           h.replay_priority,
                           COALESCE(h.ca3_attractor_seed, '[]') AS ca3_seed
                    FROM episodic_traces e
                    JOIN hippocampal_indices h ON h.episode_id = e.episode_id
                    WHERE e.status = 'ACTIVE'
                      AND e.soft_deleted_at_iso IS NULL
                      AND (e.expires_at_iso IS NULL OR e.expires_at_iso > ?)
                      AND e.consolidation_stage < 1.0
                    ORDER BY h.replay_priority DESC, e.created_at ASC
                    LIMIT ?
                    """,
                    (now_iso, candidate_limit),
                ).fetchall()
                chains = self._extract_active_sequence_chains(rconn)

            corrupted_items: list[tuple[str, str, str, str, TrustBucket]] = []
            valid_episodes: list[dict[str, Any]] = []
            sleep_inputs: list[SleepEpisodeInput] = []
            for row in ep_rows:
                ep_id = str(row["episode_id"])
                triples_raw = json.loads(row["canonical_triples"])
                ctx_raw = json.loads(row["context_meta_json"])
                tb = TrustBucket(row["trust_bucket"])
                sdr_bytes = bytes(row["sdr_blob"])
                stored_hash = str(row["content_hash"])
                hash_ok, expected_hash = self._verify_episode_hash(
                    episode_id=ep_id,
                    sdr_blob=sdr_bytes,
                    canonical_triples=triples_raw,
                    agent_id=str(row["agent_id"]),
                    trust_bucket=tb,
                    created_at=int(row["created_at"]),
                    context_meta=ctx_raw,
                    stored_hash=stored_hash,
                )
                if not hash_ok:
                    corrupted_items.append((ep_id, expected_hash, stored_hash, str(row["ca3_seed"]), tb))
                    continue
                valid_episodes.append(
                    {
                        "episode_id": ep_id,
                        "bits": tuple(int(b) for b in unpack_bits(sdr_bytes, self.config.total_bits)),
                        "triples": tuple(SemanticTriple.model_validate(item) for item in triples_raw),
                        "trust_bucket": tb,
                        "stage": float(row["consolidation_stage"]),
                        "version": int(row["version"]),
                        "replay_priority": float(row["replay_priority"]),
                    }
                )
                raw_txt = row["raw_summary_ref"]
                if not raw_txt and triples_raw:
                    raw_txt = "; ".join(
                        f"{t.get('subject', '')} {t.get('predicate', '')} {t.get('object', '')}"
                        for t in triples_raw
                    )
                sleep_inputs.append(
                    SleepEpisodeInput(
                        episode_id=ep_id,
                        raw_text=str(raw_txt or ""),
                        trust_tier=tb.default_ca3_weight,
                        trust_bucket=tb.value,
                        version=int(row["version"]),
                        status=str(row["status"]),
                        created_at_iso=self._now_iso(float(row["created_at"])),
                        tags=tuple(str(x) for x in json.loads(row["tags_json"])),
                    )
                )

            if corrupted_items:
                self._quarantine_corrupted_episodes(corrupted_items)
                total_corrupted += len(corrupted_items)

            if self.config.quantum.use_qubo_replay and len(valid_episodes) > batch_size:
                n_cand = len(valid_episodes)
                relevances = np.asarray(
                    [max(0.05, float(ep["replay_priority"])) for ep in valid_episodes],
                    dtype=np.float64,
                )
                bit_sets = [set(ep["bits"]) for ep in valid_episodes]
                sim_matrix = np.zeros((n_cand, n_cand), dtype=np.float64)
                for i in range(n_cand):
                    sim_matrix[i, i] = 1.0
                    bi = bit_sets[i]
                    for j in range(i + 1, n_cand):
                        bj = bit_sets[j]
                        union_len = len(bi | bj)
                        jac = (len(bi & bj) / float(union_len)) if union_len else 0.0
                        sim_matrix[i, j] = jac
                        sim_matrix[j, i] = jac
                selected_idx = qubo_select_diverse_replay_batch(
                    relevances=relevances,
                    similarity_matrix=sim_matrix,
                    batch_size=min(batch_size, n_cand),
                    redundancy_weight=self.config.quantum.qubo_redundancy_weight,
                    seed=42,
                )
                valid_episodes = [valid_episodes[i] for i in selected_idx]
                sleep_inputs = [sleep_inputs[i] for i in selected_idx]

            if not valid_episodes and not chains:
                continue

            # LLM-Batch außerhalb der Write-Transaktion aufrufen, damit parallele Schreib-Locks möglich bleiben
            precomputed_llm_out: dict[str, Any] | None = None
            if sleep_llm is not None and sleep_inputs:
                precomputed_llm_out = sleep_llm.extract_batch(sleep_inputs, SLEEP_OUTPUT_SCHEMA)

            with self.storage.write_transaction() as tx:
                staged_nodes = {n.node_id: n for n in self.semantic_memory.list_nodes()}
                established_pool = list(staged_nodes.values())
                interleave_cursor = 0
                m_new = self.config.sleep_interleave_ratio_new
                n_old = self.config.sleep_interleave_ratio_old

                staged_edges: dict[str, SemanticEdgeRecord] = {}
                for n in staged_nodes.values():
                    for e in self.semantic_memory.get_edges_for_node(n.node_id):
                        staged_edges[e.edge_id] = e

                for idx, ep in enumerate(valid_episodes):
                    ep_id = ep["episode_id"]
                    ep_bits: tuple[int, ...] = ep["bits"]
                    ep_trust: TrustBucket = ep["trust_bucket"]

                    if established_pool and (idx % m_new == 0):
                        for _ in range(min(n_old, len(established_pool))):
                            anchor_node = established_pool[interleave_cursor % len(established_pool)]
                            interleave_cursor += 1
                            reaffirmed = SemanticNodeRecord(
                                node_id=anchor_node.node_id,
                                label=anchor_node.label,
                                prototype_bits=anchor_node.prototype_bits,
                                canonical_triples=anchor_node.canonical_triples,
                                trust_bucket=anchor_node.trust_bucket,
                                support_count=anchor_node.support_count,
                                support_episode_ids=anchor_node.support_episode_ids,
                                is_protected=anchor_node.is_protected,
                                retention_score=min(
                                    1.0,
                                    anchor_node.retention_score + self.config.sleep_learning_rate * 0.1,
                                ),
                                updated_at=now_int,
                            )
                            self._persist_semantic_node(tx, reaffirmed)
                            staged_nodes[reaffirmed.node_id] = reaffirmed
                            total_interleaved += 1

                    for tr in ep["triples"]:
                        subj_node, s_upserted, blocked = self._upsert_semantic_node_from_episode(
                            tx=tx,
                            node_label=tr.subject,
                            ep_id=ep_id,
                            ep_trust=ep_trust,
                            ep_bits=ep_bits,
                            triple_to_attach=tr,
                            staged_nodes=staged_nodes,
                            now_int=now_int,
                        )
                        if s_upserted:
                            total_nodes_upserted += 1
                        if blocked:
                            total_downgrades_blocked += 1
                            continue

                        obj_node, o_upserted, obj_blocked = self._upsert_semantic_node_from_episode(
                            tx=tx,
                            node_label=tr.object,
                            ep_id=ep_id,
                            ep_trust=ep_trust,
                            ep_bits=ep_bits,
                            triple_to_attach=None,
                            staged_nodes=staged_nodes,
                            now_int=now_int,
                        )
                        if o_upserted:
                            total_nodes_upserted += 1
                        if obj_blocked or subj_node is None or obj_node is None:
                            if obj_blocked:
                                total_downgrades_blocked += 1
                            continue

                        edge_id = self._semantic_edge_id(subj_node.node_id, tr.predicate, obj_node.node_id)
                        old_edge = staged_edges.get(edge_id)
                        if old_edge is None:
                            new_edge = SemanticEdgeRecord(
                                edge_id=edge_id,
                                source_node_id=subj_node.node_id,
                                target_node_id=obj_node.node_id,
                                relation_type=tr.predicate,
                                weight=min(1.0, 0.5 + self.config.sleep_learning_rate),
                                trust_bucket=ep_trust,
                                support_episode_ids=(ep_id,),
                                retention_score=1.0,
                                is_protected=False,
                            )
                        else:
                            e_trust = old_edge.trust_bucket if ep_trust.rank < old_edge.trust_bucket.rank else ep_trust
                            merged_e_eps = tuple(sorted(set(old_edge.support_episode_ids) | {ep_id}))
                            new_edge = SemanticEdgeRecord(
                                edge_id=edge_id,
                                source_node_id=old_edge.source_node_id,
                                target_node_id=old_edge.target_node_id,
                                relation_type=old_edge.relation_type,
                                weight=min(1.0, old_edge.weight + self.config.sleep_learning_rate * (1.0 - old_edge.weight)),
                                trust_bucket=e_trust,
                                support_episode_ids=merged_e_eps,
                                retention_score=min(1.0, old_edge.retention_score + 0.1),
                                is_protected=old_edge.is_protected,
                            )
                        self._persist_semantic_edge(tx, new_edge, add_provenance_ep_ids=(ep_id,))
                        staged_edges[edge_id] = new_edge
                        total_edges_upserted += 1

                    new_stage = min(1.0, round(ep["stage"] + consolidation_step, 4))
                    tx.conn.execute(
                        "UPDATE episodic_traces SET consolidation_stage = ?, updated_at = ? WHERE episode_id = ?",
                        (new_stage, now_int, ep_id),
                    )
                    tx.conn.execute(
                        "UPDATE hippocampal_indices SET last_replayed_at = ? WHERE episode_id = ?",
                        (now_int, ep_id),
                    )
                    total_replayed += 1

                p_created, p_merged = self.procedural_memory.distill_sequences(
                    tx=tx, chains=chains, now_ts=now_int
                )
                total_pol_created += p_created
                total_pol_merged += p_merged

                if sleep_llm is not None and sleep_inputs:
                    raw_out = precomputed_llm_out if precomputed_llm_out is not None else {}

                    class _PrecomputedClient:
                        model_name = sleep_llm.model_name
                        prompt_version = sleep_llm.prompt_version

                        @staticmethod
                        def extract_batch(
                            _eps: Sequence[SleepEpisodeInput],
                            _schema: dict[str, Any] = SLEEP_OUTPUT_SCHEMA,
                        ) -> dict[str, Any]:
                            return raw_out

                    pipeline = SafeMultiPhaseSleepPipeline(
                        llm_client=_PrecomputedClient(),
                        config=self.config,
                    )
                    err_fn = measure_error_fn or (
                        lambda c: self._evaluate_validation_anchors(c)[0]
                    )
                    with tx.savepoint("sleep_v4_cycle"):
                        last_sleep_res = pipeline.run_cycle(
                            tx.conn,
                            sleep_inputs,
                            now_iso=now_iso,
                            measure_error_fn=err_fn,
                            savepoint_prefix="sleep_inner",
                        )
                        if last_sleep_res.rolled_back:
                            self.storage.append_audit_log(
                                tx.conn,
                                agent_id="sleep_scheduler",
                                operation=AuditOperation.PRUNE_ROLLBACK,
                                target_id=last_sleep_res.cycle_id,
                                details=last_sleep_res.model_dump(mode="json"),
                                timestamp=now_int,
                            )
                            tx.after_commit(self.hydrate)

                self.storage.append_audit_log(
                    tx.conn,
                    agent_id="sleep_scheduler",
                    operation=AuditOperation.SLEEP,
                    target_id=last_sleep_res.cycle_id if last_sleep_res else None,
                    details={
                        "replayed": len(valid_episodes),
                        "interleaved": total_interleaved,
                        "policies_created": p_created,
                        "policies_merged": p_merged,
                        "sleep_v4": last_sleep_res.model_dump(mode="json") if last_sleep_res else None,
                    },
                    timestamp=now_int,
                )

        self.last_sleep_cycle_result = last_sleep_res
        return ConsolidationResult(
            cycles_run=max(1, cycles),
            episodes_replayed=total_replayed,
            interleaved_semantic_nodes=total_interleaved,
            nodes_upserted=total_nodes_upserted,
            edges_upserted=total_edges_upserted,
            policies_created=total_pol_created,
            policies_merged=total_pol_merged,
            trust_downgrades_blocked=total_downgrades_blocked,
            corrupted_detected=total_corrupted,
            sleep_cycle=last_sleep_res.model_dump(mode="json") if last_sleep_res else None,
        )

    # ------------------------------------------------------------------
    # Stufe 4: Kontrollierte Aktualisierung (reconsolidate)
    # ------------------------------------------------------------------

    def reconsolidate(
        self,
        agent_id: str,
        target_episode_id: str,
        new_triples: Sequence[SemanticTriple],
        new_text: str | None = None,
        new_symbols: Sequence[str] | Mapping[str, Any] | None = None,
        new_context: ContextMetadata | None = None,
        conflict_id: str | None = None,
    ) -> ReconsolidateResult:
        if not self._initialized:
            self.initialize(hydrate=True)

        policy = self.get_agent_policy(agent_id)
        now_float = self._time_fn()
        now_int = int(now_float)

        with self.storage.read_connection() as rconn:
            row = rconn.execute(
                """
                SELECT e.episode_id, e.agent_id, e.sdr_blob, e.context_meta_json,
                       e.canonical_triples, e.raw_summary_ref, e.trust_bucket,
                       e.status, e.created_at,
                       COALESCE(h.ca3_attractor_seed, '[]') AS ca3_seed,
                       COALESCE(h.is_protected, 0) AS is_protected
                FROM episodic_traces e
                LEFT JOIN hippocampal_indices h ON h.episode_id = e.episode_id
                WHERE e.episode_id = ?
                """,
                (target_episode_id,),
            ).fetchone()

        if row is None:
            raise EpisodeNotFoundError(f"Episode {target_episode_id!r} nicht gefunden.")

        status = EpisodeStatus(row["status"])
        if status in (EpisodeStatus.QUARANTINED, EpisodeStatus.CORRUPTED):
            self._log_governance_denial(
                agent_id, "RECONSOLIDATE", f"TARGET_STATUS_{status.value}", target_id=target_episode_id
            )
            raise GovernanceDeniedError(
                f"Episode {target_episode_id!r} hat Status {status.value} und darf nicht rekonsolidiert werden."
            )

        existing_trust = TrustBucket(row["trust_bucket"])
        is_protected = bool(row["is_protected"])

        with self.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE episodic_traces SET is_labilized = 1, updated_at = ? WHERE episode_id = ?",
                (now_int, target_episode_id),
            )
            tx.after_commit(lambda: self.working_memory.set_labilized(target_episode_id, True))

        gate_failure: str | None = None
        if policy is None:
            gate_failure = "UNKNOWN_AGENT"
        elif policy.is_quarantined:
            gate_failure = "AGENT_QUARANTINED"
        elif not policy.can_reconsolidate:
            gate_failure = "RECONSOLIDATE_DISABLED"
        elif not policy.max_trust_bucket.can_override(existing_trust):
            gate_failure = f"TRUST_TOO_LOW:{policy.max_trust_bucket.value}<{existing_trust.value}"
        elif (is_protected or existing_trust is TrustBucket.TRUSTED_INTERNAL) and (
            policy.max_trust_bucket is not TrustBucket.TRUSTED_INTERNAL
        ):
            gate_failure = "TRUSTED_INTERNAL_REQUIRED"

        if gate_failure is not None:
            with self.storage.write_transaction() as tx:
                tx.conn.execute(
                    "UPDATE episodic_traces SET is_labilized = 0, updated_at = ? WHERE episode_id = ?",
                    (now_int, target_episode_id),
                )
                if conflict_id is not None:
                    tx.conn.execute(
                        "UPDATE conflict_links SET resolution_state = 'REJECTED' WHERE conflict_id = ?",
                        (conflict_id,),
                    )
                self.storage.append_audit_log(
                    tx.conn,
                    agent_id=agent_id,
                    operation=AuditOperation.GOVERNANCE_DENIED,
                    target_id=target_episode_id,
                    details={"action": "RECONSOLIDATE", "reason": gate_failure},
                    timestamp=now_int,
                )
                tx.after_commit(lambda: self.working_memory.set_labilized(target_episode_id, False))
            raise GovernanceDeniedError(
                f"Rekonsolidierung für {target_episode_id!r} durch {agent_id!r} blockiert: {gate_failure}"
            )

        assert policy is not None
        new_trust = policy.max_trust_bucket
        original_created_at = int(row["created_at"])
        existing_ctx = ContextMetadata.model_validate(json.loads(row["context_meta_json"]))
        eff_ctx = new_context or existing_ctx
        eff_text = new_text if new_text is not None else row["raw_summary_ref"]
        eff_triples = [
            SemanticTriple(
                subject=t.subject,
                predicate=t.predicate,
                object=t.object,
                source_episode_ids=t.source_episode_ids or (target_episode_id,),
                confidence=t.confidence,
            )
            for t in new_triples
        ]

        new_sdr = self.encoder.encode(
            text=eff_text, symbols=new_symbols, triples=eff_triples, context=eff_ctx
        )

        ep_neighbors = self.index.query(
            new_sdr.active_bits,
            top_k=10,
            min_overlap=max(2, min(self.config.min_candidate_overlap, len(new_sdr.active_bits) // 3)),
            record_type=RecordType.EPISODIC,
        )
        neighbor_bits_map: dict[str, tuple[int, ...]] = {}
        for cand in ep_neighbors:
            if cand.record_id == target_episode_id:
                continue
            nb = self.index.get_active_bits(RecordType.EPISODIC, cand.record_id)
            if nb is not None:
                neighbor_bits_map[cand.record_id] = nb

        context_salt = (
            f"{eff_ctx.timestamp}|{eff_ctx.location or ''}|"
            f"{eff_ctx.session_id or ''}|{eff_ctx.agent_id or ''}"
        )
        new_dg_bits, _ = self.hippocampus.separate_pattern(
            episode_id=target_episode_id,
            raw_sdr=new_sdr,
            neighbor_bits_map=neighbor_bits_map,
            context_salt=context_salt,
        )

        old_ca3_bits = [int(b) for b in json.loads(row["ca3_seed"])]
        triples_json_list = [t.model_dump(mode="json") for t in eff_triples]
        ctx_json_dict = eff_ctx.model_dump(mode="json")
        new_hash = compute_episode_content_hash(
            episode_id=target_episode_id,
            sdr_blob=new_sdr.sdr_blob,
            canonical_triples=triples_json_list,
            agent_id=agent_id,
            trust_bucket=new_trust,
            created_at=original_created_at,
            context_meta=ctx_json_dict,
            algorithm=self.config.quantum.hash_algorithm,
        )
        new_phasor_blob = self._compute_phasor_blob(eff_triples)

        updated_node_ids: list[str] = []
        resolved_conflicts: list[str] = []

        with self.storage.write_transaction() as tx:
            if old_ca3_bits:
                self.hippocampus.remove_episode_weights(
                    tx=tx,
                    episode_id=target_episode_id,
                    ca3_bits=old_ca3_bits,
                    trust_weight=existing_trust.default_ca3_weight,
                )
            self.hippocampus.record_episode_weights(
                tx=tx,
                episode_id=target_episode_id,
                ca3_bits=new_dg_bits,
                trust_weight=new_trust.default_ca3_weight,
            )

            tx.conn.execute(
                """
                UPDATE episodic_traces
                SET agent_id = ?, sdr_blob = ?, active_bits_json = ?,
                    context_meta_json = ?, canonical_triples = ?, raw_summary_ref = ?,
                    trust_bucket = ?, is_labilized = 0, content_hash = ?, updated_at = ?,
                    phasor_angles_blob = ?
                WHERE episode_id = ?
                """,
                (
                    agent_id,
                    new_sdr.sdr_blob,
                    json.dumps(list(new_sdr.active_bits)),
                    canonical_json(ctx_json_dict),
                    canonical_json(triples_json_list),
                    eff_text,
                    new_trust.value,
                    new_hash,
                    now_int,
                    new_phasor_blob,
                    target_episode_id,
                ),
            )
            tx.conn.execute(
                "UPDATE hippocampal_indices SET dg_separated_bits = ?, ca3_attractor_seed = ? WHERE episode_id = ?",
                (json.dumps(list(new_dg_bits)), json.dumps(list(new_dg_bits)), target_episode_id),
            )

            affected_node_rows = tx.conn.execute(
                "SELECT node_id FROM semantic_node_provenance WHERE episode_id = ?",
                (target_episode_id,),
            ).fetchall()
            affected_edge_rows = tx.conn.execute(
                "SELECT edge_id FROM semantic_edge_provenance WHERE episode_id = ?",
                (target_episode_id,),
            ).fetchall()

            for erow in affected_edge_rows:
                eid = str(erow["edge_id"])
                tx.conn.execute(
                    "DELETE FROM semantic_edge_provenance WHERE edge_id = ? AND episode_id = ?",
                    (eid, target_episode_id),
                )
                rem_eps = [
                    str(r["episode_id"])
                    for r in tx.conn.execute(
                        "SELECT episode_id FROM semantic_edge_provenance WHERE edge_id = ?", (eid,)
                    ).fetchall()
                ]
                if not rem_eps:
                    tx.conn.execute("DELETE FROM semantic_edges WHERE edge_id = ?", (eid,))
                    tx.after_commit(lambda edge_id=eid: self.semantic_memory.remove_edge(edge_id))
                else:
                    tx.conn.execute(
                        "UPDATE semantic_edges SET support_episode_ids = ? WHERE edge_id = ?",
                        (canonical_json(sorted(rem_eps)), eid),
                    )
                    existing_edge = self.semantic_memory.get_edge(eid)
                    if existing_edge is not None:
                        updated_e = SemanticEdgeRecord(
                            edge_id=existing_edge.edge_id,
                            source_node_id=existing_edge.source_node_id,
                            target_node_id=existing_edge.target_node_id,
                            relation_type=existing_edge.relation_type,
                            weight=existing_edge.weight,
                            trust_bucket=existing_edge.trust_bucket,
                            support_episode_ids=tuple(sorted(rem_eps)),
                            retention_score=existing_edge.retention_score,
                            is_protected=existing_edge.is_protected,
                        )
                        tx.after_commit(lambda e=updated_e: self.semantic_memory.upsert_edge(e))

            staged_nodes = {n.node_id: n for n in self.semantic_memory.list_nodes()}
            for nrow in affected_node_rows:
                nid = str(nrow["node_id"])
                node = staged_nodes.get(nid)
                if node is None:
                    continue
                kept_triples = []
                for tr in node.canonical_triples:
                    rem_src = tuple(ep for ep in tr.source_episode_ids if ep != target_episode_id)
                    if rem_src:
                        kept_triples.append(
                            SemanticTriple(
                                subject=tr.subject,
                                predicate=tr.predicate,
                                object=tr.object,
                                source_episode_ids=rem_src,
                                confidence=tr.confidence,
                            )
                        )
                matches_node = any(
                    self._normalize_str(t.subject) == self._normalize_str(node.label)
                    or self._normalize_str(t.object) == self._normalize_str(node.label)
                    for t in eff_triples
                )
                if matches_node:
                    for t in eff_triples:
                        if self._normalize_str(t.subject) == self._normalize_str(node.label):
                            kept_triples.append(t)
                    sdr_map = self._load_active_episode_sdr_map(tx.conn, node.support_episode_ids)
                    sdr_map[target_episode_id] = (new_sdr.active_bits, new_trust.default_ca3_weight)
                    weighted = [sdr_map[eid] for eid in node.support_episode_ids if eid in sdr_map]
                    new_proto = (
                        compute_consensus_prototype(weighted, self.config)
                        if weighted
                        else new_sdr.active_bits
                    )
                    upd_node = SemanticNodeRecord(
                        node_id=node.node_id,
                        label=node.label,
                        prototype_bits=new_proto,
                        canonical_triples=tuple(kept_triples),
                        trust_bucket=new_trust if new_trust.rank >= node.trust_bucket.rank else node.trust_bucket,
                        support_count=node.support_count,
                        support_episode_ids=node.support_episode_ids,
                        is_protected=node.is_protected,
                        retention_score=node.retention_score,
                        updated_at=now_int,
                    )
                    self._persist_semantic_node(tx, upd_node)
                    staged_nodes[nid] = upd_node
                    updated_node_ids.append(nid)
                else:
                    tx.conn.execute(
                        "DELETE FROM semantic_node_provenance WHERE node_id = ? AND episode_id = ?",
                        (nid, target_episode_id),
                    )
                    rem_eps = tuple(sorted(ep for ep in node.support_episode_ids if ep != target_episode_id))
                    if not rem_eps:
                        tx.conn.execute("DELETE FROM semantic_nodes WHERE node_id = ?", (nid,))
                        staged_nodes.pop(nid, None)
                        tx.after_commit(lambda node_id=nid: self.semantic_memory.remove_node(node_id))
                        tx.after_commit(lambda node_id=nid: self.index.remove(RecordType.SEMANTIC, node_id))
                    else:
                        sdr_map = self._load_active_episode_sdr_map(tx.conn, rem_eps)
                        weighted = [sdr_map[eid] for eid in rem_eps if eid in sdr_map]
                        new_proto = compute_consensus_prototype(weighted, self.config)
                        upd_node = SemanticNodeRecord(
                            node_id=node.node_id,
                            label=node.label,
                            prototype_bits=new_proto,
                            canonical_triples=tuple(kept_triples),
                            trust_bucket=node.trust_bucket,
                            support_count=len(rem_eps),
                            support_episode_ids=rem_eps,
                            is_protected=node.is_protected,
                            retention_score=node.retention_score,
                            updated_at=now_int,
                        )
                        self._persist_semantic_node(tx, upd_node)
                        staged_nodes[nid] = upd_node
                        updated_node_ids.append(nid)

            if affected_node_rows:
                for tr in eff_triples:
                    s_node, _, _ = self._upsert_semantic_node_from_episode(
                        tx=tx,
                        node_label=tr.subject,
                        ep_id=target_episode_id,
                        ep_trust=new_trust,
                        ep_bits=new_sdr.active_bits,
                        triple_to_attach=tr,
                        staged_nodes=staged_nodes,
                        now_int=now_int,
                    )
                    o_node, _, _ = self._upsert_semantic_node_from_episode(
                        tx=tx,
                        node_label=tr.object,
                        ep_id=target_episode_id,
                        ep_trust=new_trust,
                        ep_bits=new_sdr.active_bits,
                        triple_to_attach=None,
                        staged_nodes=staged_nodes,
                        now_int=now_int,
                    )
                    if s_node is not None and o_node is not None:
                        if s_node.node_id not in updated_node_ids:
                            updated_node_ids.append(s_node.node_id)
                        eid = self._semantic_edge_id(s_node.node_id, tr.predicate, o_node.node_id)
                        new_edge = SemanticEdgeRecord(
                            edge_id=eid,
                            source_node_id=s_node.node_id,
                            target_node_id=o_node.node_id,
                            relation_type=tr.predicate,
                            weight=0.75,
                            trust_bucket=new_trust,
                            support_episode_ids=(target_episode_id,),
                            retention_score=1.0,
                            is_protected=False,
                        )
                        self._persist_semantic_edge(tx, new_edge, add_provenance_ep_ids=(target_episode_id,))

            if conflict_id is not None:
                c_rows = tx.conn.execute(
                    """
                    SELECT conflict_id FROM conflict_links
                    WHERE resolution_state = 'OPEN'
                      AND (conflict_id = ? OR existing_target_id = ? OR new_episode_id = ?)
                    """,
                    (conflict_id, target_episode_id, target_episode_id),
                ).fetchall()
            else:
                c_rows = tx.conn.execute(
                    """
                    SELECT conflict_id FROM conflict_links
                    WHERE resolution_state = 'OPEN'
                      AND (existing_target_id = ? OR new_episode_id = ?)
                    """,
                    (target_episode_id, target_episode_id),
                ).fetchall()
            resolved_conflicts = [str(cr["conflict_id"]) for cr in c_rows]
            if resolved_conflicts:
                placeholders = ",".join("?" for _ in resolved_conflicts)
                tx.conn.execute(
                    f"UPDATE conflict_links SET resolution_state = 'RECONSOLIDATED' WHERE conflict_id IN ({placeholders})",
                    resolved_conflicts,
                )

            self.storage.append_audit_log(
                tx.conn,
                agent_id=agent_id,
                operation=AuditOperation.RECONSOLIDATE,
                target_id=target_episode_id,
                details={
                    "new_content_hash": new_hash,
                    "resolved_conflicts": resolved_conflicts,
                    "updated_nodes": updated_node_ids,
                },
                timestamp=now_int,
            )

            tx.after_commit(
                lambda: self.index.add(RecordType.EPISODIC, target_episode_id, new_sdr.active_bits)
            )
            tx.after_commit(
                lambda: self.working_memory.put(
                    episode_id=target_episode_id,
                    active_bits=new_sdr.active_bits,
                    triples=tuple(eff_triples),
                    trust_bucket=new_trust,
                    agent_id=agent_id,
                    session_id=eff_ctx.session_id,
                    is_labilized=False,
                )
            )

        self.last_activity_ts = now_float
        return ReconsolidateResult(
            episode_id=target_episode_id,
            new_content_hash=new_hash,
            trust_bucket=new_trust,
            conflicts_resolved=tuple(resolved_conflicts),
            semantic_nodes_updated=tuple(updated_node_ids),
        )

    # ------------------------------------------------------------------
    # Stufe 5: Kompression, Sicheres Pruning & Unlearning
    # ------------------------------------------------------------------

    def _evaluate_validation_anchors(
        self,
        conn: sqlite3.Connection,
        pruned_hip_episodes: set[str] | None = None,
        pruned_edge_ids: set[str] | None = None,
        staged_ca3_overlay: dict[tuple[int, int], tuple[float, int]] | None = None,
    ) -> tuple[float, list[str]]:
        anchors = conn.execute(
            """
            SELECT anchor_id, query_text, query_symbols_json,
                   expected_target_id, min_confidence, is_protected_fact
            FROM validation_anchors
            """
        ).fetchall()
        if not anchors:
            return 0.0, []

        pruned_eps = pruned_hip_episodes or set()
        pruned_edges = pruned_edge_ids or set()
        failures = 0
        protected_failures: list[str] = []

        for anc in anchors:
            anchor_id = str(anc["anchor_id"])
            expected_id = str(anc["expected_target_id"])
            min_conf = float(anc["min_confidence"])
            is_prot = bool(anc["is_protected_fact"])
            q_symbols = json.loads(anc["query_symbols_json"])
            q_sdr = self.encoder.encode(text=str(anc["query_text"]), symbols=q_symbols)
            q_bits = q_sdr.active_bits
            if not q_bits:
                failures += 1
                if is_prot:
                    protected_failures.append(anchor_id)
                continue

            target_ok = False
            if expected_id.startswith("edge_"):
                if expected_id not in pruned_edges:
                    target_ok = (
                        conn.execute(
                            "SELECT 1 FROM semantic_edges WHERE edge_id = ?", (expected_id,)
                        ).fetchone()
                        is not None
                    )
            elif expected_id.startswith("node_"):
                n_row = conn.execute(
                    "SELECT 1 FROM semantic_nodes WHERE node_id = ?", (expected_id,)
                ).fetchone()
                if n_row is not None:
                    e_cnt = conn.execute(
                        "SELECT COUNT(*) FROM semantic_edges WHERE source_node_id = ? OR target_node_id = ?",
                        (expected_id, expected_id),
                    ).fetchone()[0]
                    target_ok = e_cnt > 0 or not pruned_edges
            else:
                if expected_id not in pruned_eps:
                    row_ep = conn.execute(
                        """
                        SELECT 1 FROM episodic_traces e
                        JOIN hippocampal_indices h ON h.episode_id = e.episode_id
                        WHERE e.episode_id = ?
                          AND e.status = 'ACTIVE'
                          AND e.soft_deleted_at_iso IS NULL
                        """,
                        (expected_id,),
                    ).fetchone()
                    if row_ep is not None:
                        tt_tot = conn.execute(
                            "SELECT COUNT(*) FROM temporal_triples WHERE source_episode_id = ?",
                            (expected_id,),
                        ).fetchone()[0]
                        if int(tt_tot) == 0:
                            target_ok = True
                        else:
                            tt_live = conn.execute(
                                """
                                SELECT COUNT(*) FROM temporal_triples
                                WHERE source_episode_id = ?
                                  AND status IN ('active', 'hypothesis')
                                  AND soft_deleted_at_iso IS NULL
                                """,
                                (expected_id,),
                            ).fetchone()[0]
                            target_ok = int(tt_live) > 0

            if not target_ok:
                failures += 1
                if is_prot:
                    protected_failures.append(anchor_id)
                continue

            completed = self.hippocampus.complete_pattern(
                q_bits, staged_pairs_overlay=staged_ca3_overlay
            )
            min_ov = min(self.config.min_candidate_overlap, max(1, len(completed) // 2))
            cands = self.index.query(completed, top_k=10, min_overlap=min_ov)
            matched = False
            for cand in cands:
                if cand.record_id in pruned_eps:
                    continue
                if cand.record_id == expected_id:
                    conf = min(1.0, cand.raw_overlap / float(max(1, len(q_bits))))
                    if conf >= min_conf or cand.raw_overlap >= min_ov:
                        matched = True
                        break
            if not matched:
                failures += 1
                if is_prot:
                    protected_failures.append(anchor_id)

        return failures / float(len(anchors)), protected_failures

    def execute_pruning_cycle(
        self,
        agent_id: str = "system_admin",
        retention_threshold: float | None = None,
        compress_only: bool = False,
    ) -> PruningResult:
        if not self._initialized:
            self.initialize(hydrate=True)

        policy = self.get_agent_policy(agent_id)
        if (
            policy is None
            or policy.is_quarantined
            or policy.max_trust_bucket.rank < TrustBucket.SYSTEM_UI.rank
        ):
            self._log_governance_denial(agent_id, "PRUNE", "INSUFFICIENT_TRUST")
            raise GovernanceDeniedError(f"{agent_id!r} darf keinen Pruning-Zyklus ausführen.")

        thresh = (
            self.config.retention_prune_threshold
            if retention_threshold is None
            else float(retention_threshold)
        )
        now_int = int(self._time_fn())

        with self.storage.write_transaction() as tx:
            comp_cur = tx.conn.execute(
                """
                UPDATE episodic_traces
                SET raw_summary_ref = NULL, updated_at = ?
                WHERE consolidation_stage >= ?
                  AND raw_summary_ref IS NOT NULL
                  AND status = 'ACTIVE'
                """,
                (now_int, self.config.compression_stage_threshold),
            )
            compressed_count = comp_cur.rowcount

            if compress_only:
                self.storage.append_audit_log(
                    tx.conn,
                    agent_id=agent_id,
                    operation=AuditOperation.PRUNE,
                    target_id=None,
                    details={"compressed_episodes": compressed_count, "compress_only": True},
                    timestamp=now_int,
                )
                return PruningResult(
                    compressed_episodes=compressed_count,
                    pruned_hippocampal_indices=0,
                    pruned_semantic_edges=0,
                )

            baseline_err, _ = self._evaluate_validation_anchors(tx.conn)
            pruned_hip_ids: set[str] = set()
            pruned_edge_ids: set[str] = set()
            rolled_back = False
            rollback_reason: str | None = None
            post_err = baseline_err

            try:
                with tx.savepoint("pre_prune_check"):
                    hip_rows = tx.conn.execute(
                        """
                        SELECT h.episode_id, h.ca3_attractor_seed, e.trust_bucket
                        FROM hippocampal_indices h
                        JOIN episodic_traces e ON e.episode_id = h.episode_id
                        WHERE h.retention_score < ? AND h.is_protected = 0
                        """,
                        (thresh,),
                    ).fetchall()

                    for hrow in hip_rows:
                        ep_id = str(hrow["episode_id"])
                        ca3_bits = [int(b) for b in json.loads(hrow["ca3_attractor_seed"])]
                        tb = TrustBucket(hrow["trust_bucket"])
                        if ca3_bits:
                            self.hippocampus.remove_episode_weights(
                                tx=tx, episode_id=ep_id, ca3_bits=ca3_bits, trust_weight=tb.default_ca3_weight
                            )
                        tx.conn.execute("DELETE FROM hippocampal_indices WHERE episode_id = ?", (ep_id,))
                        pruned_hip_ids.add(ep_id)

                    edge_rows = tx.conn.execute(
                        "SELECT edge_id FROM semantic_edges WHERE retention_score < ? AND is_protected = 0",
                        (thresh,),
                    ).fetchall()
                    for erow in edge_rows:
                        eid = str(erow["edge_id"])
                        tx.conn.execute("DELETE FROM semantic_edges WHERE edge_id = ?", (eid,))
                        pruned_edge_ids.add(eid)
                        tx.after_commit(lambda edge_id=eid: self.semantic_memory.remove_edge(edge_id))

                    post_err, prot_fails = self._evaluate_validation_anchors(
                        tx.conn,
                        pruned_hip_episodes=pruned_hip_ids,
                        pruned_edge_ids=pruned_edge_ids,
                        staged_ca3_overlay=tx.ca3_staged_pairs,
                    )
                    error_increase = post_err - baseline_err
                    if prot_fails:
                        raise _PruningCircuitBreakerTripped(
                            f"PROTECTED_ANCHOR_DEGRADED:{','.join(prot_fails)}", post_err
                        )
                    if error_increase > self.config.pruning_max_error_increase:
                        raise _PruningCircuitBreakerTripped(
                            f"ERROR_INCREASE_{error_increase:.4f}_EXCEEDS_{self.config.pruning_max_error_increase:.4f}",
                            post_err,
                        )
            except _PruningCircuitBreakerTripped as tripped:
                rolled_back = True
                rollback_reason = tripped.reason
                post_err = tripped.post_error_rate
                pruned_hip_ids.clear()
                pruned_edge_ids.clear()
                self.storage.append_audit_log(
                    tx.conn,
                    agent_id=agent_id,
                    operation=AuditOperation.PRUNE_ROLLBACK,
                    target_id=None,
                    details={
                        "reason": rollback_reason,
                        "baseline_error_rate": round(baseline_err, 4),
                        "post_prune_error_rate": round(post_err, 4),
                    },
                    timestamp=now_int,
                )
            else:
                self.storage.append_audit_log(
                    tx.conn,
                    agent_id=agent_id,
                    operation=AuditOperation.PRUNE,
                    target_id=None,
                    details={
                        "compressed_episodes": compressed_count,
                        "pruned_hippocampal_indices": len(pruned_hip_ids),
                        "pruned_semantic_edges": len(pruned_edge_ids),
                        "baseline_error_rate": round(baseline_err, 4),
                        "post_prune_error_rate": round(post_err, 4),
                    },
                    timestamp=now_int,
                )

        return PruningResult(
            compressed_episodes=compressed_count,
            pruned_hippocampal_indices=len(pruned_hip_ids),
            pruned_semantic_edges=len(pruned_edge_ids),
            rolled_back=rolled_back,
            rollback_reason=rollback_reason,
            baseline_error_rate=round(baseline_err, 6),
            post_prune_error_rate=round(post_err, 6),
        )

    def unlearn_tag(
        self,
        agent_id: str,
        tag: str,
        checkpoint_wal: bool = True,
    ) -> UnlearnResult:
        if not self._initialized:
            self.initialize(hydrate=True)

        policy = self.get_agent_policy(agent_id)
        if policy is None or policy.is_quarantined or not policy.can_unlearn:
            self._log_governance_denial(agent_id, "UNLEARN", f"UNLEARN_DENIED:{tag}")
            raise GovernanceDeniedError(f"Agent {agent_id!r} besitzt keine Unlearning-Berechtigung.")

        now_int = int(self._time_fn())
        deleted_nodes_count = 0
        cleaned_mixed_nodes_count = 0
        deleted_edges_count = 0
        cleaned_policies_count = 0

        with self.storage.write_transaction() as tx:
            ep_rows = tx.conn.execute(
                """
                SELECT e.episode_id, e.trust_bucket,
                       COALESCE(h.ca3_attractor_seed, '[]') AS ca3_seed
                FROM episodic_traces e
                LEFT JOIN hippocampal_indices h ON h.episode_id = e.episode_id
                WHERE EXISTS (SELECT 1 FROM json_each(e.tags_json) WHERE json_each.value = ?)
                """,
                (tag,),
            ).fetchall()

            target_ep_ids = [str(r["episode_id"]) for r in ep_rows]
            target_ep_set = set(target_ep_ids)

            if target_ep_ids:
                ep_placeholders = ",".join("?" for _ in target_ep_ids)
                affected_node_ids = [
                    str(r["node_id"])
                    for r in tx.conn.execute(
                        f"SELECT DISTINCT node_id FROM semantic_node_provenance WHERE episode_id IN ({ep_placeholders})",
                        target_ep_ids,
                    ).fetchall()
                ]
                affected_edge_ids = [
                    str(r["edge_id"])
                    for r in tx.conn.execute(
                        f"SELECT DISTINCT edge_id FROM semantic_edge_provenance WHERE episode_id IN ({ep_placeholders})",
                        target_ep_ids,
                    ).fetchall()
                ]
                affected_policy_ids = [
                    str(r["policy_id"])
                    for r in tx.conn.execute(
                        f"SELECT DISTINCT policy_id FROM procedural_policy_provenance WHERE episode_id IN ({ep_placeholders})",
                        target_ep_ids,
                    ).fetchall()
                ]

                for r in ep_rows:
                    ep_id = str(r["episode_id"])
                    ca3_bits = [int(b) for b in json.loads(r["ca3_seed"])]
                    tb = TrustBucket(r["trust_bucket"])
                    if ca3_bits:
                        self.hippocampus.remove_episode_weights(
                            tx=tx, episode_id=ep_id, ca3_bits=ca3_bits, trust_weight=tb.default_ca3_weight
                        )
                    tx.after_commit(lambda eid=ep_id: self.working_memory.evict(eid))
                    tx.after_commit(lambda eid=ep_id: self.index.remove(RecordType.EPISODIC, eid))

                tx.conn.execute(
                    f"""
                    UPDATE temporal_triples
                    SET superseded_by_id = NULL
                    WHERE superseded_by_id IN (
                        SELECT triple_id FROM temporal_triples WHERE source_episode_id IN ({ep_placeholders})
                    )
                    """,
                    target_ep_ids,
                )
                tx.conn.execute(
                    f"DELETE FROM temporal_triples WHERE source_episode_id IN ({ep_placeholders})",
                    target_ep_ids,
                )
                tx.conn.execute(
                    f"DELETE FROM episodic_traces WHERE episode_id IN ({ep_placeholders})",
                    target_ep_ids,
                )

                for eid in affected_edge_ids:
                    rem_rows = tx.conn.execute(
                        "SELECT episode_id FROM semantic_edge_provenance WHERE edge_id = ?", (eid,)
                    ).fetchall()
                    rem_eps = sorted(str(r["episode_id"]) for r in rem_rows)
                    if not rem_eps:
                        cur = tx.conn.execute("DELETE FROM semantic_edges WHERE edge_id = ?", (eid,))
                        deleted_edges_count += cur.rowcount
                        tx.after_commit(lambda edge_id=eid: self.semantic_memory.remove_edge(edge_id))
                    else:
                        tx.conn.execute(
                            "UPDATE semantic_edges SET support_episode_ids = ? WHERE edge_id = ?",
                            (canonical_json(rem_eps), eid),
                        )
                        existing_edge = self.semantic_memory.get_edge(eid)
                        if existing_edge is not None:
                            upd_edge = SemanticEdgeRecord(
                                edge_id=existing_edge.edge_id,
                                source_node_id=existing_edge.source_node_id,
                                target_node_id=existing_edge.target_node_id,
                                relation_type=existing_edge.relation_type,
                                weight=existing_edge.weight,
                                trust_bucket=existing_edge.trust_bucket,
                                support_episode_ids=tuple(rem_eps),
                                retention_score=existing_edge.retention_score,
                                is_protected=existing_edge.is_protected,
                            )
                            tx.after_commit(lambda e=upd_edge: self.semantic_memory.upsert_edge(e))

                for nid in affected_node_ids:
                    rem_rows = tx.conn.execute(
                        "SELECT episode_id FROM semantic_node_provenance WHERE node_id = ?", (nid,)
                    ).fetchall()
                    rem_eps = tuple(sorted(str(r["episode_id"]) for r in rem_rows))

                    if not rem_eps:
                        node_row = tx.conn.execute(
                            "SELECT COUNT(*) FROM semantic_edges WHERE source_node_id = ? OR target_node_id = ?",
                            (nid, nid),
                        ).fetchone()
                        edge_refs = int(node_row[0]) if node_row else 0
                        tx.conn.execute("DELETE FROM semantic_nodes WHERE node_id = ?", (nid,))
                        deleted_nodes_count += 1
                        deleted_edges_count += edge_refs
                        tx.after_commit(lambda node_id=nid: self.semantic_memory.remove_node(node_id))
                        tx.after_commit(lambda node_id=nid: self.index.remove(RecordType.SEMANTIC, node_id))
                    else:
                        n_row = tx.conn.execute(
                            """
                            SELECT label, canonical_triples, trust_bucket, is_protected, retention_score
                            FROM semantic_nodes WHERE node_id = ?
                            """,
                            (nid,),
                        ).fetchone()
                        if n_row is None:
                            continue
                        raw_triples = [
                            SemanticTriple.model_validate(item)
                            for item in json.loads(n_row["canonical_triples"])
                        ]
                        cleaned_triples: list[SemanticTriple] = []
                        for tr in raw_triples:
                            kept_src = tuple(
                                ep for ep in tr.source_episode_ids if ep not in target_ep_set
                            )
                            if kept_src:
                                cleaned_triples.append(
                                    SemanticTriple(
                                        subject=tr.subject,
                                        predicate=tr.predicate,
                                        object=tr.object,
                                        source_episode_ids=kept_src,
                                        confidence=tr.confidence,
                                    )
                                )

                        sdr_map = self._load_active_episode_sdr_map(tx.conn, rem_eps)
                        weighted_sdrs = [sdr_map[eid] for eid in rem_eps if eid in sdr_map]
                        if not weighted_sdrs:
                            tx.conn.execute("DELETE FROM semantic_nodes WHERE node_id = ?", (nid,))
                            deleted_nodes_count += 1
                            tx.after_commit(lambda node_id=nid: self.semantic_memory.remove_node(node_id))
                            tx.after_commit(lambda node_id=nid: self.index.remove(RecordType.SEMANTIC, node_id))
                            continue

                        new_proto = compute_consensus_prototype(weighted_sdrs, self.config)
                        rem_trusts = [
                            TrustBucket(r["trust_bucket"])
                            for r in tx.conn.execute(
                                f"SELECT trust_bucket FROM episodic_traces WHERE episode_id IN ({','.join('?' for _ in rem_eps)})",
                                list(rem_eps),
                            ).fetchall()
                        ]
                        best_trust = (
                            max(rem_trusts, key=lambda t: t.rank)
                            if rem_trusts
                            else TrustBucket(n_row["trust_bucket"])
                        )
                        cleaned_node = SemanticNodeRecord(
                            node_id=nid,
                            label=str(n_row["label"]),
                            prototype_bits=new_proto,
                            canonical_triples=tuple(cleaned_triples),
                            trust_bucket=best_trust,
                            support_count=len(rem_eps),
                            support_episode_ids=rem_eps,
                            is_protected=bool(n_row["is_protected"]),
                            retention_score=float(n_row["retention_score"]),
                            updated_at=now_int,
                        )
                        self._persist_semantic_node(tx, cleaned_node)
                        cleaned_mixed_nodes_count += 1

                for pid in affected_policy_ids:
                    tx.conn.execute("DELETE FROM procedural_policies WHERE policy_id = ?", (pid,))
                    cleaned_policies_count += 1
                    tx.after_commit(lambda policy_id=pid: self.procedural_memory.remove_policy(policy_id))

            tag_digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()[:16]
            self.storage.append_audit_log(
                tx.conn,
                agent_id=agent_id,
                operation=AuditOperation.UNLEARN,
                target_id=f"tag_sha256:{tag_digest}",
                details={
                    "deleted_episodes": len(target_ep_ids),
                    "deleted_semantic_nodes": deleted_nodes_count,
                    "cleaned_mixed_nodes": cleaned_mixed_nodes_count,
                    "deleted_semantic_edges": deleted_edges_count,
                    "cleaned_procedural_policies": cleaned_policies_count,
                },
                timestamp=now_int,
            )

        wal_pages = (0, 0, 0)
        if checkpoint_wal:
            wal_pages = self.storage.wal_checkpoint("TRUNCATE")

        return UnlearnResult(
            tag=tag,
            deleted_episodes=len(target_ep_ids),
            deleted_semantic_nodes=deleted_nodes_count,
            cleaned_mixed_nodes=cleaned_mixed_nodes_count,
            deleted_semantic_edges=deleted_edges_count,
            cleaned_procedural_policies=cleaned_policies_count,
            wal_checkpoint_pages=wal_pages,
        )

    def list_conflicts(
        self, state: ConflictResolutionState | None = None, limit: int = 100
    ) -> list[ConflictLink]:
        with self.storage.read_connection() as rconn:
            if state is not None:
                rows = rconn.execute(
                    """
                    SELECT conflict_id, new_episode_id, existing_target_id,
                           conflict_reason, resolution_state, created_at
                    FROM conflict_links WHERE resolution_state = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (state.value, limit),
                ).fetchall()
            else:
                rows = rconn.execute(
                    """
                    SELECT conflict_id, new_episode_id, existing_target_id,
                           conflict_reason, resolution_state, created_at
                    FROM conflict_links ORDER BY created_at DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [
                ConflictLink(
                    conflict_id=str(r["conflict_id"]),
                    new_episode_id=str(r["new_episode_id"]),
                    existing_target_id=str(r["existing_target_id"]),
                    conflict_reason=str(r["conflict_reason"]),
                    resolution_state=ConflictResolutionState(r["resolution_state"]),
                    created_at=int(r["created_at"]),
                )
                for r in rows
            ]

    def list_audit_log(
        self, limit: int = 100, operation: AuditOperation | None = None
    ) -> list[dict[str, Any]]:
        with self.storage.read_connection() as rconn:
            if operation is not None:
                rows = rconn.execute(
                    """
                    SELECT log_id, timestamp, agent_id, operation, target_id, details_json
                    FROM audit_log WHERE operation = ? ORDER BY log_id DESC LIMIT ?
                    """,
                    (operation.value, limit),
                ).fetchall()
            else:
                rows = rconn.execute(
                    """
                    SELECT log_id, timestamp, agent_id, operation, target_id, details_json
                    FROM audit_log ORDER BY log_id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [
                {
                    "log_id": int(r["log_id"]),
                    "timestamp": int(r["timestamp"]),
                    "agent_id": str(r["agent_id"]),
                    "operation": str(r["operation"]),
                    "target_id": r["target_id"],
                    "details": json.loads(r["details_json"]),
                }
                for r in rows
            ]

    # ------------------------------------------------------------------
    # v4.0 REM-Hypothesen & Soft-Delete / TTL-Bereinigung
    # ------------------------------------------------------------------

    def list_hypotheses(
        self, status: str | None = "hypothesis", limit: int = 100
    ) -> list[TemporalSemanticTriple]:
        if not self._initialized:
            self.initialize(hydrate=True)
        with self.storage.read_connection(consistent_snapshot=True) as rconn:
            if status is not None:
                rows = rconn.execute(
                    """
                    SELECT triple_id, subject, predicate, object, tags_json, functional, negated,
                           created_at_iso, last_verified_iso, valid_from_iso, valid_to_iso,
                           expires_at_iso, soft_deleted_at_iso, trust_tier, provenance,
                           source_episode_id, superseded_by_id, status
                    FROM temporal_triples
                    WHERE status = ? AND soft_deleted_at_iso IS NULL
                    ORDER BY created_at_iso DESC LIMIT ?
                    """,
                    (status, limit),
                ).fetchall()
            else:
                rows = rconn.execute(
                    """
                    SELECT triple_id, subject, predicate, object, tags_json, functional, negated,
                           created_at_iso, last_verified_iso, valid_from_iso, valid_to_iso,
                           expires_at_iso, soft_deleted_at_iso, trust_tier, provenance,
                           source_episode_id, superseded_by_id, status
                    FROM temporal_triples
                    WHERE status = 'hypothesis' OR provenance LIKE 'sleep-rem:%'
                    ORDER BY created_at_iso DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
            return [
                TemporalSemanticTriple(
                    triple_id=str(r["triple_id"]),
                    subject=str(r["subject"]),
                    predicate=str(r["predicate"]),
                    obj=str(r["object"]),
                    tags=tuple(str(x) for x in json.loads(r["tags_json"])),
                    functional=bool(r["functional"]),
                    negated=bool(r["negated"]),
                    created_at_iso=str(r["created_at_iso"]),
                    last_verified_iso=str(r["last_verified_iso"]),
                    valid_from_iso=str(r["valid_from_iso"]),
                    valid_to_iso=r["valid_to_iso"],
                    expires_at_iso=r["expires_at_iso"],
                    soft_deleted_at_iso=r["soft_deleted_at_iso"],
                    trust_tier=float(r["trust_tier"]),
                    provenance=str(r["provenance"]),
                    source_trace_id=str(r["source_episode_id"]),
                    superseded_by_id=r["superseded_by_id"],
                    status=str(r["status"]),  # type: ignore[arg-type]
                )
                for r in rows
            ]

    def approve_hypothesis(
        self,
        agent_id: str,
        triple_id: str,
        approve: bool = True,
    ) -> TemporalSemanticTriple:
        if not self._initialized:
            self.initialize(hydrate=True)

        policy = self.get_agent_policy(agent_id)
        if (
            policy is None
            or policy.is_quarantined
            or (
                not policy.can_reconsolidate
                and policy.max_trust_bucket.rank < TrustBucket.TRUSTED_INTERNAL.rank
            )
        ):
            self._log_governance_denial(
                agent_id, "APPROVE_HYPOTHESIS", f"INSUFFICIENT_PRIVILEGES:{triple_id}", target_id=triple_id
            )
            raise GovernanceDeniedError(
                f"Agent {agent_id!r} besitzt keine Supervisor-Berechtigung zur Hypothesen-Freigabe."
            )

        now_float = self._time_fn()
        now_int = int(now_float)
        now_iso = self._now_iso(now_float)

        with self.storage.write_transaction() as tx:
            row = tx.conn.execute(
                """
                SELECT triple_id, subject, predicate, object, tags_json, functional, negated,
                       created_at_iso, last_verified_iso, valid_from_iso, valid_to_iso,
                       expires_at_iso, soft_deleted_at_iso, trust_tier, provenance,
                       source_episode_id, superseded_by_id, status
                FROM temporal_triples
                WHERE triple_id = ?
                """,
                (triple_id,),
            ).fetchone()
            if row is None:
                raise EpisodeNotFoundError(f"Hypothese {triple_id!r} nicht gefunden.")

            new_status = "active" if approve else "superseded"
            new_valid_to = None if approve else now_iso
            new_soft_del = None if approve else now_iso
            tx.conn.execute(
                """
                UPDATE temporal_triples
                SET status = ?,
                    last_verified_iso = ?,
                    valid_to_iso = ?,
                    soft_deleted_at_iso = ?
                WHERE triple_id = ?
                """,
                (new_status, now_iso, new_valid_to, new_soft_del, triple_id),
            )

            sup_tags = tuple(str(x) for x in json.loads(row["tags_json"]))
            src_ep = str(row["source_episode_id"])
            res_triple = TemporalSemanticTriple(
                triple_id=str(row["triple_id"]),
                subject=str(row["subject"]),
                predicate=str(row["predicate"]),
                obj=str(row["object"]),
                tags=sup_tags,
                functional=bool(row["functional"]),
                negated=bool(row["negated"]),
                created_at_iso=str(row["created_at_iso"]),
                last_verified_iso=now_iso,
                valid_from_iso=str(row["valid_from_iso"]),
                valid_to_iso=new_valid_to,
                expires_at_iso=row["expires_at_iso"],
                soft_deleted_at_iso=new_soft_del,
                trust_tier=float(row["trust_tier"]),
                provenance=str(row["provenance"]),
                source_trace_id=src_ep,
                superseded_by_id=row["superseded_by_id"],
                status=new_status,  # type: ignore[arg-type]
            )

            if approve:
                sem_triple = res_triple.to_semantic_triple()
                sem_sdr = self.encoder.encode(
                    text=f"{sem_triple.subject} {sem_triple.predicate} {sem_triple.object}",
                    triples=[sem_triple],
                )
                staged_nodes = {n.node_id: n for n in self.semantic_memory.list_nodes()}
                subj_node, _, _ = self._upsert_semantic_node_from_episode(
                    tx=tx,
                    node_label=sem_triple.subject,
                    ep_id=src_ep,
                    ep_trust=policy.max_trust_bucket,
                    ep_bits=sem_sdr.active_bits,
                    triple_to_attach=sem_triple,
                    staged_nodes=staged_nodes,
                    now_int=now_int,
                )
                obj_node, _, _ = self._upsert_semantic_node_from_episode(
                    tx=tx,
                    node_label=sem_triple.object,
                    ep_id=src_ep,
                    ep_trust=policy.max_trust_bucket,
                    ep_bits=sem_sdr.active_bits,
                    triple_to_attach=None,
                    staged_nodes=staged_nodes,
                    now_int=now_int,
                )
                if subj_node is not None and obj_node is not None:
                    eid = self._semantic_edge_id(subj_node.node_id, sem_triple.predicate, obj_node.node_id)
                    edge = SemanticEdgeRecord(
                        edge_id=eid,
                        source_node_id=subj_node.node_id,
                        target_node_id=obj_node.node_id,
                        relation_type=sem_triple.predicate,
                        weight=0.75,
                        trust_bucket=policy.max_trust_bucket,
                        support_episode_ids=tuple(sorted(set([src_ep, *sup_tags]))),
                        retention_score=1.0,
                        is_protected=False,
                    )
                    self._persist_semantic_edge(tx, edge, add_provenance_ep_ids=(src_ep,))

            self.storage.append_audit_log(
                tx.conn,
                agent_id=agent_id,
                operation=AuditOperation.RECONSOLIDATE,
                target_id=triple_id,
                details={"hypothesis_approved": approve, "status": new_status},
                timestamp=now_int,
            )

        return res_triple

    def purge_expired_soft_deletes(self, now_iso: str | None = None) -> dict[str, int]:
        if not self._initialized:
            self.initialize(hydrate=True)

        eff_now_iso = now_iso or self._now_iso()
        now_ms = parse_iso_ms(eff_now_iso) or self._now_ms()
        grace_ms = int(float(self.config.soft_delete_grace_hours) * 3_600_000)
        cutoff_iso = (
            dt.datetime.fromtimestamp((now_ms - grace_ms) / 1000.0, tz=dt.timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )

        with self.storage.write_transaction() as tx:
            tt_ttl = tx.conn.execute(
                "DELETE FROM temporal_triples WHERE expires_at_iso IS NOT NULL AND expires_at_iso <= ?",
                (eff_now_iso,),
            ).rowcount
            tt_soft = tx.conn.execute(
                "DELETE FROM temporal_triples WHERE soft_deleted_at_iso IS NOT NULL AND soft_deleted_at_iso <= ?",
                (cutoff_iso,),
            ).rowcount

            dead_ep_rows = tx.conn.execute(
                """
                SELECT e.episode_id, e.trust_bucket, COALESCE(h.ca3_attractor_seed, '[]') AS ca3_seed
                FROM episodic_traces e
                LEFT JOIN hippocampal_indices h ON h.episode_id = e.episode_id
                WHERE (e.expires_at_iso IS NOT NULL AND e.expires_at_iso <= ?)
                   OR (e.soft_deleted_at_iso IS NOT NULL AND e.soft_deleted_at_iso <= ?)
                """,
                (eff_now_iso, cutoff_iso),
            ).fetchall()

            for r in dead_ep_rows:
                ep_id = str(r["episode_id"])
                ca3_bits = [int(b) for b in json.loads(r["ca3_seed"])]
                tb = TrustBucket(r["trust_bucket"])
                if ca3_bits:
                    self.hippocampus.remove_episode_weights(
                        tx=tx, episode_id=ep_id, ca3_bits=ca3_bits, trust_weight=tb.default_ca3_weight
                    )
                tx.after_commit(lambda eid=ep_id: self.working_memory.evict(eid))
                tx.after_commit(lambda eid=ep_id: self.index.remove(RecordType.EPISODIC, eid))

            ep_deleted = 0
            if dead_ep_rows:
                ep_ids = [str(r["episode_id"]) for r in dead_ep_rows]
                ph = ",".join("?" for _ in ep_ids)
                ep_deleted = tx.conn.execute(
                    f"DELETE FROM episodic_traces WHERE episode_id IN ({ph})", ep_ids
                ).rowcount

        return {
            "purged_ttl_triples": max(0, int(tt_ttl)),
            "purged_soft_deleted_triples": max(0, int(tt_soft)),
            "purged_episodes": max(0, int(ep_deleted)),
        }

