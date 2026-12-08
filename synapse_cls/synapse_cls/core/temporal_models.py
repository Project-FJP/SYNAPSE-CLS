from __future__ import annotations

import datetime as dt
import math
import uuid
from enum import Enum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from synapse_cls.models import SemanticTriple, TrustBucket


def utc_now_iso() -> str:
    """Gibt einen kanonischen UTC-ISO-8601-Zeitstempel mit 'Z'-Suffix zurück."""
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def utc_now_ms() -> int:
    """Gibt die aktuelle UTC-Epoch-Zeit in Millisekunden zurück."""
    return int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)


def parse_iso_ms(value: str | None) -> int | None:
    """Parst einen ISO-8601-Zeitstempel in UTC-Epoch-Millisekunden."""
    if not value:
        return None
    norm = value.strip()
    if norm.endswith("Z"):
        norm = f"{norm[:-1]}+00:00"
    parsed = dt.datetime.fromisoformat(norm)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso_after_seconds(seconds: float | int, base_iso: str | None = None) -> str:
    """Berechnet einen UTC-ISO-8601-Zeitstempel `seconds` nach `base_iso` (oder jetzt)."""
    if base_iso is None:
        base_dt = dt.datetime.now(dt.timezone.utc)
    else:
        norm = base_iso.strip()
        if norm.endswith("Z"):
            norm = f"{norm[:-1]}+00:00"
        base_dt = dt.datetime.fromisoformat(norm)
        if base_dt.tzinfo is None:
            base_dt = base_dt.replace(tzinfo=dt.timezone.utc)
    target = base_dt + dt.timedelta(seconds=float(seconds))
    return target.astimezone(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def recency_weight(
    created_at_ms: int,
    now_ms: int,
    half_life_hours: float = 168.0,
) -> float:
    """Berechnet einen exponentiellen Aktualitätsfaktor in [0.05, 1.0]."""
    if half_life_hours <= 0.0 or created_at_ms >= now_ms:
        return 1.0
    age_hours = max(0.0, (now_ms - created_at_ms) / 3_600_000.0)
    decay = math.pow(0.5, age_hours / float(half_life_hours))
    return max(0.05, min(1.0, decay))


class AgentRolePreset(str, Enum):
    """Rollen-Presets zur Governance-Abbildung auf TrustBucket und Agent-Rechte."""

    UNTRUSTED_READER = "untrusted_reader"
    WORKER = "worker"
    SUPERVISOR = "supervisor"


ROLE_DEFAULTS: dict[AgentRolePreset, dict[str, Any]] = {
    AgentRolePreset.UNTRUSTED_READER: {
        "trust_bucket": TrustBucket.UNVERIFIED_CHAT,
        "trust_tier": 0.40,
        "can_write": True,
        "can_reconsolidate": False,
        "can_unlearn": False,
        "can_sleep": False,
        "force_quarantine": True,
    },
    AgentRolePreset.WORKER: {
        "trust_bucket": TrustBucket.VERIFIED_AGENT,
        "trust_tier": 0.75,
        "can_write": True,
        "can_reconsolidate": False,
        "can_unlearn": False,
        "can_sleep": False,
        "force_quarantine": False,
    },
    AgentRolePreset.SUPERVISOR: {
        "trust_bucket": TrustBucket.TRUSTED_INTERNAL,
        "trust_tier": 1.00,
        "can_write": True,
        "can_reconsolidate": True,
        "can_unlearn": True,
        "can_sleep": True,
        "force_quarantine": False,
    },
}


def map_role_preset_to_trust(role_preset: AgentRolePreset | str) -> dict[str, Any]:
    """Explizite Mapping-Funktion zwischen AgentRolePreset und TrustBucket / agent_policies."""
    if isinstance(role_preset, str):
        role = AgentRolePreset(role_preset.strip().lower())
    else:
        role = role_preset
    return dict(ROLE_DEFAULTS[role])


CANONICAL_PREDICATES: dict[str, dict[str, Any]] = {
    "uses_port": {"functional": True, "inverse": "port_used_by"},
    "has_status": {"functional": True, "inverse": "status_of"},
    "has_version": {"functional": True, "inverse": "version_of"},
    "has_owner": {"functional": True, "inverse": "owns"},
    "owns": {"functional": False, "inverse": "has_owner"},
    "located_in": {"functional": True, "inverse": "location_of"},
    "has_value": {"functional": True, "inverse": None},
    "has_ip": {"functional": True, "inverse": "ip_of"},
    "has_url": {"functional": True, "inverse": "url_of"},
    "uses_env": {"functional": True, "inverse": None},
    "uses_tech": {"functional": False, "inverse": "tech_used_by"},
    "replaces": {"functional": False, "inverse": "replaced_by"},
    "depends_on": {"functional": False, "inverse": "required_by"},
    "has_path": {"functional": False, "inverse": None},
    "references_ticket": {"functional": False, "inverse": "referenced_by"},
    "causes": {"functional": False, "inverse": "caused_by"},
    "resolved_by": {"functional": False, "inverse": "resolves"},
    "mitigates": {"functional": False, "inverse": "mitigated_by"},
    "related_to": {"functional": False, "inverse": "related_to"},
    "no_longer_uses": {"functional": False, "inverse": None},
}


def is_functional_predicate(predicate: str) -> bool:
    spec = CANONICAL_PREDICATES.get(predicate.strip().lower())
    return bool(spec and spec.get("functional", False))


class MemoryPresetConfig(BaseModel):
    """Konfigurierbares Gedächtnis-Preset für bi-temporale und adaptive Betriebsmodi."""

    model_config = ConfigDict(frozen=True)

    name: Literal["synapse_cls", "mem0_add_update", "graphiti_bitemporal", "letta_sleep"] = "synapse_cls"
    auto_supersede_functional: bool = True
    keep_invalidated_history: bool = True
    recency_half_life_hours: float = Field(default=168.0, gt=0.0)
    enable_sleep_llm: bool = False
    sleep_idle_seconds: int = Field(default=300, ge=1)
    soft_delete_grace_hours: float = Field(default=24.0, ge=0.0)
    output_format: Literal["auto", "markdown", "yaml", "json", "toon"] = "auto"

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> MemoryPresetConfig:
        norm = preset_name.strip().lower()
        presets: dict[str, dict[str, Any]] = {
            "synapse_cls": {
                "name": "synapse_cls",
                "auto_supersede_functional": True,
                "keep_invalidated_history": True,
                "recency_half_life_hours": 168.0,
                "enable_sleep_llm": False,
                "sleep_idle_seconds": 300,
                "soft_delete_grace_hours": 24.0,
                "output_format": "auto",
            },
            "mem0_add_update": {
                "name": "mem0_add_update",
                "auto_supersede_functional": True,
                "keep_invalidated_history": False,
                "recency_half_life_hours": 72.0,
                "enable_sleep_llm": False,
                "sleep_idle_seconds": 300,
                "soft_delete_grace_hours": 24.0,
                "output_format": "auto",
            },
            "graphiti_bitemporal": {
                "name": "graphiti_bitemporal",
                "auto_supersede_functional": True,
                "keep_invalidated_history": True,
                "recency_half_life_hours": 720.0,
                "enable_sleep_llm": False,
                "sleep_idle_seconds": 300,
                "soft_delete_grace_hours": 72.0,
                "output_format": "auto",
            },
            "letta_sleep": {
                "name": "letta_sleep",
                "auto_supersede_functional": True,
                "keep_invalidated_history": True,
                "recency_half_life_hours": 168.0,
                "enable_sleep_llm": True,
                "sleep_idle_seconds": 60,
                "soft_delete_grace_hours": 24.0,
                "output_format": "markdown",
            },
        }
        if norm not in presets:
            raise ValueError(f"Unbekanntes Memory-Preset: {preset_name!r}")
        data = dict(presets[norm])
        data.update(overrides)
        return cls.model_validate(data)


class TemporalSemanticTriple(BaseModel):
    """Bi-temporales Fakten-Tripel mit Provenienz, Governance-Status und Ablaufdatum."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    triple_id: str = Field(default_factory=lambda: f"tr_{uuid.uuid4().hex[:16]}")
    subject: str = Field(min_length=1)
    predicate: str = Field(min_length=1)
    obj: str = Field(min_length=1, validation_alias=AliasChoices("obj", "object"))
    tags: tuple[str, ...] = Field(default_factory=tuple)
    functional: bool = False
    negated: bool = False
    created_at_iso: str = Field(default_factory=utc_now_iso)
    last_verified_iso: str = Field(default_factory=utc_now_iso)
    valid_from_iso: str = Field(default_factory=utc_now_iso)
    valid_to_iso: str | None = None
    expires_at_iso: str | None = None
    soft_deleted_at_iso: str | None = None
    trust_tier: float = Field(default=0.75, ge=0.0, le=1.0)
    provenance: str = "system1:deterministic"
    source_trace_id: str = ""
    superseded_by_id: str | None = None
    status: Literal["active", "superseded", "hypothesis", "quarantined"] = "active"

    @field_validator("tags", mode="before")
    @classmethod
    def _coerce_tags(cls, value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        return tuple(str(v) for v in value)

    @property
    def object(self) -> str:
        return self.obj

    def to_semantic_triple(self, confidence: float | None = None) -> SemanticTriple:
        conf = float(self.trust_tier if confidence is None else confidence)
        src_ids = (self.source_trace_id,) if self.source_trace_id else ()
        return SemanticTriple(
            subject=self.subject,
            predicate=self.predicate,
            object=self.obj,
            source_episode_ids=src_ids,
            confidence=max(0.0, min(1.0, conf)),
        )

    @classmethod
    def from_semantic_triple(
        cls,
        triple: SemanticTriple,
        *,
        source_trace_id: str = "",
        trust_tier: float | None = None,
        provenance: str = "explicit",
        tags: tuple[str, ...] = (),
        expires_at_iso: str | None = None,
        status: Literal["active", "superseded", "hypothesis", "quarantined"] = "active",
        valid_from_iso: str | None = None,
    ) -> TemporalSemanticTriple:
        now_iso = utc_now_iso()
        src = source_trace_id or (triple.source_episode_ids[0] if triple.source_episode_ids else "")
        pred_norm = triple.predicate.strip().lower()
        return cls(
            subject=triple.subject,
            predicate=triple.predicate,
            obj=triple.object,
            tags=tags,
            functional=is_functional_predicate(pred_norm),
            negated=pred_norm == "no_longer_uses",
            created_at_iso=now_iso,
            last_verified_iso=now_iso,
            valid_from_iso=valid_from_iso or now_iso,
            expires_at_iso=expires_at_iso,
            trust_tier=float(triple.confidence if trust_tier is None else trust_tier),
            provenance=provenance,
            source_trace_id=src,
            status=status,
        )
