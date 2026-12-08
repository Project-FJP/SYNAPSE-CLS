from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from synapse_cls.core.temporal_models import MemoryPresetConfig


class QuantumMathConfig(BaseModel):
    """Konfiguration für optionale quanten-inspirierte & hybride Semantik-Module (v5.0)."""

    model_config = ConfigDict(frozen=True)

    use_phasor_binding: bool = False
    use_qubo_replay: bool = False
    use_quantum_walk: bool = False
    use_sdr_margin_guard: bool = False
    phasor_dim: int = Field(default=512, ge=8, le=8192)
    semantic_backend: Literal["auto", "ngram", "onnx"] = "auto"
    semantic_model_name: str = "BAAI/bge-small-en-v1.5"
    semantic_local_files_only: bool = True
    use_low_rank_projection: bool = False
    margin_guard_threshold: float = -0.75
    hash_algorithm: Literal["sha256", "sha3_256", "blake2b"] = "sha256"


class SynapseConfig(BaseModel):
    """Zentrale, unveränderliche Konfiguration für SYNAPSE-CLS."""

    model_config = ConfigDict(frozen=True)

    # --- 8.192-Bit-SDR-Layout (~0,78 % Sparsity => max. 64 Bits) ---
    total_bits: int = Field(default=8192)
    symbol_start: int = Field(default=0, ge=0)
    symbol_size: int = Field(default=3072, gt=0)
    symbol_k: int = Field(default=24, gt=0)
    symbol_slots_per_token: int = Field(default=6, gt=0)

    semantic_start: int = Field(default=3072, ge=0)
    semantic_size: int = Field(default=3072, gt=0)
    semantic_k: int = Field(default=24, gt=0)

    context_start: int = Field(default=6144, ge=0)
    context_size: int = Field(default=2048, gt=0)
    context_k: int = Field(default=16, gt=0)
    context_slots_per_token: int = Field(default=4, gt=0)

    # --- Lokaler Feature-Vectorizer & FlyHash ---
    feature_dim: int = Field(default=1024, gt=0)
    fly_projection_density: float = Field(default=0.10, gt=0.0, le=0.5)
    fly_seed: int = Field(default=0x51A95E01)
    ngram_min: int = Field(default=3, ge=2)
    ngram_max: int = Field(default=5, ge=2)

    # --- InvertedSDRIndex & Subraum-Gewichtung ---
    symbol_weight: float = Field(default=1.5, gt=0.0)
    semantic_weight: float = Field(default=1.0, gt=0.0)
    context_weight: float = Field(default=0.75, gt=0.0)
    min_candidate_overlap: int = Field(default=4, ge=1)
    default_top_k: int = Field(default=20, ge=1)

    # --- Predictive Coding, DG & CA3 ---
    salience_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    dg_max_overlap_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    ca3_max_iterations: int = Field(default=5, ge=1, le=32)
    ca3_query_clamp_gamma: float = Field(default=0.35, ge=0.0)
    ca3_max_active_episodes: int = Field(default=10000, ge=100)

    # --- Schlaf-Konsolidierung, Kompression & Pruning ---
    idle_sleep_seconds: int = Field(default=300, ge=1)
    sleep_interleave_ratio_new: int = Field(default=4, ge=1)
    sleep_interleave_ratio_old: int = Field(default=2, ge=1)
    sleep_learning_rate: float = Field(default=0.15, gt=0.0, le=1.0)
    td_learning_rate: float = Field(default=0.25, gt=0.0, le=1.0)
    routine_merge_overlap_threshold: float = Field(default=0.80, gt=0.0, le=1.0)
    compression_stage_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    retention_prune_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    pruning_max_error_increase: float = Field(default=0.04, gt=0.0, le=1.0)

    # --- Rekonstruktions-Konfidenz & Working Memory ---
    gap_ratio_secured_max: float = Field(default=0.15, ge=0.0, le=1.0)
    gap_ratio_probable_max: float = Field(default=0.40, ge=0.0, le=1.0)
    working_memory_capacity: int = Field(default=16, ge=1, le=128)
    working_memory_ttl_seconds: int = Field(default=1800, ge=1)

    # --- SQLite-WAL-Betriebsparameter ---
    busy_timeout_ms: int = Field(default=5000, ge=100)
    wal_autocheckpoint: int = Field(default=1000, ge=1)
    reader_pool_size: int = Field(default=4, ge=1, le=64)

    # --- v4.0 Bi-Temporale & Adaptive Preset-Parameter ---
    preset: MemoryPresetConfig = Field(default_factory=MemoryPresetConfig)
    soft_delete_grace_hours: float = Field(default=24.0, ge=0.0)
    recency_half_life_hours: float = Field(default=168.0, gt=0.0)
    default_output_format: Literal["auto", "markdown", "yaml", "json", "toon"] = Field(default="auto")

    # --- v5.0 Quanten-Mathe, Semantik-Upgrade & PQC-Vorbereitung ---
    quantum: QuantumMathConfig = Field(default_factory=QuantumMathConfig)

    @model_validator(mode="after")
    def _validate_layout(self) -> SynapseConfig:
        if self.total_bits % 8 != 0:
            raise ValueError("total_bits muss durch 8 teilbar sein.")
        if self.symbol_start != 0:
            raise ValueError("symbol_start muss 0 sein.")
        if self.semantic_start != self.symbol_start + self.symbol_size:
            raise ValueError("semantic_start muss direkt auf den Symbol-Subraum folgen.")
        if self.context_start != self.semantic_start + self.semantic_size:
            raise ValueError("context_start muss direkt auf den Semantik-Subraum folgen.")
        if self.context_start + self.context_size != self.total_bits:
            raise ValueError("Die drei Subräume müssen zusammen exakt total_bits abdecken.")
        if self.ngram_min > self.ngram_max:
            raise ValueError("ngram_min darf nicht größer als ngram_max sein.")
        if self.gap_ratio_secured_max >= self.gap_ratio_probable_max:
            raise ValueError("gap_ratio_secured_max muss kleiner als gap_ratio_probable_max sein.")
        return self

    @classmethod
    def from_preset(cls, preset_name: str, **overrides: Any) -> SynapseConfig:
        preset_overrides: dict[str, Any] = {}
        config_overrides: dict[str, Any] = {}
        preset_fields = set(MemoryPresetConfig.model_fields.keys())
        for k, v in overrides.items():
            if k in preset_fields:
                preset_overrides[k] = v
            else:
                config_overrides[k] = v
        preset_cfg = MemoryPresetConfig.from_preset(preset_name, **preset_overrides)
        return cls(
            preset=preset_cfg,
            idle_sleep_seconds=config_overrides.pop("idle_sleep_seconds", preset_cfg.sleep_idle_seconds),
            soft_delete_grace_hours=config_overrides.pop(
                "soft_delete_grace_hours", preset_cfg.soft_delete_grace_hours
            ),
            recency_half_life_hours=config_overrides.pop(
                "recency_half_life_hours", preset_cfg.recency_half_life_hours
            ),
            default_output_format=config_overrides.pop(
                "default_output_format", preset_cfg.output_format
            ),
            **config_overrides,
        )

    @property
    def sdr_byte_length(self) -> int:
        return self.total_bits // 8
