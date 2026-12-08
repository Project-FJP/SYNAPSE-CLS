from __future__ import annotations

import datetime as dt
import json
import os
import re
import sqlite3
import unicodedata
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from synapse_cls.config import SynapseConfig
from synapse_cls.core.temporal_models import (
    CANONICAL_PREDICATES,
    TemporalSemanticTriple,
    is_functional_predicate,
    utc_now_iso,
)

SLEEP_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["episodes", "hypotheses"],
    "properties": {
        "episodes": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["episode_id", "triples"],
                "properties": {
                    "episode_id": {"type": "string"},
                    "triples": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["subject", "predicate", "object"],
                            "properties": {
                                "subject": {"type": "string"},
                                "predicate": {"type": "string"},
                                "object": {"type": "string"},
                                "functional": {"type": "boolean"},
                                "negated": {"type": "boolean"},
                            },
                        },
                    },
                },
            },
        },
        "hypotheses": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["subject", "predicate", "object", "supporting_episode_ids"],
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                    "supporting_episode_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "confidence": {"type": "number"},
                },
            },
        },
    },
}

_GROUND_TOKEN_RE = re.compile(r"[\w.\-]+", re.UNICODE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_GROUND_STOPWORDS: frozenset[str] = frozenset(
    {"der", "die", "das", "ein", "eine", "the", "a", "an", "of", "in", "im", "on", "at"}
)


class SleepCircuitBreakerTripped(Exception):
    """Ausgelöst, wenn Phase 4 die zulässige Fehlerrate um > max_error_increase erhöht."""

    def __init__(self, reason: str, baseline_error: float, post_error: float) -> None:
        super().__init__(reason)
        self.reason = reason
        self.baseline_error = baseline_error
        self.post_error = post_error


class SleepEpisodeInput(BaseModel):
    """Eingabeeinheit einer Episode für die System-2-Schlaf-Pipeline."""

    model_config = ConfigDict(frozen=True)

    episode_id: str
    raw_text: str
    trust_tier: float = Field(ge=0.0, le=1.0)
    trust_bucket: str = "VERIFIED_AGENT"
    version: int = Field(default=1, ge=1)
    status: str = "ACTIVE"
    created_at_iso: str = Field(default_factory=utc_now_iso)
    tags: tuple[str, ...] = Field(default_factory=tuple)


class SleepCycleResult(BaseModel):
    """Strukturiertes Ergebnis eines 4-Phasen-Schlafzyklus."""

    model_config = ConfigDict(frozen=True)

    cycle_id: str
    processed_episodes: int = 0
    skipped_quarantined: int = 0
    skipped_version_conflict: int = 0
    extracted_triples: int = 0
    superseded_triples: int = 0
    rejected_ungrounded: int = 0
    rejected_predicate: int = 0
    rejected_foreign_episode: int = 0
    hypotheses_created: int = 0
    hypotheses_rejected: int = 0
    soft_deleted_triples: int = 0
    rolled_back: bool = False
    rollback_reason: str | None = None
    baseline_error_rate: float = 0.0
    post_error_rate: float = 0.0


@runtime_checkable
class SleepLLMClient(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def prompt_version(self) -> str: ...

    def extract_batch(
        self,
        episodes: Sequence[SleepEpisodeInput],
        schema: dict[str, Any] = SLEEP_OUTPUT_SCHEMA,
    ) -> dict[str, Any]: ...


def _strip_json_fences(raw_text: str) -> str:
    cleaned = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class OllamaSleepClient:
    """Lokaler System-2-Adapter gegen Ollama `/api/chat` mit JSON-Schema-Zwang."""

    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 30.0,
        prompt_version: str = "v4.0",
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = float(timeout_seconds)
        self._prompt_version = prompt_version

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def prompt_version(self) -> str:
        return self._prompt_version

    def extract_batch(
        self,
        episodes: Sequence[SleepEpisodeInput],
        schema: dict[str, Any] = SLEEP_OUTPUT_SCHEMA,
    ) -> dict[str, Any]:
        payload_eps = [
            {"episode_id": ep.episode_id, "text": ep.raw_text, "created_at": ep.created_at_iso}
            for ep in episodes
        ]
        prompt = (
            "Extrahiere ausschließlich belegte Fakten-Tripel mit kanonischen Prädikaten "
            f"({', '.join(sorted(CANONICAL_PREDICATES))}) und Hypothesen mit >= 3 unabhängigen Episoden.\n"
            f"Episoden: {json.dumps(payload_eps, ensure_ascii=False)}"
        )
        body = json.dumps(
            {
                "model": self._model,
                "messages": [{"role": "user", "content": prompt}],
                "format": schema,
                "stream": False,
                "options": {"temperature": 0},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        content = raw.get("message", {}).get("content", "{}")
        return json.loads(_strip_json_fences(str(content)))


class ClaudeHaikuSleepClient:
    """Anthropic Messages-API-Adapter für System-2-Schlaf-Konsolidierung."""

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com/v1/messages",
        timeout_seconds: float = 30.0,
        prompt_version: str = "v4.0",
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self._base_url = base_url
        self._timeout = float(timeout_seconds)
        self._prompt_version = prompt_version

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def prompt_version(self) -> str:
        return self._prompt_version

    def extract_batch(
        self,
        episodes: Sequence[SleepEpisodeInput],
        schema: dict[str, Any] = SLEEP_OUTPUT_SCHEMA,
    ) -> dict[str, Any]:
        if not self._api_key:
            raise RuntimeError("ANTHROPIC_API_KEY ist nicht gesetzt.")
        payload_eps = [
            {"episode_id": ep.episode_id, "text": ep.raw_text, "created_at": ep.created_at_iso}
            for ep in episodes
        ]
        user_msg = (
            "Antworte strikt als gültiges JSON gemäß Schema ohne Markdown-Erklärung.\n"
            f"Erlaubte Prädikate: {sorted(CANONICAL_PREDICATES)}\n"
            f"Schema: {json.dumps(schema)}\n"
            f"Episoden: {json.dumps(payload_eps, ensure_ascii=False)}"
        )
        body = json.dumps(
            {
                "model": self._model,
                "max_tokens": 2048,
                "temperature": 0,
                "messages": [{"role": "user", "content": user_msg}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self._base_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        blocks = raw.get("content", [])
        text_content = "".join(
            str(b.get("text", "")) for b in blocks if isinstance(b, dict)
        )
        return json.loads(_strip_json_fences(text_content))


class SafeMultiPhaseSleepPipeline:
    """4-Phasen-Schlaf-Pipeline (NREM, Bi-Temporale Triage, REM-Hypothesen, Guarded Soft-Delete)."""

    def __init__(
        self,
        llm_client: SleepLLMClient,
        config: SynapseConfig | None = None,
        min_rem_support: int = 3,
    ) -> None:
        self.llm = llm_client
        self.config = config or SynapseConfig()
        self.min_rem_support = max(2, int(min_rem_support))

    @staticmethod
    def _is_grounded(term: str, raw_text: str) -> bool:
        """Prüft strikt gegen Prompt-Injection, ob Subjekt/Objekt im Rohtext belegt sind."""
        if not term or not raw_text:
            return False
        norm_term = unicodedata.normalize("NFKC", term).strip().casefold()
        norm_text = unicodedata.normalize("NFKC", raw_text).casefold()
        if not norm_term:
            return False
        if norm_term in norm_text:
            return True

        term_tokens = [
            tok
            for tok in _GROUND_TOKEN_RE.findall(norm_term)
            if tok not in _GROUND_STOPWORDS
        ]
        if not term_tokens:
            return False
        text_tokens = set(_GROUND_TOKEN_RE.findall(norm_text))
        return all(
            (tok in text_tokens or tok in norm_text)
            for tok in term_tokens
        )

    @staticmethod
    def _canonical_json(data: Any) -> str:
        return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    def run_cycle(
        self,
        conn: sqlite3.Connection,
        episodes: Sequence[SleepEpisodeInput],
        *,
        now_iso: str | None = None,
        check_version_fn: Callable[[sqlite3.Connection, str, int], bool] | None = None,
        measure_error_fn: Callable[[sqlite3.Connection], float] | None = None,
        savepoint_prefix: str = "sleep_pipeline",
    ) -> SleepCycleResult:
        eff_now_iso = now_iso or utc_now_iso()
        cycle_id = f"slp_{uuid.uuid4().hex[:12]}"
        provenance = f"sleep:{self.llm.model_name}@{self.llm.prompt_version}:{cycle_id}"

        def _default_check_version(c: sqlite3.Connection, ep_id: str, expected_v: int) -> bool:
            row = c.execute(
                "SELECT version, status FROM episodic_traces WHERE episode_id = ?",
                (ep_id,),
            ).fetchone()
            if row is None:
                return False
            return str(row["status"]) == "ACTIVE" and int(row["version"]) == int(expected_v)

        version_checker = check_version_fn or _default_check_version

        skipped_quarantined = 0
        skipped_version_conflict = 0
        eligible: list[SleepEpisodeInput] = []
        ep_by_id: dict[str, SleepEpisodeInput] = {}

        # Filterphase: Quarantäne & Optimistic Locking prüfen
        for ep in episodes:
            if ep.status.strip().upper() in ("QUARANTINED", "CORRUPTED"):
                skipped_quarantined += 1
                continue
            if not version_checker(conn, ep.episode_id, ep.version):
                skipped_version_conflict += 1
                continue
            eligible.append(ep)
            ep_by_id[ep.episode_id] = ep

        if not eligible:
            return SleepCycleResult(
                cycle_id=cycle_id,
                skipped_quarantined=skipped_quarantined,
                skipped_version_conflict=skipped_version_conflict,
            )

        baseline_error = measure_error_fn(conn) if measure_error_fn is not None else 0.0
        llm_out = self.llm.extract_batch(eligible, SLEEP_OUTPUT_SCHEMA)
        raw_ep_items = llm_out.get("episodes", []) if isinstance(llm_out, dict) else []
        raw_hypotheses = llm_out.get("hypotheses", []) if isinstance(llm_out, dict) else []

        extracted_triples = 0
        superseded_triples = 0
        rejected_ungrounded = 0
        rejected_predicate = 0
        rejected_foreign_episode = 0
        hypotheses_created = 0
        hypotheses_rejected = 0
        soft_deleted_triples = 0
        processed_episodes = 0

        sp_name = f"{savepoint_prefix}_{uuid.uuid4().hex[:8]}"
        conn.execute(f"SAVEPOINT {sp_name}")
        try:
            # Phase 1 & Phase 2: NREM Nach-Extraktion & Bi-Temporales Auto-Supersede
            for ep_item in raw_ep_items:
                if not isinstance(ep_item, dict):
                    continue
                ep_id = str(ep_item.get("episode_id", ""))
                ep_obj = ep_by_id.get(ep_id)
                if ep_obj is None:
                    rejected_foreign_episode += 1
                    continue

                # Live Optimistic-Locking-Check kurz vor dem DB-Write
                if not version_checker(conn, ep_id, ep_obj.version):
                    skipped_version_conflict += 1
                    continue

                processed_episodes += 1
                raw_triples = ep_item.get("triples", [])
                if not isinstance(raw_triples, list):
                    continue

                for raw_t in raw_triples:
                    if not isinstance(raw_t, dict):
                        continue
                    subj = str(raw_t.get("subject", "")).strip()
                    pred = str(raw_t.get("predicate", "")).strip().lower()
                    obj = str(raw_t.get("object", raw_t.get("obj", ""))).strip()
                    if not subj or not pred or not obj:
                        continue
                    if pred not in CANONICAL_PREDICATES:
                        rejected_predicate += 1
                        continue
                    if not (
                        self._is_grounded(subj, ep_obj.raw_text)
                        and self._is_grounded(obj, ep_obj.raw_text)
                    ):
                        rejected_ungrounded += 1
                        continue

                    is_neg = bool(raw_t.get("negated", False)) or pred == "no_longer_uses"
                    is_func = (
                        bool(raw_t.get("functional"))
                        if "functional" in raw_t
                        else is_functional_predicate(pred)
                    )
                    tt = TemporalSemanticTriple(
                        subject=subj,
                        predicate=pred,
                        obj=obj,
                        tags=ep_obj.tags,
                        functional=is_func,
                        negated=is_neg,
                        created_at_iso=eff_now_iso,
                        last_verified_iso=eff_now_iso,
                        valid_from_iso=ep_obj.created_at_iso or eff_now_iso,
                        trust_tier=float(ep_obj.trust_tier),  # Strikte Vererbung von Quellepisode!
                        provenance=provenance,
                        source_trace_id=ep_id,
                        status="active",
                    )

                    # Duplikat innerhalb derselben Quellepisode idempotent aktualisieren
                    dup_row = conn.execute(
                        """
                        SELECT triple_id FROM temporal_triples
                        WHERE source_episode_id = ?
                          AND LOWER(subject) = LOWER(?)
                          AND LOWER(predicate) = LOWER(?)
                          AND LOWER(object) = LOWER(?)
                          AND status = 'active'
                        """,
                        (ep_id, tt.subject, tt.predicate, tt.obj),
                    ).fetchone()
                    if dup_row is not None:
                        conn.execute(
                            "UPDATE temporal_triples SET last_verified_iso = ?, provenance = ? WHERE triple_id = ?",
                            (eff_now_iso, provenance, str(dup_row["triple_id"])),
                        )
                        continue

                    conn.execute(
                        """
                        INSERT INTO temporal_triples (
                            triple_id, subject, predicate, object, tags_json,
                            functional, negated, created_at_iso, last_verified_iso,
                            valid_from_iso, valid_to_iso, expires_at_iso, soft_deleted_at_iso,
                            trust_tier, provenance, source_episode_id, superseded_by_id, status
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, NULL, 'active')
                        """,
                        (
                            tt.triple_id,
                            tt.subject,
                            tt.predicate,
                            tt.obj,
                            self._canonical_json(list(tt.tags)),
                            1 if tt.functional else 0,
                            1 if tt.negated else 0,
                            tt.created_at_iso,
                            tt.last_verified_iso,
                            tt.valid_from_iso,
                            float(tt.trust_tier),
                            tt.provenance,
                            ep_id,
                        ),
                    )
                    extracted_triples += 1

                    # Phase 2: Deterministisches Auto-Supersede (nur functional=True, not negated, trust >= old, valid_from >= old)
                    if (
                        self.config.preset.auto_supersede_functional
                        and tt.functional
                        and not tt.negated
                    ):
                        old_rows = conn.execute(
                            """
                            SELECT triple_id, trust_tier, valid_from_iso
                            FROM temporal_triples
                            WHERE status = 'active'
                              AND soft_deleted_at_iso IS NULL
                              AND triple_id != ?
                              AND LOWER(subject) = LOWER(?)
                              AND LOWER(predicate) = LOWER(?)
                              AND LOWER(object) != LOWER(?)
                            """,
                            (tt.triple_id, tt.subject, tt.predicate, tt.obj),
                        ).fetchall()
                        for old_r in old_rows:
                            if float(tt.trust_tier) + 1e-9 < float(old_r["trust_tier"]):
                                continue
                            if tt.valid_from_iso < str(old_r["valid_from_iso"]):
                                continue
                            soft_del = (
                                None if self.config.preset.keep_invalidated_history else eff_now_iso
                            )
                            conn.execute(
                                """
                                UPDATE temporal_triples
                                SET status = 'superseded',
                                    valid_to_iso = ?,
                                    soft_deleted_at_iso = COALESCE(soft_deleted_at_iso, ?),
                                    superseded_by_id = ?
                                WHERE triple_id = ?
                                """,
                                (eff_now_iso, soft_del, tt.triple_id, str(old_r["triple_id"])),
                            )
                            superseded_triples += 1
                            if soft_del is not None:
                                soft_deleted_triples += 1

            # Phase 3: REM Hypothesenbildung (>= 3 unabhängige Episoden + Whitelist-Prädikat)
            for raw_hyp in raw_hypotheses:
                if not isinstance(raw_hyp, dict):
                    continue
                subj = str(raw_hyp.get("subject", "")).strip()
                pred = str(raw_hyp.get("predicate", "")).strip().lower()
                obj = str(raw_hyp.get("object", raw_hyp.get("obj", ""))).strip()
                sup_raw = raw_hyp.get("supporting_episode_ids", [])
                if not subj or not pred or not obj or not isinstance(sup_raw, list):
                    hypotheses_rejected += 1
                    continue
                if pred not in CANONICAL_PREDICATES:
                    rejected_predicate += 1
                    hypotheses_rejected += 1
                    continue

                unique_sup: list[str] = []
                seen_sup: set[str] = set()
                sup_trusts: list[float] = []
                for sid in sup_raw:
                    s_id = str(sid)
                    if s_id in seen_sup:
                        continue
                    seen_sup.add(s_id)
                    if s_id in ep_by_id:
                        unique_sup.append(s_id)
                        sup_trusts.append(ep_by_id[s_id].trust_tier)
                    else:
                        db_ep = conn.execute(
                            "SELECT status, trust_bucket FROM episodic_traces WHERE episode_id = ?",
                            (s_id,),
                        ).fetchone()
                        if db_ep is not None and str(db_ep["status"]) == "ACTIVE":
                            unique_sup.append(s_id)
                            tb_str = str(db_ep["trust_bucket"])
                            tier_map = {
                                "UNVERIFIED_CHAT": 0.40,
                                "VERIFIED_AGENT": 0.75,
                                "SYSTEM_UI": 0.85,
                                "TRUSTED_INTERNAL": 1.00,
                            }
                            sup_trusts.append(tier_map.get(tb_str, 0.5))

                if len(unique_sup) < self.min_rem_support:
                    hypotheses_rejected += 1
                    continue

                hyp_tid = f"hyp_{uuid.uuid4().hex[:14]}"
                min_trust = min(sup_trusts) if sup_trusts else 0.5
                hyp_prov = f"sleep-rem:{self.llm.model_name}@{self.llm.prompt_version}:{cycle_id}"
                conn.execute(
                    """
                    INSERT INTO temporal_triples (
                        triple_id, subject, predicate, object, tags_json,
                        functional, negated, created_at_iso, last_verified_iso,
                        valid_from_iso, valid_to_iso, expires_at_iso, soft_deleted_at_iso,
                        trust_tier, provenance, source_episode_id, superseded_by_id, status
                    ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, NULL, 'hypothesis')
                    """,
                    (
                        hyp_tid,
                        subj,
                        pred,
                        obj,
                        self._canonical_json(unique_sup),
                        1 if is_functional_predicate(pred) else 0,
                        eff_now_iso,
                        eff_now_iso,
                        eff_now_iso,
                        float(min_trust),
                        hyp_prov,
                        unique_sup[0],
                    ),
                )
                hypotheses_created += 1

            # Phase 4: Guarded Soft-Delete (sofern History deaktiviert) & 4-%-Schutzschalter
            if not self.config.preset.keep_invalidated_history:
                cur = conn.execute(
                    """
                    UPDATE temporal_triples
                    SET soft_deleted_at_iso = COALESCE(soft_deleted_at_iso, ?)
                    WHERE status = 'superseded' AND soft_deleted_at_iso IS NULL
                    """,
                    (eff_now_iso,),
                )
                soft_deleted_triples += max(0, int(cur.rowcount))

            post_error = (
                measure_error_fn(conn) if measure_error_fn is not None else baseline_error
            )
            error_delta = post_error - baseline_error
            if error_delta > self.config.pruning_max_error_increase:
                raise SleepCircuitBreakerTripped(
                    f"SLEEP_ERROR_DELTA_{error_delta:.4f}_EXCEEDS_{self.config.pruning_max_error_increase:.4f}",
                    baseline_error=baseline_error,
                    post_error=post_error,
                )
        except SleepCircuitBreakerTripped as tripped:
            conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
            conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            return SleepCycleResult(
                cycle_id=cycle_id,
                processed_episodes=processed_episodes,
                skipped_quarantined=skipped_quarantined,
                skipped_version_conflict=skipped_version_conflict,
                rejected_ungrounded=rejected_ungrounded,
                rejected_predicate=rejected_predicate,
                rejected_foreign_episode=rejected_foreign_episode,
                hypotheses_rejected=hypotheses_rejected,
                rolled_back=True,
                rollback_reason=tripped.reason,
                baseline_error_rate=round(tripped.baseline_error, 6),
                post_error_rate=round(tripped.post_error, 6),
            )
        except BaseException:
            conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
            conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            raise
        else:
            conn.execute(f"RELEASE SAVEPOINT {sp_name}")

        return SleepCycleResult(
            cycle_id=cycle_id,
            processed_episodes=processed_episodes,
            skipped_quarantined=skipped_quarantined,
            skipped_version_conflict=skipped_version_conflict,
            extracted_triples=extracted_triples,
            superseded_triples=superseded_triples,
            rejected_ungrounded=rejected_ungrounded,
            rejected_predicate=rejected_predicate,
            rejected_foreign_episode=rejected_foreign_episode,
            hypotheses_created=hypotheses_created,
            hypotheses_rejected=hypotheses_rejected,
            soft_deleted_triples=soft_deleted_triples,
            rolled_back=False,
            baseline_error_rate=round(baseline_error, 6),
            post_error_rate=round(post_error, 6),
        )
