from __future__ import annotations

import argparse
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import copy
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any
import urllib.request
import webbrowser

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from semantic_flyhash import SemanticSDREncoder
from sqlite_store import SQLiteMemoryStore
from synapse_cls import (
    SDR,
    AmygdalaSalienceEvaluator,
    BasalGangliaProceduralMemory,
    ConfidenceLevel,
    HippocampalMemorySystem,
    NeocorticalSemanticMemory,
    NeuromodulatoryController,
    RawSensoryFrame,
    SemanticTriple,
    SensoryGatingAndEncoder,
    SourceTrustTier,
    SpatioTemporalContextManager,
    SymbolCodebook,
    WorkingMemoryBuffer,
    consolidate_and_replay,
    encode_episode,
    encode_natural_query,
    execute_pruning_cycle,
    retrieve_and_reconstruct,
    update_plasticity,
)

# ---------------------------------------------------------------------------
# Konfiguration über Umgebungsvariablen (keine hartkodierten API-Keys)
# ---------------------------------------------------------------------------
_DEFAULT_DIR = Path.home() / ".synapse-cls"
DEFAULT_STATE_PATH = Path(
    os.environ.get(
        "SYNAPSE_DB_PATH",
        os.environ.get("SYNAPSE_STATE_PATH", str(_DEFAULT_DIR / "synapse_state.db")),
    )
).resolve()
IDLE_SLEEP_THRESHOLD_MS = int(os.environ.get("SYNAPSE_IDLE_SLEEP_MS", str(5 * 60 * 1000)))
IDLE_SLEEP_CHECK_SEC = float(os.environ.get("SYNAPSE_IDLE_CHECK_SEC", "60.0"))
EXTRACTOR_MODEL_GEMINI = os.environ.get("SYNAPSE_GEMINI_MODEL", "gemini-2.5-flash")
EXTRACTOR_MODEL_OPENAI = os.environ.get("SYNAPSE_OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")


# ---------------------------------------------------------------------------
# OpenAPI- & MCP-kompatible Pydantic-Modelle (Objekt-Arrays statt Tuples)
# ---------------------------------------------------------------------------
class FactTripleInput(BaseModel):
    subject: str = Field(..., min_length=1, description="Subjekt-Symbol, z. B. 'car'")
    predicate: str = Field(..., min_length=1, description="Relation, z. B. 'parked_today_at'")
    object: str = Field(..., min_length=1, description="Objekt-Symbol, z. B. 'spot:lot_14'")


class CuePairInput(BaseModel):
    role: str = Field(..., min_length=1, description="Rolle, z. B. 'subject', 'time', 'place_anchor'")
    value: str = Field(..., min_length=1, description="Cue-Wert, z. B. 'car' oder 'today'")


class RememberRequest(BaseModel):
    facts: list[FactTripleInput | list[str]]
    tags: list[str] = Field(default_factory=list)
    time_label: str = "today"
    place_label: str = "default_env"
    reward: float = 0.0
    trusted_internal: bool = True
    protection_flag: bool = False


class ExtractTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Unstrukturierter Freitext zur Triple-Extraktion")
    time_label: str = "today"
    place_label: str = "default_env"
    default_tags: list[str] = Field(default_factory=list)
    prefer_llm: bool = True


class RememberTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Freitext, der extrahiert und gespeichert wird")
    tags: list[str] = Field(default_factory=list)
    time_label: str = "today"
    place_label: str = "default_env"
    reward: float = 0.0
    trusted_internal: bool = False
    protection_flag: bool = False
    prefer_llm: bool = True


class RecallRequest(BaseModel):
    cues: list[CuePairInput | list[str]]
    time_label: str = "today"
    place_label: str = "default_env"
    top_k: int = Field(default=5, ge=1, le=50)


class RecallTextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Freitext-Anfrage für FlyHash + Symbol-Recall")
    cues: list[CuePairInput | list[str]] = Field(default_factory=list)
    time_label: str = ""
    place_label: str = ""
    top_k: int = Field(default=5, ge=1, le=50)


class SleepCycleRequest(BaseModel):
    replay_steps: int = Field(default=8, ge=1, le=100)


class ForgetTagRequest(BaseModel):
    tag: str = Field(..., min_length=1)


class PruneRequest(BaseModel):
    unlearn_tag: str | None = None
    max_age_ms: int | None = Field(default=None, ge=0)


class AgentUpdateRequest(BaseModel):
    agent_id: str = Field(..., min_length=1)
    name: str | None = None
    model_label: str | None = None
    source_trust_tier: float | None = Field(default=None, ge=0.0, le=1.0)
    quarantined: bool | None = None


class ReconsolidateRequest(BaseModel):
    trace_id: str = Field(..., min_length=1)
    new_facts: list[FactTripleInput | list[str]]
    reward: float = 0.5
    trusted_internal: bool = True


class PolicySelectRequest(BaseModel):
    context_cues: list[CuePairInput | list[str]] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    goal: str = ""


# ---------------------------------------------------------------------------
# Normalisierung, Konfidenz-Gating & Signatur-Adapter für synapse_cls v2.1
# ---------------------------------------------------------------------------
def _to_snake(token: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9äöüÄÖÜß:._-]+", "_", token.strip().lower())
    return cleaned.strip("_") or "unknown"


def normalize_triples(
    facts: list[FactTripleInput | tuple[str, str, str] | list[str] | dict[str, Any]]
) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    for item in facts:
        if isinstance(item, FactTripleInput):
            s, p, o = item.subject.strip(), item.predicate.strip(), item.object.strip()
        elif isinstance(item, dict):
            s = str(item.get("subject", "")).strip()
            p = str(item.get("predicate", "")).strip()
            o = str(item.get("object", "")).strip()
        elif isinstance(item, (list, tuple)) and len(item) == 3:
            s, p, o = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
        else:
            raise ValueError(f"Ungültiges Triple-Format: {item!r}")
        if not s or not p or not o:
            raise ValueError("subject, predicate und object dürfen nicht leer sein.")
        out.append((s, p, o))
    return out


def normalize_cues(
    cues: list[CuePairInput | tuple[str, str] | list[str] | dict[str, Any]]
) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in cues:
        if isinstance(item, CuePairInput):
            role, val = item.role.strip(), item.value.strip()
        elif isinstance(item, dict):
            role = str(item.get("role", "")).strip()
            val = str(item.get("value", "")).strip()
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            role, val = str(item[0]).strip(), str(item[1]).strip()
        else:
            raise ValueError(f"Ungültiges Cue-Format: {item!r}")
        if not role or not val:
            raise ValueError("role und value dürfen nicht leer sein.")
        out.append((role, val))
    return out


def compute_wm_confidence(trusted_internal: bool, conflict_links: list[str]) -> ConfidenceLevel:
    if not trusted_internal or len(conflict_links) > 0:
        return ConfidenceLevel.RECONSTRUCTED_UNCERTAIN
    return ConfidenceLevel.PROBABLE


# ---------------------------------------------------------------------------
# LLM-to-Triple-Extraktor (Gemini / OpenAI-kompatibel / Heuristik-Fallback)
# ---------------------------------------------------------------------------
class LLMToTripleExtractor:
    """Wandelt unstrukturierten Freitext in kanonische (S, P, O)-Tripel für RememberRequest um."""

    SYSTEM_PROMPT = (
        "Du bist ein präziser Wissens-Extraktor für das neuronale Gedächtnissystem SYNAPSE-CLS. "
        "Zerlege den Eingabetext ausschließlich in atomare Fakten-Tripel (subject, predicate, object) "
        "in stabiler lowercase_snake_case-Notation (Doppelpunkt-Präfixe wie 'spot:lot_14' oder 'port:9443' sind erlaubt). "
        "Erfinde keine Fakten. Antworte ausschließlich mit validem JSON gemäß Schema: "
        '{"triples": [{"subject": "...", "predicate": "...", "object": "..."}], '
        '"tags": ["..."], "time_label": "...", "place_label": "...", "estimated_salience": 0.0-1.0}.'
    )

    def extract(
        self,
        text: str,
        *,
        time_label: str = "today",
        place_label: str = "default_env",
        default_tags: list[str] | None = None,
        prefer_llm: bool = True,
    ) -> dict[str, Any]:
        tags = list(default_tags or [])
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

        raw_payload: dict[str, Any] | None = None
        extractor_used = "heuristic_fallback"
        extractor_error: str | None = None

        if prefer_llm and gemini_key:
            try:
                raw_payload = self._call_gemini(text, gemini_key)
                extractor_used = f"gemini:{EXTRACTOR_MODEL_GEMINI}"
            except Exception as exc:
                extractor_error = f"Gemini-Extraktion fehlgeschlagen: {exc}"

        if raw_payload is None and prefer_llm and openai_key:
            try:
                raw_payload = self._call_openai(text, openai_key)
                extractor_used = f"openai:{EXTRACTOR_MODEL_OPENAI}"
            except Exception as exc:
                extractor_error = f"OpenAI-Extraktion fehlgeschlagen: {exc}"

        if raw_payload is None:
            raw_payload = self._heuristic_extract(text)

        triples: list[FactTripleInput] = []
        for item in raw_payload.get("triples", []):
            if not isinstance(item, dict):
                continue
            s = _to_snake(str(item.get("subject", "")))
            p = _to_snake(str(item.get("predicate", "")))
            o = _to_snake(str(item.get("object", "")))
            if s != "unknown" and p != "unknown" and o != "unknown":
                triples.append(FactTripleInput(subject=s, predicate=p, object=o))

        merged_tags = sorted(
            {
                *(_to_snake(t) for t in tags if t.strip()),
                *(_to_snake(str(t)) for t in raw_payload.get("tags", []) if str(t).strip()),
            }
        )
        resolved_time = _to_snake(str(raw_payload.get("time_label") or time_label))
        resolved_place = _to_snake(str(raw_payload.get("place_label") or place_label))
        salience = max(0.0, min(1.0, float(raw_payload.get("estimated_salience", 0.5))))

        return {
            "extractor": extractor_used,
            "fallback_reason": extractor_error,
            "triples": [t.model_dump() for t in triples],
            "tags": merged_tags,
            "time_label": resolved_time if time_label == "today" else _to_snake(time_label),
            "place_label": resolved_place if place_label == "default_env" else _to_snake(place_label),
            "estimated_salience": salience,
        }

    def _call_gemini(self, text: str, api_key: str) -> dict[str, Any]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{EXTRACTOR_MODEL_GEMINI}:generateContent?key={api_key}"
        )
        body = {
            "systemInstruction": {"parts": [{"text": self.SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        candidate_text = data["candidates"][0]["content"]["parts"][0]["text"]
        return json.loads(candidate_text)

    def _call_openai(self, text: str, api_key: str) -> dict[str, Any]:
        url = f"{OPENAI_BASE_URL}/chat/completions"
        body = {
            "model": EXTRACTOR_MODEL_OPENAI,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return json.loads(content)

    def _heuristic_extract(self, text: str) -> dict[str, Any]:
        triples: list[dict[str, str]] = []
        for raw_sent in re.split(r"[.!?\n;]+", text):
            sent = raw_sent.strip()
            if not sent:
                continue
            m = re.match(
                r"^(?:der|die|das|the|a|an)?\s*([\w\säöüÄÖÜß-]+?)\s+"
                r"(ist|sind|is|are|hat|has|steht|parkt|läuft|runs\s+on|runs_on|located_at|uses|nutzt)\s+(.+)$",
                sent,
                re.IGNORECASE,
            )
            if m:
                triples.append(
                    {
                        "subject": _to_snake(m.group(1)),
                        "predicate": _to_snake(m.group(2)),
                        "object": _to_snake(m.group(3)),
                    }
                )
            else:
                words = [_to_snake(w) for w in sent.split() if _to_snake(w) != "unknown"]
                if len(words) >= 3:
                    triples.append({"subject": words[0], "predicate": words[1], "object": "_".join(words[2:])})
        return {
            "triples": triples,
            "tags": ["unstructured_text"],
            "time_label": "today",
            "place_label": "default_env",
            "estimated_salience": 0.65 if triples else 0.1,
        }


# ---------------------------------------------------------------------------
# Thread-sichere, atomar persistierte Runtime für SYNAPSE-CLS v3.0
# ---------------------------------------------------------------------------
def _default_agents() -> list[dict[str, Any]]:
    return [
        {
            "id": "claude",
            "name": "Claude",
            "model_label": "Sonnet 3.7 · MCP",
            "icon_key": "bot",
            "source_trust_tier": 0.85,
            "permissions": "READ + WRITE",
            "wm_quota_used": 4,
            "wm_quota_max": 16,
            "quarantined": False,
            "online": True,
        },
        {
            "id": "chatgpt",
            "name": "ChatGPT",
            "model_label": "GPT-4o · MCP",
            "icon_key": "brain",
            "source_trust_tier": 0.78,
            "permissions": "READ + WRITE",
            "wm_quota_used": 3,
            "wm_quota_max": 16,
            "quarantined": False,
            "online": True,
        },
        {
            "id": "gemini",
            "name": "Gemini",
            "model_label": "2.5 Pro · MCP",
            "icon_key": "sparkles",
            "source_trust_tier": 0.88,
            "permissions": "READ + WRITE",
            "wm_quota_used": 2,
            "wm_quota_max": 16,
            "quarantined": False,
            "online": True,
        },
        {
            "id": "local_llama",
            "name": "Local Llama Agent",
            "model_label": "Llama-3.3-70B",
            "icon_key": "terminal",
            "source_trust_tier": 0.70,
            "permissions": "READ ONLY",
            "wm_quota_used": 0,
            "wm_quota_max": 16,
            "quarantined": True,
            "online": False,
        },
    ]


class SynapseRuntime:
    SCHEMA_VERSION = "3.0"

    def __init__(self, state_path: Path | None = None, db_path: Path | None = None) -> None:
        raw_path = Path(state_path) if state_path is not None else Path(DEFAULT_STATE_PATH)
        if db_path is not None:
            self.db_path = Path(db_path)
            self.legacy_pickle_path = raw_path if raw_path.suffix == ".pkl" else self.db_path.with_suffix(".pkl")
        elif raw_path.suffix == ".pkl":
            self.db_path = raw_path.with_suffix(".db")
            self.legacy_pickle_path = raw_path
        else:
            self.db_path = raw_path
            self.legacy_pickle_path = raw_path.with_suffix(".pkl")
        self.state_path = self.db_path

        self.lock = threading.RLock()
        self.extractor = LLMToTripleExtractor()
        self.semantic_encoder = SemanticSDREncoder()
        self.store = SQLiteMemoryStore(self.db_path)
        self.last_activity_ms = int(time.time() * 1000)

        if self.store.has_data():
            self._load()
        elif self.legacy_pickle_path.exists() and self.store.migrate_from_pickle(self.legacy_pickle_path):
            self._load()
        else:
            self._init_fresh_modules()
            self.store.save_agents_tx(self.agents)
            self.store.save_codebook_entries(self.codebook)

    def _init_fresh_modules(self) -> None:
        self.codebook = SymbolCodebook(bits_per_symbol=8)
        self.hms = HippocampalMemorySystem()
        self.nsm = NeocorticalSemanticMemory()
        self.bgpm = BasalGangliaProceduralMemory()
        self.wm = WorkingMemoryBuffer()
        self.ctx_mgr = SpatioTemporalContextManager()
        self.sensory = SensoryGatingAndEncoder()
        self.amygdala = AmygdalaSalienceEvaluator()
        self.neuromod = NeuromodulatoryController()
        self.trace_triples: dict[str, list[tuple[str, str, str]]] = {}
        self.trace_texts: dict[str, str] = {}
        self.agents: list[dict[str, Any]] = _default_agents()

    def _load(self) -> None:
        state = self.store.load_runtime_state()
        self.codebook = state["codebook"]
        self.hms = state["hms"]
        self.nsm = state["nsm"]
        self.bgpm = state["bgpm"]
        self.wm = state["wm"]
        self.ctx_mgr = state["ctx_mgr"]
        self.sensory = SensoryGatingAndEncoder()
        self.amygdala = AmygdalaSalienceEvaluator()
        self.neuromod = NeuromodulatoryController()
        self.trace_triples = state["trace_triples"]
        self.trace_texts = state["trace_texts"]
        self.agents = state["agents"] or _default_agents()
        if not state["agents"]:
            self.store.save_agents_tx(self.agents)

    def _touch_activity(self) -> None:
        self.last_activity_ms = int(time.time() * 1000)

    def has_pending_unconsolidated(self) -> bool:
        with self.lock:
            return any(not entry.consolidated for entry in self.hms.index_entries.values())

    def audit_events(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.lock:
            return self.store.recent_audit_events(limit=limit)

    def close(self) -> None:
        with self.lock:
            self.store.close()

    def _build_triples(self, facts: list[tuple[str, str, str]], trace_id: str | None = None) -> list[SemanticTriple]:
        return [
            SemanticTriple(subject=s, predicate=p, object=o, source_trace_id=trace_id, confidence=1.0)
            for s, p, o in facts
        ]

    def remember(
        self,
        req: RememberRequest,
        *,
        semantic_sdr: SDR | None = None,
        raw_text: str | None = None,
    ) -> dict[str, Any]:
        norm_facts = normalize_triples(req.facts)
        now_ms = int(time.time() * 1000)
        trust_tier = SourceTrustTier.TRUSTED_INTERNAL if req.trusted_internal else SourceTrustTier.EXTERNAL_UNVERIFIED
        pairs = (
            [("subject", s) for s, _, _ in norm_facts]
            + [("predicate", p) for _, p, _ in norm_facts]
            + [("object", o) for _, _, o in norm_facts]
        )

        with self.lock:
            self._touch_activity()
            codebook_snapshot = copy.deepcopy(self.codebook)

            raw_frame = RawSensoryFrame(
                frame_id=f"frame_{now_ms}",
                timestamp_ms=now_ms,
                symbol_pairs=pairs,
                triples=self._build_triples(norm_facts),
                tags=set(req.tags),
                time_label=req.time_label,
                place_label=req.place_label,
                reward=req.reward,
                source_trust_tier=trust_tier,
                semantic_sdr=semantic_sdr,
                raw_text=raw_text,
            )

            sensory_out = self.sensory.process_frame(
                raw_frame,
                self.codebook,
                self.nsm,
                self.ctx_mgr,
            )

            trace, index_entry = encode_episode(
                raw_frame,
                sensory_out,
                self.hms,
                self.nsm,
                self.amygdala,
                self.neuromod,
                self.ctx_mgr,
                protection_flag=req.protection_flag,
                now_ms=now_ms,
            )

            if trace is None:
                self.codebook = codebook_snapshot
                return {
                    "status": "gated_out_low_salience",
                    "trace_id": None,
                    "facts_stored": 0,
                    "confidence": None,
                    "conflict_links": [],
                }

            bound_triples = self._build_triples(norm_facts, trace_id=trace.trace_id)
            trace.semantic_triples = bound_triples
            self.trace_triples[trace.trace_id] = norm_facts
            if raw_text:
                self.trace_texts[trace.trace_id] = raw_text

            conflicts = list(trace.metadata.conflict_links)
            wm_confidence = compute_wm_confidence(req.trusted_internal, conflicts)
            self.wm.admit_and_refresh(
                trace_id=trace.trace_id,
                confidence=wm_confidence,
                salience=float(trace.metadata.salience),
                now_ms=now_ms,
                summary=raw_text if raw_text else f"{len(norm_facts)} Fakten",
                content_sdr=sensory_out.content_sdr,
            )

            if index_entry is not None:
                self.store.save_episode_tx(
                    trace,
                    index_entry,
                    self.hms,
                    self.ctx_mgr,
                    self.codebook,
                    raw_text=raw_text,
                    wm=self.wm,
                )
            self.store.append_audit_event(
                now_ms,
                "internal" if req.trusted_internal else "external_agent",
                "ENCODED",
                trace.trace_id,
                wm_confidence.value,
            )
            return {
                "status": "stored",
                "trace_id": trace.trace_id,
                "index_id": index_entry.index_id if index_entry else None,
                "facts_stored": len(norm_facts),
                "confidence": wm_confidence.value,
                "conflict_links": conflicts,
                "semantic_bits": len(semantic_sdr.indices) if semantic_sdr else 0,
            }

    def remember_text(self, req: RememberTextRequest) -> dict[str, Any]:
        extracted = self.extractor.extract(
            req.text,
            time_label=req.time_label,
            place_label=req.place_label,
            default_tags=req.tags,
            prefer_llm=req.prefer_llm,
        )
        semantic_sdr = self.semantic_encoder.encode_text(req.text)
        triples_payload = list(extracted["triples"])
        if not triples_payload:
            snippet = _to_snake(req.text[:48])
            if snippet == "unknown":
                return {
                    "status": "no_triples_extracted",
                    "extraction": extracted,
                    "memory_result": None,
                }
            triples_payload = [{"subject": "text_note", "predicate": "mentions", "object": snippet}]

        rem_req = RememberRequest(
            facts=[FactTripleInput(**t) for t in triples_payload],
            tags=extracted["tags"],
            time_label=extracted["time_label"],
            place_label=extracted["place_label"],
            reward=req.reward if req.reward != 0.0 else max(0.65, extracted["estimated_salience"]),
            trusted_internal=req.trusted_internal,
            protection_flag=req.protection_flag,
        )
        mem_res = self.remember(rem_req, semantic_sdr=semantic_sdr, raw_text=req.text.strip())
        return {
            "status": mem_res["status"],
            "extraction": extracted,
            "semantic_backend": self.semantic_encoder.embedder.backend_name,
            "memory_result": mem_res,
        }

    def _format_recall(self, rec: Any) -> dict[str, Any]:
        triples = [
            {
                "subject": t.subject,
                "predicate": t.predicate,
                "object": t.object,
                "source_trace_id": t.source_trace_id,
            }
            for t in rec.semantic_triples
        ]
        matched_id = rec.matched_trace_id
        matched_text = self.trace_texts.get(matched_id, "") if matched_id else ""
        return {
            "matched_trace_id": matched_id,
            "confidence": rec.confidence.value,
            "semantic_triples": triples,
            "llm_context": rec.to_llm_context(),
            "warnings": list(rec.warnings),
            "ca3_score": getattr(rec, "ca3_score", 0.0),
            "reconstructed_gap_ratio": getattr(rec, "reconstructed_gap_ratio", 0.0),
            "matched_text": matched_text,
            "semantic_backend": self.semantic_encoder.embedder.backend_name,
        }

    def recall(self, req: RecallRequest) -> dict[str, Any]:
        norm_cues = normalize_cues(req.cues)
        now_ms = int(time.time() * 1000)
        with self.lock:
            self._touch_activity()
            codebook_snapshot = copy.deepcopy(self.codebook)
            try:
                full_cue_pairs = list(norm_cues) + [("time", req.time_label), ("place_anchor", req.place_label)]
                cue_sdr = self.codebook.encode_pairs(full_cue_pairs)
                rec = retrieve_and_reconstruct(
                    cue_sdr,
                    self.hms,
                    self.nsm,
                    wm=self.wm,
                    top_k=req.top_k,
                    now_ms=now_ms,
                )
            finally:
                self.codebook = codebook_snapshot
            return self._format_recall(rec)

    def recall_text(self, req: RecallTextRequest) -> dict[str, Any]:
        norm_cues = normalize_cues(req.cues) if req.cues else []
        now_ms = int(time.time() * 1000)
        with self.lock:
            self._touch_activity()
            codebook_snapshot = copy.deepcopy(self.codebook)
            try:
                cue_sdr = encode_natural_query(
                    req.text,
                    self.codebook,
                    self.semantic_encoder,
                    norm_cues,
                    time_label=req.time_label or None,
                    place_label=req.place_label or None,
                )
                rec = retrieve_and_reconstruct(
                    cue_sdr,
                    self.hms,
                    self.nsm,
                    wm=self.wm,
                    top_k=req.top_k,
                    now_ms=now_ms,
                )
            finally:
                self.codebook = codebook_snapshot
            return self._format_recall(rec)

    def sleep_consolidate(self, req: SleepCycleRequest) -> dict[str, Any]:
        with self.lock:
            self._touch_activity()
            report = consolidate_and_replay(
                self.hms,
                self.nsm,
                self.bgpm,
                replay_steps=req.replay_steps,
            )
            self.store.sync_semantic_and_policies_tx(
                self.nsm,
                self.bgpm,
                self.hms,
                ctx_mgr=self.ctx_mgr,
                codebook=self.codebook,
                wm=self.wm,
            )
            self.store.append_audit_event(
                int(time.time() * 1000),
                "daemon_sleep",
                "SLEEP_REPLAY",
                None,
                "ROLLED_BACK" if report.rolled_back else "CONSOLIDATED",
            )
            return {
                "status": "consolidated",
                "consolidated_count": report.consolidated_count,
                "rolled_back": report.rolled_back,
                "validation_error_delta": report.validation_error_delta,
                "bgpm_policies": len(self.bgpm.policies),
            }

    def prune_or_unlearn(self, unlearn_tag: str | None = None, *, max_age_ms: int | None = None) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        with self.lock:
            self._touch_activity()
            kwargs: dict[str, Any] = {
                "codebook": self.codebook,
                "bgpm": self.bgpm,
                "wm": self.wm,
                "unlearn_tag": unlearn_tag,
            }
            if max_age_ms is not None:
                kwargs["max_age_ms"] = max_age_ms

            rep = execute_pruning_cycle(self.hms, self.nsm, now_ms, **kwargs)

            active_hms_ids = set(self.hms.traces.keys())
            active_nsm_source_ids = {
                triple.source_trace_id
                for node in self.nsm.nodes.values()
                for triple in node.canonical_triples
                if triple.source_trace_id
            }
            pruned_set = set(rep.pruned_trace_ids)
            purged_mapping_ids: list[str] = []
            for tid in list(self.trace_triples.keys()):
                if tid in pruned_set or (tid not in active_hms_ids and tid not in active_nsm_source_ids):
                    del self.trace_triples[tid]
                    self.trace_texts.pop(tid, None)
                    purged_mapping_ids.append(tid)

            self.store.sync_semantic_and_policies_tx(
                self.nsm,
                self.bgpm,
                self.hms,
                ctx_mgr=self.ctx_mgr,
                codebook=self.codebook,
                wm=self.wm,
            )
            self.store.append_audit_event(
                now_ms,
                "system",
                "UNLEARN" if unlearn_tag else "PRUNE",
                unlearn_tag or (next(iter(pruned_set), None)),
                f"PRUNED_{len(pruned_set)}",
            )
            return {
                "status": "unlearned" if unlearn_tag else "pruned",
                "tag": unlearn_tag,
                "pruned_trace_ids": list(pruned_set),
                "pruned_node_ids": list(rep.pruned_node_ids),
                "pruned_policy_ids": list(rep.pruned_policy_ids),
                "pruned_wm_trace_ids": list(rep.pruned_wm_trace_ids),
                "purged_mapping_ids": purged_mapping_ids,
                "remaining_traces": len(self.hms.traces),
                "remaining_trace_triples": len(self.trace_triples),
            }

    def reconsolidate(self, req: ReconsolidateRequest) -> dict[str, Any]:
        norm_facts = normalize_triples(req.new_facts)
        now_ms = int(time.time() * 1000)
        with self.lock:
            self._touch_activity()
            if req.trace_id not in self.hms.traces:
                raise KeyError(f"Trace '{req.trace_id}' nicht im Hippocampus vorhanden.")
            new_triples = self._build_triples(norm_facts, trace_id=req.trace_id)
            res = update_plasticity(
                req.trace_id,
                self.hms,
                self.nsm,
                self.codebook,
                new_triples=new_triples,
                reward=req.reward,
                mark_labilized_for_update=True,
                now_ms=now_ms,
            )
            self.trace_triples[req.trace_id] = norm_facts
            self.store.update_trace_tx(res, self.hms, self.nsm, self.codebook)
            self.store.append_audit_event(
                now_ms,
                "internal" if req.trusted_internal else "external_agent",
                "RECONSOLIDATED",
                req.trace_id,
                "UPDATED",
            )
            return {
                "status": "reconsolidated",
                "trace_id": req.trace_id,
                "updated_facts": len(norm_facts),
                "result": res.trace_id,
            }

    def select_policy(self, req: PolicySelectRequest) -> dict[str, Any]:
        norm_cues = normalize_cues(req.context_cues)
        with self.lock:
            self._touch_activity()
            selected = self.bgpm.select_policy(
                context_cues=norm_cues,
                tags=req.tags,
                goal=req.goal,
            )
            if selected is None:
                return {"status": "no_matching_policy", "policy": None}
            return {"status": "selected", "policy": selected}

    def recent_episodes(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.lock:
            ordered = sorted(
                self.hms.traces.values(),
                key=lambda tr: tr.metadata.created_at_ms,
                reverse=True,
            )[:limit]
            items: list[dict[str, Any]] = []
            for tr in ordered:
                idx_entry = self.hms.index_entries.get(f"idx_{tr.trace_id}")
                tier = tr.metadata.source_trust_tier
                if tr.metadata.conflict_links:
                    status = "CONFLICTING"
                elif tier == SourceTrustTier.TRUSTED_INTERNAL:
                    status = "VERIFIED"
                else:
                    status = "UNVERIFIED"
                items.append(
                    {
                        "trace_id": tr.trace_id,
                        "created_at_ms": tr.metadata.created_at_ms,
                        "source_origin": tr.metadata.source_trust_tier.value,
                        "verification_status": status,
                        "source_trust_tier": 0.94 if tier == SourceTrustTier.TRUSTED_INTERNAL else 0.45,
                        "summary": self.trace_texts.get(tr.trace_id) or (tr.raw_summary_ref or ""),
                        "triples": [
                            {
                                "subject": t.subject,
                                "predicate": t.predicate,
                                "object": t.object,
                                "source_trace_id": t.source_trace_id,
                            }
                            for t in tr.semantic_triples
                        ],
                        "tags": sorted(tr.metadata.tags),
                        "salience": round(tr.metadata.salience, 3),
                        "consolidated": bool(idx_entry.consolidated) if idx_entry else False,
                        "conflict_links": list(tr.metadata.conflict_links),
                    }
                )
            return items

    def list_agents(self) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(a) for a in self.agents]

    def upsert_agent(self, req: AgentUpdateRequest) -> dict[str, Any]:
        with self.lock:
            existing = next((a for a in self.agents if a["id"] == req.agent_id), None)
            if existing is None:
                trust = req.source_trust_tier if req.source_trust_tier is not None else 0.80
                quarantined = req.quarantined if req.quarantined is not None else (trust < 0.5)
                existing = {
                    "id": req.agent_id,
                    "name": req.name or req.agent_id,
                    "model_label": req.model_label or "MCP Client",
                    "icon_key": "bot",
                    "source_trust_tier": trust,
                    "permissions": "READ ONLY" if quarantined else "READ + WRITE",
                    "wm_quota_used": 0,
                    "wm_quota_max": 16,
                    "quarantined": quarantined,
                    "online": True,
                }
                self.agents.append(existing)
            else:
                if req.name is not None:
                    existing["name"] = req.name
                if req.model_label is not None:
                    existing["model_label"] = req.model_label
                if req.source_trust_tier is not None:
                    existing["source_trust_tier"] = req.source_trust_tier
                if req.quarantined is not None:
                    existing["quarantined"] = req.quarantined
                    existing["permissions"] = "READ ONLY" if req.quarantined else "READ + WRITE"
            self.store.upsert_agent_tx(existing)
            return dict(existing)

    def dashboard_state(self) -> dict[str, Any]:
        with self.lock:
            wm_slots = [
                {
                    "trace_id": s.trace_id,
                    "confidence": s.confidence.value,
                    "salience": s.salience,
                }
                for s in self.wm.slots
            ]
            conflict_traces = [
                tid
                for tid, tr in self.hms.traces.items()
                if tr.metadata.conflict_links
            ]
            return {
                "schema_version": self.SCHEMA_VERSION,
                "storage_backend": "sqlite-wal",
                "db_path": str(self.db_path),
                "semantic_backend": self.semantic_encoder.embedder.backend_name,
                "hms_trace_count": len(self.hms.traces),
                "ca3_pair_refcount_size": len(self.hms.ca3_pair_refcount),
                "nsm_node_count": len(self.nsm.nodes),
                "nsm_edge_count": len(self.nsm.edges),
                "bgpm_policy_count": len(self.bgpm.policies),
                "wm_slot_count": len(wm_slots),
                "wm_slots": wm_slots,
                "codebook_symbol_count": len(self.codebook.registry),
                "trace_triples_count": len(self.trace_triples),
                "conflict_trace_count": len(conflict_traces),
                "conflict_trace_ids": conflict_traces,
                "audit_events": self.store.recent_audit_events(limit=10),
            }


# ---------------------------------------------------------------------------
# Lazy-Singleton (keine Import-Side-Effects)
# ---------------------------------------------------------------------------
_RUNTIME_LOCK = threading.Lock()
_RUNTIME_INSTANCE: SynapseRuntime | None = None


def get_runtime() -> SynapseRuntime:
    global _RUNTIME_INSTANCE
    if _RUNTIME_INSTANCE is None:
        with _RUNTIME_LOCK:
            if _RUNTIME_INSTANCE is None:
                _RUNTIME_INSTANCE = SynapseRuntime()
    return _RUNTIME_INSTANCE


# ---------------------------------------------------------------------------
# FastMCP Server (Streamable HTTP unter /mcp & stdio-Fallback)
# ---------------------------------------------------------------------------
mcp = FastMCP(
    "synapse-cls",
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
)


async def idle_sleep_scheduler(runtime: SynapseRuntime) -> None:
    """Führt nach Leerlaufphase inkrementelle Mikro-Konsolidierung im Hintergrund aus."""
    while True:
        try:
            await asyncio.sleep(IDLE_SLEEP_CHECK_SEC)
            now_ms = int(time.time() * 1000)
            if (
                now_ms - runtime.last_activity_ms >= IDLE_SLEEP_THRESHOLD_MS
                and runtime.has_pending_unconsolidated()
            ):
                await asyncio.to_thread(
                    runtime.sleep_consolidate,
                    SleepCycleRequest(replay_steps=8),
                )
        except asyncio.CancelledError:
            break
        except Exception:
            continue


# ---------------------------------------------------------------------------
# FastAPI App (Dashboard, ChatGPT Actions / OpenAPI, REST + Streamable HTTP MCP)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    rt = get_runtime()
    sleep_task = asyncio.create_task(idle_sleep_scheduler(rt))
    try:
        async with AsyncExitStack() as stack:
            session_mgr = getattr(mcp, "session_manager", None)
            if session_mgr is not None:
                try:
                    await stack.enter_async_context(session_mgr.run())
                except RuntimeError:
                    # FastMCP SessionManager erlaubt nur einen Lebenszyklus pro Instanz (relevant für mehrfache pytest TestClients)
                    pass
            yield
    finally:
        sleep_task.cancel()
        try:
            await sleep_task
        except asyncio.CancelledError:
            pass
        rt.close()


app = FastAPI(
    title="SYNAPSE-CLS v3.0 Memory Daemon",
    version="3.0.0",
    description="Bio-inspiriertes episodisch-semantisches Gedächtnis- & FlyHash-Backend (SQLite-WAL + Multi-AI HTTP-MCP).",
    lifespan=lifespan,
)

cors_origins = [o.strip() for o in os.environ.get("SYNAPSE_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    rt = get_runtime()
    return {
        "status": "ok",
        "schema_version": SynapseRuntime.SCHEMA_VERSION,
        "storage_backend": "sqlite-wal",
        "semantic_backend": rt.semantic_encoder.embedder.backend_name,
    }


@app.get("/api/state")
def api_state() -> dict[str, Any]:
    return get_runtime().dashboard_state()


@app.get("/api/audit")
def api_audit(limit: int = 20) -> dict[str, Any]:
    safe_limit = max(1, min(200, limit))
    return {"events": get_runtime().audit_events(limit=safe_limit)}


@app.get("/api/episodes/recent")
def api_recent_episodes(limit: int = 20) -> dict[str, Any]:
    safe_limit = max(1, min(100, limit))
    return {"episodes": get_runtime().recent_episodes(limit=safe_limit)}


@app.get("/api/agents")
def api_agents() -> dict[str, Any]:
    return {"agents": get_runtime().list_agents()}


@app.post("/api/agents")
def api_upsert_agent(req: AgentUpdateRequest) -> dict[str, Any]:
    return {"agent": get_runtime().upsert_agent(req)}


@app.post("/api/extract")
def api_extract(req: ExtractTextRequest) -> dict[str, Any]:
    return get_runtime().extractor.extract(
        req.text,
        time_label=req.time_label,
        place_label=req.place_label,
        default_tags=req.default_tags,
        prefer_llm=req.prefer_llm,
    )


@app.post("/api/remember")
def api_remember(req: RememberRequest) -> dict[str, Any]:
    try:
        return get_runtime().remember(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/remember_text")
def api_remember_text(req: RememberTextRequest) -> dict[str, Any]:
    try:
        return get_runtime().remember_text(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/recall")
def api_recall(req: RecallRequest) -> dict[str, Any]:
    try:
        return get_runtime().recall(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/recall_text")
def api_recall_text(req: RecallTextRequest) -> dict[str, Any]:
    try:
        return get_runtime().recall_text(req)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/sleep")
def api_sleep(req: SleepCycleRequest) -> dict[str, Any]:
    return get_runtime().sleep_consolidate(req)


@app.post("/api/prune")
def api_prune(req: PruneRequest) -> dict[str, Any]:
    return get_runtime().prune_or_unlearn(req.unlearn_tag, max_age_ms=req.max_age_ms)


@app.post("/api/forget")
def api_forget(req: ForgetTagRequest) -> dict[str, Any]:
    return get_runtime().prune_or_unlearn(req.tag)


@app.post("/api/reconsolidate")
def api_reconsolidate(req: ReconsolidateRequest) -> dict[str, Any]:
    try:
        return get_runtime().reconsolidate(req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/policy/select")
def api_policy_select(req: PolicySelectRequest) -> dict[str, Any]:
    return get_runtime().select_policy(req)


# ---------------------------------------------------------------------------
# MCP Tools (registriert auf Streamable-HTTP & stdio FastMCP-Instanz)
# ---------------------------------------------------------------------------


@mcp.tool()
def remember_episode(
    facts: list[FactTripleInput],
    tags: list[str] | None = None,
    time_label: str = "today",
    place_label: str = "default_env",
    reward: float = 0.0,
    trusted_internal: bool = True,
    protection_flag: bool = False,
) -> dict[str, Any]:
    """Speichert strukturierte (subject, predicate, object)-Fakten im Hippocampus & Working Memory."""
    return get_runtime().remember(
        RememberRequest(
            facts=facts,
            tags=tags or [],
            time_label=time_label,
            place_label=place_label,
            reward=reward,
            trusted_internal=trusted_internal,
            protection_flag=protection_flag,
        )
    )


@mcp.tool()
def remember_text(
    text: str,
    tags: list[str] | None = None,
    time_label: str = "today",
    place_label: str = "default_env",
    reward: float = 0.0,
    trusted_internal: bool = False,
) -> dict[str, Any]:
    """Extrahiert Fakten-Tripel aus Freitext und speichert sie (standardmäßig EXTERNAL_UNVERIFIED)."""
    return get_runtime().remember_text(
        RememberTextRequest(
            text=text,
            tags=tags or [],
            time_label=time_label,
            place_label=place_label,
            reward=reward,
            trusted_internal=trusted_internal,
        )
    )


@mcp.tool()
def recall_memory(
    cues: list[CuePairInput],
    time_label: str = "today",
    place_label: str = "default_env",
    top_k: int = 5,
) -> dict[str, Any]:
    """Rekonstruiert Erinnerungen aus Teil-Cues inkl. LLM-Kontext und Konfidenz."""
    return get_runtime().recall(
        RecallRequest(cues=cues, time_label=time_label, place_label=place_label, top_k=top_k)
    )


@mcp.tool()
def recall_memory_text(
    text: str,
    time_label: str = "",
    place_label: str = "",
    top_k: int = 5,
) -> dict[str, Any]:
    """Rekonstruiert Erinnerungen aus freier Textfrage via FlyHash-Semantik + Symbol-Codebook."""
    return get_runtime().recall_text(
        RecallTextRequest(text=text, time_label=time_label, place_label=place_label, top_k=top_k)
    )


@mcp.tool()
def run_sleep_cycle(replay_steps: int = 8) -> dict[str, Any]:
    """Startet Replay-Konsolidierung vom Hippocampus in den Neokortex inkl. Validation-Guard."""
    return get_runtime().sleep_consolidate(SleepCycleRequest(replay_steps=replay_steps))


@mcp.tool()
def forget_tag(tag: str) -> dict[str, Any]:
    """Löscht alle Episoden, Semantik-Kanten, WM-Slots, Policies und Roh-Mappings eines Tags."""
    return get_runtime().prune_or_unlearn(tag)


@mcp.tool()
def get_memory_state() -> dict[str, Any]:
    """Liefert Live-Metriken zu Hippocampus, CA3-Refcounts, Neokortex, WM und Konflikten."""
    return get_runtime().dashboard_state()


@mcp.tool()
def correct_or_update_episode(
    trace_id: str,
    new_facts: list[FactTripleInput],
    reward: float = 0.5,
) -> dict[str, Any]:
    """Labilisiert und rekonsolidiert eine bestehende Episode mit korrigierten Fakten-Tripeln."""
    return get_runtime().reconsolidate(
        ReconsolidateRequest(trace_id=trace_id, new_facts=new_facts, reward=reward)
    )


@mcp.tool()
def select_action_policy(
    context_cues: list[CuePairInput] | None = None,
    tags: list[str] | None = None,
    goal: str = "",
) -> dict[str, Any]:
    """Wählt eine gelernte prozedurale Policy aus BasalGangliaProceduralMemory."""
    return get_runtime().select_policy(
        PolicySelectRequest(context_cues=context_cues or [], tags=tags or [], goal=goal)
    )


def run_stdio_proxy(daemon_url: str) -> None:
    """Leitet zeilenbasiertes stdio-JSON-RPC an den zentralen HTTP-MCP-Daemon (/mcp) weiter."""
    url = daemon_url.strip()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = urllib.request.Request(
            url,
            data=line.encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                content_type = resp.headers.get("Content-Type", "")
                body = resp.read().decode("utf-8")
            if "text/event-stream" in content_type:
                for sse_line in body.splitlines():
                    if sse_line.startswith("data:"):
                        payload = sse_line[5:].strip()
                        if payload:
                            sys.stdout.write(payload + "\n")
                            sys.stdout.flush()
            elif body.strip():
                sys.stdout.write(body.strip() + "\n")
                sys.stdout.flush()
        except Exception as exc:
            req_id = None
            try:
                parsed = json.loads(line)
                req_id = parsed.get("id")
            except Exception:
                pass
            if req_id is not None:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": f"Daemon proxy error: {exc}"},
                }
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()


# WICHTIG: Streamable HTTP MCP (/mcp) vor StaticFiles (/) mounten
app.mount("/mcp", mcp.streamable_http_app())

_BASE_PATH = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
_DIST_DIR = _BASE_PATH / "dist"
if _DIST_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_DIST_DIR), html=True), name="observatory-ui")


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="SYNAPSE-CLS v3.0 Daemon (FastAPI + Streamable HTTP MCP)")
    parser.add_argument("--mode", choices=["api", "mcp", "proxy"], default="api")
    parser.add_argument("--host", default=os.environ.get("SYNAPSE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SYNAPSE_PORT", "8000")))
    parser.add_argument(
        "--daemon-url",
        default=os.environ.get("SYNAPSE_DAEMON_URL", "http://127.0.0.1:8000/mcp"),
    )
    args = parser.parse_args()

    if args.mode == "mcp":
        mcp.run()
    elif args.mode == "proxy":
        run_stdio_proxy(args.daemon_url)
    else:
        if getattr(sys, "frozen", False):
            webbrowser.open(f"http://{args.host}:{args.port}")
        uvicorn.run(app, host=args.host, port=args.port)
