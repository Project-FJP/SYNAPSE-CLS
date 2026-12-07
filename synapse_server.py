from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import copy
import inspect
import json
import os
from pathlib import Path
import pickle
import re
import tempfile
import threading
import time
from typing import Any
import urllib.request

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from synapse_cls import (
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
    execute_pruning_cycle,
    retrieve_and_reconstruct,
    update_plasticity,
)

# ---------------------------------------------------------------------------
# Konfiguration über Umgebungsvariablen (keine hartkodierten API-Keys)
# ---------------------------------------------------------------------------
DEFAULT_STATE_PATH = Path(os.environ.get("SYNAPSE_STATE_PATH", "./synapse_state.pkl")).resolve()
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


class SleepCycleRequest(BaseModel):
    replay_steps: int = Field(default=8, ge=1, le=100)


class ForgetTagRequest(BaseModel):
    tag: str = Field(..., min_length=1)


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


def _call_adapted(fn: Any, alias_values: dict[tuple[str, ...], Any]) -> Any:
    """Bindet Argumente dynamisch über inspect.signature an synapse_cls-v2.1-Parameter."""
    sig = inspect.signature(fn)
    kwargs: dict[str, Any] = {}
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    for aliases, value in alias_values.items():
        matched = False
        for name in aliases:
            if name in sig.parameters:
                kwargs[name] = value
                matched = True
                break
        if not matched and accepts_varkw and aliases:
            kwargs[aliases[0]] = value

    missing_required = [
        name
        for name, param in sig.parameters.items()
        if param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and param.default is inspect.Parameter.empty
        and name not in kwargs
    ]
    if missing_required:
        raise RuntimeError(
            f"Signatur-Mismatch bei {getattr(fn, '__name__', repr(fn))}: fehlende Pflichtparameter {missing_required}"
        )
    return fn(**kwargs)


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
                r"^(?:der|die|das|the|a|an)?\s*([\wäöüÄÖÜß-]+)\s+"
                r"(ist|sind|is|are|hat|has|steht|parkt|läuft|runs_on|located_at|uses|nutzt)\s+(.+)$",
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
# Thread-sichere, atomar persistierte Runtime für SYNAPSE-CLS v2.1
# ---------------------------------------------------------------------------
class SynapseRuntime:
    SCHEMA_VERSION = "2.1"

    def __init__(self, state_path: Path = DEFAULT_STATE_PATH) -> None:
        self.state_path = Path(state_path)
        self.lock = threading.RLock()
        self.extractor = LLMToTripleExtractor()

        if self.state_path.exists():
            self._load()
        else:
            self._init_fresh_modules()
            self._save()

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

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "schema_version": self.SCHEMA_VERSION,
            "saved_at_ms": int(time.time() * 1000),
            "payload": {
                "codebook": self.codebook,
                "hms": self.hms,
                "nsm": self.nsm,
                "bgpm": self.bgpm,
                "wm": self.wm,
                "ctx_mgr": self.ctx_mgr,
                "sensory": self.sensory,
                "amygdala": self.amygdala,
                "neuromod": self.neuromod,
                "trace_triples": self.trace_triples,
            },
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".synapse_tmp_", suffix=".pkl", dir=str(self.state_path.parent))
        try:
            with os.fdopen(fd, "wb") as f:
                pickle.dump(envelope, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.state_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _load(self) -> None:
        with self.state_path.open("rb") as f:
            envelope = pickle.load(f)
        if not isinstance(envelope, dict) or envelope.get("schema_version") != self.SCHEMA_VERSION:
            raise RuntimeError(
                f"Inkompatible State-Datei {self.state_path}: erwartet schema_version={self.SCHEMA_VERSION}."
            )
        p = envelope["payload"]
        self.codebook = p["codebook"]
        self.hms = p["hms"]
        self.nsm = p["nsm"]
        self.bgpm = p["bgpm"]
        self.wm = p["wm"]
        self.ctx_mgr = p["ctx_mgr"]
        self.sensory = p["sensory"]
        self.amygdala = p["amygdala"]
        self.neuromod = p["neuromod"]
        self.trace_triples = p.get("trace_triples", {})

    def _build_triples(self, facts: list[tuple[str, str, str]], trace_id: str | None = None) -> list[SemanticTriple]:
        return [
            SemanticTriple(subject=s, predicate=p, object=o, source_trace_id=trace_id)
            for s, p, o in facts
        ]

    def remember(self, req: RememberRequest) -> dict[str, Any]:
        norm_facts = normalize_triples(req.facts)
        now_ms = int(time.time() * 1000)
        trust_tier = SourceTrustTier.TRUSTED_INTERNAL if req.trusted_internal else SourceTrustTier.EXTERNAL_UNVERIFIED
        pairs = (
            [("subject", s) for s, _, _ in norm_facts]
            + [("predicate", p) for _, p, _ in norm_facts]
            + [("object", o) for _, _, o in norm_facts]
        )

        with self.lock:
            codebook_snapshot = copy.deepcopy(self.codebook)

            raw_frame = _call_adapted(
                RawSensoryFrame,
                {
                    ("frame_id", "id"): f"frame_{now_ms}",
                    ("timestamp_ms", "now_ms"): now_ms,
                    ("symbol_pairs", "content_pairs", "pairs", "observations"): pairs,
                    ("triples", "semantic_triples"): self._build_triples(norm_facts),
                    ("tags",): set(req.tags),
                    ("time_label",): req.time_label,
                    ("place_label",): req.place_label,
                    ("reward", "reward_outcome"): req.reward,
                    ("source_trust_tier", "trust_tier"): trust_tier,
                },
            )

            sensory_out = _call_adapted(
                self.sensory.process_frame,
                {
                    ("frame", "raw_frame"): raw_frame,
                    ("codebook",): self.codebook,
                    ("nsm", "semantic_memory"): self.nsm,
                    ("hms", "hippocampus"): self.hms,
                    ("ctx_mgr", "context_mgr", "context_manager"): self.ctx_mgr,
                },
            )

            trace, index_entry = _call_adapted(
                encode_episode,
                {
                    ("frame", "raw_frame"): raw_frame,
                    ("sensory_out", "encoded_frame", "sensory_state"): sensory_out,
                    ("hms", "hippocampus"): self.hms,
                    ("nsm", "semantic_memory"): self.nsm,
                    ("amygdala", "salience_evaluator", "salience_eval"): self.amygdala,
                    ("neuromod", "neuromodulator", "neuromod_ctrl"): self.neuromod,
                    ("ctx_mgr", "context_mgr", "context_manager"): self.ctx_mgr,
                    ("codebook",): self.codebook,
                    ("triples", "semantic_triples"): self._build_triples(norm_facts),
                    ("tags",): set(req.tags),
                    ("time_label",): req.time_label,
                    ("place_label",): req.place_label,
                    ("reward", "reward_outcome"): req.reward,
                    ("source_trust_tier", "trust_tier"): trust_tier,
                    ("protection_flag",): req.protection_flag,
                    ("now_ms", "timestamp_ms"): now_ms,
                },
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
            if hasattr(trace, "semantic_triples"):
                trace.semantic_triples = bound_triples
            self.trace_triples[trace.trace_id] = norm_facts

            conflicts = list(getattr(trace.metadata, "conflict_links", []))
            wm_confidence = compute_wm_confidence(req.trusted_internal, conflicts)
            _call_adapted(
                self.wm.admit_and_refresh,
                {
                    ("trace", "episodic_trace"): trace,
                    ("trace_id",): trace.trace_id,
                    ("confidence", "confidence_level"): wm_confidence,
                    ("salience", "effective_salience"): float(getattr(trace.metadata, "salience", 0.5)),
                    ("now_ms", "timestamp_ms"): now_ms,
                    ("summary",): f"{len(norm_facts)} Fakten",
                    ("content_sdr",): getattr(sensory_out, "content_sdr", None),
                },
            )

            self._save()
            return {
                "status": "stored",
                "trace_id": trace.trace_id,
                "index_id": getattr(index_entry, "index_id", None),
                "facts_stored": len(norm_facts),
                "confidence": wm_confidence.value if hasattr(wm_confidence, "value") else str(wm_confidence),
                "conflict_links": conflicts,
            }

    def remember_text(self, req: RememberTextRequest) -> dict[str, Any]:
        extracted = self.extractor.extract(
            req.text,
            time_label=req.time_label,
            place_label=req.place_label,
            default_tags=req.tags,
            prefer_llm=req.prefer_llm,
        )
        if not extracted["triples"]:
            return {
                "status": "no_triples_extracted",
                "extraction": extracted,
                "memory_result": None,
            }
        rem_req = RememberRequest(
            facts=[FactTripleInput(**t) for t in extracted["triples"]],
            tags=extracted["tags"],
            time_label=extracted["time_label"],
            place_label=extracted["place_label"],
            reward=req.reward if req.reward != 0.0 else extracted["estimated_salience"],
            trusted_internal=req.trusted_internal,
            protection_flag=req.protection_flag,
        )
        mem_res = self.remember(rem_req)
        return {
            "status": mem_res["status"],
            "extraction": extracted,
            "memory_result": mem_res,
        }

    def recall(self, req: RecallRequest) -> dict[str, Any]:
        norm_cues = normalize_cues(req.cues)
        now_ms = int(time.time() * 1000)
        with self.lock:
            codebook_snapshot = copy.deepcopy(self.codebook)
            try:
                full_cue_pairs = list(norm_cues) + [("time", req.time_label), ("place_anchor", req.place_label)]
                cue_sdr = self.codebook.encode_pairs(full_cue_pairs) if hasattr(self.codebook, "encode_pairs") else None

                rec = _call_adapted(
                    retrieve_and_reconstruct,
                    {
                        ("cue_sdr", "input_sdr"): cue_sdr,
                        ("cue_pairs", "cues"): norm_cues,
                        ("hms", "hippocampus"): self.hms,
                        ("nsm", "semantic_memory"): self.nsm,
                        ("wm", "working_memory"): self.wm,
                        ("codebook",): self.codebook,
                        ("ctx_mgr", "context_mgr", "context_manager"): self.ctx_mgr,
                        ("time_label",): req.time_label,
                        ("place_label",): req.place_label,
                        ("top_k",): req.top_k,
                        ("now_ms", "timestamp_ms"): now_ms,
                    },
                )
            finally:
                self.codebook = codebook_snapshot

            triples = [
                {
                    "subject": t.subject,
                    "predicate": t.predicate,
                    "object": t.object,
                    "source_trace_id": getattr(t, "source_trace_id", None),
                }
                for t in getattr(rec, "semantic_triples", [])
            ]
            llm_context = rec.to_llm_context() if hasattr(rec, "to_llm_context") else ""
            confidence = getattr(rec, "confidence", None)
            return {
                "matched_trace_id": getattr(rec, "matched_trace_id", None),
                "confidence": confidence.value if hasattr(confidence, "value") else str(confidence),
                "semantic_triples": triples,
                "llm_context": llm_context,
                "warnings": list(getattr(rec, "warnings", [])),
            }

    def sleep_consolidate(self, req: SleepCycleRequest) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        with self.lock:
            report = _call_adapted(
                consolidate_and_replay,
                {
                    ("hms", "hippocampus"): self.hms,
                    ("nsm", "semantic_memory"): self.nsm,
                    ("bgpm", "procedural_memory"): self.bgpm,
                    ("codebook",): self.codebook,
                    ("neuromod", "neuromodulator"): self.neuromod,
                    ("replay_steps", "num_replay_steps", "steps"): req.replay_steps,
                    ("now_ms", "timestamp_ms"): now_ms,
                },
            )
            self._save()
            return {
                "status": "consolidated",
                "consolidated_count": getattr(report, "consolidated_count", None),
                "rolled_back": getattr(report, "rolled_back", False),
                "validation_error_delta": getattr(report, "validation_error_delta", None),
                "bgpm_policies": len(getattr(self.bgpm, "policies", {})),
            }

    def prune_or_unlearn(self, unlearn_tag: str) -> dict[str, Any]:
        now_ms = int(time.time() * 1000)
        with self.lock:
            rep = execute_pruning_cycle(
                self.hms,
                self.nsm,
                now_ms,
                codebook=self.codebook,
                bgpm=self.bgpm,
                wm=self.wm,
                unlearn_tag=unlearn_tag,
            )

            active_hms_ids = set(self.hms.traces.keys())
            active_nsm_source_ids = {
                triple.source_trace_id
                for node in self.nsm.nodes.values()
                for triple in getattr(node, "canonical_triples", [])
                if getattr(triple, "source_trace_id", None)
            }
            pruned_set = set(getattr(rep, "pruned_trace_ids", []))
            purged_mapping_ids: list[str] = []
            for tid in list(self.trace_triples.keys()):
                if tid in pruned_set or (tid not in active_hms_ids and tid not in active_nsm_source_ids):
                    del self.trace_triples[tid]
                    purged_mapping_ids.append(tid)

            self._save()
            return {
                "status": "unlearned",
                "tag": unlearn_tag,
                "pruned_trace_ids": list(pruned_set),
                "purged_mapping_ids": purged_mapping_ids,
                "remaining_traces": len(self.hms.traces),
                "remaining_trace_triples": len(self.trace_triples),
            }

    def reconsolidate(self, req: ReconsolidateRequest) -> dict[str, Any]:
        norm_facts = normalize_triples(req.new_facts)
        now_ms = int(time.time() * 1000)
        with self.lock:
            if req.trace_id not in self.hms.traces:
                raise KeyError(f"Trace '{req.trace_id}' nicht im Hippocampus vorhanden.")
            new_triples = self._build_triples(norm_facts, trace_id=req.trace_id)
            res = _call_adapted(
                update_plasticity,
                {
                    ("trace_id",): req.trace_id,
                    ("hms", "hippocampus"): self.hms,
                    ("nsm", "semantic_memory"): self.nsm,
                    ("codebook",): self.codebook,
                    ("neuromod", "neuromodulator"): self.neuromod,
                    ("new_triples",): new_triples,
                    ("reward", "reward_outcome"): req.reward,
                    ("mark_labilized_for_update",): True,
                    ("now_ms", "timestamp_ms"): now_ms,
                },
            )
            self.trace_triples[req.trace_id] = norm_facts
            self._save()
            return {
                "status": "reconsolidated",
                "trace_id": req.trace_id,
                "updated_facts": len(norm_facts),
                "result": res.trace_id if hasattr(res, "trace_id") else "ok",
            }

    def select_policy(self, req: PolicySelectRequest) -> dict[str, Any]:
        norm_cues = normalize_cues(req.context_cues)
        with self.lock:
            selected = _call_adapted(
                self.bgpm.select_policy,
                {
                    ("context_cues", "cues", "cue_pairs"): norm_cues,
                    ("tags", "context_tags"): req.tags,
                    ("goal",): req.goal,
                    ("codebook",): self.codebook,
                    ("wm", "working_memory"): self.wm,
                },
            )
            if selected is None:
                return {"status": "no_matching_policy", "policy": None}
            return {"status": "selected", "policy": selected if isinstance(selected, dict) else repr(selected)}

    def dashboard_state(self) -> dict[str, Any]:
        with self.lock:
            wm_slots = [
                {
                    "trace_id": getattr(s, "trace_id", s.get("trace_id") if isinstance(s, dict) else None),
                    "confidence": str(getattr(s, "confidence", s.get("confidence") if isinstance(s, dict) else None)),
                    "salience": getattr(s, "salience", s.get("salience") if isinstance(s, dict) else None),
                }
                for s in getattr(self.wm, "slots", [])
            ]
            conflict_traces = [
                tid
                for tid, tr in self.hms.traces.items()
                if getattr(getattr(tr, "metadata", None), "conflict_links", [])
            ]
            return {
                "schema_version": self.SCHEMA_VERSION,
                "hms_trace_count": len(self.hms.traces),
                "ca3_pair_refcount_size": len(getattr(self.hms, "ca3_pair_refcount", {})),
                "nsm_node_count": len(self.nsm.nodes),
                "bgpm_policy_count": len(getattr(self.bgpm, "policies", {})),
                "wm_slot_count": len(wm_slots),
                "wm_slots": wm_slots,
                "codebook_symbol_count": len(getattr(self.codebook, "registry", {})),
                "trace_triples_count": len(self.trace_triples),
                "conflict_trace_count": len(conflict_traces),
                "conflict_trace_ids": conflict_traces,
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
# FastAPI App (Dashboard, ChatGPT Actions / OpenAPI, REST)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_runtime()
    yield


app = FastAPI(
    title="SYNAPSE-CLS v2.1 Memory Server",
    version="2.1.0",
    description="Bio-inspiriertes episodisch-semantisches Gedächtnis- & Konsolidierungs-Backend.",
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
    return {"status": "ok", "schema_version": SynapseRuntime.SCHEMA_VERSION}


@app.get("/api/state")
def api_state() -> dict[str, Any]:
    return get_runtime().dashboard_state()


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


@app.post("/api/sleep")
def api_sleep(req: SleepCycleRequest) -> dict[str, Any]:
    return get_runtime().sleep_consolidate(req)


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
# FastMCP Server (Claude Desktop, Cursor & MCP-Clients)
# ---------------------------------------------------------------------------
mcp = FastMCP("synapse-cls")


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


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="SYNAPSE-CLS v2.1 Server (FastAPI + FastMCP)")
    parser.add_argument("--mode", choices=["api", "mcp"], default="api")
    parser.add_argument("--host", default=os.environ.get("SYNAPSE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SYNAPSE_PORT", "8000")))
    args = parser.parse_args()

    if args.mode == "mcp":
        mcp.run()
    else:
        uvicorn.run(app, host=args.host, port=args.port)
