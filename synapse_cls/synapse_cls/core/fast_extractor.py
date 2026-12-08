from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from synapse_cls.core.temporal_models import (
    TemporalSemanticTriple,
    iso_after_seconds,
    is_functional_predicate,
    utc_now_iso,
)

MAX_INPUT_CHARS = 8192

DOMAIN_ALIASES: dict[str, tuple[str, ...]] = {
    "db": ("postgres", "postgresql", "sqlite", "datenbank", "database"),
    "datenbank": ("db", "postgres", "postgresql", "sqlite", "database"),
    "database": ("db", "postgres", "postgresql", "sqlite", "datenbank"),
    "postgres": ("db", "postgresql", "datenbank", "database"),
    "postgresql": ("db", "postgres", "datenbank", "database"),
    "sqlite": ("db", "datenbank", "database"),
    "k8s": ("kubernetes", "cluster"),
    "kubernetes": ("k8s", "cluster"),
    "auth": ("jwt", "oauth", "authentication", "authentifizierung"),
    "jwt": ("auth", "token", "authentication"),
    "authentication": ("auth", "jwt"),
    "authentifizierung": ("auth", "jwt"),
    "cooling": ("kühlkreislauf", "kuehlkreislauf", "kühlung"),
    "kühlkreislauf": ("cooling", "kuehlkreislauf", "kühlung"),
    "kuehlkreislauf": ("cooling", "kühlkreislauf", "kühlung"),
    "kühlung": ("cooling", "kühlkreislauf"),
}

ENV_IGNORE: frozenset[str] = frozenset(
    {
        "UTF_8",
        "ISO_8601",
        "HTTP_1",
        "HTTP_2",
        "TLS_1",
        "SHA_256",
        "GDPR_ART",
    }
)

OBJECT_STOPLIST: frozenset[str] = frozenset(
    {
        "der",
        "die",
        "das",
        "ein",
        "eine",
        "einer",
        "einem",
        "einen",
        "und",
        "oder",
        "the",
        "a",
        "an",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "auf",
        "in",
        "im",
        "am",
        "um",
        "bei",
        "mit",
        "für",
        "von",
        "zu",
        "statt",
        "instead",
        "of",
        "jetzt",
        "now",
        "heute",
        "gestern",
        "angeblich",
        "mehr",
        "nicht",
        "no",
        "longer",
    }
)

SUBJECT_IGNORE: frozenset[str] = frozenset(
    {
        "der",
        "die",
        "das",
        "ein",
        "eine",
        "the",
        "a",
        "an",
        "in",
        "im",
        "am",
        "um",
        "bei",
        "seit",
        "für",
        "auf",
        "mit",
        "und",
        "oder",
        "heute",
        "gestern",
        "morgen",
        "port",
        "version",
        "ticket",
        "path",
        "pfad",
        "url",
        "ip",
        "env",
        "status",
        "error",
        "fehler",
        "warnung",
        "warning",
        "info",
        "hinweis",
        "achtung",
        "seitens",
        "wegen",
        "nach",
        "vor",
    }
)

_TECH_TERMS: tuple[str, ...] = (
    "PostgreSQL",
    "Postgres",
    "SQLite",
    "Redis",
    "Kafka",
    "Kubernetes",
    "K8s",
    "Docker",
    "FastAPI",
    "Pydantic",
    "React",
    "Vite",
    "Python",
    "Node.js",
    "Nginx",
    "JWT",
    "OAuth2",
    "OAuth",
    "gRPC",
    "GraphQL",
    "Prometheus",
    "Grafana",
    "OpenTelemetry",
    "DuckDB",
)

# Vorkompilierte Extraktionsregeln (System 1, < 1 ms)
RE_IP = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b"
)
RE_URL = re.compile(r"https?://[^\s<>\"'\]\)]+")
RE_TICKET = re.compile(r"\b([A-Z]{2,10}-\d{1,8})\b")
RE_ENV = re.compile(r"(?:\$([A-Z][A-Z0-9_]{1,31})|\b([A-Z][A-Z0-9]*_[A-Z0-9_]{1,31})\b)")
RE_VERSION = re.compile(
    r"(?<!\d)\bv?(?:\d+\.\d+(?:\.\d+){0,2})(?:-[A-Za-z0-9.]+)?\b(?!\.\d)"
)
RE_PATH = re.compile(
    r"(?:(?<=^)|(?<=[\s(\"'=]))"
    r"((?:~/|\.\.?/|/)(?:[\w.\-]+/)*[\w.\-]+"
    r"|(?:[\w.\-]+/)*[\w.\-]+\.(?:yaml|yml|json|toml|ini|conf|cfg|env|py|ts|tsx|js|jsx|sql|db|log|md|txt|sh|pem|crt|key))"
    r"(?=$|[\s,;)\"'])"
)
RE_PORT = re.compile(
    r"(?:\bport\s*[:=]?\s*(\d{2,5})\b|(?<=[A-Za-z_\-\]]):(\d{2,5})\b(?!:\d))",
    re.IGNORECASE,
)
RE_SERVICE = re.compile(
    r"\b([A-ZÄÖÜ][\w\-]{1,40}(?:-[A-ZÄÖÜa-zäöüß0-9_]+)?(?:\s+(?:Service|Gateway|Worker|Proxy|Engine|API|Cluster|Core|Daemon|Agent|Server|Database|DB))?)\b"
)

RULE_PORT = re.compile(
    r"(?:\bport(?:-?wechsel)?\s+(?:von|from)\s+(\d{2,5})\s+(?:auf|to|->|=>)\s+(\d{2,5})\b"
    r"|\bport\s*[:=]?\s*(\d{2,5})\s+(?:statt|instead\s+of)\s+(?:port\s*[:=]?\s*)?(\d{2,5})\b"
    r"|\bport\s*[:=]?\s*(\d{2,5})\s*(?:->|=>)\s*(\d{2,5})\b"
    r"|\b(\d{2,5})\s+(?:statt|instead\s+of)\s+(?:port\s*[:=]?\s*)?(\d{2,5})\b)",
    re.IGNORECASE,
)
RULE_TECH = re.compile(
    r"(?<![\w.])(" + "|".join(re.escape(t) for t in _TECH_TERMS) + r")(?![\w.])",
    re.IGNORECASE,
)
RULE_REPLACES = re.compile(
    r"(?P<subj>[\w.\-]+(?:\s+[\w.\-]+)?)\s+(?:replaces|ersetzt)\s+(?P<old>[\w.\-]+)"
    r"|(?P<neg_subj>[\w.\-]+(?:\s+[\w.\-]+)?)\s+(?:no\s+longer\s+uses|nutzt\s+nicht\s+mehr|verwendet\s+nicht\s+mehr|nutzt\s+kein|verwendet\s+kein)\s+(?P<neg_obj>[\w.\-]+)",
    re.IGNORECASE,
)
RULE_LOCATED = re.compile(
    r"(?:\blocated\s+in|\bhosted\s+in|\bläuft\s+in|\bsteht\s+in|\bin\s+der\s+Region|\bim\s+(?:RZ|Cluster|Datacenter))\s+([\w.\-/]{2,64})",
    re.IGNORECASE,
)
RULE_OWNS = re.compile(
    r"\b([\w.\-]+(?:\s+[\w.\-]+)?)\s+(?:owns|besitzt|betreibt|verwaltet)\s+([\w.\-]+)\b",
    re.IGNORECASE,
)
RULE_KV = re.compile(
    r"(?<![\w:/])([\w.\-]{2,40})\s*(?:=|->)\s*([^\s,;\"']{1,80})"
)

_NEGATION_WINDOW_RE = re.compile(
    r"(?:no\s+longer\s+uses|nicht\s+mehr\s+(?:verwendet|nutzt)|verwendet\s+kein|nutzt\s+kein|deprecated|removed)\s*$",
    re.IGNORECASE,
)


def expand_aliases(tokens: Sequence[str]) -> list[str]:
    """Expandiert bekannte Domänen-Begriffe deterministisch auf kanonische `alias:*`-Tokens."""
    seen: set[str] = set()
    aliases: list[str] = []

    def add_alias(term: str) -> None:
        norm = unicodedata.normalize("NFKC", term).strip().casefold()
        if not norm:
            return
        tok = f"alias:{norm}"
        if tok not in seen:
            seen.add(tok)
            aliases.append(tok)

    for raw in tokens:
        norm_raw = unicodedata.normalize("NFKC", str(raw)).strip().casefold()
        if not norm_raw:
            continue
        candidates = [norm_raw]
        for sep in (":", "|", "/", "_", "-", " "):
            if sep in norm_raw:
                candidates.extend(part for part in norm_raw.split(sep) if part)
        for cand in candidates:
            if cand in DOMAIN_ALIASES:
                add_alias(cand)
                for mapped in DOMAIN_ALIASES[cand]:
                    add_alias(mapped)

    return aliases


class ExtractionResult(BaseModel):
    """Ergebnis des deterministischen System-1-Extraktors."""

    model_config = ConfigDict(frozen=True)

    triples: tuple[TemporalSemanticTriple, ...] = Field(default_factory=tuple)
    symbols: tuple[str, ...] = Field(default_factory=tuple)
    aliases: tuple[str, ...] = Field(default_factory=tuple)
    superseded_hints: tuple[tuple[str, str, str], ...] = Field(default_factory=tuple)
    expires_at_iso: str | None = None
    latency_ms: float = 0.0


class DeterministicExtractor:
    """Schneller, deterministischer System-1-Extraktor (< 1 ms, ohne LLM)."""

    def __init__(self, max_input_chars: int = MAX_INPUT_CHARS) -> None:
        self.max_input_chars = max(256, int(max_input_chars))

    @staticmethod
    def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
        s0, s1 = span
        return any(not (s1 <= o0 or s0 >= o1) for o0, o1 in occupied)

    @staticmethod
    def _mask_spans(text: str, spans: Sequence[tuple[int, int]]) -> str:
        if not spans:
            return text
        chars = list(text)
        n = len(chars)
        for start, end in spans:
            for idx in range(max(0, start), min(n, end)):
                chars[idx] = " "
        return "".join(chars)

    @staticmethod
    def _extract_subject(text: str, default_subject: str) -> str:
        for match in RE_SERVICE.finditer(text):
            raw_cand = match.group(1).strip()
            if not raw_cand:
                continue
            words = raw_cand.split()
            filtered = [w for w in words if w.casefold() not in SUBJECT_IGNORE]
            if not filtered:
                continue
            candidate = " ".join(filtered[:2])
            if len(candidate) >= 2 and candidate.casefold() not in SUBJECT_IGNORE:
                return candidate
        return default_subject

    def extract(
        self,
        text: str | None,
        *,
        default_subject: str = "system",
        trust_tier: float = 0.75,
        provenance: str = "system1:deterministic",
        tags: Sequence[str] = (),
        ttl_seconds: float | None = None,
        source_trace_id: str = "",
        status: str = "active",
        now_iso: str | None = None,
    ) -> ExtractionResult:
        t0 = time.perf_counter()
        eff_now_iso = now_iso or utc_now_iso()
        expires_at_iso = (
            iso_after_seconds(ttl_seconds, base_iso=eff_now_iso)
            if ttl_seconds is not None
            else None
        )

        if not text or not text.strip():
            return ExtractionResult(
                expires_at_iso=expires_at_iso,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        clipped = unicodedata.normalize("NFKC", text[: self.max_input_chars])
        primary_subject = self._extract_subject(clipped, default_subject=default_subject)

        occupied_spans: list[tuple[int, int]] = []
        triples: list[TemporalSemanticTriple] = []
        seen_triples: set[tuple[str, str, str, bool]] = set()
        symbols: list[str] = []
        seen_symbols: set[str] = set()
        superseded_hints: list[tuple[str, str, str]] = []
        seen_hints: set[tuple[str, str, str]] = set()
        alias_seed_tokens: list[str] = []

        def add_symbol(sym: str) -> None:
            clean = sym.strip()
            key = clean.casefold()
            if clean and key not in seen_symbols:
                seen_symbols.add(key)
                symbols.append(clean)
            alias_seed_tokens.append(clean)

        def add_hint(subj: str, pred: str, old_obj: str) -> None:
            key = (subj.casefold(), pred.casefold(), old_obj.casefold())
            if old_obj and key not in seen_hints:
                seen_hints.add(key)
                superseded_hints.append((subj, pred, old_obj))

        def add_triple(
            subj: str,
            pred: str,
            obj: str,
            *,
            negated: bool = False,
            functional: bool | None = None,
        ) -> None:
            s_clean = subj.strip()
            p_clean = pred.strip().lower()
            o_clean = obj.strip().rstrip(".,;)")
            if (
                not s_clean
                or not p_clean
                or not o_clean
                or o_clean.casefold() in OBJECT_STOPLIST
            ):
                return
            is_func = is_functional_predicate(p_clean) if functional is None else functional
            dedup_key = (s_clean.casefold(), p_clean, o_clean.casefold(), negated)
            if dedup_key in seen_triples:
                return
            seen_triples.add(dedup_key)
            triples.append(
                TemporalSemanticTriple(
                    subject=s_clean,
                    predicate=p_clean,
                    obj=o_clean,
                    tags=tuple(tags),
                    functional=is_func,
                    negated=negated,
                    created_at_iso=eff_now_iso,
                    last_verified_iso=eff_now_iso,
                    valid_from_iso=eff_now_iso,
                    expires_at_iso=expires_at_iso,
                    trust_tier=float(trust_tier),
                    provenance=provenance,
                    source_trace_id=source_trace_id,
                    status=status,  # type: ignore[arg-type]
                )
            )
            alias_seed_tokens.extend((s_clean, o_clean))

        if primary_subject != default_subject:
            add_symbol(f"service:{primary_subject.casefold()}")

        # 1. URLs zuerst extrahieren und maskieren
        url_spans: list[tuple[int, int]] = []
        for m in RE_URL.finditer(clipped):
            url_val = m.group(0).rstrip(".,;)")
            url_spans.append(m.span())
            occupied_spans.append(m.span())
            add_symbol(f"url:{url_val}")
            add_triple(primary_subject, "has_url", url_val)

        text_no_urls = self._mask_spans(clipped, url_spans)

        # 2. IPv4-Adressen vor Versionen extrahieren und maskieren (10.0.0.5 != version:10.0.0)
        ip_spans: list[tuple[int, int]] = []
        for m in RE_IP.finditer(text_no_urls):
            ip_val = m.group(0)
            ip_spans.append(m.span())
            occupied_spans.append(m.span())
            add_symbol(f"ip:{ip_val}")
            add_triple(primary_subject, "has_ip", ip_val)

        text_masked = self._mask_spans(text_no_urls, ip_spans)

        # 3. Tickets (AUTH-123)
        for m in RE_TICKET.finditer(text_masked):
            ticket = m.group(1)
            occupied_spans.append(m.span())
            add_symbol(f"ticket:{ticket}")
            add_triple(primary_subject, "references_ticket", ticket)

        # 4. Umgebungsvariablen (nur mit _ oder $, nie AUTH aus AUTH-123)
        for m in RE_ENV.finditer(text_masked):
            env_name = m.group(1) or m.group(2)
            if env_name and env_name not in ENV_IGNORE:
                occupied_spans.append(m.span())
                add_symbol(f"env:{env_name}")
                add_triple(primary_subject, "uses_env", env_name)

        # 5. Dateipfade (Original-Case erhalten, kein tcp/ip oder und/oder)
        for m in RE_PATH.finditer(text_masked):
            path_val = m.group(1)
            if not path_val:
                continue
            occupied_spans.append(m.span(1))
            add_symbol(f"path:{path_val}")
            add_triple(primary_subject, "has_path", path_val)

        # 6. Port-Regeln VOR Tech-Regeln mit Span-Overlap-Schutz & superseded_hints
        for m in RULE_PORT.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            if m.group(1) and m.group(2):
                old_p, new_p = m.group(1), m.group(2)
            elif m.group(3) and m.group(4):
                new_p, old_p = m.group(3), m.group(4)
            elif m.group(5) and m.group(6):
                old_p, new_p = m.group(5), m.group(6)
            else:
                new_p, old_p = m.group(7), m.group(8)
            occupied_spans.append(span)
            add_symbol(f"port:{new_p}")
            add_triple(primary_subject, "uses_port", new_p, functional=True)
            add_hint(primary_subject, "uses_port", old_p)

        for m in RE_PORT.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            port_val = m.group(1) or m.group(2)
            if port_val:
                occupied_spans.append(span)
                add_symbol(f"port:{port_val}")
                add_triple(primary_subject, "uses_port", port_val, functional=True)

        # 7. Versionen (nach IP/URL/Path-Maskierung)
        for m in RE_VERSION.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            ver = m.group(0).lstrip("vV")
            occupied_spans.append(span)
            add_symbol(f"version:{ver}")
            add_triple(primary_subject, "has_version", ver)

        # 8. Negationen & Ersetzungen (replaces / no_longer_uses)
        for m in RULE_REPLACES.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            if m.group("subj") and m.group("old"):
                s_val = " ".join(m.group("subj").split()[:2])
                o_val = m.group("old")
                if s_val.casefold() not in SUBJECT_IGNORE and o_val.casefold() not in OBJECT_STOPLIST:
                    occupied_spans.append(span)
                    add_triple(s_val, "replaces", o_val, functional=False)
            elif m.group("neg_subj") and m.group("neg_obj"):
                s_val = " ".join(m.group("neg_subj").split()[:2])
                o_val = m.group("neg_obj")
                if s_val.casefold() in SUBJECT_IGNORE:
                    s_val = primary_subject
                if o_val.casefold() not in OBJECT_STOPLIST:
                    occupied_spans.append(span)
                    add_triple(s_val, "no_longer_uses", o_val, negated=True, functional=False)

        # 9. Technologie-Regel (nach Port-Regeln, inkl. Negationsfenster)
        for m in RULE_TECH.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            tech = m.group(1)
            prefix_ctx = text_masked[max(0, span[0] - 48) : span[0]]
            occupied_spans.append(span)
            if _NEGATION_WINDOW_RE.search(prefix_ctx):
                add_triple(primary_subject, "no_longer_uses", tech, negated=True, functional=False)
            else:
                add_symbol(f"tech:{tech.casefold()}")
                add_triple(primary_subject, "uses_tech", tech, functional=False)

        # 10. Ort / Eigentümer / Key=Value (= oder ->, niemals :)
        for m in RULE_LOCATED.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            loc = m.group(1).strip().rstrip(".,;)")
            if loc.casefold() not in OBJECT_STOPLIST:
                occupied_spans.append(span)
                add_symbol(f"loc:{loc}")
                add_triple(primary_subject, "located_in", loc, functional=True)

        for m in RULE_OWNS.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            owner = " ".join(m.group(1).split()[:2])
            owned = m.group(2).rstrip(".,;)")
            if owner.casefold() not in SUBJECT_IGNORE and owned.casefold() not in OBJECT_STOPLIST:
                occupied_spans.append(span)
                add_triple(owner, "owns", owned, functional=False)

        for m in RULE_KV.finditer(text_masked):
            span = m.span()
            if self._overlaps(span, occupied_spans):
                continue
            k_val = m.group(1).strip()
            v_val = m.group(2).strip().rstrip(".,;)")
            if k_val and v_val and v_val.casefold() not in OBJECT_STOPLIST:
                occupied_spans.append(span)
                add_symbol(f"{k_val}:{v_val}")
                add_triple(k_val, "has_value", v_val, functional=True)

        # Wörter aus dem Text ebenfalls für Alias-Erkennung einspeisen
        for word in re.findall(r"[\w\-]+", clipped):
            alias_seed_tokens.append(word)

        aliases = expand_aliases(alias_seed_tokens)
        for al in aliases:
            if al.casefold() not in seen_symbols:
                seen_symbols.add(al.casefold())
                symbols.append(al)

        return ExtractionResult(
            triples=tuple(triples),
            symbols=tuple(symbols),
            aliases=tuple(aliases),
            superseded_hints=tuple(superseded_hints),
            expires_at_iso=expires_at_iso,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
