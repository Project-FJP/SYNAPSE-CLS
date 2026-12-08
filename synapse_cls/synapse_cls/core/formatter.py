from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from synapse_cls.core.temporal_models import TemporalSemanticTriple
from synapse_cls.models import SemanticTriple


def count_tokens_approx(text: str) -> int:
    """Misst Tokenzahl exakt über tiktoken (`cl100k_base`) oder per robuster Heuristik."""
    if not text:
        return 0
    try:
        import tiktoken  # type: ignore[import-not-found]

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, math.ceil(len(text) / 3.6))


def _normalize_triple_dicts(
    triples: Sequence[TemporalSemanticTriple | SemanticTriple | Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in triples:
        if isinstance(item, TemporalSemanticTriple):
            rows.append(
                {
                    "subject": item.subject,
                    "predicate": item.predicate,
                    "object": item.obj,
                    "status": item.status,
                    "trust": round(float(item.trust_tier), 2),
                }
            )
        elif isinstance(item, SemanticTriple):
            rows.append(
                {
                    "subject": item.subject,
                    "predicate": item.predicate,
                    "object": item.object,
                    "status": "active",
                    "trust": round(float(item.confidence), 2),
                }
            )
        else:
            rows.append(
                {
                    "subject": str(item.get("subject", "")),
                    "predicate": str(item.get("predicate", "")),
                    "object": str(item.get("object", item.get("obj", ""))),
                    "status": str(item.get("status", "active")),
                    "trust": round(float(item.get("trust_tier", item.get("confidence", 1.0))), 2),
                }
            )
    return rows


def to_json(
    triples: Sequence[TemporalSemanticTriple | SemanticTriple | Mapping[str, Any]],
) -> str:
    rows = _normalize_triple_dicts(triples)
    return json.dumps({"triples": rows}, ensure_ascii=False, indent=2)


def to_markdown(
    triples: Sequence[TemporalSemanticTriple | SemanticTriple | Mapping[str, Any]],
) -> str:
    rows = _normalize_triple_dicts(triples)
    if not rows:
        return "_Keine Fakten._"
    lines = [
        f"- **{r['subject']}** `{r['predicate']}` {r['object']} ({r['status']}, {r['trust']})"
        for r in rows
    ]
    return "\n".join(lines)


def _yaml_scalar(value: Any) -> str:
    s = str(value)
    if any(ch in s for ch in (":", "#", "{", "}", "[", "]", ",")) or s.startswith((" ", "-", "*")):
        escaped = s.replace('"', '\\"')
        return f'"{escaped}"'
    return s


def to_yaml(
    triples: Sequence[TemporalSemanticTriple | SemanticTriple | Mapping[str, Any]],
) -> str:
    rows = _normalize_triple_dicts(triples)
    if not rows:
        return "triples: []"
    lines = ["triples:"]
    for r in rows:
        lines.append(f"  - s: {_yaml_scalar(r['subject'])}")
        lines.append(f"    p: {_yaml_scalar(r['predicate'])}")
        lines.append(f"    o: {_yaml_scalar(r['object'])}")
        lines.append(f"    st: {_yaml_scalar(r['status'])}")
        lines.append(f"    tr: {r['trust']}")
    return "\n".join(lines)


def to_toon(
    triples: Sequence[TemporalSemanticTriple | SemanticTriple | Mapping[str, Any]],
) -> str:
    """Kompaktes Token-Oriented Object Notation (TOON) für gleichförmige Fakten-Tabellen."""
    rows = _normalize_triple_dicts(triples)
    if not rows:
        return "triples[0]{subject,predicate,object,status,trust}:"
    header = f"triples[{len(rows)}]{{subject,predicate,object,status,trust}}:"
    lines = [header]
    for r in rows:
        vals = [
            str(r["subject"]).replace(",", ";"),
            str(r["predicate"]).replace(",", ";"),
            str(r["object"]).replace(",", ";"),
            str(r["status"]),
            str(r["trust"]),
        ]
        lines.append("  " + ",".join(vals))
    return "\n".join(lines)


def format_memory_output(
    triples: Sequence[TemporalSemanticTriple | SemanticTriple | Mapping[str, Any]],
    mode: Literal["auto", "markdown", "yaml", "json", "toon"] = "auto",
    purpose: str = "rules_or_briefing",
) -> dict[str, Any]:
    """Formatiert Fakten adaptiv mit Token-Budget-Messung gegen JSON-Baseline."""
    renderers = {
        "json": to_json,
        "markdown": to_markdown,
        "yaml": to_yaml,
        "toon": to_toon,
    }
    baseline_json = to_json(triples)
    baseline_tokens = max(1, count_tokens_approx(baseline_json))

    if mode != "auto":
        if mode not in renderers:
            raise ValueError(f"Unbekanntes Ausgabeformat: {mode!r}")
        chosen_fmt = mode
        content = renderers[chosen_fmt](triples)
    elif purpose == "tool_call":
        chosen_fmt = "json"
        content = baseline_json
    elif purpose == "nested_config":
        chosen_fmt = "yaml"
        content = to_yaml(triples)
    elif purpose == "uniform_table" and len(triples) >= 5:
        candidates = {fmt: renderers[fmt](triples) for fmt in ("json", "markdown", "yaml", "toon")}
        chosen_fmt = min(
            ("toon", "markdown", "yaml", "json"),
            key=lambda fmt: count_tokens_approx(candidates[fmt]),
        )
        content = candidates[chosen_fmt]
    else:
        candidates = {fmt: renderers[fmt](triples) for fmt in ("markdown", "yaml", "json")}
        chosen_fmt = min(
            ("markdown", "yaml", "json"),
            key=lambda fmt: count_tokens_approx(candidates[fmt]),
        )
        content = candidates[chosen_fmt]

    tokens = count_tokens_approx(content)
    savings_pct = round(((baseline_tokens - tokens) / float(baseline_tokens)) * 100.0, 2)
    return {
        "format": chosen_fmt,
        "tokens": tokens,
        "json_baseline_tokens": baseline_tokens,
        "token_savings_vs_json_pct": savings_pct,
        "content": content,
    }
