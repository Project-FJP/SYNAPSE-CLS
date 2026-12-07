from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import urllib.request
from typing import Protocol

from synapse_cls import (
    CONTENT_DIM,
    SEMANTIC_DIM,
    SEMANTIC_OFFSET,
    SYMBOLIC_DIM,
    TOTAL_DIM,
    SDR,
    k_wta_select,
)

__all__ = [
    "SYMBOLIC_DIM",
    "SEMANTIC_OFFSET",
    "SEMANTIC_DIM",
    "CONTENT_DIM",
    "TOTAL_DIM",
    "TextEmbedder",
    "CharNGramFallbackEmbedder",
    "HybridSemanticEmbedder",
    "FlyHashProjector",
    "SemanticSDREncoder",
]


class TextEmbedder(Protocol):
    dim: int
    backend_name: str

    def embed(self, text: str) -> list[float]: ...


_STOPWORDS = frozenset(
    {
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer",
        "in", "im", "am", "an", "auf", "aus", "bei", "mit", "nach", "von", "zu", "zum", "zur",
        "hat", "haben", "ist", "sind", "war", "waren", "wird", "werden", "und", "oder", "für",
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "on", "in", "at", "by",
        "for", "from", "of", "to", "with", "and", "or", "that", "this", "it",
    }
)


class CharNGramFallbackEmbedder:
    """Zero-Dependency-Fallback: Multi-Probe Signed CountSketch über Stems, Wörter und Char-3/4-Gramme."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.backend_name = "char_ngram_fallback"

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        norm_text = re.sub(r"\s+", " ", text.strip().lower())
        if not norm_text:
            return vec

        tokens: list[tuple[str, float]] = []
        raw_words = re.findall(r"[a-z0-9äöüß_:-]+", norm_text)
        words = [w for w in raw_words if w not in _STOPWORDS] or raw_words
        for w in words:
            tokens.append((f"w:{w}", 1.2))
            if len(w) >= 4:
                tokens.append((f"p4:{w[:4]}", 3.0))
            if len(w) >= 5:
                tokens.append((f"p5:{w[:5]}", 1.5))
            padded = f"<{w}>"
            for n, wt in ((3, 0.4), (4, 0.35)):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        tokens.append((f"g{n}:{padded[i:i+n]}", wt))

        for tok, weight in tokens:
            for probe in range(6):
                digest = hashlib.blake2b(f"{tok}#{probe}".encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


class HybridSemanticEmbedder:
    """
    Wählt automatisch das beste verfügbare Embedding-Backend:
    1) fastembed (lokal, schnell, offline)
    2) Gemini / OpenAI Embeddings (falls API-Key gesetzt & prefer_remote=True)
    3) CharNGramFallbackEmbedder (immer verfügbar)
    """

    def __init__(
        self,
        local_model: str = "BAAI/bge-small-en-v1.5",
        prefer_remote: bool = False,
    ) -> None:
        self._fallback = CharNGramFallbackEmbedder(dim=384)
        self._fastembed_model = None
        self.dim = 384
        self.backend_name = self._fallback.backend_name
        self.prefer_remote = prefer_remote

        try:
            from fastembed import TextEmbedding  # type: ignore

            self._fastembed_model = TextEmbedding(model_name=local_model)
            probe = next(iter(self._fastembed_model.embed(["probe"])))
            self.dim = len(probe)
            self.backend_name = f"fastembed:{local_model}"
        except Exception:
            self._fastembed_model = None

    def embed(self, text: str) -> list[float]:
        if self._fastembed_model is not None:
            vec = next(iter(self._fastembed_model.embed([text])))
            return [float(x) for x in vec]

        if self.prefer_remote:
            gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
            if gemini_key:
                try:
                    return self._embed_gemini(text, gemini_key)
                except Exception:
                    pass
            openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
            if openai_key:
                try:
                    return self._embed_openai(text, openai_key)
                except Exception:
                    pass

        return self._fallback.embed(text)

    def _embed_gemini(self, text: str, api_key: str) -> list[float]:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"text-embedding-004:embedContent?key={api_key}"
        )
        body = {"content": {"parts": [{"text": text}]}}
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vals = [float(x) for x in data["embedding"]["values"]]
        self.dim = len(vals)
        self.backend_name = "gemini:text-embedding-004"
        return vals

    def _embed_openai(self, text: str, api_key: str) -> list[float]:
        base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        body = {"model": "text-embedding-3-small", "input": text}
        req = urllib.request.Request(
            f"{base}/embeddings",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        vals = [float(x) for x in data["data"][0]["embedding"]]
        self.dim = len(vals)
        self.backend_name = "openai:text-embedding-3-small"
        return vals


class FlyHashProjector:
    """
    Bio-inspirierte LSH-Projektion (Dasgupta, Stevens, Navlakha 2017):
    Zentriert dichte Embeddings, expandiert über spärliche signierte Zufallskonnektivität
    in den Semantik-Subraum [3072..6143] (~6% Aktivität) und wählt per k-WTA die Top-k Bits.
    """

    def __init__(
        self,
        input_dim: int = 384,
        output_offset: int = SEMANTIC_OFFSET,
        output_dim: int = SEMANTIC_DIM,
        k_active: int = 32,
        fan_in_ratio: float = 0.125,
        expansion_pools: int = 512,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.output_offset = output_offset
        self.output_dim = output_dim
        self.k_active = k_active
        self.fan_in_ratio = fan_in_ratio
        self.expansion_pools = min(output_dim, max(k_active * 4, expansion_pools))
        self.seed = seed
        self.fan_in = max(8, int(input_dim * fan_in_ratio))
        self.slots, self.projections = self._build_projections()

    def _build_projections(self) -> tuple[list[int], list[tuple[tuple[int, float], ...]]]:
        rng = random.Random(self.seed)
        slots = sorted(rng.sample(range(self.output_dim), self.expansion_pools))
        all_inputs = list(range(self.input_dim))
        sample_n = min(self.fan_in, self.input_dim)
        projections = [
            tuple((idx, rng.choice((-1.0, 1.0))) for idx in rng.sample(all_inputs, sample_n))
            for _ in range(self.expansion_pools)
        ]
        return slots, projections

    def project(self, dense_vec: list[float]) -> SDR:
        if not dense_vec:
            return SDR(indices=frozenset(), dim=TOTAL_DIM, weights={})
        if len(dense_vec) != self.input_dim:
            self.input_dim = len(dense_vec)
            self.fan_in = max(8, int(self.input_dim * self.fan_in_ratio))
            self.slots, self.projections = self._build_projections()

        # Mittelwertzentrierung ist entscheidend für ausgewogene FlyHash-Bitverteilung
        mean_val = sum(dense_vec) / len(dense_vec)
        centered = [v - mean_val for v in dense_vec]
        if all(abs(v) < 1e-12 for v in centered):
            return SDR(indices=frozenset(), dim=TOTAL_DIM, weights={})

        scores: dict[int, float] = {}
        for out_local, weighted_inputs in zip(self.slots, self.projections):
            act = sum(sgn * centered[i] for i, sgn in weighted_inputs)
            if act > 0.0:
                scores[self.output_offset + out_local] = act

        return k_wta_select(scores, k=self.k_active, dimension=TOTAL_DIM)


class SemanticSDREncoder:
    """Fassade für Embeddings + FlyHash -> SDR im Subraum [3072..6143]."""

    def __init__(self, embedder: TextEmbedder | None = None, k_active: int = 32) -> None:
        self.embedder = embedder or HybridSemanticEmbedder()
        self.projector = FlyHashProjector(input_dim=self.embedder.dim, k_active=k_active)

    def encode_text(self, text: str) -> SDR:
        vec = self.embedder.embed(text)
        return self.projector.project(vec)
