from __future__ import annotations

import hashlib
import inspect
import re
import struct
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse_cls.core.fast_extractor import expand_aliases
from synapse_cls.core.quantum_math import LowRankTensorProjector

_WORD_RE = re.compile(r"[a-z0-9äöüß_]+", re.IGNORECASE)


def blake2b_u64(token: str, personalization: bytes = b"SYN_EMB1") -> int:
    digest = hashlib.blake2b(
        token.encode("utf-8"),
        digest_size=8,
        person=personalization,
    ).digest()
    return struct.unpack("<Q", digest)[0]


_blake2b_u64 = blake2b_u64


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


class CharNGramFallbackEmbedder:
    """Deterministischer Offline-Embedder über Wörter, Bi-Gramme, Char-N-Gramme und Domänen-Aliase."""

    backend_name: str = "char_ngram_fallback"

    def __init__(self, dim: int = 384, ngram_min: int = 3, ngram_max: int = 4) -> None:
        if dim <= 0:
            raise ValueError("dim muss positiv sein.")
        if ngram_min > ngram_max:
            raise ValueError("ngram_min darf nicht größer als ngram_max sein.")
        self.dim = int(dim)
        self.ngram_min = int(ngram_min)
        self.ngram_max = int(ngram_max)

    @staticmethod
    def _normalize_text(text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        return " ".join(normalized.split())

    def embed(self, text: str, aliases: Sequence[str] | None = None) -> np.ndarray:
        norm_text = self._normalize_text(text or "")
        vec = np.zeros(self.dim, dtype=np.float32)
        words = _WORD_RE.findall(norm_text) if norm_text else []
        if not words and norm_text:
            words = norm_text.split()

        auto_aliases = expand_aliases(words) if words else []
        merged_aliases = list(dict.fromkeys([*(aliases or ()), *auto_aliases]))

        if not words and not merged_aliases:
            return vec

        features: list[tuple[str, float]] = []
        for w in words:
            features.append((f"w:{w}", 2.0))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i + 1]}", 1.5))
        for w in words:
            padded = f"<{w}>"
            w_len = len(padded)
            for n in range(self.ngram_min, self.ngram_max + 1):
                if w_len < n:
                    continue
                for start in range(w_len - n + 1):
                    features.append((f"c{n}:{padded[start : start + n]}", 0.75))
        for al in merged_aliases:
            clean_al = self._normalize_text(str(al)).replace(":", "_")
            if clean_al:
                features.append((f"al:{clean_al}", 1.8))

        if not features:
            return vec

        buf = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in features:
            h = blake2b_u64(feat, personalization=b"SYN_EMB1")
            idx = int(h % self.dim)
            sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
            buf[idx] += sign * weight

        return _l2_normalize(buf)


class OnnxMiniLMEmbedder:
    """Optionales lokales ONNX-MiniLM/BGE-Embedding mit stillem deterministischem N-Gramm-Fallback."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        local_files_only: bool = True,
        backend: str = "auto",
        dim: int = 384,
    ) -> None:
        self.model_name = str(model_name)
        self.local_files_only = bool(local_files_only)
        self.requested_backend = str(backend).strip().lower() or "auto"
        self.dim = int(dim)
        self._fallback = CharNGramFallbackEmbedder(dim=self.dim)
        self._onnx_model: Any | None = None
        self.backend_name: str = "char_ngram_fallback"
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_backend == "ngram":
            self._onnx_model = None
            self.backend_name = "char_ngram_fallback"
            return

        if self.requested_backend not in {"auto", "onnx"}:
            self._onnx_model = None
            self.backend_name = "char_ngram_fallback"
            return

        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except Exception:
            self._onnx_model = None
            self.backend_name = "char_ngram_fallback"
            return

        try:
            sig = inspect.signature(TextEmbedding.__init__)
            kwargs: dict[str, Any] = {}
            if "local_files_only" in sig.parameters:
                kwargs["local_files_only"] = self.local_files_only
            if "model_name" in sig.parameters:
                model = TextEmbedding(model_name=self.model_name, **kwargs)
            else:
                model = TextEmbedding(self.model_name, **kwargs)
            self._onnx_model = model
            self.backend_name = "onnx"
        except Exception:
            self._onnx_model = None
            self.backend_name = "char_ngram_fallback"

    def embed(self, text: str, aliases: Sequence[str] | None = None) -> np.ndarray:
        norm_text = " ".join(unicodedata.normalize("NFKC", text or "").split())
        if not norm_text and not aliases:
            return np.zeros(self.dim, dtype=np.float32)

        if self._onnx_model is not None:
            try:
                alias_suffix = " ".join(str(a).replace(":", " ") for a in (aliases or ()))
                combined = f"{norm_text} {alias_suffix}".strip()
                first_vec = next(iter(self._onnx_model.embed([combined])))
                arr = np.asarray(first_vec, dtype=np.float32).reshape(-1)
                if arr.shape[0] > self.dim:
                    arr = arr[: self.dim]
                elif arr.shape[0] < self.dim:
                    padded = np.zeros(self.dim, dtype=np.float32)
                    padded[: arr.shape[0]] = arr
                    arr = padded
                return _l2_normalize(arr)
            except Exception:
                # Falls ONNX-Laufzeit oder lokaler Modell-Cache beim Inferenz-Aufruf versagt: stiller Fallback
                self._onnx_model = None
                self.backend_name = "char_ngram_fallback"

        return self._fallback.embed(norm_text, aliases=aliases)


class FlyHashProjector:
    """Deterministischer FlyHash- / Low-Rank-Tensor-Projektor mit Mittelwert-Zentrierung und k-WTA."""

    def __init__(
        self,
        in_dim: int = 384,
        out_dim: int = 3072,
        k_active: int = 32,
        use_low_rank: bool = False,
        seed: int = 17,
        bond_rank: int = 24,
        bit_offset: int = 3072,
        density: float = 0.10,
    ) -> None:
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("in_dim und out_dim müssen positiv sein.")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.k_active = max(1, min(int(k_active), self.out_dim))
        self.use_low_rank = bool(use_low_rank)
        self.seed = int(seed)
        self.bond_rank = max(1, min(int(bond_rank), self.in_dim, self.out_dim))
        self.bit_offset = int(bit_offset)
        self.density = float(density)
        self.fan_in = max(1, min(self.in_dim, int(round(self.in_dim * self.density))))

        self._low_rank_projector: LowRankTensorProjector | None = None
        self._conn_indices: np.ndarray | None = None
        self._conn_signs: np.ndarray | None = None

        if self.use_low_rank:
            self._low_rank_projector = LowRankTensorProjector(
                in_dim=self.in_dim,
                out_dim=self.out_dim,
                bond_rank=self.bond_rank,
                seed=self.seed,
            )
        else:
            rng = np.random.Generator(np.random.PCG64(self.seed))
            noise = rng.random((self.out_dim, self.in_dim), dtype=np.float32)
            self._conn_indices = np.argpartition(noise, self.fan_in, axis=1)[:, : self.fan_in].astype(np.uint16)
            self._conn_signs = np.where(
                rng.random((self.out_dim, self.fan_in), dtype=np.float32) >= 0.5,
                np.float32(1.0),
                np.float32(-1.0),
            )

    @property
    def compression_ratio(self) -> float:
        if self._low_rank_projector is not None:
            return self._low_rank_projector.compression_ratio
        return 1.0

    def project(self, x: np.ndarray) -> np.ndarray:
        vec = np.asarray(x, dtype=np.float32)
        if vec.shape != (self.in_dim,):
            raise ValueError(f"Erwartet Vektor der Form ({self.in_dim},), erhalten: {vec.shape}")
        if not np.any(vec):
            return np.empty(0, dtype=np.uint16)

        centered = vec - float(np.mean(vec))
        if self.use_low_rank and self._low_rank_projector is not None:
            y = self._low_rank_projector.project(centered)
        else:
            assert self._conn_indices is not None and self._conn_signs is not None
            y = (centered[self._conn_indices] * self._conn_signs).sum(axis=1, dtype=np.float32)

        top_local = np.argpartition(y, -self.k_active)[-self.k_active :]
        ordered = sorted(
            (int(idx) for idx in top_local),
            key=lambda idx: (-float(y[idx]), idx),
        )[: self.k_active]
        selected = np.asarray(ordered, dtype=np.uint16) + np.uint16(self.bit_offset)
        selected.sort()
        return selected


class HybridSemanticSDREncoder:
    """Semantischer Encoder mit optionalem ONNX-MiniLM/BGE, FlyHash/Low-Rank-Projektion & LRU-Cache."""

    def __init__(
        self,
        semantic_backend: str = "auto",
        semantic_model_name: str = "BAAI/bge-small-en-v1.5",
        semantic_local_files_only: bool = True,
        use_low_rank_projection: bool = False,
        low_rank_bond_dim: int = 24,
        embed_dim: int = 384,
        out_dim: int = 3072,
        k_active: int = 32,
        seed: int = 17,
        bit_offset: int = 3072,
        density: float = 0.10,
        max_cache_size: int = 2048,
    ) -> None:
        self._lock = threading.RLock()
        self.semantic_backend = str(semantic_backend)
        self.semantic_model_name = str(semantic_model_name)
        self.semantic_local_files_only = bool(semantic_local_files_only)
        self.use_low_rank_projection = bool(use_low_rank_projection)
        self.low_rank_bond_dim = int(low_rank_bond_dim)
        self.embed_dim = int(embed_dim)
        self.out_dim = int(out_dim)
        self.k_active = int(k_active)
        self.seed = int(seed)
        self.bit_offset = int(bit_offset)
        self.density = float(density)
        self.max_cache_size = max(16, int(max_cache_size))

        self._cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
        self._embedder = OnnxMiniLMEmbedder(
            model_name=self.semantic_model_name,
            local_files_only=self.semantic_local_files_only,
            backend=self.semantic_backend,
            dim=self.embed_dim,
        )
        self._projector = FlyHashProjector(
            in_dim=self.embed_dim,
            out_dim=self.out_dim,
            k_active=self.k_active,
            use_low_rank=self.use_low_rank_projection,
            seed=self.seed,
            bond_rank=self.low_rank_bond_dim,
            bit_offset=self.bit_offset,
            density=self.density,
        )

    @property
    def backend_name(self) -> str:
        with self._lock:
            return self._embedder.backend_name

    @property
    def low_rank_enabled(self) -> bool:
        with self._lock:
            return self.use_low_rank_projection

    @property
    def compression_ratio(self) -> float:
        with self._lock:
            return self._projector.compression_ratio

    @property
    def cache_size(self) -> int:
        with self._lock:
            return len(self._cache)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def reconfigure(
        self,
        *,
        semantic_backend: str | None = None,
        semantic_model_name: str | None = None,
        semantic_local_files_only: bool | None = None,
        use_low_rank_projection: bool | None = None,
        low_rank_bond_dim: int | None = None,
        k_active: int | None = None,
    ) -> None:
        with self._lock:
            if semantic_backend is not None:
                self.semantic_backend = str(semantic_backend)
            if semantic_model_name is not None:
                self.semantic_model_name = str(semantic_model_name)
            if semantic_local_files_only is not None:
                self.semantic_local_files_only = bool(semantic_local_files_only)
            if use_low_rank_projection is not None:
                self.use_low_rank_projection = bool(use_low_rank_projection)
            if low_rank_bond_dim is not None:
                self.low_rank_bond_dim = int(low_rank_bond_dim)
            if k_active is not None:
                self.k_active = int(k_active)

            self._embedder = OnnxMiniLMEmbedder(
                model_name=self.semantic_model_name,
                local_files_only=self.semantic_local_files_only,
                backend=self.semantic_backend,
                dim=self.embed_dim,
            )
            self._projector = FlyHashProjector(
                in_dim=self.embed_dim,
                out_dim=self.out_dim,
                k_active=self.k_active,
                use_low_rank=self.use_low_rank_projection,
                seed=self.seed,
                bond_rank=self.low_rank_bond_dim,
                bit_offset=self.bit_offset,
                density=self.density,
            )
            self._cache.clear()

    def encode(
        self,
        text: str | None,
        aliases: Sequence[str] | None = None,
    ) -> np.ndarray:
        norm_text = " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())
        norm_aliases = tuple(
            dict.fromkeys(
                " ".join(unicodedata.normalize("NFKC", str(a)).casefold().split())
                for a in (aliases or ())
                if str(a).strip()
            )
        )
        if not norm_text and not norm_aliases:
            return np.empty(0, dtype=np.uint16)

        with self._lock:
            cache_key = (
                norm_text,
                norm_aliases,
                self._embedder.backend_name,
                self.semantic_model_name,
                self.use_low_rank_projection,
                self.low_rank_bond_dim,
                self.k_active,
                self.out_dim,
                self.bit_offset,
            )
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached.copy()

            emb = self._embedder.embed(norm_text, aliases=norm_aliases)
            bits = self._projector.project(emb)
            self._cache[cache_key] = bits
            self._cache.move_to_end(cache_key)
            while len(self._cache) > self.max_cache_size:
                self._cache.popitem(last=False)
            return bits.copy()
