from __future__ import annotations

import datetime as dt
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

from synapse_cls.config import SynapseConfig
from synapse_cls.core.semantic_encoder import HybridSemanticSDREncoder, blake2b_u64
from synapse_cls.models import ContextMetadata, SDREncodingResult, SemanticTriple

_KV_TOKEN_RE = re.compile(r"\b([a-zA-Z0-9_\-\.]{1,32}:[a-zA-Z0-9_\-\./:@]{1,64})\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_WORD_RE = re.compile(r"[a-z0-9äöüß_]+", re.IGNORECASE)


def pack_bits(active_bits: Sequence[int] | np.ndarray, total_bits: int = 8192) -> bytes:
    if total_bits % 8 != 0:
        raise ValueError("total_bits muss durch 8 teilbar sein.")
    arr = np.zeros(total_bits, dtype=np.uint8)
    if len(active_bits) > 0:
        idx = np.asarray(active_bits, dtype=np.int64)
        if np.any((idx < 0) | (idx >= total_bits)):
            raise ValueError(f"Bit-Indizes müssen im Bereich [0, {total_bits - 1}] liegen.")
        arr[idx] = 1
    return np.packbits(arr, bitorder="big").tobytes()


def unpack_bits(sdr_blob: bytes, total_bits: int = 8192) -> np.ndarray:
    expected_bytes = total_bits // 8
    if len(sdr_blob) != expected_bytes:
        raise ValueError(f"Erwartet {expected_bytes} Bytes, erhalten: {len(sdr_blob)}")
    packed = np.frombuffer(sdr_blob, dtype=np.uint8)
    unpacked = np.unpackbits(packed, bitorder="big")
    return np.flatnonzero(unpacked).astype(np.uint16)


def sdr_jaccard_overlap(
    bits_a: Sequence[int] | set[int] | np.ndarray,
    bits_b: Sequence[int] | set[int] | np.ndarray,
) -> float:
    """Berechnet die Jaccard-Überlappung |A ∩ B| / |A ∪ B| zweier aktiver SDR-Bitmengen."""
    set_a = {int(b) for b in (bits_a.tolist() if isinstance(bits_a, np.ndarray) else bits_a)}
    set_b = {int(b) for b in (bits_b.tolist() if isinstance(bits_b, np.ndarray) else bits_b)}
    union_len = len(set_a | set_b)
    if union_len == 0:
        return 0.0
    return len(set_a & set_b) / float(union_len)


def sdr_recall_overlap(
    query_bits: Sequence[int] | set[int] | np.ndarray,
    target_bits: Sequence[int] | set[int] | np.ndarray,
) -> float:
    """Berechnet den Abruf-Overlap |Q ∩ T| / |Q| zweier aktiver SDR-Bitmengen."""
    set_q = {int(b) for b in (query_bits.tolist() if isinstance(query_bits, np.ndarray) else query_bits)}
    if not set_q:
        return 0.0
    set_t = {int(b) for b in (target_bits.tolist() if isinstance(target_bits, np.ndarray) else target_bits)}
    return len(set_q & set_t) / float(len(set_q))


@runtime_checkable
class FeatureVectorizer(Protocol):
    @property
    def dimension(self) -> int: ...

    def vectorize(self, text: str) -> np.ndarray: ...


class SignedNGramFeatureVectorizer:
    """Deterministischer, lokal laufender Feature-Hasher über Wörter, Bi-Gramme und Char-N-Gramme."""

    def __init__(self, dimension: int = 1024, ngram_min: int = 3, ngram_max: int = 5) -> None:
        if dimension <= 0:
            raise ValueError("dimension muss positiv sein.")
        if ngram_min > ngram_max:
            raise ValueError("ngram_min darf nicht größer als ngram_max sein.")
        self._dim = dimension
        self._ngram_min = ngram_min
        self._ngram_max = ngram_max

    @property
    def dimension(self) -> int:
        return self._dim

    @staticmethod
    def _normalize_text(text: str) -> str:
        normalized = unicodedata.normalize("NFKC", text).lower()
        return " ".join(normalized.split())

    def vectorize(self, text: str) -> np.ndarray:
        norm_text = self._normalize_text(text)
        vec = np.zeros(self._dim, dtype=np.float32)
        if not norm_text:
            return vec

        words = _WORD_RE.findall(norm_text)
        if not words:
            words = norm_text.split()

        features: list[tuple[str, float]] = []
        for w in words:
            features.append((f"w:{w}", 2.0))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i + 1]}", 1.5))
        for w in words:
            padded = f"<{w}>"
            w_len = len(padded)
            for n in range(self._ngram_min, self._ngram_max + 1):
                if w_len < n:
                    continue
                for start in range(w_len - n + 1):
                    features.append((f"c{n}:{padded[start : start + n]}", 0.75))

        if not features:
            return vec

        buf = [0.0] * self._dim
        dim = self._dim
        for feat, weight in features:
            h = blake2b_u64(feat, personalization=b"SYN_FEAT")
            idx = h % dim
            sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
            buf[idx] += sign * weight

        vec = np.asarray(buf, dtype=np.float32)
        l2 = float(np.linalg.norm(vec))
        if l2 > 0.0:
            vec /= l2
        return vec


class FlyHash:
    """Spärliche zufällige Expansion-Projektion mit Zentrierung und Top-k-WTA."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        k: int,
        density: float = 0.10,
        seed: int = 0x51A95E01,
        bit_offset: int = 3072,
    ) -> None:
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.k = min(k, output_dim)
        self.bit_offset = bit_offset
        self.fan_in = max(1, min(input_dim, int(round(input_dim * density))))

        rng = np.random.Generator(np.random.PCG64(seed))
        noise = rng.random((output_dim, input_dim), dtype=np.float32)
        self._conn_indices = np.argpartition(noise, self.fan_in, axis=1)[:, : self.fan_in].astype(np.uint16)

    def project(self, x: np.ndarray) -> np.ndarray:
        if x.shape != (self.input_dim,):
            raise ValueError(f"Erwartet Eingabevektor der Form ({self.input_dim},), erhalten: {x.shape}")
        if not np.any(x):
            return np.empty(0, dtype=np.uint16)

        x_centered = x.astype(np.float32, copy=False) - float(np.mean(x))
        y = x_centered[self._conn_indices].sum(axis=1, dtype=np.float32)

        top_local = np.argpartition(y, -self.k)[-self.k :]
        ordered = sorted(
            (int(idx) for idx in top_local),
            key=lambda idx: (-float(y[idx]), idx),
        )[: self.k]
        selected = np.asarray(ordered, dtype=np.uint16) + np.uint16(self.bit_offset)
        selected.sort()
        return selected


class SDREncoder:
    """Kanonischer 8.192-Bit-SDR-Encoder mit strikt getrennten Subraum-Budgets."""

    def __init__(
        self,
        config: SynapseConfig | None = None,
        vectorizer: FeatureVectorizer | None = None,
    ) -> None:
        self.config = config or SynapseConfig()
        self._has_custom_vectorizer = vectorizer is not None
        self._vectorizer: FeatureVectorizer | None = vectorizer
        if self._vectorizer is not None and self._vectorizer.dimension != self.config.feature_dim:
            raise ValueError("Vectorizer-Dimension stimmt nicht mit config.feature_dim überein.")
        self._fly_hash: FlyHash | None = (
            FlyHash(
                input_dim=self.config.feature_dim,
                output_dim=self.config.semantic_size,
                k=self.config.semantic_k,
                density=self.config.fly_projection_density,
                seed=self.config.fly_seed,
                bit_offset=self.config.semantic_start,
            )
            if self._has_custom_vectorizer
            else None
        )
        self.semantic_encoder = HybridSemanticSDREncoder(
            semantic_backend=self.config.quantum.semantic_backend,
            semantic_model_name=self.config.quantum.semantic_model_name,
            semantic_local_files_only=self.config.quantum.semantic_local_files_only,
            use_low_rank_projection=self.config.quantum.use_low_rank_projection,
            low_rank_bond_dim=self.config.quantum.low_rank_bond_dim,
            out_dim=self.config.semantic_size,
            k_active=self.config.semantic_k,
            seed=self.config.fly_seed,
            bit_offset=self.config.semantic_start,
            density=self.config.fly_projection_density,
        )

    @property
    def vectorizer(self) -> FeatureVectorizer:
        if self._vectorizer is None:
            self._vectorizer = SignedNGramFeatureVectorizer(
                dimension=self.config.feature_dim,
                ngram_min=self.config.ngram_min,
                ngram_max=self.config.ngram_max,
            )
        return self._vectorizer

    @property
    def fly_hash(self) -> FlyHash:
        if self._fly_hash is None:
            self._fly_hash = FlyHash(
                input_dim=self.config.feature_dim,
                output_dim=self.config.semantic_size,
                k=self.config.semantic_k,
                density=self.config.fly_projection_density,
                seed=self.config.fly_seed,
                bit_offset=self.config.semantic_start,
            )
        return self._fly_hash

    def configure_semantic(self, config: SynapseConfig | None = None) -> None:
        """Synchronisiert das Semantik-Backend & Low-Rank-Flag und leert den Embedding-Cache."""
        if config is not None:
            self.config = config
        self.semantic_encoder.reconfigure(
            semantic_backend=self.config.quantum.semantic_backend,
            semantic_model_name=self.config.quantum.semantic_model_name,
            semantic_local_files_only=self.config.quantum.semantic_local_files_only,
            use_low_rank_projection=self.config.quantum.use_low_rank_projection,
            low_rank_bond_dim=self.config.quantum.low_rank_bond_dim,
            k_active=self.config.semantic_k,
        )

    @staticmethod
    def _normalize_token(token: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", token).strip().lower().split())

    def _extract_symbol_tokens(
        self,
        text: str | None,
        symbols: Sequence[str] | Mapping[str, Any] | None,
        triples: Sequence[SemanticTriple] | None,
    ) -> list[str]:
        seen: set[str] = set()
        tokens: list[str] = []

        def add_tok(raw: str) -> None:
            norm = self._normalize_token(raw)
            if norm and norm not in seen:
                seen.add(norm)
                tokens.append(norm)

        if symbols is not None:
            if isinstance(symbols, Mapping):
                for k, v in symbols.items():
                    add_tok(f"{k}:{v}")
            else:
                for item in symbols:
                    add_tok(str(item))

        if triples:
            for tr in triples:
                subj = self._normalize_token(tr.subject)
                pred = self._normalize_token(tr.predicate)
                obj = self._normalize_token(tr.object)
                if subj and pred and obj:
                    add_tok(f"{subj}|{pred}|{obj}")
                    add_tok(f"{pred}:{obj}")
                    add_tok(f"subj:{subj}")

        if text:
            for match in _KV_TOKEN_RE.findall(text):
                add_tok(match)
            for ip in _IPV4_RE.findall(text):
                add_tok(f"ip:{ip}")

        return tokens

    def _encode_sparse_hashed_subspace(
        self,
        tokens: Sequence[str],
        offset: int,
        size: int,
        budget_k: int,
        slots_per_token: int,
        personalization: bytes,
    ) -> np.ndarray:
        if not tokens:
            return np.empty(0, dtype=np.uint16)

        scores: dict[int, float] = {}
        for tok in tokens:
            for slot_rank in range(slots_per_token):
                h = blake2b_u64(f"{tok}#{slot_rank}", personalization=personalization)
                local_bit = int(h % size)
                tie = ((h >> 40) & 0xFFFF) * 1e-9
                slot_score = (1.0 - 0.1 * slot_rank) + tie
                prev = scores.get(local_bit, 0.0)
                if slot_score > prev:
                    scores[local_bit] = slot_score

        if len(scores) <= budget_k:
            chosen = sorted(offset + bit for bit in scores.keys())
        else:
            ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:budget_k]
            chosen = sorted(offset + bit for bit, _ in ranked)
        return np.asarray(chosen, dtype=np.uint16)

    def encode_symbols(
        self,
        text: str | None = None,
        symbols: Sequence[str] | Mapping[str, Any] | None = None,
        triples: Sequence[SemanticTriple] | None = None,
    ) -> np.ndarray:
        tokens = self._extract_symbol_tokens(text=text, symbols=symbols, triples=triples)
        return self._encode_sparse_hashed_subspace(
            tokens=tokens,
            offset=self.config.symbol_start,
            size=self.config.symbol_size,
            budget_k=self.config.symbol_k,
            slots_per_token=self.config.symbol_slots_per_token,
            personalization=b"SYN_SYM1",
        )

    def encode_semantic(
        self,
        text: str | None,
        aliases: Sequence[str] | None = None,
    ) -> np.ndarray:
        if (not text or not text.strip()) and not aliases:
            return np.empty(0, dtype=np.uint16)
        from synapse_cls.core.fast_extractor import expand_aliases

        words = _WORD_RE.findall((text or "").lower())
        auto_aliases = expand_aliases(words)
        merged_aliases = list(dict.fromkeys([*(aliases or ()), *auto_aliases]))
        if not self._has_custom_vectorizer:
            return self.semantic_encoder.encode(text=text, aliases=merged_aliases or None)
        alias_suffix = " ".join(al.replace(":", "_") for al in merged_aliases)
        combined = f"{text or ''} {alias_suffix}".strip()
        feature_vec = self.vectorizer.vectorize(combined)
        return self.fly_hash.project(feature_vec)

    def _extract_context_tokens(self, context: ContextMetadata | None) -> list[str]:
        if context is None:
            return []
        tokens: list[str] = []

        if context.timestamp is not None:
            ts_dt = dt.datetime.fromtimestamp(context.timestamp, tz=dt.timezone.utc)
            iso_year, iso_week, iso_weekday = ts_dt.isocalendar()
            tokens.append(f"ts_day:{ts_dt.strftime('%Y-%m-%d')}")
            tokens.append(f"ts_week:{iso_year}-W{iso_week:02d}")
            tokens.append(f"ts_dow:{iso_weekday}")
            tokens.append(f"ts_hour:{ts_dt.hour:02d}")

        if context.location:
            loc_norm = self._normalize_token(context.location)
            if loc_norm:
                parts = [p for p in loc_norm.split("/") if p]
                for i in range(1, len(parts) + 1):
                    tokens.append(f"loc:{'/'.join(parts[:i])}")

        if context.agent_id:
            agent_norm = self._normalize_token(context.agent_id)
            if agent_norm:
                tokens.append(f"agent:{agent_norm}")

        if context.session_id:
            sess_norm = self._normalize_token(context.session_id)
            if sess_norm:
                tokens.append(f"session:{sess_norm}")

        for k in sorted(context.extra.keys()):
            v = context.extra[k]
            if v is not None:
                tokens.append(f"ctx_{self._normalize_token(str(k))}:{self._normalize_token(str(v))}")

        return tokens

    def encode_context(self, context: ContextMetadata | None) -> np.ndarray:
        tokens = self._extract_context_tokens(context)
        return self._encode_sparse_hashed_subspace(
            tokens=tokens,
            offset=self.config.context_start,
            size=self.config.context_size,
            budget_k=self.config.context_k,
            slots_per_token=self.config.context_slots_per_token,
            personalization=b"SYN_CTX1",
        )

    def encode(
        self,
        text: str | None = None,
        symbols: Sequence[str] | Mapping[str, Any] | None = None,
        triples: Sequence[SemanticTriple] | None = None,
        context: ContextMetadata | None = None,
        aliases: Sequence[str] | None = None,
    ) -> SDREncodingResult:
        sym_aliases: list[str] = list(aliases or ())
        if symbols is not None and not isinstance(symbols, Mapping):
            for item in symbols:
                s = str(item)
                if s.lower().startswith("alias:"):
                    sym_aliases.append(s)

        sym_bits = self.encode_symbols(text=text, symbols=symbols, triples=triples)
        sem_bits = self.encode_semantic(text=text, aliases=sym_aliases or None)
        ctx_bits = self.encode_context(context=context)

        if sym_bits.size or sem_bits.size or ctx_bits.size:
            all_bits = np.concatenate([sym_bits, sem_bits, ctx_bits]).astype(np.uint16, copy=False)
            all_bits.sort()
        else:
            all_bits = np.empty(0, dtype=np.uint16)

        sdr_blob = pack_bits(all_bits, total_bits=self.config.total_bits)
        return SDREncodingResult(
            sdr_blob=sdr_blob,
            active_bits=tuple(int(b) for b in all_bits),
            symbol_bits=tuple(int(b) for b in sym_bits),
            semantic_bits=tuple(int(b) for b in sem_bits),
            context_bits=tuple(int(b) for b in ctx_bits),
        )
