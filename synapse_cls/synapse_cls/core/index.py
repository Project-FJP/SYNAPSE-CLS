from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence

import numpy as np

from synapse_cls.config import SynapseConfig
from synapse_cls.models import IndexCandidate, RecordType


class _SortedInt32Bucket:
    """Kontinuierlich allokiertes, sortiertes int32-Array mit geometrischem Wachstum."""

    __slots__ = ("_buf", "_size")

    def __init__(self, initial_capacity: int = 8) -> None:
        self._buf = np.empty(initial_capacity, dtype=np.int32)
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def view(self) -> np.ndarray:
        return self._buf[: self._size]

    def set_sorted(self, sorted_values: np.ndarray) -> None:
        n = int(sorted_values.size)
        if n > self._buf.size:
            cap = max(8, 1 << (n - 1).bit_length())
            self._buf = np.empty(cap, dtype=np.int32)
        if n > 0:
            self._buf[:n] = sorted_values
        self._size = n

    def insert(self, slot_id: int) -> None:
        v = self._buf[: self._size]
        pos = int(np.searchsorted(v, slot_id))
        if pos < self._size and int(self._buf[pos]) == slot_id:
            return
        if self._size == self._buf.size:
            new_buf = np.empty(self._buf.size * 2, dtype=np.int32)
            new_buf[: self._size] = self._buf
            self._buf = new_buf
        if pos < self._size:
            self._buf[pos + 1 : self._size + 1] = self._buf[pos : self._size]
        self._buf[pos] = slot_id
        self._size += 1

    def remove(self, slot_id: int) -> None:
        if self._size == 0:
            return
        v = self._buf[: self._size]
        pos = int(np.searchsorted(v, slot_id))
        if pos >= self._size or int(self._buf[pos]) != slot_id:
            return
        if pos + 1 < self._size:
            self._buf[pos : self._size - 1] = self._buf[pos + 1 : self._size]
        self._size -= 1

    def clear(self) -> None:
        self._size = 0


class InvertedSDRIndex:
    """Invertierter 8.192-Bit-Index (bit_to_ids[0..8191]) für Sub-2-ms-Kandidatensuche."""

    _TYPE_FREE = 0
    _TYPE_EPISODIC = 1
    _TYPE_SEMANTIC = 2

    def __init__(self, config: SynapseConfig | None = None) -> None:
        self.config = config or SynapseConfig()
        self._lock = threading.RLock()
        self._buckets: list[_SortedInt32Bucket] = [
            _SortedInt32Bucket() for _ in range(self.config.total_bits)
        ]

        self._key_to_slot: dict[tuple[RecordType, str], int] = {}
        self._slot_to_key: list[tuple[RecordType, str] | None] = []
        self._slot_bits: list[np.ndarray | None] = []
        self._slot_type_codes = np.empty(1024, dtype=np.uint8)
        self._free_slots: list[int] = []

    def __len__(self) -> int:
        with self._lock:
            return len(self._key_to_slot)

    def _type_to_code(self, record_type: RecordType) -> int:
        return self._TYPE_EPISODIC if record_type is RecordType.EPISODIC else self._TYPE_SEMANTIC

    def _ensure_slot_capacity(self, needed_slots: int) -> None:
        cap = int(self._slot_type_codes.size)
        if needed_slots <= cap:
            return
        new_cap = max(cap * 2, 1 << (needed_slots - 1).bit_length())
        new_arr = np.empty(new_cap, dtype=np.uint8)
        new_arr[:cap] = self._slot_type_codes
        self._slot_type_codes = new_arr

    def _normalize_bits(self, active_bits: Sequence[int] | np.ndarray) -> np.ndarray:
        if len(active_bits) == 0:
            return np.empty(0, dtype=np.uint16)
        arr = np.unique(np.asarray(active_bits, dtype=np.int64))
        if np.any((arr < 0) | (arr >= self.config.total_bits)):
            raise ValueError(f"Bit-Indizes müssen in [0, {self.config.total_bits - 1}] liegen.")
        return arr.astype(np.uint16, copy=False)

    def get_active_bits(self, record_type: RecordType, record_id: str) -> tuple[int, ...] | None:
        key = (record_type, record_id)
        with self._lock:
            slot = self._key_to_slot.get(key)
            if slot is None:
                return None
            bits = self._slot_bits[slot]
            if bits is None:
                return None
            return tuple(int(b) for b in bits)

    def add(
        self,
        record_type: RecordType,
        record_id: str,
        active_bits: Sequence[int] | np.ndarray,
    ) -> None:
        bits = self._normalize_bits(active_bits)
        key = (record_type, record_id)
        with self._lock:
            existing_slot = self._key_to_slot.get(key)
            if existing_slot is not None:
                old_bits = self._slot_bits[existing_slot]
                if old_bits is not None:
                    for b in old_bits:
                        self._buckets[int(b)].remove(existing_slot)
                for b in bits:
                    self._buckets[int(b)].insert(existing_slot)
                self._slot_bits[existing_slot] = bits
                return

            if self._free_slots:
                slot = self._free_slots.pop()
                self._slot_to_key[slot] = key
                self._slot_bits[slot] = bits
            else:
                slot = len(self._slot_to_key)
                self._ensure_slot_capacity(slot + 1)
                self._slot_to_key.append(key)
                self._slot_bits.append(bits)

            self._slot_type_codes[slot] = self._type_to_code(record_type)
            self._key_to_slot[key] = slot
            for b in bits:
                self._buckets[int(b)].insert(slot)

    def remove(self, record_type: RecordType, record_id: str) -> bool:
        key = (record_type, record_id)
        with self._lock:
            slot = self._key_to_slot.pop(key, None)
            if slot is None:
                return False
            old_bits = self._slot_bits[slot]
            if old_bits is not None:
                for b in old_bits:
                    self._buckets[int(b)].remove(slot)
            self._slot_to_key[slot] = None
            self._slot_bits[slot] = None
            self._slot_type_codes[slot] = self._TYPE_FREE
            self._free_slots.append(slot)
            return True

    def bulk_load(
        self,
        entries: Iterable[tuple[RecordType, str, Sequence[int] | np.ndarray]],
        replace: bool = True,
    ) -> int:
        normalized: list[tuple[RecordType, str, np.ndarray]] = [
            (rtype, rid, self._normalize_bits(bits)) for rtype, rid, bits in entries
        ]

        with self._lock:
            if replace:
                for bucket in self._buckets:
                    bucket.clear()
                self._key_to_slot.clear()
                self._slot_to_key.clear()
                self._slot_bits.clear()
                self._free_slots.clear()

            if not normalized:
                return 0

            if not replace and self._key_to_slot:
                for rtype, rid, bits in normalized:
                    self.add(rtype, rid, bits)
                return len(normalized)

            n = len(normalized)
            self._ensure_slot_capacity(n)

            slot_ids_parts: list[np.ndarray] = []
            bit_parts: list[np.ndarray] = []

            for slot, (rtype, rid, bits) in enumerate(normalized):
                key = (rtype, rid)
                if key in self._key_to_slot:
                    raise ValueError(f"Doppelter Schlüssel in bulk_load: {key}")
                self._key_to_slot[key] = slot
                self._slot_to_key.append(key)
                self._slot_bits.append(bits)
                self._slot_type_codes[slot] = self._type_to_code(rtype)
                if bits.size > 0:
                    bit_parts.append(bits.astype(np.int32, copy=False))
                    slot_ids_parts.append(np.full(bits.size, slot, dtype=np.int32))

            if bit_parts:
                all_bits = np.concatenate(bit_parts)
                all_slots = np.concatenate(slot_ids_parts)
                order = np.lexsort((all_slots, all_bits))
                sorted_bits = all_bits[order]
                sorted_slots = all_slots[order]

                unique_bits, split_starts = np.unique(sorted_bits, return_index=True)
                split_ends = np.empty_like(split_starts)
                split_ends[:-1] = split_starts[1:]
                split_ends[-1] = sorted_bits.size

                for idx, b_val in enumerate(unique_bits):
                    s = int(split_starts[idx])
                    e = int(split_ends[idx])
                    self._buckets[int(b_val)].set_sorted(sorted_slots[s:e])

            return n

    def get_bucket(self, bit_index: int) -> tuple[tuple[RecordType, str], ...]:
        if bit_index < 0 or bit_index >= self.config.total_bits:
            raise ValueError(f"Ungültiger Bit-Index: {bit_index}")
        with self._lock:
            slots = self._buckets[bit_index].view()
            result: list[tuple[RecordType, str]] = []
            for s in slots:
                key = self._slot_to_key[int(s)]
                if key is not None:
                    result.append(key)
            return tuple(result)

    def query(
        self,
        query_bits: Sequence[int] | np.ndarray,
        top_k: int | None = None,
        min_overlap: int | None = None,
        record_type: RecordType | None = None,
    ) -> list[IndexCandidate]:
        k = self.config.default_top_k if top_k is None else top_k
        threshold = self.config.min_candidate_overlap if min_overlap is None else min_overlap
        if k < 1:
            raise ValueError("top_k muss >= 1 sein.")
        if threshold < 1:
            raise ValueError("min_overlap muss >= 1 sein.")
        if len(query_bits) == 0:
            return []

        q_arr = np.unique(np.asarray(query_bits, dtype=np.int64))
        if np.any((q_arr < 0) | (q_arr >= self.config.total_bits)):
            raise ValueError(f"Query-Bits müssen in [0, {self.config.total_bits - 1}] liegen.")

        sem_start = self.config.semantic_start
        ctx_start = self.config.context_start

        with self._lock:
            n_slots = len(self._slot_to_key)
            if n_slots == 0 or not self._key_to_slot:
                return []

            sym_views: list[np.ndarray] = []
            sem_views: list[np.ndarray] = []
            ctx_views: list[np.ndarray] = []

            buckets = self._buckets
            for b_np in q_arr:
                b = int(b_np)
                bucket = buckets[b]
                if len(bucket) == 0:
                    continue
                v = bucket.view()
                if b < sem_start:
                    sym_views.append(v)
                elif b < ctx_start:
                    sem_views.append(v)
                else:
                    ctx_views.append(v)

            if not (sym_views or sem_views or ctx_views):
                return []

            sym_counts = (
                np.bincount(
                    sym_views[0] if len(sym_views) == 1 else np.concatenate(sym_views),
                    minlength=n_slots,
                )
                if sym_views
                else None
            )
            sem_counts = (
                np.bincount(
                    sem_views[0] if len(sem_views) == 1 else np.concatenate(sem_views),
                    minlength=n_slots,
                )
                if sem_views
                else None
            )
            ctx_counts = (
                np.bincount(
                    ctx_views[0] if len(ctx_views) == 1 else np.concatenate(ctx_views),
                    minlength=n_slots,
                )
                if ctx_views
                else None
            )

            raw_overlap: np.ndarray | None = None
            for part in (sym_counts, sem_counts, ctx_counts):
                if part is not None:
                    raw_overlap = part if raw_overlap is None else (raw_overlap + part)
            assert raw_overlap is not None

            if record_type is None:
                cand_mask = raw_overlap >= threshold
            else:
                target_code = self._type_to_code(record_type)
                cand_mask = (raw_overlap >= threshold) & (
                    self._slot_type_codes[:n_slots] == target_code
                )

            cand_slots = np.flatnonzero(cand_mask)
            if cand_slots.size == 0:
                return []

            sym_cand = sym_counts[cand_slots] if sym_counts is not None else 0
            sem_cand = sem_counts[cand_slots] if sem_counts is not None else 0
            ctx_cand = ctx_counts[cand_slots] if ctx_counts is not None else 0

            cand_scores = (
                self.config.symbol_weight * sym_cand
                + self.config.semantic_weight * sem_cand
                + self.config.context_weight * ctx_cand
            )
            cand_raw = raw_overlap[cand_slots]

            if cand_slots.size > k:
                kth_score = float(np.partition(cand_scores, -k)[-k])
                above_idx = np.flatnonzero(cand_scores > kth_score)
                needed = k - int(above_idx.size)
                if needed > 0:
                    eq_idx = np.flatnonzero(cand_scores == kth_score)
                    eq_sorted = sorted(
                        eq_idx.tolist(),
                        key=lambda pos: (
                            -int(cand_raw[pos]),
                            self._slot_to_key[int(cand_slots[pos])][0].value,  # type: ignore[index]
                            self._slot_to_key[int(cand_slots[pos])][1],        # type: ignore[index]
                        ),
                    )[:needed]
                    selected_local = np.concatenate(
                        [above_idx, np.asarray(eq_sorted, dtype=np.intp)]
                    )
                else:
                    selected_local = above_idx
            else:
                selected_local = np.arange(cand_slots.size, dtype=np.intp)

            final_rows: list[tuple[float, int, RecordType, str, int]] = []
            for local_pos in selected_local:
                slot = int(cand_slots[int(local_pos)])
                key = self._slot_to_key[slot]
                if key is None:
                    continue
                rtype, rid = key
                final_rows.append(
                    (
                        float(cand_scores[int(local_pos)]),
                        int(cand_raw[int(local_pos)]),
                        rtype,
                        rid,
                        slot,
                    )
                )

            final_rows.sort(key=lambda item: (-item[0], -item[1], item[2].value, item[3]))

            return [
                IndexCandidate(
                    record_type=rtype,
                    record_id=rid,
                    score=score,
                    raw_overlap=raw_ov,
                    symbol_overlap=int(sym_counts[slot]) if sym_counts is not None else 0,
                    semantic_overlap=int(sem_counts[slot]) if sem_counts is not None else 0,
                    context_overlap=int(ctx_counts[slot]) if ctx_counts is not None else 0,
                )
                for score, raw_ov, rtype, rid, slot in final_rows
            ]
