from __future__ import annotations

from typing import Protocol


class _SDRLike(Protocol):
    indices: frozenset[int]


class InvertedSDRIndex:
    """
    Invertierter Bit-Postings-Index für Sparse Distributed Representations (SDR).
    Reduziert Kandidatensuche von O(N * k) auf O(k * avg_posting_len).
    """

    def __init__(self) -> None:
        self.bit_to_ids: dict[int, set[str]] = {}
        self.id_to_bits: dict[str, tuple[int, ...]] = {}

    def __len__(self) -> int:
        return len(self.id_to_bits)

    def upsert(self, item_id: str, sdr: _SDRLike) -> None:
        if item_id in self.id_to_bits:
            self.remove(item_id)
        bits = tuple(getattr(sdr, "active_indices", getattr(sdr, "indices", ())))
        if not bits:
            return
        self.id_to_bits[item_id] = bits
        for bit in bits:
            bucket = self.bit_to_ids.get(bit)
            if bucket is None:
                self.bit_to_ids[bit] = {item_id}
            else:
                bucket.add(item_id)

    def remove(self, item_id: str) -> None:
        old_bits = self.id_to_bits.pop(item_id, None)
        if not old_bits:
            return
        for bit in old_bits:
            bucket = self.bit_to_ids.get(bit)
            if bucket is not None:
                bucket.discard(item_id)
                if not bucket:
                    self.bit_to_ids.pop(bit, None)

    def query_candidates(
        self,
        cue_sdr: _SDRLike,
        min_overlap_bits: int = 2,
        top_m: int = 48,
    ) -> list[tuple[str, float, float]]:
        """
        Liefert bis zu `top_m` Kandidaten als (item_id, jaccard_approx, cue_recall)
        absteigend sortiert nach kombinierter Überlappung.
        """
        cue_bits = getattr(cue_sdr, "active_indices", getattr(cue_sdr, "indices", ()))
        cue_len = len(cue_bits)
        if cue_len == 0:
            return []

        hit_counts: dict[str, int] = {}
        for bit in cue_bits:
            bucket = self.bit_to_ids.get(bit)
            if not bucket:
                continue
            for item_id in bucket:
                hit_counts[item_id] = hit_counts.get(item_id, 0) + 1

        effective_min = 1 if cue_len < min_overlap_bits else min_overlap_bits
        scored: list[tuple[str, float, float]] = []
        for item_id, inter in hit_counts.items():
            if inter < effective_min:
                continue
            item_len = len(self.id_to_bits[item_id])
            union = cue_len + item_len - inter
            jaccard = inter / union if union > 0 else 0.0
            recall = inter / cue_len
            scored.append((item_id, jaccard, recall))

        scored.sort(key=lambda row: (-(0.60 * row[1] + 0.40 * row[2]), row[0]))
        return scored[:top_m]

    def clear(self) -> None:
        self.bit_to_ids.clear()
        self.id_to_bits.clear()
