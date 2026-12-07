from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import struct
import threading
from collections.abc import Sequence

import numpy as np

from synapse_cls.config import SynapseConfig
from synapse_cls.core.storage import WriteTransactionContext
from synapse_cls.models import SDREncodingResult, TrustBucket


class HippocampalMemorySystem:
    """Hippocampus-Rechenkern: Gyrus Dentatus (Pattern Separation) + CA3-Attraktor-Matrix."""

    def __init__(self, config: SynapseConfig | None = None) -> None:
        self.config = config or SynapseConfig()
        self._lock = threading.RLock()

        self._pair_state: dict[tuple[int, int], tuple[float, int]] = {}
        self._adj: list[dict[int, float]] = [{} for _ in range(self.config.total_bits)]
        self._row_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._dirty_rows: set[int] = set()
        self._active_ca3_set: set[str] = set()

    def active_episode_count(self) -> int:
        with self._lock:
            return len(self._active_ca3_set)

    def ca3_pair_count(self) -> int:
        with self._lock:
            return len(self._pair_state)

    def get_pair_state(self, bit_a: int, bit_b: int) -> tuple[float, int] | None:
        low, high = (bit_a, bit_b) if bit_a < bit_b else (bit_b, bit_a)
        with self._lock:
            return self._pair_state.get((low, high))

    @staticmethod
    def _effective_weight(weight_sum: float, ref_count: int) -> float:
        if ref_count <= 0:
            return 0.0
        return float(weight_sum) / math.sqrt(float(ref_count))

    def hydrate_from_db(self, conn: sqlite3.Connection) -> int:
        weight_rows = conn.execute(
            "SELECT bit_low, bit_high, weight_sum, ref_count, effective_weight FROM ca3_weights"
        ).fetchall()

        ep_rows = conn.execute(
            """
            SELECT h.episode_id
            FROM hippocampal_indices h
            JOIN episodic_traces e ON e.episode_id = h.episode_id
            WHERE e.status = 'ACTIVE' AND h.ca3_attractor_seed != '[]'
            ORDER BY e.created_at ASC
            """
        ).fetchall()

        new_pair_state: dict[tuple[int, int], tuple[float, int]] = {}
        new_adj: list[dict[int, float]] = [{} for _ in range(self.config.total_bits)]

        for row in weight_rows:
            low = int(row["bit_low"])
            high = int(row["bit_high"])
            w_sum = float(row["weight_sum"])
            ref = int(row["ref_count"])
            eff = float(row["effective_weight"])
            if ref <= 0:
                continue
            new_pair_state[(low, high)] = (w_sum, ref)
            new_adj[low][high] = eff
            new_adj[high][low] = eff

        ep_ids = [str(r["episode_id"]) for r in ep_rows]
        with self._lock:
            self._pair_state = new_pair_state
            self._adj = new_adj
            self._row_cache.clear()
            self._dirty_rows.clear()
            self._active_ca3_set = set(ep_ids)

        return len(new_pair_state)

    def separate_pattern(
        self,
        episode_id: str,
        raw_sdr: SDREncodingResult,
        neighbor_bits_map: dict[str, tuple[int, ...]],
        context_salt: str = "",
    ) -> tuple[tuple[int, ...], bool]:
        raw_bits = raw_sdr.active_bits
        if not raw_bits or not neighbor_bits_map:
            return raw_bits, False

        raw_set = set(raw_bits)
        symbol_set = set(raw_sdr.symbol_bits)

        union_neighbor_bits: set[int] = set()
        shared_counts: dict[int, int] = {}
        max_overlap_ratio = 0.0

        for n_bits in neighbor_bits_map.values():
            n_set = set(n_bits)
            union_neighbor_bits.update(n_set)
            overlap = raw_set & n_set
            ratio = len(overlap) / float(len(raw_set))
            if ratio > max_overlap_ratio:
                max_overlap_ratio = ratio
            for b in overlap:
                shared_counts[b] = shared_counts.get(b, 0) + 1

        if max_overlap_ratio <= self.config.dg_max_overlap_ratio:
            return raw_bits, False

        max_allowed_shared = max(1, int(math.floor(self.config.dg_max_overlap_ratio * len(raw_set))))

        kept_bits: set[int] = set(symbol_set)
        non_symbol_raw = [b for b in raw_bits if b not in symbol_set]
        non_overlapping = [b for b in non_symbol_raw if b not in union_neighbor_bits]
        overlapping = [b for b in non_symbol_raw if b in union_neighbor_bits]

        kept_bits.update(non_overlapping)
        overlapping.sort(
            key=lambda b: (
                0 if b >= self.config.context_start else 1,
                shared_counts.get(b, 0),
                b,
            )
        )

        current_kept_per_neighbor = {
            nid: len(kept_bits & set(nbits)) for nid, nbits in neighbor_bits_map.items()
        }
        neighbor_sets = {nid: set(nbits) for nid, nbits in neighbor_bits_map.items()}

        inhibited_count = 0
        for b in overlapping:
            exceeds = any(
                (current_kept_per_neighbor[nid] + 1) > max_allowed_shared
                for nid, nset in neighbor_sets.items()
                if b in nset
            )
            if not exceeds:
                kept_bits.add(b)
                for nid, nset in neighbor_sets.items():
                    if b in nset:
                        current_kept_per_neighbor[nid] += 1
            else:
                inhibited_count += 1

        span_start = self.config.semantic_start
        span_len = self.config.total_bits - span_start
        forbidden = set(kept_bits) | union_neighbor_bits

        salt_base = f"{episode_id}|{context_salt}"
        for idx in range(inhibited_count):
            attempt = 0
            while True:
                digest = hashlib.blake2b(
                    f"{salt_base}#{idx}#{attempt}".encode("utf-8"),
                    digest_size=8,
                    person=b"SYN_DG01",
                ).digest()
                candidate_bit = span_start + (struct.unpack("<Q", digest)[0] % span_len)
                if candidate_bit not in forbidden:
                    kept_bits.add(candidate_bit)
                    forbidden.add(candidate_bit)
                    break
                attempt += 1
                if attempt > 256:
                    if candidate_bit not in kept_bits:
                        kept_bits.add(candidate_bit)
                    break

        return tuple(sorted(kept_bits)), True

    def _evict_oldest_ca3_if_needed(self, tx: WriteTransactionContext) -> None:
        effective_active = len(self._active_ca3_set - tx.ca3_staged_evictions)
        if effective_active < self.config.ca3_max_active_episodes:
            return

        row = tx.conn.execute(
            """
            SELECT h.episode_id, h.ca3_attractor_seed, e.trust_bucket
            FROM hippocampal_indices h
            JOIN episodic_traces e ON e.episode_id = h.episode_id
            WHERE h.is_protected = 0
              AND h.ca3_attractor_seed != '[]'
              AND e.status = 'ACTIVE'
            ORDER BY e.consolidation_stage DESC, h.retention_score ASC, e.created_at ASC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return

        evict_ep_id = str(row["episode_id"])
        evict_bits = [int(b) for b in json.loads(row["ca3_attractor_seed"])]
        evict_weight = TrustBucket(row["trust_bucket"]).default_ca3_weight

        self._stage_decrement_pairs(tx, evict_bits, evict_weight)
        tx.conn.execute(
            "UPDATE hippocampal_indices SET ca3_attractor_seed = '[]' WHERE episode_id = ?",
            (evict_ep_id,),
        )
        tx.ca3_staged_evictions.add(evict_ep_id)
        tx.after_commit(lambda eid=evict_ep_id: self._remove_active_episode_ram(eid))

    def _remove_active_episode_ram(self, episode_id: str) -> None:
        with self._lock:
            self._active_ca3_set.discard(episode_id)

    def _stage_decrement_pairs(
        self,
        tx: WriteTransactionContext,
        bits: Sequence[int],
        weight_delta: float,
    ) -> None:
        unique_bits = sorted(set(int(b) for b in bits))
        if len(unique_bits) < 2:
            return

        updates: list[tuple[int, int, float, int, float]] = []
        deletes: list[tuple[int, int]] = []
        ram_deltas: list[tuple[int, int, float, int, float]] = []

        with self._lock:
            for i in range(len(unique_bits)):
                low = unique_bits[i]
                for j in range(i + 1, len(unique_bits)):
                    high = unique_bits[j]
                    pair = (low, high)
                    if pair in tx.ca3_staged_pairs:
                        cur_sum, cur_ref = tx.ca3_staged_pairs[pair]
                    else:
                        cur_sum, cur_ref = self._pair_state.get(pair, (0.0, 0))
                    if cur_ref <= 0:
                        continue
                    new_ref = cur_ref - 1
                    new_sum = max(0.0, cur_sum - weight_delta) if new_ref > 0 else 0.0
                    new_eff = self._effective_weight(new_sum, new_ref)
                    tx.ca3_staged_pairs[pair] = (new_sum, new_ref)
                    if new_ref == 0:
                        deletes.append(pair)
                    else:
                        updates.append((low, high, new_sum, new_ref, new_eff))
                    ram_deltas.append((low, high, new_sum, new_ref, new_eff))

        if deletes:
            tx.conn.executemany(
                "DELETE FROM ca3_weights WHERE bit_low = ? AND bit_high = ?",
                deletes,
            )
        if updates:
            tx.conn.executemany(
                """
                INSERT INTO ca3_weights (bit_low, bit_high, weight_sum, ref_count, effective_weight)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(bit_low, bit_high) DO UPDATE SET
                    weight_sum = excluded.weight_sum,
                    ref_count = excluded.ref_count,
                    effective_weight = excluded.effective_weight
                """,
                updates,
            )
        if ram_deltas:
            tx.after_commit(lambda d=ram_deltas: self._apply_ram_deltas(d))

    def record_episode_weights(
        self,
        tx: WriteTransactionContext,
        episode_id: str,
        ca3_bits: Sequence[int],
        trust_weight: float,
    ) -> None:
        unique_bits = sorted(set(int(b) for b in ca3_bits))

        with self._lock:
            self._evict_oldest_ca3_if_needed(tx)

            upserts: list[tuple[int, int, float, int, float]] = []
            ram_deltas: list[tuple[int, int, float, int, float]] = []

            for i in range(len(unique_bits)):
                low = unique_bits[i]
                for j in range(i + 1, len(unique_bits)):
                    high = unique_bits[j]
                    pair = (low, high)
                    if pair in tx.ca3_staged_pairs:
                        cur_sum, cur_ref = tx.ca3_staged_pairs[pair]
                    else:
                        cur_sum, cur_ref = self._pair_state.get(pair, (0.0, 0))
                    new_sum = cur_sum + trust_weight
                    new_ref = cur_ref + 1
                    new_eff = self._effective_weight(new_sum, new_ref)
                    tx.ca3_staged_pairs[pair] = (new_sum, new_ref)
                    upserts.append((low, high, new_sum, new_ref, new_eff))
                    ram_deltas.append((low, high, new_sum, new_ref, new_eff))

        tx.ca3_staged_evictions.discard(episode_id)
        if upserts:
            tx.conn.executemany(
                """
                INSERT INTO ca3_weights (bit_low, bit_high, weight_sum, ref_count, effective_weight)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(bit_low, bit_high) DO UPDATE SET
                    weight_sum = excluded.weight_sum,
                    ref_count = excluded.ref_count,
                    effective_weight = excluded.effective_weight
                """,
                upserts,
            )

        def _commit_ram() -> None:
            self._apply_ram_deltas(ram_deltas)
            with self._lock:
                self._active_ca3_set.add(episode_id)

        tx.after_commit(_commit_ram)

    def remove_episode_weights(
        self,
        tx: WriteTransactionContext,
        episode_id: str,
        ca3_bits: Sequence[int],
        trust_weight: float,
    ) -> None:
        self._stage_decrement_pairs(tx, ca3_bits, trust_weight)
        tx.ca3_staged_evictions.add(episode_id)
        tx.after_commit(lambda eid=episode_id: self._remove_active_episode_ram(eid))

    def _apply_ram_deltas(self, deltas: list[tuple[int, int, float, int, float]]) -> None:
        with self._lock:
            for low, high, w_sum, ref, eff in deltas:
                pair = (low, high)
                if ref <= 0:
                    self._pair_state.pop(pair, None)
                    self._adj[low].pop(high, None)
                    self._adj[high].pop(low, None)
                else:
                    self._pair_state[pair] = (w_sum, ref)
                    self._adj[low][high] = eff
                    self._adj[high][low] = eff
                self._dirty_rows.add(low)
                self._dirty_rows.add(high)

    def _get_row_arrays_locked(
        self,
        bit_idx: int,
        staged_pairs: dict[tuple[int, int], tuple[float, int]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if staged_pairs:
            base_row = dict(self._adj[bit_idx])
            for (low, high), (w_sum, ref) in staged_pairs.items():
                if low == bit_idx:
                    other = high
                elif high == bit_idx:
                    other = low
                else:
                    continue
                if ref <= 0:
                    base_row.pop(other, None)
                else:
                    base_row[other] = self._effective_weight(w_sum, ref)
            if not base_row:
                return None
            return (
                np.asarray(list(base_row.keys()), dtype=np.int32),
                np.asarray(list(base_row.values()), dtype=np.float32),
            )

        if bit_idx in self._dirty_rows:
            self._dirty_rows.discard(bit_idx)
            row = self._adj[bit_idx]
            if not row:
                self._row_cache.pop(bit_idx, None)
                return None
            cols = np.asarray(list(row.keys()), dtype=np.int32)
            vals = np.asarray(list(row.values()), dtype=np.float32)
            self._row_cache[bit_idx] = (cols, vals)
            return cols, vals

        cached = self._row_cache.get(bit_idx)
        if cached is not None:
            return cached
        row = self._adj[bit_idx]
        if not row:
            return None
        cols = np.asarray(list(row.keys()), dtype=np.int32)
        vals = np.asarray(list(row.values()), dtype=np.float32)
        self._row_cache[bit_idx] = (cols, vals)
        return cols, vals

    def complete_pattern(
        self,
        query_bits: Sequence[int],
        target_k: int = 64,
        max_iterations: int | None = None,
        staged_pairs_overlay: dict[tuple[int, int], tuple[float, int]] | None = None,
    ) -> tuple[int, ...]:
        if not query_bits:
            return ()

        q_arr = np.unique(np.asarray(query_bits, dtype=np.int32))
        if np.any((q_arr < 0) | (q_arr >= self.config.total_bits)):
            raise ValueError(f"Query-Bits müssen in [0, {self.config.total_bits - 1}] liegen.")

        iters = self.config.ca3_max_iterations if max_iterations is None else max_iterations
        gamma = float(self.config.ca3_query_clamp_gamma)
        k_cap = max(int(target_k), int(q_arr.size))

        active = q_arr.copy()
        with self._lock:
            for _ in range(iters):
                h = np.zeros(self.config.total_bits, dtype=np.float32)
                has_ca3_signal = False
                for bit_np in active:
                    row_arr = self._get_row_arrays_locked(int(bit_np), staged_pairs=staged_pairs_overlay)
                    if row_arr is None:
                        continue
                    cols, vals = row_arr
                    h[cols] += vals
                    has_ca3_signal = True

                if not has_ca3_signal:
                    return tuple(int(b) for b in q_arr)

                h[q_arr] += gamma
                peak = float(np.max(h))
                if peak <= 0.0:
                    break

                min_excit = max(1e-6, 0.15 * peak)
                eligible = np.flatnonzero(h >= min_excit)
                if eligible.size == 0:
                    break

                if eligible.size > k_cap:
                    el_scores = h[eligible]
                    top_local = np.argpartition(el_scores, -k_cap)[-k_cap:]
                    next_bits = np.sort(eligible[top_local]).astype(np.int32, copy=False)
                else:
                    next_bits = np.sort(eligible).astype(np.int32, copy=False)

                if np.array_equal(next_bits, active):
                    active = next_bits
                    break
                active = next_bits

        return tuple(int(b) for b in active)
