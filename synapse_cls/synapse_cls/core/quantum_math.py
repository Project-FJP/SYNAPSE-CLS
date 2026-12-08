from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


def _deterministic_seed(label: str, base_seed: int, domain: bytes) -> int:
    h = hashlib.blake2b(
        f"{base_seed}:{label}".encode("utf-8"),
        digest_size=8,
        person=domain[:16].ljust(16, b"_"),
    ).digest()
    return struct.unpack("<Q", h)[0]


class UnitaryPhasorSpace:
    """Komplexwertiger, unitärer VSA/FHRR-Hilbertraum (C^D) für rollenerhaltende Bindung."""

    def __init__(self, dim: int = 512, seed: int = 42) -> None:
        if dim < 8:
            raise ValueError("Phasor-Dimension dim muss >= 8 sein.")
        self.dim = int(dim)
        self.seed = int(seed)
        self._scale = 1.0 / math.sqrt(float(self.dim))

        # Deterministische, quasi-orthogonale Rollen-Basisvektoren
        self.role_subject = self.encode_symbol("role:subject")
        self.role_predicate = self.encode_symbol("role:predicate")
        self.role_object = self.encode_symbol("role:object")

        # Feste Eigenfrequenzen für normerhaltende unitäre Zeitentwicklung
        rng = np.random.Generator(np.random.PCG64(_deterministic_seed("time_omega", self.seed, b"SYN_QTIME")))
        self._time_omega = rng.uniform(-math.pi / 4.0, math.pi / 4.0, size=self.dim).astype(np.float64)

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            out = np.zeros(vec.shape, dtype=np.complex128)
            out[0] = 1.0 + 0.0j
            return out
        return (vec / norm).astype(np.complex128, copy=False)

    def encode_symbol(self, symbol: str) -> np.ndarray:
        """Erzeugt deterministisch über blake2b einen unitären Phasor (Norm = 1.0)."""
        norm_sym = " ".join(str(symbol).strip().lower().split())
        seed_u64 = _deterministic_seed(norm_sym, self.seed, b"SYN_PHASOR")
        rng = np.random.Generator(np.random.PCG64(seed_u64))
        angles = rng.uniform(-math.pi, math.pi, size=self.dim)
        vec = self._scale * np.exp(1j * angles)
        return self._l2_normalize(vec)

    def bind(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Unitäre Hadamard-Bindung (Phasenaddition) mit exakter L2-Normierung."""
        return self._l2_normalize(np.asarray(a, dtype=np.complex128) * np.asarray(b, dtype=np.complex128))

    def unbind(self, bound: np.ndarray, key: np.ndarray) -> np.ndarray:
        """Inverse unitäre Entbindung über Komplex-Konjugation."""
        return self._l2_normalize(
            np.asarray(bound, dtype=np.complex128) * np.conj(np.asarray(key, dtype=np.complex128))
        )

    def encode_triple(self, subject: str, predicate: str, obj: str) -> np.ndarray:
        """Additives Rollen-Superpositions-Bundling für asymmetrische (S, P, O)-Tripel."""
        psi_s = self.encode_symbol(subject)
        psi_p = self.encode_symbol(predicate)
        psi_o = self.encode_symbol(obj)
        bundled = (
            self.bind(self.role_subject, psi_s)
            + self.bind(self.role_predicate, psi_p)
            + self.bind(self.role_object, psi_o)
        )
        return self._l2_normalize(bundled)

    def to_phase_angles(self, psi: np.ndarray) -> bytes:
        """Komprimiert einen Phasor verlustarm als float32-Phasenwinkel (Phase-Only FHRR)."""
        angles = np.angle(np.asarray(psi, dtype=np.complex128)).astype(np.float32)
        return angles.tobytes()

    def from_phase_angles(self, blob: bytes) -> np.ndarray:
        """Rekonstruiert einen exakt L2-normierten Phasor aus float32-Phasenwinkeln."""
        expected_bytes = self.dim * 4
        if len(blob) != expected_bytes:
            raise ValueError(
                f"Phasor-Blob hat {len(blob)} Bytes, erwartet für dim={self.dim}: {expected_bytes}"
            )
        angles = np.frombuffer(blob, dtype=np.float32).astype(np.float64)
        vec = self._scale * np.exp(1j * angles)
        return self._l2_normalize(vec)

    def unitary_time_step(self, psi: np.ndarray, steps: int = 1) -> np.ndarray:
        """Normerhaltende unitäre Phasenrotation über `steps` diskrete Zeitschritte."""
        rot = np.exp(1j * self._time_omega * float(steps))
        return self._l2_normalize(np.asarray(psi, dtype=np.complex128) * rot)

    @staticmethod
    def fidelity_kernel(psi: np.ndarray, phi: np.ndarray) -> float:
        """Quanten-inspirierter Fidelity-Kernel |<psi|phi>|^2 in [0.0, 1.0]."""
        p = np.asarray(psi, dtype=np.complex128)
        q = np.asarray(phi, dtype=np.complex128)
        n_p = float(np.linalg.norm(p))
        n_q = float(np.linalg.norm(q))
        if n_p <= 1e-12 or n_q <= 1e-12:
            return 0.0
        overlap = abs(complex(np.vdot(p / n_p, q / n_q)))
        val = overlap * overlap
        return max(0.0, min(1.0, float(val)))


def qubo_select_diverse_replay_batch(
    priorities: Sequence[float] | np.ndarray,
    similarity_matrix: np.ndarray | Sequence[Sequence[float]],
    batch_size: int,
    diversity_penalty: float = 0.65,
    cardinality_penalty: float = 2.5,
    steps: int = 800,
    seed: int = 42,
) -> list[int]:
    """
    Löst die diverse Replay-Batch-Auswahl als QUBO via Fixed-Cardinality 1-zu-1 Swap Simulated Annealing.

    Garantiert exakt `min(batch_size, len(priorities))` eindeutige Indizes.
    """
    n = len(priorities)
    if n == 0 or batch_size <= 0:
        return []
    target_k = min(int(batch_size), n)
    if target_k == n:
        return list(range(n))

    prio = np.asarray(priorities, dtype=np.float64)
    sim = np.asarray(similarity_matrix, dtype=np.float64)
    if sim.shape != (n, n):
        raise ValueError(f"similarity_matrix muss Form ({n}, {n}) haben, erhalten: {sim.shape}")

    sim_sym = 0.5 * (sim + sim.T)
    np.fill_diagonal(sim_sym, 0.0)
    lam = max(0.0, float(diversity_penalty))
    _ = float(cardinality_penalty)  # In Variante 1-to-1-Swap bleibt |S| == target_k exakt invariant.

    # Deterministische, bereits diversitätsbewusste gierige Startlösung mit exakter Kardinalität
    selected_list: list[int] = []
    remaining = set(range(n))
    first = int(np.argmax(prio))
    selected_list.append(first)
    remaining.remove(first)

    while len(selected_list) < target_k and remaining:
        best_cand = -1
        best_gain = -float("inf")
        for cand in sorted(remaining):
            pen = lam * sum(float(sim_sym[cand, s]) for s in selected_list)
            gain = float(prio[cand]) - pen
            if gain > best_gain:
                best_gain = gain
                best_cand = cand
        selected_list.append(best_cand)
        remaining.remove(best_cand)

    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[selected_list] = True

    def _energy(mask: np.ndarray) -> float:
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return 0.0
        lin = -float(np.sum(prio[idx]))
        sub = sim_sym[np.ix_(idx, idx)]
        quad = 0.5 * lam * float(np.sum(sub))
        return lin + quad

    # Vektor der Summen der Ähnlichkeiten jedes Knotens zur aktuellen Auswahlmenge
    sim_sum_sel = sim_sym @ selected_mask.astype(np.float64)
    curr_energy = _energy(selected_mask)
    best_mask = selected_mask.copy()
    best_energy = curr_energy

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    sel_idx = np.flatnonzero(selected_mask).tolist()
    un_idx = np.flatnonzero(~selected_mask).tolist()

    eff_steps = max(1, int(steps))
    t_start = 0.75
    t_end = 0.01

    for step in range(eff_steps):
        if not sel_idx or not un_idx:
            break
        u_pos = int(rng.integers(0, len(sel_idx)))
        v_pos = int(rng.integers(0, len(un_idx)))
        u = sel_idx[u_pos]
        v = un_idx[v_pos]

        # Exakte Energiedifferenz für 1-zu-1 Swap u -> v (Kardinalität bleibt exakt erhalten)
        delta_lin = float(prio[u]) - float(prio[v])
        delta_quad = lam * (
            (float(sim_sum_sel[v]) - float(sim_sym[v, u])) - float(sim_sum_sel[u])
        )
        delta_e = delta_lin + delta_quad

        progress = step / float(max(1, eff_steps - 1))
        temp = t_start * ((t_end / t_start) ** progress)

        if delta_e <= 0.0 or float(rng.random()) < math.exp(-delta_e / max(1e-9, temp)):
            selected_mask[u] = False
            selected_mask[v] = True
            sel_idx[u_pos] = v
            un_idx[v_pos] = u
            sim_sum_sel += sim_sym[:, v] - sim_sym[:, u]
            curr_energy += delta_e
            if curr_energy < best_energy:
                best_energy = curr_energy
                best_mask = selected_mask.copy()

    result_indices = np.flatnonzero(best_mask).tolist()
    # Explizite Kardinalitäts-Reparatur als letzte Sicherheitsstufe
    if len(result_indices) > target_k:
        result_indices = sorted(result_indices, key=lambda idx: -float(prio[idx]))[:target_k]
    elif len(result_indices) < target_k:
        chosen = set(result_indices)
        for cand in sorted(range(n), key=lambda idx: (-float(prio[idx]), idx)):
            if cand not in chosen:
                result_indices.append(cand)
                chosen.add(cand)
                if len(result_indices) == target_k:
                    break
    return sorted(int(i) for i in result_indices)


@dataclass(slots=True, frozen=True)
class QuantumWalkResult:
    """Ergebnis eines Continuous-Time Quantum Walks über einen symmetrischen Subgraphen."""

    hits: tuple[tuple[str, float], ...]
    full_distribution: dict[str, float]
    norm_sum: float


class QuantumWalkGraphReasoner:
    """Continuous-Time Quantum Walk (U(t) = exp(-i H t)) mit Born-Regel-Auswertung."""

    def __init__(self, max_nodes: int = 64) -> None:
        self.max_nodes = max(2, int(max_nodes))
        self.last_distribution: dict[str, float] = {}

    def propagate(
        self,
        adjacency_edges: Sequence[tuple[str, str, float]],
        seed_weights: dict[str, float],
        *,
        node_trust: dict[str, float] | None = None,
        blocked_nodes: set[str] | frozenset[str] | None = None,
        evolution_time: float = 1.5,
        top_k: int = 10,
        exclude_seeds: bool = True,
    ) -> QuantumWalkResult:
        blocked = set(blocked_nodes or ())
        adj_map: dict[str, dict[str, float]] = {}
        nodes_set: set[str] = set()

        for nid, w in seed_weights.items():
            if nid not in blocked and w > 0.0:
                nodes_set.add(nid)

        for src, dst, w in adjacency_edges:
            if src in blocked or dst in blocked or src == dst:
                continue
            weight = max(0.0, float(w))
            if weight <= 0.0:
                continue
            nodes_set.add(src)
            nodes_set.add(dst)
            adj_map.setdefault(src, {})[dst] = max(adj_map.get(src, {}).get(dst, 0.0), weight)
            adj_map.setdefault(dst, {})[src] = max(adj_map.get(dst, {}).get(src, 0.0), weight)

        ordered_nodes = sorted(nodes_set)[: self.max_nodes]
        m = len(ordered_nodes)
        if m == 0:
            self.last_distribution = {}
            return QuantumWalkResult(hits=(), full_distribution={}, norm_sum=0.0)

        idx_by_id = {nid: i for i, nid in enumerate(ordered_nodes)}
        psi0 = np.zeros(m, dtype=np.complex128)
        for nid, w in seed_weights.items():
            if nid in idx_by_id and w > 0.0:
                psi0[idx_by_id[nid]] = float(w)

        psi0_norm = float(np.linalg.norm(psi0))
        if psi0_norm <= 1e-12:
            self.last_distribution = {}
            return QuantumWalkResult(hits=(), full_distribution={}, norm_sum=0.0)
        psi0 /= psi0_norm

        if m == 1:
            nid = ordered_nodes[0]
            dist = {nid: 1.0}
            self.last_distribution = dist
            hits = () if (exclude_seeds and nid in seed_weights) else ((nid, 1.0),)
            return QuantumWalkResult(hits=hits, full_distribution=dist, norm_sum=1.0)

        h_mat = np.zeros((m, m), dtype=np.float64)
        for i, src in enumerate(ordered_nodes):
            trust = float((node_trust or {}).get(src, 0.75))
            # Höheres Trust-Niveau bildet ein tieferes Potenzialtal (fokussiert Amplitude)
            h_mat[i, i] = (1.0 - max(0.0, min(1.0, trust))) * 0.5
            for dst, w in adj_map.get(src, {}).items():
                j = idx_by_id.get(dst)
                if j is not None and i != j:
                    h_mat[i, j] = -w
                    h_mat[j, i] = -w

        evals, evecs = np.linalg.eigh(h_mat)
        phase_factors = np.exp(-1j * evals * float(evolution_time))
        coeffs = evecs.T @ psi0
        psi_t = evecs @ (phase_factors * coeffs)

        probs = np.real(psi_t * np.conj(psi_t))
        prob_sum = float(np.sum(probs))
        if prob_sum > 0.0:
            probs = probs / prob_sum

        full_dist = {ordered_nodes[i]: float(probs[i]) for i in range(m)}
        self.last_distribution = full_dist
        norm_sum = float(sum(full_dist.values()))

        seed_keys = set(seed_weights.keys())
        ranked: list[tuple[str, float]] = []
        for nid, p in full_dist.items():
            if exclude_seeds and nid in seed_keys:
                continue
            if p > 1e-9:
                ranked.append((nid, float(p)))
        ranked.sort(key=lambda item: (-item[1], item[0]))

        return QuantumWalkResult(
            hits=tuple(ranked[: max(1, int(top_k))]),
            full_distribution=full_dist,
            norm_sum=norm_sum,
        )


class OnlineSDRMarginGuard:
    """Inkrementelle L2-regularisierte Passive-Aggressive-SVM auf spärlichen SDR-Bits."""

    def __init__(self, dim: int = 8192, c_reg: float = 0.5) -> None:
        if dim <= 0:
            raise ValueError("dim muss positiv sein.")
        self.dim = int(dim)
        self.c_reg = max(1e-4, float(c_reg))
        self._weights: dict[int, float] = {}
        self.bias: float = 0.0
        self.pos_updates: int = 0
        self.neg_updates: int = 0

    def _clean_indices(self, indices: Sequence[int] | np.ndarray) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for raw in indices:
            idx = int(raw)
            if 0 <= idx < self.dim and idx not in seen:
                seen.add(idx)
                out.append(idx)
        return out

    @property
    def is_ready(self) -> bool:
        return self.pos_updates >= 1 and self.neg_updates >= 1

    def decision_score(self, indices: Sequence[int] | np.ndarray) -> float:
        unique_idx = self._clean_indices(indices)
        total = self.bias
        w_map = self._weights
        for idx in unique_idx:
            total += w_map.get(idx, 0.0)
        return float(total)

    def update(self, indices: Sequence[int] | np.ndarray, label: int) -> float:
        if label not in (1, -1):
            raise ValueError("label muss +1 oder -1 sein.")
        unique_idx = self._clean_indices(indices)
        if not unique_idx:
            return self.decision_score(unique_idx)

        score = self.decision_score(unique_idx)
        loss = max(0.0, 1.0 - float(label) * score)
        if loss > 0.0:
            # Passive-Aggressive I Update auf spärlichen Binär-Features (+ Bias)
            sq_norm = float(len(unique_idx) + 1)
            tau = min(self.c_reg, loss / sq_norm)
            delta = tau * float(label)
            decay = 1.0 - min(0.02, 0.002 * tau)
            for idx in unique_idx:
                new_w = self._weights.get(idx, 0.0) * decay + delta
                if abs(new_w) <= 1e-9:
                    self._weights.pop(idx, None)
                else:
                    self._weights[idx] = new_w
            self.bias = self.bias * decay + delta

        if label > 0:
            self.pos_updates += 1
        else:
            self.neg_updates += 1
        return self.decision_score(unique_idx)

    def get_state(self) -> dict[str, Any]:
        return {
            "dim": self.dim,
            "c_reg": self.c_reg,
            "bias": float(self.bias),
            "pos_updates": int(self.pos_updates),
            "neg_updates": int(self.neg_updates),
            "weights": {str(k): float(v) for k, v in sorted(self._weights.items()) if abs(v) > 1e-9},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        if not state:
            return
        self.dim = int(state.get("dim", self.dim))
        self.c_reg = float(state.get("c_reg", self.c_reg))
        self.bias = float(state.get("bias", 0.0))
        self.pos_updates = int(state.get("pos_updates", 0))
        self.neg_updates = int(state.get("neg_updates", 0))
        raw_w = state.get("weights", {})
        self._weights = {}
        if isinstance(raw_w, dict):
            for k, v in raw_w.items():
                bit = int(k)
                w_val = float(v)
                if 0 <= bit < self.dim and abs(w_val) > 1e-9:
                    self._weights[bit] = w_val


class LowRankTensorProjector:
    """Faktorisierte Matrix-Produkt-Operatoren U @ V ohne Materialisierung der Vollmatrix."""

    def __init__(self, in_dim: int, out_dim: int, bond_rank: int = 24, seed: int = 7) -> None:
        if in_dim <= 0 or out_dim <= 0 or bond_rank <= 0:
            raise ValueError("in_dim, out_dim und bond_rank müssen positiv sein.")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.bond_rank = int(min(bond_rank, in_dim, out_dim))
        self.seed = int(seed)

        rng = np.random.Generator(np.random.PCG64(self.seed))
        # Direkte QR-Orthogonalisierung auf den schmalen Faktoren ohne dichte (in_dim x out_dim)-Matrix
        q_in, _ = np.linalg.qr(rng.standard_normal((self.in_dim, self.bond_rank)), mode="reduced")
        q_out, _ = np.linalg.qr(rng.standard_normal((self.out_dim, self.bond_rank)), mode="reduced")

        self.U = q_in.astype(np.float32)  # (in_dim, bond_rank)
        self.V = q_out.T.astype(np.float32)  # (bond_rank, out_dim)

    @property
    def compression_ratio(self) -> float:
        dense_params = float(self.in_dim * self.out_dim)
        factor_params = float(self.bond_rank * (self.in_dim + self.out_dim))
        return dense_params / max(1.0, factor_params)

    def project(self, x: np.ndarray) -> np.ndarray:
        """Faktorisierter Forward-Pass (x @ U) @ V ohne U @ V zu materialisieren."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.shape != (self.in_dim,):
            raise ValueError(f"Erwartet Eingabe der Form ({self.in_dim},), erhalten: {arr.shape}")
        latent = arr @ self.U
        return (latent @ self.V).astype(np.float32, copy=False)
