from __future__ import annotations

import json
import sqlite3
import time
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

from synapse_cls.core.quantum_math import QuantumWalkGraphReasoner
from synapse_cls.core.sdr import unpack_bits
from synapse_cls.core.semantic import SemanticEdgeRecord, SemanticNodeRecord
from synapse_cls.core.temporal_models import TemporalSemanticTriple
from synapse_cls.models import (
    AuditOperation,
    ConflictResolutionResult,
    ConflictResolutionState,
    ContextMetadata,
    EpisodeStatus,
    MultiHopReasoningResult,
    OpenConflictDetail,
    QuantumWalkHit,
    ReasoningPathRecord,
    RecordType,
    SemanticTriple,
    TemporalEventRecord,
    TrustBucket,
)

if TYPE_CHECKING:
    from synapse_cls.core.engine import SynapseEngine


def _build_sequence_chain(
    conn: sqlite3.Connection,
    episode_id: str,
    max_hops: int = 32,
) -> tuple[str, ...]:
    chain: deque[str] = deque([episode_id])
    seen: set[str] = {episode_id}

    curr = episode_id
    for _ in range(max_hops):
        row = conn.execute(
            "SELECT prev_episode_id FROM hippocampal_indices WHERE episode_id = ?",
            (curr,),
        ).fetchone()
        if row is None or not row["prev_episode_id"]:
            break
        prev_id = str(row["prev_episode_id"])
        if prev_id in seen:
            break
        seen.add(prev_id)
        chain.appendleft(prev_id)
        curr = prev_id

    curr = episode_id
    for _ in range(max_hops):
        row = conn.execute(
            "SELECT next_episode_id FROM hippocampal_indices WHERE episode_id = ?",
            (curr,),
        ).fetchone()
        if row is None or not row["next_episode_id"]:
            break
        next_id = str(row["next_episode_id"])
        if next_id in seen:
            break
        seen.add(next_id)
        chain.append(next_id)
        curr = next_id

    return tuple(chain)


def recall_temporal_window(
    engine: SynapseEngine,
    start_ts: int,
    end_ts: int,
    location: str | None = None,
    include_quarantined: bool = False,
    limit: int = 25,
) -> list[TemporalEventRecord]:
    """Zeitfenster-Abruf mit optionalem Ortsfilter, Sequenzketten & Hash-Verifikation."""
    if not engine._initialized:
        engine.initialize(hydrate=True)

    now_iso = engine._now_iso()
    corrupted_to_lock: list[tuple[str, str, str, str, TrustBucket]] = []
    events: list[TemporalEventRecord] = []

    with engine.storage.read_connection(consistent_snapshot=True) as rconn:
        params: list[Any] = [int(start_ts), int(end_ts), now_iso]
        status_clause = (
            "e.status != 'CORRUPTED'"
            if include_quarantined
            else "e.status = 'ACTIVE'"
        )
        loc_clause = ""
        if location is not None and location.strip():
            loc_clause = "AND LOWER(COALESCE(json_extract(e.context_meta_json, '$.location'), '')) = LOWER(?)"
            params.append(location.strip())
        params.append(max(1, int(limit)))

        rows = rconn.execute(
            f"""
            SELECT e.episode_id, e.agent_id, e.sdr_blob, e.context_meta_json,
                   e.canonical_triples, e.raw_summary_ref, e.trust_bucket,
                   e.status, e.content_hash, e.created_at,
                   COALESCE(
                       CAST(json_extract(e.context_meta_json, '$.timestamp') AS INTEGER),
                       e.created_at
                   ) AS event_ts,
                   COALESCE(h.ca3_attractor_seed, '[]') AS ca3_seed,
                   h.prev_episode_id, h.next_episode_id
            FROM episodic_traces e
            LEFT JOIN hippocampal_indices h ON h.episode_id = e.episode_id
            WHERE {status_clause}
              AND e.soft_deleted_at_iso IS NULL
              AND (e.expires_at_iso IS NULL OR e.expires_at_iso > ?)
              AND COALESCE(
                    CAST(json_extract(e.context_meta_json, '$.timestamp') AS INTEGER),
                    e.created_at
                  ) BETWEEN ? AND ?
              {loc_clause}
            ORDER BY event_ts ASC, e.created_at ASC
            LIMIT ?
            """,
            [now_iso, int(start_ts), int(end_ts), *(params[3:])],
        ).fetchall()

        verified_rows: list[tuple[sqlite3.Row, dict[str, Any], list[Any], TrustBucket]] = []
        for row in rows:
            ep_id = str(row["episode_id"])
            triples_raw = json.loads(row["canonical_triples"])
            ctx_raw = json.loads(row["context_meta_json"])
            tb = TrustBucket(row["trust_bucket"])
            sdr_bytes = bytes(row["sdr_blob"])
            stored_hash = str(row["content_hash"])
            hash_ok, expected_hash = engine._verify_episode_hash(
                episode_id=ep_id,
                sdr_blob=sdr_bytes,
                canonical_triples=triples_raw,
                agent_id=str(row["agent_id"]),
                trust_bucket=tb,
                created_at=int(row["created_at"]),
                context_meta=ctx_raw,
                stored_hash=stored_hash,
            )
            if not hash_ok:
                corrupted_to_lock.append(
                    (ep_id, expected_hash, stored_hash, str(row["ca3_seed"]), tb)
                )
                continue
            verified_rows.append((row, ctx_raw, triples_raw, tb))

        tt_by_ep: dict[str, list[dict[str, Any]]] = {}
        if verified_rows:
            ver_ids = [str(r["episode_id"]) for r, _, _, _ in verified_rows]
            ph = ",".join("?" for _ in ver_ids)
            tt_status_clause = (
                "status IN ('active','quarantined')"
                if include_quarantined
                else "status = 'active'"
            )
            tt_rows = rconn.execute(
                f"""
                SELECT triple_id, subject, predicate, object, tags_json, functional, negated,
                       created_at_iso, last_verified_iso, valid_from_iso, valid_to_iso,
                       expires_at_iso, trust_tier, provenance, source_episode_id, status
                FROM temporal_triples
                WHERE source_episode_id IN ({ph})
                  AND {tt_status_clause}
                  AND soft_deleted_at_iso IS NULL
                  AND (expires_at_iso IS NULL OR expires_at_iso > ?)
                ORDER BY valid_from_iso ASC
                """,
                [*ver_ids, now_iso],
            ).fetchall()
            for tr in tt_rows:
                tt_by_ep.setdefault(str(tr["source_episode_id"]), []).append(
                    {
                        "triple_id": str(tr["triple_id"]),
                        "subject": str(tr["subject"]),
                        "predicate": str(tr["predicate"]),
                        "object": str(tr["object"]),
                        "functional": bool(tr["functional"]),
                        "negated": bool(tr["negated"]),
                        "valid_from_iso": str(tr["valid_from_iso"]),
                        "valid_to_iso": tr["valid_to_iso"],
                        "trust_tier": float(tr["trust_tier"]),
                        "provenance": str(tr["provenance"]),
                        "status": str(tr["status"]),
                    }
                )

        for row, ctx_raw, triples_raw, tb in verified_rows:
            ep_id = str(row["episode_id"])
            seq_chain = _build_sequence_chain(rconn, ep_id)
            events.append(
                TemporalEventRecord(
                    episode_id=ep_id,
                    agent_id=str(row["agent_id"]),
                    event_timestamp=int(row["event_ts"]),
                    created_at=int(row["created_at"]),
                    location=ctx_raw.get("location"),
                    session_id=ctx_raw.get("session_id"),
                    trust_bucket=tb,
                    status=EpisodeStatus(row["status"]),
                    summary=row["raw_summary_ref"],
                    triples=tuple(SemanticTriple.model_validate(item) for item in triples_raw),
                    temporal_triples=tuple(tt_by_ep.get(ep_id, ())),
                    prev_episode_id=row["prev_episode_id"],
                    next_episode_id=row["next_episode_id"],
                    sequence_chain=seq_chain,
                )
            )

    # Korrumpierte Episoden erst NACH Schließen des Read-Snapshots sperren (kein Lock-Escalate)
    if corrupted_to_lock:
        engine._quarantine_corrupted_episodes(corrupted_to_lock)

    events.sort(key=lambda ev: (ev.event_timestamp, ev.created_at))
    return events


def multi_hop_reason(
    engine: SynapseEngine,
    query_text: str | None = None,
    symbols: Sequence[str] | None = None,
    max_hops: int = 3,
    min_edge_weight: float = 0.25,
    max_seeds: int = 4,
    max_paths: int = 10,
    use_quantum_walk: bool | None = None,
    evolution_time: float = 1.5,
) -> MultiHopReasoningResult:
    """Zyklusfreie BFS- / Spreading-Activation-Suche + optionaler Continuous-Time Quantum Walk."""
    if not engine._initialized:
        engine.initialize(hydrate=True)

    t0 = time.perf_counter()
    q_sdr = engine.encoder.encode(text=query_text, symbols=symbols)
    q_bits = q_sdr.active_bits

    seed_nodes: list[SemanticNodeRecord] = []
    seen_seeds: set[str] = set()

    if q_bits:
        min_ov = min(engine.config.min_candidate_overlap, max(1, len(q_bits) // 3))
        candidates = engine.index.query(
            q_bits,
            top_k=max(max_seeds * 2, 6),
            min_overlap=min_ov,
            record_type=RecordType.SEMANTIC,
        )
        for cand in candidates:
            node = engine.semantic_memory.get_node(cand.record_id)
            if node is not None and node.node_id not in seen_seeds:
                seen_seeds.add(node.node_id)
                seed_nodes.append(node)
            if len(seed_nodes) >= max_seeds:
                break

    # Fallback über direkte Label-Suche, falls Anfrage sehr kurz ist
    if len(seed_nodes) < max_seeds and (query_text or symbols):
        needle_terms = [
            t.strip().casefold()
            for t in [*(symbols or ()), *((query_text or "").split())]
            if len(t.strip()) >= 2
        ]
        for node in engine.semantic_memory.list_nodes():
            if node.node_id in seen_seeds:
                continue
            label_cf = node.label.casefold()
            if any(term in label_cf or label_cf in term for term in needle_terms):
                seen_seeds.add(node.node_id)
                seed_nodes.append(node)
                if len(seed_nodes) >= max_seeds:
                    break

    visited_nodes: set[str] = {n.node_id for n in seed_nodes}
    collected_paths: list[ReasoningPathRecord] = []

    queue: deque[
        tuple[
            str,  # seed_node_id
            str,  # curr_node_id
            tuple[str, ...],  # node_ids
            tuple[str, ...],  # node_labels
            tuple[str, ...],  # relations
            tuple[float, ...],  # edge_weights
            float,  # path_score
            TrustBucket,  # min_trust
            frozenset[str],  # path_visited
        ]
    ] = deque()

    for seed in seed_nodes:
        queue.append(
            (
                seed.node_id,
                seed.node_id,
                (seed.node_id,),
                (seed.label,),
                (),
                (),
                1.0,
                seed.trust_bucket,
                frozenset({seed.node_id}),
            )
        )

    eff_max_hops = max(1, min(10, int(max_hops)))
    while queue:
        (
            seed_id,
            curr_id,
            node_ids,
            node_labels,
            relations,
            edge_weights,
            path_score,
            min_trust,
            path_visited,
        ) = queue.popleft()

        if len(relations) >= eff_max_hops:
            continue

        outgoing = engine.semantic_memory.get_outgoing_edges(curr_id)
        for edge in outgoing:
            if edge.weight < min_edge_weight:
                continue
            if edge.target_node_id in path_visited:
                continue
            tgt_node = engine.semantic_memory.get_node(edge.target_node_id)
            if tgt_node is None:
                continue

            visited_nodes.add(tgt_node.node_id)
            next_min_trust = min_trust
            if edge.trust_bucket.rank < next_min_trust.rank:
                next_min_trust = edge.trust_bucket
            if tgt_node.trust_bucket.rank < next_min_trust.rank:
                next_min_trust = tgt_node.trust_bucket

            next_ids = (*node_ids, tgt_node.node_id)
            next_labels = (*node_labels, tgt_node.label)
            next_rels = (*relations, edge.relation_type)
            next_weights = (*edge_weights, float(edge.weight))
            next_score = float(path_score * max(0.01, edge.weight))

            chain_parts = [next_labels[0]]
            for rel, w, lbl in zip(next_rels, next_weights, next_labels[1:]):
                chain_parts.append(f"--[{rel} ({w:.2f})]--> {lbl}")

            collected_paths.append(
                ReasoningPathRecord(
                    seed_node_id=seed_id,
                    node_ids=next_ids,
                    node_labels=next_labels,
                    relations=next_rels,
                    edge_weights=next_weights,
                    hops=len(next_rels),
                    path_score=round(next_score, 6),
                    min_trust_bucket=next_min_trust,
                    chain_text=" ".join(chain_parts),
                    end_triples=tgt_node.canonical_triples,
                )
            )

            if len(next_rels) < eff_max_hops:
                queue.append(
                    (
                        seed_id,
                        tgt_node.node_id,
                        next_ids,
                        next_labels,
                        next_rels,
                        next_weights,
                        next_score,
                        next_min_trust,
                        path_visited | {tgt_node.node_id},
                    )
                )

    collected_paths.sort(key=lambda p: (-p.path_score, -p.hops, p.chain_text))

    qw_discoveries: tuple[QuantumWalkHit, ...] = ()
    eff_use_qw = (
        engine.config.quantum.use_quantum_walk_reasoning
        if use_quantum_walk is None
        else bool(use_quantum_walk)
    )
    if eff_use_qw and seed_nodes:
        max_sub = max(1, min(64, int(engine.config.quantum.quantum_walk_max_subgraph)))
        with engine.storage.read_connection() as rconn:
            bad_ep_ids = {
                str(r["episode_id"])
                for r in rconn.execute(
                    "SELECT episode_id FROM episodic_traces WHERE status IN ('QUARANTINED', 'CORRUPTED')"
                ).fetchall()
            }

        def _is_node_blocked(node: SemanticNodeRecord) -> bool:
            if not bad_ep_ids or not node.support_episode_ids:
                return False
            return all(eid in bad_ep_ids for eid in node.support_episode_ids)

        def _is_edge_blocked(edge: SemanticEdgeRecord) -> bool:
            if edge.weight < min_edge_weight:
                return True
            if bad_ep_ids and edge.support_episode_ids:
                return all(eid in bad_ep_ids for eid in edge.support_episode_ids)
            return False

        sub_nodes: list[str] = []
        sub_seen: set[str] = set()
        bfs_q: deque[tuple[str, int]] = deque()
        for seed in seed_nodes:
            if _is_node_blocked(seed) or seed.node_id in sub_seen:
                continue
            sub_seen.add(seed.node_id)
            sub_nodes.append(seed.node_id)
            bfs_q.append((seed.node_id, 0))
            if len(sub_nodes) >= max_sub:
                break

        while bfs_q and len(sub_nodes) < max_sub:
            curr_nid, depth = bfs_q.popleft()
            if depth >= 2:
                continue
            for edge in engine.semantic_memory.get_edges_for_node(curr_nid):
                if _is_edge_blocked(edge):
                    continue
                other_id = (
                    edge.target_node_id
                    if edge.source_node_id == curr_nid
                    else edge.source_node_id
                )
                if other_id in sub_seen:
                    continue
                other_node = engine.semantic_memory.get_node(other_id)
                if other_node is None or _is_node_blocked(other_node):
                    continue
                sub_seen.add(other_id)
                sub_nodes.append(other_id)
                bfs_q.append((other_id, depth + 1))
                if len(sub_nodes) >= max_sub:
                    break

        sub_edges: list[tuple[str, str, float]] = []
        seen_edge_ids: set[str] = set()
        for nid in sub_nodes:
            for edge in engine.semantic_memory.get_edges_for_node(nid):
                if edge.edge_id in seen_edge_ids or _is_edge_blocked(edge):
                    continue
                if edge.source_node_id in sub_seen and edge.target_node_id in sub_seen:
                    seen_edge_ids.add(edge.edge_id)
                    sub_edges.append(
                        (edge.source_node_id, edge.target_node_id, max(0.01, float(edge.weight)))
                    )

        seed_id_set = {s.node_id for s in seed_nodes if s.node_id in sub_seen}
        if sub_nodes and seed_id_set:
            qw_res = QuantumWalkGraphReasoner(gamma=1.0).propagate(
                nodes=sub_nodes,
                edges=sub_edges,
                seed_nodes=[s.node_id for s in seed_nodes if s.node_id in sub_seen],
                evolution_time=float(evolution_time),
                top_k=max(1, int(max_paths)),
                exclude_seeds=True,
                blocked_nodes={n for n in sub_nodes if (nd := engine.semantic_memory.get_node(n)) is not None and _is_node_blocked(nd)},
            )
            hits: list[QuantumWalkHit] = []
            for nid, prob in qw_res.top_nodes:
                nd = engine.semantic_memory.get_node(nid)
                hits.append(
                    QuantumWalkHit(
                        node_id=nid,
                        label=nd.label if nd is not None else nid,
                        probability=round(float(prob), 6),
                        is_seed=nid in seed_id_set,
                    )
                )
            qw_discoveries = tuple(hits)

    return MultiHopReasoningResult(
        query_text=query_text,
        seed_node_ids=tuple(n.node_id for n in seed_nodes),
        paths=tuple(collected_paths[: max(1, int(max_paths))]),
        visited_node_count=len(visited_nodes),
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        quantum_walk_discoveries=qw_discoveries,
    )


def list_open_conflicts_detailed(
    engine: SynapseEngine, limit: int = 100
) -> list[OpenConflictDetail]:
    """Verknüpft offene Konflikte mit Detaildaten beider Konfliktseiten."""
    if not engine._initialized:
        engine.initialize(hydrate=True)

    details: list[OpenConflictDetail] = []
    with engine.storage.read_connection(consistent_snapshot=True) as rconn:
        c_rows = rconn.execute(
            """
            SELECT c.conflict_id, c.conflict_reason, c.resolution_state, c.created_at,
                   c.new_episode_id, c.existing_target_id,
                   ne.agent_id AS new_agent_id, ne.trust_bucket AS new_trust_bucket,
                   ne.raw_summary_ref AS new_summary, ne.context_meta_json AS new_ctx_json,
                   ne.canonical_triples AS new_triples_json
            FROM conflict_links c
            LEFT JOIN episodic_traces ne ON ne.episode_id = c.new_episode_id
            WHERE c.resolution_state = 'OPEN'
            ORDER BY c.created_at DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()

        for row in c_rows:
            new_ctx = json.loads(row["new_ctx_json"]) if row["new_ctx_json"] else {}
            new_triples = (
                tuple(SemanticTriple.model_validate(item) for item in json.loads(row["new_triples_json"]))
                if row["new_triples_json"]
                else ()
            )
            new_tb = TrustBucket(row["new_trust_bucket"] or TrustBucket.UNVERIFIED_CHAT.value)
            tgt_id = str(row["existing_target_id"])

            ex_ep = rconn.execute(
                """
                SELECT trust_bucket, raw_summary_ref, context_meta_json, canonical_triples
                FROM episodic_traces
                WHERE episode_id = ?
                """,
                (tgt_id,),
            ).fetchone()

            if ex_ep is not None:
                ex_ctx = json.loads(ex_ep["context_meta_json"])
                ex_type = RecordType.EPISODIC
                ex_tb: TrustBucket | None = TrustBucket(ex_ep["trust_bucket"])
                ex_summary: str | None = ex_ep["raw_summary_ref"]
                ex_loc: str | None = ex_ctx.get("location")
                ex_triples = tuple(
                    SemanticTriple.model_validate(item)
                    for item in json.loads(ex_ep["canonical_triples"])
                )
            else:
                node = engine.semantic_memory.get_node(tgt_id)
                ex_type = RecordType.SEMANTIC
                if node is not None:
                    ex_tb = node.trust_bucket
                    ex_summary = node.label
                    ex_loc = None
                    ex_triples = node.canonical_triples
                else:
                    ex_tb = None
                    ex_summary = None
                    ex_loc = None
                    ex_triples = ()

            details.append(
                OpenConflictDetail(
                    conflict_id=str(row["conflict_id"]),
                    conflict_reason=str(row["conflict_reason"]),
                    resolution_state=ConflictResolutionState(row["resolution_state"]),
                    created_at=int(row["created_at"]),
                    new_episode_id=str(row["new_episode_id"]),
                    new_agent_id=row["new_agent_id"],
                    new_trust_bucket=new_tb,
                    new_summary=row["new_summary"],
                    new_location=new_ctx.get("location"),
                    new_triples=new_triples,
                    existing_target_id=tgt_id,
                    existing_target_type=ex_type,
                    existing_trust_bucket=ex_tb,
                    existing_summary=ex_summary,
                    existing_location=ex_loc,
                    existing_triples=ex_triples,
                )
            )

    return details


def resolve_conflict(
    engine: SynapseEngine,
    agent_id: str,
    conflict_id: str,
    decision: Literal[
        "keep_existing_quarantine_new",
        "accept_new_reconsolidate",
        "keep_both_separate",
    ],
    confirmed_triples: Sequence[SemanticTriple] | None = None,
) -> ConflictResolutionResult:
    """Human-in-the-Loop-Konfliktauflösung mit Governance-Prüfung & Audit-Protokoll."""
    if not engine._initialized:
        engine.initialize(hydrate=True)

    from synapse_cls.core.engine import EpisodeNotFoundError, GovernanceDeniedError

    policy = engine.get_agent_policy(agent_id)
    if (
        policy is None
        or policy.is_quarantined
        or (not policy.can_reconsolidate and policy.max_trust_bucket is not TrustBucket.SYSTEM_UI)
    ):
        engine._log_governance_denial(
            agent_id, "RESOLVE_CONFLICT", f"GOVERNANCE_DENIED:{conflict_id}", target_id=conflict_id
        )
        raise GovernanceDeniedError(
            f"Agent {agent_id!r} besitzt keine Berechtigung zur Konfliktauflösung."
        )

    with engine.storage.read_connection() as rconn:
        crow = rconn.execute(
            """
            SELECT conflict_id, new_episode_id, existing_target_id, conflict_reason, resolution_state
            FROM conflict_links
            WHERE conflict_id = ?
            """,
            (conflict_id,),
        ).fetchone()
        if crow is None:
            raise EpisodeNotFoundError(f"Konflikt {conflict_id!r} nicht gefunden.")

        new_ep_id = str(crow["new_episode_id"])
        existing_target_id = str(crow["existing_target_id"])
        new_ep_row = rconn.execute(
            """
            SELECT e.trust_bucket, e.raw_summary_ref, e.context_meta_json, e.canonical_triples,
                   e.sdr_blob, COALESCE(h.ca3_attractor_seed, '[]') AS ca3_seed
            FROM episodic_traces e
            LEFT JOIN hippocampal_indices h ON h.episode_id = e.episode_id
            WHERE e.episode_id = ?
            """,
            (new_ep_id,),
        ).fetchone()
        ex_ep_row = rconn.execute(
            "SELECT episode_id, trust_bucket, status FROM episodic_traces WHERE episode_id = ?",
            (existing_target_id,),
        ).fetchone()

    now_float = engine._time_fn()
    now_int = int(now_float)
    now_iso = engine._now_iso(now_float)

    if decision == "keep_existing_quarantine_new":
        with engine.storage.write_transaction() as tx:
            tx.conn.execute(
                "UPDATE episodic_traces SET status = 'QUARANTINED', updated_at = ? WHERE episode_id = ?",
                (now_int, new_ep_id),
            )
            tx.conn.execute(
                "UPDATE temporal_triples SET status = 'quarantined' WHERE source_episode_id = ?",
                (new_ep_id,),
            )
            tx.conn.execute(
                "UPDATE hippocampal_indices SET replay_priority = 0.0 WHERE episode_id = ?",
                (new_ep_id,),
            )
            tx.conn.execute(
                "UPDATE conflict_links SET resolution_state = 'REJECTED' WHERE conflict_id = ?",
                (conflict_id,),
            )
            if new_ep_row is not None:
                ca3_bits = [int(b) for b in json.loads(new_ep_row["ca3_seed"])]
                tb = TrustBucket(new_ep_row["trust_bucket"])
                if ca3_bits:
                    engine.hippocampus.remove_episode_weights(
                        tx=tx, episode_id=new_ep_id, ca3_bits=ca3_bits, trust_weight=tb.default_ca3_weight
                    )

            affected_ids = [
                str(r["triple_id"])
                for r in tx.conn.execute(
                    "SELECT triple_id FROM temporal_triples WHERE source_episode_id = ?",
                    (new_ep_id,),
                ).fetchall()
            ]
            audit_id = engine.storage.append_audit_log(
                tx.conn,
                agent_id=agent_id,
                operation=AuditOperation.RECONSOLIDATE,
                target_id=conflict_id,
                details={
                    "decision": decision,
                    "quarantined_episode_id": new_ep_id,
                    "existing_target_id": existing_target_id,
                },
                timestamp=now_int,
            )
            tx.after_commit(lambda eid=new_ep_id: engine.index.remove(RecordType.EPISODIC, eid))
            tx.after_commit(lambda eid=new_ep_id: engine.working_memory.evict(eid))
            if (
                engine.config.quantum.use_sdr_margin_guard
                and engine.margin_guard is not None
                and new_ep_row is not None
            ):
                neg_bits = unpack_bits(bytes(new_ep_row["sdr_blob"]), engine.config.total_bits)
                guard_ref = engine.margin_guard
                tx.after_commit(lambda g=guard_ref, b=neg_bits: g.update(b, -1))

        return ConflictResolutionResult(
            conflict_id=conflict_id,
            decision=decision,
            resolution_state=ConflictResolutionState.REJECTED,
            quarantined_episode_id=new_ep_id,
            affected_triple_ids=tuple(affected_ids),
            audit_log_id=audit_id,
        )

    if decision == "accept_new_reconsolidate":
        if not policy.can_reconsolidate:
            engine._log_governance_denial(
                agent_id, "RESOLVE_CONFLICT", "RECONSOLIDATE_DISABLED", target_id=conflict_id
            )
            raise GovernanceDeniedError(
                f"Agent {agent_id!r} besitzt keine Rekonsolidierungs-Berechtigung."
            )

        if confirmed_triples is not None:
            eff_triples = list(confirmed_triples)
        elif new_ep_row is not None:
            eff_triples = [
                SemanticTriple.model_validate(item)
                for item in json.loads(new_ep_row["canonical_triples"])
            ]
        else:
            eff_triples = []

        eff_text = new_ep_row["raw_summary_ref"] if new_ep_row is not None else None
        eff_ctx = (
            ContextMetadata.model_validate(json.loads(new_ep_row["context_meta_json"]))
            if new_ep_row is not None
            else None
        )

        if ex_ep_row is not None:
            recons = engine.reconsolidate(
                agent_id=agent_id,
                target_episode_id=existing_target_id,
                new_triples=eff_triples,
                new_text=eff_text,
                new_context=eff_ctx,
                conflict_id=conflict_id,
            )
            # Temporal-Ledger synchronisieren
            with engine.storage.write_transaction() as tx:
                tx.conn.execute(
                    """
                    UPDATE temporal_triples
                    SET status = 'superseded', valid_to_iso = COALESCE(valid_to_iso, ?)
                    WHERE source_episode_id = ? AND status = 'active'
                    """,
                    (now_iso, existing_target_id),
                )
                tx.conn.execute(
                    "UPDATE episodic_traces SET version = version + 1, updated_at = ? WHERE episode_id = ?",
                    (now_int, existing_target_id),
                )
                new_tts = [
                    TemporalSemanticTriple.from_semantic_triple(
                        t,
                        source_trace_id=existing_target_id,
                        trust_tier=policy.max_trust_bucket.default_ca3_weight,
                        provenance=f"reconsolidate:{agent_id}",
                        status="active",
                        valid_from_iso=now_iso,
                    )
                    for t in eff_triples
                ]
                engine._persist_temporal_triples(
                    tx=tx,
                    episode_id=existing_target_id,
                    triples=new_tts,
                    now_iso=now_iso,
                    now_int=now_int,
                    allow_supersede=True,
                )
                audit_id = engine.storage.append_audit_log(
                    tx.conn,
                    agent_id=agent_id,
                    operation=AuditOperation.RECONSOLIDATE,
                    target_id=conflict_id,
                    details={
                        "decision": decision,
                        "reconsolidated_target_id": existing_target_id,
                        "new_content_hash": recons.new_content_hash,
                    },
                    timestamp=now_int,
                )
                affected_ids = tuple(t.triple_id for t in new_tts)

            return ConflictResolutionResult(
                conflict_id=conflict_id,
                decision=decision,
                resolution_state=ConflictResolutionState.RECONSOLIDATED,
                reconsolidated_target_id=existing_target_id,
                affected_triple_ids=affected_ids,
                audit_log_id=audit_id,
            )

        # Ziel ist ein SemanticNodeRecord
        sem_node = engine.semantic_memory.get_node(existing_target_id)
        if sem_node is None:
            raise EpisodeNotFoundError(f"Konflikt-Ziel {existing_target_id!r} nicht gefunden.")
        if not policy.max_trust_bucket.can_override(sem_node.trust_bucket) or (
            (sem_node.is_protected or sem_node.trust_bucket is TrustBucket.TRUSTED_INTERNAL)
            and policy.max_trust_bucket is not TrustBucket.TRUSTED_INTERNAL
        ):
            engine._log_governance_denial(
                agent_id,
                "RESOLVE_CONFLICT",
                f"TRUST_TOO_LOW:{policy.max_trust_bucket.value}",
                target_id=existing_target_id,
            )
            raise GovernanceDeniedError(
                f"Agent {agent_id!r} darf SemanticNode {existing_target_id!r} nicht überschreiben."
            )

        new_sdr = engine.encoder.encode(text=eff_text, triples=eff_triples, context=eff_ctx)
        upd_node = SemanticNodeRecord(
            node_id=sem_node.node_id,
            label=sem_node.label,
            prototype_bits=new_sdr.active_bits if new_sdr.active_bits else sem_node.prototype_bits,
            canonical_triples=tuple(eff_triples),
            trust_bucket=policy.max_trust_bucket,
            support_count=sem_node.support_count,
            support_episode_ids=tuple(sorted(set([*sem_node.support_episode_ids, new_ep_id]))),
            is_protected=sem_node.is_protected,
            retention_score=sem_node.retention_score,
            updated_at=now_int,
        )
        with engine.storage.write_transaction() as tx:
            engine._persist_semantic_node(tx, upd_node, add_provenance_ep_ids=(new_ep_id,))
            tx.conn.execute(
                "UPDATE conflict_links SET resolution_state = 'RECONSOLIDATED' WHERE conflict_id = ?",
                (conflict_id,),
            )
            audit_id = engine.storage.append_audit_log(
                tx.conn,
                agent_id=agent_id,
                operation=AuditOperation.RECONSOLIDATE,
                target_id=conflict_id,
                details={
                    "decision": decision,
                    "reconsolidated_target_id": existing_target_id,
                    "target_type": "semantic",
                },
                timestamp=now_int,
            )

        return ConflictResolutionResult(
            conflict_id=conflict_id,
            decision=decision,
            resolution_state=ConflictResolutionState.RECONSOLIDATED,
            reconsolidated_target_id=existing_target_id,
            audit_log_id=audit_id,
        )

    # decision == "keep_both_separate"
    with engine.storage.write_transaction() as tx:
        tx.conn.execute(
            "UPDATE conflict_links SET resolution_state = 'RECONSOLIDATED' WHERE conflict_id = ?",
            (conflict_id,),
        )
        audit_id = engine.storage.append_audit_log(
            tx.conn,
            agent_id=agent_id,
            operation=AuditOperation.RECONSOLIDATE,
            target_id=conflict_id,
            details={
                "decision": decision,
                "kept_separate": [new_ep_id, existing_target_id],
            },
            timestamp=now_int,
        )

    return ConflictResolutionResult(
        conflict_id=conflict_id,
        decision=decision,
        resolution_state=ConflictResolutionState.RECONSOLIDATED,
        audit_log_id=audit_id,
    )


def build_agent_briefing(engine: SynapseEngine, max_chars: int = 2400) -> str:
    """Erstellt ein hart auf `max_chars` begrenztes System-Briefing."""
    if not engine._initialized:
        engine.initialize(hydrate=True)

    eff_max = max(64, int(max_chars))
    now_iso = engine._now_iso()
    with engine.storage.read_connection(consistent_snapshot=True) as rconn:
        ep_count = int(
            rconn.execute(
                "SELECT COUNT(*) FROM episodic_traces WHERE status = 'ACTIVE' AND soft_deleted_at_iso IS NULL"
            ).fetchone()[0]
        )
        open_conflicts = int(
            rconn.execute("SELECT COUNT(*) FROM conflict_links WHERE resolution_state = 'OPEN'").fetchone()[0]
        )
        hyp_count = int(
            rconn.execute("SELECT COUNT(*) FROM temporal_triples WHERE status = 'hypothesis'").fetchone()[0]
        )
        trusted_rows = rconn.execute(
            """
            SELECT e.episode_id, e.canonical_triples
            FROM episodic_traces e
            WHERE e.status = 'ACTIVE'
              AND e.trust_bucket = 'TRUSTED_INTERNAL'
              AND e.soft_deleted_at_iso IS NULL
              AND (e.expires_at_iso IS NULL OR e.expires_at_iso > ?)
            ORDER BY e.created_at DESC
            LIMIT 12
            """,
            (now_iso,),
        ).fetchall()

    trusted_facts: list[str] = []
    seen_f: set[tuple[str, str, str]] = set()
    for node in engine.semantic_memory.list_nodes():
        if node.trust_bucket is TrustBucket.TRUSTED_INTERNAL:
            for tr in node.canonical_triples:
                key = (tr.subject.casefold(), tr.predicate.casefold(), tr.object.casefold())
                if key not in seen_f:
                    seen_f.add(key)
                    trusted_facts.append(f"- {tr.subject} {tr.predicate} {tr.object}")

    for row in trusted_rows:
        for item in json.loads(row["canonical_triples"]):
            tr = SemanticTriple.model_validate(item)
            key = (tr.subject.casefold(), tr.predicate.casefold(), tr.object.casefold())
            if key not in seen_f:
                seen_f.add(key)
                trusted_facts.append(f"- {tr.subject} {tr.predicate} {tr.object}")

    policies = sorted(
        engine.procedural_memory.list_policies(),
        key=lambda p: (-p.q_value, -p.success_rate, p.policy_id),
    )

    lines: list[str] = [
        "# SYNAPSE-CLS Briefing",
        (
            f"System: {ep_count} Episoden | {len(engine.semantic_memory.list_nodes())} Semantik-Knoten "
            f"| {len(policies)} Routinen | {open_conflicts} offene Konflikte | {hyp_count} Hypothesen"
        ),
    ]
    if open_conflicts > 0:
        lines.append("## Offene Konflikte")
        for c in list_open_conflicts_detailed(engine, limit=3):
            lines.append(f"- [{c.conflict_id}] {c.conflict_reason}")

    if trusted_facts:
        lines.append("## Gesicherte Fakten (TRUSTED_INTERNAL)")
        lines.extend(trusted_facts[:12])

    if policies:
        lines.append("## Top-Routinen")
        for p in policies[:5]:
            lines.append(
                f"- {p.policy_id}: Q={p.q_value:.2f}, Erfolg={p.success_rate:.0%}, Schritte={len(p.action_plan)}"
            )

    text = "\n".join(lines)
    if len(text) <= eff_max:
        return text
    if eff_max <= 3:
        return text[:eff_max]
    return text[: eff_max - 3].rstrip() + "..."


def export_knowledge_markdown(engine: SynapseEngine) -> str:
    """Exportiert Semantik-Knoten, [[Wikilink]]-Kanten, bi-temporale Tripel & Routinen als Markdown."""
    if not engine._initialized:
        engine.initialize(hydrate=True)

    nodes = sorted(engine.semantic_memory.list_nodes(), key=lambda n: n.label.casefold())
    node_label_map = {n.node_id: n.label for n in nodes}
    edges_seen: dict[str, SemanticEdgeRecord] = {}
    for n in nodes:
        for e in engine.semantic_memory.get_outgoing_edges(n.node_id):
            edges_seen[e.edge_id] = e
    edges = sorted(edges_seen.values(), key=lambda e: (-e.weight, e.edge_id))

    with engine.storage.read_connection(consistent_snapshot=True) as rconn:
        tt_rows = rconn.execute(
            """
            SELECT triple_id, subject, predicate, object, status, trust_tier,
                   valid_from_iso, valid_to_iso, provenance
            FROM temporal_triples
            WHERE soft_deleted_at_iso IS NULL AND status != 'quarantined'
            ORDER BY valid_from_iso DESC
            LIMIT 250
            """
        ).fetchall()

    policies = sorted(
        engine.procedural_memory.list_policies(),
        key=lambda p: (-p.q_value, p.policy_id),
    )

    lines: list[str] = [
        "# SYNAPSE-CLS Wissensgraph-Export",
        "",
        "## Semantische Konzepte",
    ]
    if not nodes:
        lines.append("_Keine konsolidierten Konzepte vorhanden._")
    for n in nodes:
        lines.append(
            f"### [[{n.label}]] (`{n.trust_bucket.value}`, Support: {n.support_count})"
        )
        for tr in n.canonical_triples:
            lines.append(f"- [[{tr.subject}]] `{tr.predicate}` [[{tr.object}]] (Conf: {tr.confidence:.2f})")
        lines.append("")

    lines.append("## Relationen & Graphen-Kanten")
    if not edges:
        lines.append("_Keine Kanten vorhanden._")
    for e in edges:
        src_lbl = node_label_map.get(e.source_node_id, e.source_node_id)
        tgt_lbl = node_label_map.get(e.target_node_id, e.target_node_id)
        lines.append(
            f"- [[{src_lbl}]] --[{e.relation_type} ({e.weight:.2f})]--> [[{tgt_lbl}]] ({e.trust_bucket.value})"
        )

    lines.extend(["", "## Bi-Temporale Fakten"])
    if not tt_rows:
        lines.append("_Keine temporalen Tripel vorhanden._")
    for r in tt_rows:
        win = f"{r['valid_from_iso']} -> {r['valid_to_iso'] or 'jetzt'}"
        lines.append(
            f"- [{r['status']}] [[{r['subject']}]] `{r['predicate']}` `{r['object']}` "
            f"(Trust: {float(r['trust_tier']):.2f}, {win}, Quelle: `{r['provenance']}`)"
        )

    lines.extend(["", "## Prozedurale Routinen"])
    if not policies:
        lines.append("_Keine prozeduralen Routinen vorhanden._")
    for p in policies:
        lines.append(
            f"- **{p.policy_id}**: Q={p.q_value:.2f}, Erfolgsrate={p.success_rate:.0%}, "
            f"Ausführungen={p.execution_count}, Steifigkeit={p.stiffness:.2f}"
        )

    return "\n".join(lines).strip() + "\n"
