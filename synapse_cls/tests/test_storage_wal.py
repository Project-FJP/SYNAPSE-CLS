from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from synapse_cls.core.sdr import pack_bits
from synapse_cls.core.storage import SQLiteWALManager
from synapse_cls.models import (
    AuditOperation,
    ContextMetadata,
    SemanticTriple,
    TrustBucket,
    canonical_json,
    compute_episode_content_hash,
)


def _insert_dummy_episode(
    conn: sqlite3.Connection,
    episode_id: str,
    agent_id: str = "hermes",
    bits: list[int] | None = None,
) -> None:
    active = bits or [5, 100, 3100, 6200]
    blob = pack_bits(active)
    triples = [SemanticTriple(subject="svc", predicate="port", object="8080")]
    ctx = ContextMetadata(timestamp=1796673600, agent_id=agent_id)
    content_hash = compute_episode_content_hash(
        episode_id=episode_id,
        sdr_blob=blob,
        canonical_triples=triples,
        agent_id=agent_id,
        trust_bucket=TrustBucket.TRUSTED_INTERNAL,
        created_at=1796673600,
        context_meta=ctx,
    )
    conn.execute(
        """
        INSERT INTO episodic_traces (
            episode_id, agent_id, sdr_blob, active_bits_json, context_meta_json,
            canonical_triples, raw_summary_ref, trust_bucket, consolidation_stage,
            is_labilized, status, tags_json, content_hash, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            episode_id,
            agent_id,
            blob,
            "[5,100,3100,6200]",
            canonical_json(ctx.model_dump(mode="json")),
            canonical_json([t.model_dump(mode="json") for t in triples]),
            "raw",
            TrustBucket.TRUSTED_INTERNAL.value,
            0.0,
            0,
            "ACTIVE",
            '["infra_prod"]',
            content_hash,
            1796673600,
            1796673600,
        ),
    )


def test_wal_pragmas_and_default_policies(tmp_path: Path) -> None:
    db_path = tmp_path / "synapse.db"
    mgr = SQLiteWALManager(db_path)
    mgr.initialize()
    try:
        with mgr.read_connection() as rconn:
            assert str(rconn.execute("PRAGMA journal_mode").fetchone()[0]).lower() == "wal"
            assert int(rconn.execute("PRAGMA foreign_keys").fetchone()[0]) == 1
            assert int(rconn.execute("PRAGMA query_only").fetchone()[0]) == 1

            rows = rconn.execute("SELECT agent_id FROM agent_policies").fetchall()
            agents = {row["agent_id"] for row in rows}
            assert {"system_admin", "hermes", "claude", "chatgpt", "dashboard_ui"} <= agents
    finally:
        mgr.close()


def test_foreign_key_cascade_and_check_constraints(tmp_path: Path) -> None:
    mgr = SQLiteWALManager(tmp_path / "synapse.db")
    mgr.initialize()
    try:
        with mgr.write_transaction() as tx:
            _insert_dummy_episode(tx.conn, "ep_1")
            tx.conn.execute(
                """
                INSERT INTO hippocampal_indices (episode_id, dg_separated_bits, ca3_attractor_seed)
                VALUES ('ep_1', '[5,100]', '[5,100]')
                """
            )
            tx.conn.execute(
                """
                INSERT INTO conflict_links (conflict_id, new_episode_id, existing_target_id, conflict_reason, created_at)
                VALUES ('c_1', 'ep_1', 'ep_0', 'SYMBOL_CONTRADICTION', 1796673600)
                """
            )

        with mgr.write_transaction() as tx:
            tx.conn.execute("DELETE FROM episodic_traces WHERE episode_id = 'ep_1'")

        with mgr.read_connection() as rconn:
            assert rconn.execute("SELECT COUNT(*) FROM hippocampal_indices").fetchone()[0] == 0
            assert rconn.execute("SELECT COUNT(*) FROM conflict_links").fetchone()[0] == 0

        with pytest.raises(sqlite3.IntegrityError):
            with mgr.write_transaction() as tx:
                tx.conn.execute(
                    """
                    INSERT INTO episodic_traces (
                        episode_id, agent_id, sdr_blob, active_bits_json, context_meta_json,
                        canonical_triples, trust_bucket, content_hash, created_at, updated_at
                    ) VALUES ('bad', 'hermes', X'00', '[]', '{}', '[]', 'TRUSTED_INTERNAL',
                              '0000000000000000000000000000000000000000000000000000000000000000', 1, 1)
                    """
                )

        with pytest.raises(sqlite3.IntegrityError):
            with mgr.write_transaction() as tx:
                tx.conn.execute(
                    "INSERT INTO ca3_weights (bit_low, bit_high, weight_sum, ref_count) VALUES (10, 5, 1.0, 1)"
                )
    finally:
        mgr.close()


def test_write_through_consistency_and_savepoint_rollback(tmp_path: Path) -> None:
    mgr = SQLiteWALManager(tmp_path / "synapse.db")
    mgr.initialize()
    ram_events: list[str] = []
    try:
        with pytest.raises(RuntimeError):
            with mgr.write_transaction() as tx:
                _insert_dummy_episode(tx.conn, "ep_rollback")
                tx.after_commit(lambda: ram_events.append("ep_rollback"))
                raise RuntimeError("Simulierter Fehler vor Commit")

        assert ram_events == []
        with mgr.read_connection() as rconn:
            assert rconn.execute("SELECT COUNT(*) FROM episodic_traces").fetchone()[0] == 0

        with mgr.write_transaction() as tx:
            _insert_dummy_episode(tx.conn, "ep_outer")
            tx.after_commit(lambda: ram_events.append("ep_outer"))

            with pytest.raises(ValueError):
                with tx.savepoint("pre_prune_check"):
                    _insert_dummy_episode(tx.conn, "ep_inner_aborted")
                    tx.after_commit(lambda: ram_events.append("ep_inner_aborted"))
                    raise ValueError("Schutzschalter ausgelöst")

            mgr.append_audit_log(
                tx.conn,
                "system_admin",
                AuditOperation.PRUNE_ROLLBACK,
                "ep_outer",
                {"reason": "circuit_breaker"},
            )

        assert ram_events == ["ep_outer"]
        with mgr.read_connection() as rconn:
            ids = {r[0] for r in rconn.execute("SELECT episode_id FROM episodic_traces").fetchall()}
            assert ids == {"ep_outer"}
    finally:
        mgr.close()


def test_concurrent_readers_and_serialized_writers_no_locks(tmp_path: Path) -> None:
    mgr = SQLiteWALManager(tmp_path / "synapse.db")
    mgr.initialize()
    errors: list[BaseException] = []
    stop_event = threading.Event()
    read_iterations = 0
    read_lock = threading.Lock()

    def writer_worker(worker_idx: int) -> None:
        try:
            for i in range(25):
                ep_id = f"w{worker_idx}_ep{i}"
                with mgr.write_transaction() as tx:
                    _insert_dummy_episode(tx.conn, ep_id)
                time.sleep(0.001)
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    def reader_worker() -> None:
        nonlocal read_iterations
        try:
            while not stop_event.is_set():
                with mgr.read_connection() as rconn:
                    _ = rconn.execute("SELECT COUNT(*) FROM episodic_traces").fetchone()[0]
                with read_lock:
                    read_iterations += 1
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    try:
        readers = [threading.Thread(target=reader_worker) for _ in range(3)]
        writers = [threading.Thread(target=writer_worker, args=(idx,)) for idx in range(2)]
        for r in readers:
            r.start()
        for w in writers:
            w.start()
        for w in writers:
            w.join()
        stop_event.set()
        for r in readers:
            r.join()

        assert not errors
        assert read_iterations > 0
        with mgr.read_connection() as rconn:
            assert rconn.execute("SELECT COUNT(*) FROM episodic_traces").fetchone()[0] == 50
    finally:
        mgr.close()
