from __future__ import annotations

import queue
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from synapse_cls.config import SynapseConfig
from synapse_cls.models import AuditOperation, TrustBucket, canonical_json

_SAVEPOINT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS episodic_traces (
        episode_id           TEXT PRIMARY KEY,
        agent_id             TEXT NOT NULL,
        sdr_blob             BLOB NOT NULL CHECK(length(sdr_blob) = 1024),
        active_bits_json     TEXT NOT NULL,
        context_meta_json    TEXT NOT NULL,
        canonical_triples    TEXT NOT NULL,
        raw_summary_ref      TEXT,
        trust_bucket         TEXT NOT NULL CHECK(trust_bucket IN ('UNVERIFIED_CHAT','VERIFIED_AGENT','SYSTEM_UI','TRUSTED_INTERNAL')),
        consolidation_stage  REAL NOT NULL DEFAULT 0.0 CHECK(consolidation_stage >= 0.0 AND consolidation_stage <= 1.0),
        is_labilized         INTEGER NOT NULL DEFAULT 0 CHECK(is_labilized IN (0, 1)),
        status               TEXT NOT NULL DEFAULT 'ACTIVE' CHECK(status IN ('ACTIVE','QUARANTINED','CORRUPTED')),
        tags_json            TEXT NOT NULL DEFAULT '[]',
        content_hash         TEXT NOT NULL CHECK(length(content_hash) = 64),
        created_at           INTEGER NOT NULL,
        updated_at           INTEGER NOT NULL,
        version              INTEGER NOT NULL DEFAULT 1,
        expires_at_iso       TEXT,
        soft_deleted_at_iso  TEXT,
        role_preset          TEXT DEFAULT 'worker',
        phasor_angles_blob   BLOB
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_ep_status ON episodic_traces(status, consolidation_stage);",
    "CREATE INDEX IF NOT EXISTS idx_ep_created ON episodic_traces(created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_ep_agent ON episodic_traces(agent_id, status);",
    """
    CREATE TABLE IF NOT EXISTS temporal_triples (
        triple_id            TEXT PRIMARY KEY,
        subject              TEXT NOT NULL,
        predicate            TEXT NOT NULL,
        object               TEXT NOT NULL,
        tags_json            TEXT NOT NULL DEFAULT '[]',
        functional           INTEGER NOT NULL DEFAULT 0 CHECK(functional IN (0, 1)),
        negated              INTEGER NOT NULL DEFAULT 0 CHECK(negated IN (0, 1)),
        created_at_iso       TEXT NOT NULL,
        last_verified_iso    TEXT NOT NULL,
        valid_from_iso       TEXT NOT NULL,
        valid_to_iso         TEXT,
        expires_at_iso       TEXT,
        soft_deleted_at_iso  TEXT,
        trust_tier           REAL NOT NULL DEFAULT 0.75 CHECK(trust_tier >= 0.0 AND trust_tier <= 1.0),
        provenance           TEXT NOT NULL DEFAULT 'system1:deterministic',
        source_episode_id    TEXT NOT NULL,
        superseded_by_id     TEXT,
        status               TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','superseded','hypothesis','quarantined')),
        FOREIGN KEY (source_episode_id) REFERENCES episodic_traces(episode_id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_tt_subject_pred_status ON temporal_triples(subject, predicate, status);",
    "CREATE INDEX IF NOT EXISTS idx_tt_valid_window ON temporal_triples(valid_from_iso, valid_to_iso);",
    "CREATE INDEX IF NOT EXISTS idx_tt_source_ep ON temporal_triples(source_episode_id);",
    """
    CREATE TABLE IF NOT EXISTS hippocampal_indices (
        episode_id           TEXT PRIMARY KEY,
        dg_separated_bits    TEXT NOT NULL,
        ca3_attractor_seed   TEXT NOT NULL,
        prev_episode_id      TEXT,
        next_episode_id      TEXT,
        replay_priority      REAL NOT NULL DEFAULT 0.5 CHECK(replay_priority >= 0.0),
        retention_score      REAL NOT NULL DEFAULT 1.0 CHECK(retention_score >= 0.0),
        is_protected         INTEGER NOT NULL DEFAULT 0 CHECK(is_protected IN (0, 1)),
        last_replayed_at     INTEGER,
        FOREIGN KEY (episode_id) REFERENCES episodic_traces(episode_id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_hip_replay ON hippocampal_indices(replay_priority DESC);",
    "CREATE INDEX IF NOT EXISTS idx_hip_retention ON hippocampal_indices(is_protected, retention_score);",
    """
    CREATE TABLE IF NOT EXISTS ca3_weights (
        bit_low              INTEGER NOT NULL CHECK(bit_low >= 0 AND bit_low <= 8191),
        bit_high             INTEGER NOT NULL CHECK(bit_high >= 0 AND bit_high <= 8191 AND bit_low < bit_high),
        weight_sum           REAL NOT NULL DEFAULT 0.0,
        ref_count            INTEGER NOT NULL DEFAULT 0 CHECK(ref_count >= 0),
        effective_weight     REAL NOT NULL DEFAULT 0.0,
        PRIMARY KEY (bit_low, bit_high)
    ) WITHOUT ROWID;
    """,
    """
    CREATE TABLE IF NOT EXISTS semantic_nodes (
        node_id              TEXT PRIMARY KEY,
        label                TEXT NOT NULL,
        prototype_sdr_blob   BLOB NOT NULL CHECK(length(prototype_sdr_blob) = 1024),
        canonical_triples    TEXT NOT NULL,
        trust_bucket         TEXT NOT NULL CHECK(trust_bucket IN ('UNVERIFIED_CHAT','VERIFIED_AGENT','SYSTEM_UI','TRUSTED_INTERNAL')),
        support_count        INTEGER NOT NULL DEFAULT 1 CHECK(support_count >= 0),
        support_episode_ids  TEXT NOT NULL DEFAULT '[]',
        is_protected         INTEGER NOT NULL DEFAULT 0 CHECK(is_protected IN (0, 1)),
        retention_score      REAL NOT NULL DEFAULT 1.0 CHECK(retention_score >= 0.0),
        updated_at           INTEGER NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_sem_node_label ON semantic_nodes(label);",
    """
    CREATE TABLE IF NOT EXISTS semantic_node_provenance (
        node_id              TEXT NOT NULL,
        episode_id           TEXT NOT NULL,
        PRIMARY KEY (node_id, episode_id),
        FOREIGN KEY (node_id) REFERENCES semantic_nodes(node_id) ON DELETE CASCADE,
        FOREIGN KEY (episode_id) REFERENCES episodic_traces(episode_id) ON DELETE CASCADE
    ) WITHOUT ROWID;
    """,
    "CREATE INDEX IF NOT EXISTS idx_snp_episode ON semantic_node_provenance(episode_id);",
    """
    CREATE TABLE IF NOT EXISTS semantic_edges (
        edge_id              TEXT PRIMARY KEY,
        source_node_id       TEXT NOT NULL,
        target_node_id       TEXT NOT NULL,
        relation_type        TEXT NOT NULL,
        weight               REAL NOT NULL DEFAULT 0.5,
        trust_bucket         TEXT NOT NULL CHECK(trust_bucket IN ('UNVERIFIED_CHAT','VERIFIED_AGENT','SYSTEM_UI','TRUSTED_INTERNAL')),
        support_episode_ids  TEXT NOT NULL DEFAULT '[]',
        retention_score      REAL NOT NULL DEFAULT 1.0 CHECK(retention_score >= 0.0),
        is_protected         INTEGER NOT NULL DEFAULT 0 CHECK(is_protected IN (0, 1)),
        FOREIGN KEY (source_node_id) REFERENCES semantic_nodes(node_id) ON DELETE CASCADE,
        FOREIGN KEY (target_node_id) REFERENCES semantic_nodes(node_id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_sem_edge_src ON semantic_edges(source_node_id, relation_type);",
    "CREATE INDEX IF NOT EXISTS idx_sem_edge_tgt ON semantic_edges(target_node_id);",
    "CREATE INDEX IF NOT EXISTS idx_sem_edge_ret ON semantic_edges(is_protected, retention_score);",
    """
    CREATE TABLE IF NOT EXISTS semantic_edge_provenance (
        edge_id              TEXT NOT NULL,
        episode_id           TEXT NOT NULL,
        PRIMARY KEY (edge_id, episode_id),
        FOREIGN KEY (edge_id) REFERENCES semantic_edges(edge_id) ON DELETE CASCADE,
        FOREIGN KEY (episode_id) REFERENCES episodic_traces(episode_id) ON DELETE CASCADE
    ) WITHOUT ROWID;
    """,
    "CREATE INDEX IF NOT EXISTS idx_sep_episode ON semantic_edge_provenance(episode_id);",
    """
    CREATE TABLE IF NOT EXISTS conflict_links (
        conflict_id          TEXT PRIMARY KEY,
        new_episode_id       TEXT NOT NULL,
        existing_target_id   TEXT NOT NULL,
        conflict_reason      TEXT NOT NULL,
        resolution_state     TEXT NOT NULL DEFAULT 'OPEN' CHECK(resolution_state IN ('OPEN','RECONSOLIDATED','REJECTED')),
        created_at           INTEGER NOT NULL,
        FOREIGN KEY (new_episode_id) REFERENCES episodic_traces(episode_id) ON DELETE CASCADE
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_conflict_state ON conflict_links(resolution_state, created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_conflict_target ON conflict_links(existing_target_id);",
    """
    CREATE TABLE IF NOT EXISTS procedural_policies (
        policy_id            TEXT PRIMARY KEY,
        trigger_sdr_blob     BLOB NOT NULL CHECK(length(trigger_sdr_blob) = 1024),
        action_plan_json     TEXT NOT NULL,
        q_value              REAL NOT NULL DEFAULT 0.0,
        success_rate         REAL NOT NULL DEFAULT 0.0 CHECK(success_rate >= 0.0 AND success_rate <= 1.0),
        execution_count      INTEGER NOT NULL DEFAULT 0 CHECK(execution_count >= 0),
        stiffness            REAL NOT NULL DEFAULT 0.1 CHECK(stiffness >= 0.0 AND stiffness <= 1.0),
        source_episode_ids   TEXT NOT NULL DEFAULT '[]',
        updated_at           INTEGER NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS procedural_policy_provenance (
        policy_id            TEXT NOT NULL,
        episode_id           TEXT NOT NULL,
        PRIMARY KEY (policy_id, episode_id),
        FOREIGN KEY (policy_id) REFERENCES procedural_policies(policy_id) ON DELETE CASCADE,
        FOREIGN KEY (episode_id) REFERENCES episodic_traces(episode_id) ON DELETE CASCADE
    ) WITHOUT ROWID;
    """,
    "CREATE INDEX IF NOT EXISTS idx_ppp_episode ON procedural_policy_provenance(episode_id);",
    """
    CREATE TABLE IF NOT EXISTS agent_policies (
        agent_id             TEXT PRIMARY KEY,
        max_trust_bucket     TEXT NOT NULL CHECK(max_trust_bucket IN ('UNVERIFIED_CHAT','VERIFIED_AGENT','SYSTEM_UI','TRUSTED_INTERNAL')),
        can_write            INTEGER NOT NULL DEFAULT 1 CHECK(can_write IN (0, 1)),
        can_reconsolidate    INTEGER NOT NULL DEFAULT 0 CHECK(can_reconsolidate IN (0, 1)),
        can_unlearn          INTEGER NOT NULL DEFAULT 0 CHECK(can_unlearn IN (0, 1)),
        is_quarantined       INTEGER NOT NULL DEFAULT 0 CHECK(is_quarantined IN (0, 1)),
        rate_limit_per_min   INTEGER NOT NULL DEFAULT 120 CHECK(rate_limit_per_min >= 0),
        updated_at           INTEGER NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        log_id               INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp            INTEGER NOT NULL,
        agent_id             TEXT NOT NULL,
        operation            TEXT NOT NULL,
        target_id            TEXT,
        details_json         TEXT NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_audit_op_target ON audit_log(operation, target_id);",
    """
    CREATE TABLE IF NOT EXISTS validation_anchors (
        anchor_id            TEXT PRIMARY KEY,
        query_text           TEXT NOT NULL,
        query_symbols_json   TEXT NOT NULL DEFAULT '[]',
        expected_target_id   TEXT NOT NULL,
        min_confidence       REAL NOT NULL DEFAULT 0.75 CHECK(min_confidence >= 0.0 AND min_confidence <= 1.0),
        is_protected_fact    INTEGER NOT NULL DEFAULT 1 CHECK(is_protected_fact IN (0, 1)),
        created_at           INTEGER NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS system_kv_state (
        key                  TEXT PRIMARY KEY,
        value_json           TEXT NOT NULL,
        updated_at           INTEGER NOT NULL
    );
    """,
)

DEFAULT_AGENT_POLICIES: tuple[tuple[str, str, int, int, int, int, int], ...] = (
    ("system_admin", TrustBucket.TRUSTED_INTERNAL.value, 1, 1, 1, 0, 10000),
    ("hermes", TrustBucket.TRUSTED_INTERNAL.value, 1, 1, 0, 0, 600),
    ("claude", TrustBucket.VERIFIED_AGENT.value, 1, 0, 0, 0, 300),
    ("chatgpt", TrustBucket.UNVERIFIED_CHAT.value, 1, 0, 0, 0, 60),
    ("dashboard_ui", TrustBucket.SYSTEM_UI.value, 0, 0, 0, 0, 600),
)

_EPISODIC_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("version", "INTEGER NOT NULL DEFAULT 1"),
    ("expires_at_iso", "TEXT"),
    ("soft_deleted_at_iso", "TEXT"),
    ("role_preset", "TEXT DEFAULT 'worker'"),
    ("phasor_angles_blob", "BLOB"),
)


class WriteTransactionContext:
    """Kapselt eine laufende SQLite-Schreibtransaktion samt Write-Through-RAM-Callbacks und CA3-Overlay."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._post_commit_callbacks: list[Callable[[], None]] = []
        self.ca3_staged_pairs: dict[tuple[int, int], tuple[float, int]] = {}
        self.ca3_staged_evictions: set[str] = set()

    def after_commit(self, callback: Callable[[], None]) -> None:
        self._post_commit_callbacks.append(callback)

    @contextmanager
    def savepoint(self, name: str) -> Iterator[None]:
        if not _SAVEPOINT_RE.match(name):
            raise ValueError(f"Ungültiger Savepoint-Name: {name!r}")
        checkpoint_idx = len(self._post_commit_callbacks)
        pairs_snapshot = dict(self.ca3_staged_pairs)
        evictions_snapshot = set(self.ca3_staged_evictions)
        self.conn.execute(f"SAVEPOINT {name}")
        try:
            yield
        except BaseException:
            self.conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
            self.conn.execute(f"RELEASE SAVEPOINT {name}")
            del self._post_commit_callbacks[checkpoint_idx:]
            self.ca3_staged_pairs = pairs_snapshot
            self.ca3_staged_evictions = evictions_snapshot
            raise
        else:
            self.conn.execute(f"RELEASE SAVEPOINT {name}")

    def _run_post_commit(self) -> None:
        callbacks = self._post_commit_callbacks
        self._post_commit_callbacks = []
        self.ca3_staged_pairs.clear()
        self.ca3_staged_evictions.clear()
        for cb in callbacks:
            cb()

    def _discard_callbacks(self) -> None:
        self._post_commit_callbacks.clear()
        self.ca3_staged_pairs.clear()
        self.ca3_staged_evictions.clear()


class SQLiteWALManager:
    """Single-Writer / Multi-Reader WAL-Manager für synapse.db."""

    def __init__(self, db_path: str | Path, config: SynapseConfig | None = None) -> None:
        raw_path = str(db_path)
        if raw_path == ":memory:" or raw_path.startswith("file::memory:"):
            raise ValueError("SQLiteWALManager benötigt einen dateibasierten Pfad.")
        self.db_path = Path(db_path).resolve()
        self.config = config or SynapseConfig()
        self._write_lock = threading.RLock()
        self._closed = False
        self._writer_conn: sqlite3.Connection | None = None
        self._reader_pool: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(
            maxsize=self.config.reader_pool_size
        )

    @staticmethod
    def _migrate_schema(conn: sqlite3.Connection) -> None:
        existing_cols = {
            str(row["name"])
            for row in conn.execute("PRAGMA table_info(episodic_traces)").fetchall()
        }
        for col_name, col_def in _EPISODIC_MIGRATION_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE episodic_traces ADD COLUMN {col_name} {col_def}")

    def initialize(self) -> None:
        with self._write_lock:
            if self._closed:
                raise RuntimeError("SQLiteWALManager wurde bereits geschlossen.")
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            if self._writer_conn is None:
                self._writer_conn = self._open_writer_connection()

            conn = self._writer_conn
            conn.execute("BEGIN IMMEDIATE")
            try:
                for stmt in DDL_STATEMENTS:
                    conn.execute(stmt)
                self._migrate_schema(conn)
                now = int(time.time())
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO agent_policies (
                        agent_id, max_trust_bucket, can_write, can_reconsolidate,
                        can_unlearn, is_quarantined, rate_limit_per_min, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [(*row, now) for row in DEFAULT_AGENT_POLICIES],
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

            self._warm_reader_pool()

    def _apply_common_pragmas(self, conn: sqlite3.Connection, is_writer: bool) -> None:
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {self.config.busy_timeout_ms}")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")
        if is_writer:
            mode_row = conn.execute("PRAGMA journal_mode = WAL").fetchone()
            if mode_row is None or str(mode_row[0]).lower() != "wal":
                raise RuntimeError(f"Konnte WAL-Modus nicht aktivieren, erhalten: {mode_row}")
            conn.execute(f"PRAGMA wal_autocheckpoint = {self.config.wal_autocheckpoint}")
        else:
            conn.execute("PRAGMA query_only = ON")

    def _open_writer_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.config.busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._apply_common_pragmas(conn, is_writer=True)
        return conn

    def _open_reader_connection(self) -> sqlite3.Connection:
        ro_uri = f"{self.db_path.as_uri()}?mode=ro"
        conn = sqlite3.connect(
            ro_uri,
            uri=True,
            timeout=self.config.busy_timeout_ms / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._apply_common_pragmas(conn, is_writer=False)
        return conn

    def _warm_reader_pool(self) -> None:
        while not self._reader_pool.full():
            self._reader_pool.put(self._open_reader_connection())

    @contextmanager
    def read_connection(self, consistent_snapshot: bool = True) -> Iterator[sqlite3.Connection]:
        if self._closed or self._writer_conn is None:
            raise RuntimeError("SQLiteWALManager ist nicht initialisiert oder bereits geschlossen.")
        try:
            conn = self._reader_pool.get_nowait()
        except queue.Empty:
            conn = self._open_reader_connection()

        started_tx = False
        try:
            if consistent_snapshot:
                conn.execute("BEGIN DEFERRED")
                started_tx = True
            yield conn
        finally:
            if started_tx and conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
            if self._closed:
                conn.close()
            else:
                try:
                    self._reader_pool.put_nowait(conn)
                except queue.Full:
                    conn.close()

    @contextmanager
    def write_transaction(self) -> Iterator[WriteTransactionContext]:
        with self._write_lock:
            if self._closed or self._writer_conn is None:
                raise RuntimeError("SQLiteWALManager ist nicht initialisiert oder bereits geschlossen.")
            conn = self._writer_conn
            conn.execute("BEGIN IMMEDIATE")
            tx = WriteTransactionContext(conn)
            try:
                yield tx
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                tx._discard_callbacks()
                raise
            tx._run_post_commit()

    def wal_checkpoint(self, mode: str = "TRUNCATE") -> tuple[int, int, int]:
        allowed = {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}
        mode_upper = mode.upper()
        if mode_upper not in allowed:
            raise ValueError(f"Ungültiger Checkpoint-Modus: {mode!r}")
        with self._write_lock:
            if self._closed or self._writer_conn is None:
                raise RuntimeError("SQLiteWALManager ist nicht initialisiert oder bereits geschlossen.")
            row = self._writer_conn.execute(f"PRAGMA wal_checkpoint({mode_upper})").fetchone()
            assert row is not None
            return int(row[0]), int(row[1]), int(row[2])

    @staticmethod
    def append_audit_log(
        conn: sqlite3.Connection,
        agent_id: str,
        operation: AuditOperation | str,
        target_id: str | None,
        details: dict[str, Any],
        timestamp: int | None = None,
    ) -> int:
        op_str = operation.value if isinstance(operation, AuditOperation) else str(operation)
        ts = int(time.time()) if timestamp is None else timestamp
        cur = conn.execute(
            """
            INSERT INTO audit_log (timestamp, agent_id, operation, target_id, details_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (ts, agent_id, op_str, target_id, canonical_json(details)),
        )
        return int(cur.lastrowid)

    def close(self) -> None:
        with self._write_lock:
            if self._closed:
                return
            self._closed = True
            while True:
                try:
                    reader = self._reader_pool.get_nowait()
                except queue.Empty:
                    break
                reader.close()
            if self._writer_conn is not None:
                self._writer_conn.close()
                self._writer_conn = None
