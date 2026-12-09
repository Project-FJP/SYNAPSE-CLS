from __future__ import annotations

import ipaddress
import os
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from synapse_cls.core.extensions import build_agent_briefing, export_knowledge_markdown

if TYPE_CHECKING:
    from synapse_cls.core.engine import SynapseEngine
    from synapse_cls.core.storage import SQLiteWALManager

CURRENT_SCHEMA_VERSION = 5
OBSIDIAN_MEMORY_DIRNAME = "00_Synapse_Memory"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    app_dir: Path
    config_dir: Path
    data_dir: Path
    db_path: Path
    backup_dir: Path
    vault_dir: Path


def _xdg_dir(env_name: str, fallback: Path) -> Path:
    raw = os.environ.get(env_name, "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return fallback.expanduser().resolve()


def resolve_runtime_paths(
    *,
    db_path: Path | str | None = None,
    config_dir: Path | str | None = None,
    backup_dir: Path | str | None = None,
    vault_dir: Path | str | None = None,
    app_dir: Path | str | None = None,
) -> RuntimePaths:
    """Löst XDG-konforme Laufzeitpfade auf und trennt Code, Secrets/Config und Nutzdaten strikt."""
    home = Path.home()
    xdg_config = _xdg_dir("XDG_CONFIG_HOME", home / ".config")
    xdg_data = _xdg_dir("XDG_DATA_HOME", home / ".local" / "share")

    resolved_app = (
        Path(app_dir).expanduser().resolve()
        if app_dir is not None
        else (xdg_data / "synapse-cls-app").resolve()
    )

    cfg_env = os.environ.get("SYNAPSE_CONFIG_DIR", "").strip()
    resolved_config = (
        Path(config_dir).expanduser().resolve()
        if config_dir is not None
        else (Path(cfg_env).expanduser().resolve() if cfg_env else (xdg_config / "synapse-cls").resolve())
    )

    data_env = os.environ.get("SYNAPSE_DATA_DIR", "").strip()
    resolved_data = (
        Path(data_env).expanduser().resolve()
        if data_env
        else (xdg_data / "synapse-cls").resolve()
    )

    db_env = os.environ.get("SYNAPSE_DB_PATH", "").strip()
    resolved_db = (
        Path(db_path).expanduser().resolve()
        if db_path is not None
        else (Path(db_env).expanduser().resolve() if db_env else (resolved_data / "synapse.db").resolve())
    )

    bkp_env = os.environ.get("SYNAPSE_BACKUP_DIR", "").strip()
    resolved_backup = (
        Path(backup_dir).expanduser().resolve()
        if backup_dir is not None
        else (Path(bkp_env).expanduser().resolve() if bkp_env else (resolved_data / "backups").resolve())
    )

    vlt_env = os.environ.get("SYNAPSE_VAULT_DIR", "").strip()
    resolved_vault = (
        Path(vault_dir).expanduser().resolve()
        if vault_dir is not None
        else (Path(vlt_env).expanduser().resolve() if vlt_env else (resolved_data / "vault").resolve())
    )

    return RuntimePaths(
        app_dir=resolved_app,
        config_dir=resolved_config,
        data_dir=resolved_data,
        db_path=resolved_db,
        backup_dir=resolved_backup,
        vault_dir=resolved_vault,
    )


def ensure_runtime_directories(paths: RuntimePaths) -> None:
    """Erstellt Konfigurations- und Persistenzverzeichnisse mit sicheren Berechtigungen."""
    paths.config_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(paths.config_dir, 0o700)
    except OSError:
        pass
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    paths.db_path.parent.mkdir(parents=True, exist_ok=True)
    paths.backup_dir.mkdir(parents=True, exist_ok=True)
    paths.vault_dir.mkdir(parents=True, exist_ok=True)


def is_loopback_host(host: str) -> bool:
    """Prüft, ob eine Host-Angabe ausschließlich auf das lokale Loopback-Interface zeigt."""
    normalized = host.strip().lower().strip("[]")
    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def create_online_backup(
    db_path: Path | str,
    backup_dir: Path | str,
    *,
    keep_last: int = 14,
) -> Path:
    """Erstellt ein konsistentes Online-Backup einer aktiven SQLite-WAL-Datenbank."""
    if keep_last < 1:
        raise ValueError("keep_last muss >= 1 sein.")

    source = Path(db_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Datenbankdatei nicht gefunden: {source}")

    target_dir = Path(backup_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    final_path = (target_dir / f"synapse-{timestamp}.db").resolve()
    suffix_idx = 1
    while final_path.exists():
        final_path = (target_dir / f"synapse-{timestamp}-{suffix_idx}.db").resolve()
        suffix_idx += 1

    fd, tmp_name = tempfile.mkstemp(prefix=".synapse_backup_", suffix=".db", dir=str(target_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)

    src_conn: sqlite3.Connection | None = None
    dst_conn: sqlite3.Connection | None = None
    try:
        ro_uri = f"{source.as_uri()}?mode=ro"
        src_conn = sqlite3.connect(ro_uri, uri=True, timeout=30.0)
        dst_conn = sqlite3.connect(str(tmp_path), timeout=30.0)
        src_conn.backup(dst_conn)
        dst_conn.commit()
        check_row = dst_conn.execute("PRAGMA integrity_check").fetchone()
        if check_row is None or str(check_row[0]).lower() != "ok":
            raise RuntimeError(f"Backup-Integritätsprüfung fehlgeschlagen: {check_row}")
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        if dst_conn is not None:
            dst_conn.close()
        if src_conn is not None:
            src_conn.close()

    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, final_path)

    existing_backups = sorted(
        (p for p in target_dir.glob("synapse-*.db") if p.is_file()),
        key=lambda p: (p.stat().st_mtime, p.name),
        reverse=True,
    )
    for stale in existing_backups[keep_last:]:
        stale.unlink(missing_ok=True)

    return final_path


def _read_schema_version(db_path: Path) -> int:
    if not db_path.is_file() or db_path.stat().st_size == 0:
        return 0
    conn = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=15.0)
    try:
        row = conn.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0
    finally:
        conn.close()


def _write_schema_version(db_path: Path, version: int) -> None:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    try:
        conn.execute(f"PRAGMA user_version = {int(version)}")
        conn.commit()
    finally:
        conn.close()


def run_schema_migrations(
    storage: SQLiteWALManager,
    backup_dir: Path | str | None = None,
    *,
    target_version: int = CURRENT_SCHEMA_VERSION,
) -> int:
    """Sichert bestehende DBs automatisch vor Schema-Upgrades und aktualisiert PRAGMA user_version."""
    db_path = Path(storage.db_path).expanduser().resolve()
    pre_existing = db_path.is_file() and db_path.stat().st_size > 0
    current_version = _read_schema_version(db_path) if pre_existing else 0

    if pre_existing and current_version < target_version:
        effective_backup_dir = (
            Path(backup_dir).expanduser().resolve()
            if backup_dir is not None
            else (db_path.parent / "backups").resolve()
        )
        try:
            storage.wal_checkpoint("TRUNCATE")
        except Exception:
            pass
        create_online_backup(db_path, effective_backup_dir)

    storage.initialize()
    final_version = max(current_version, int(target_version))
    _write_schema_version(db_path, final_version)
    return final_version


def _safe_filename(label: str, fallback: str = "concept") -> str:
    cleaned = _SAFE_NAME_RE.sub("_", label.strip()).strip("._-")
    if not cleaned or cleaned in {".", ".."}:
        cleaned = fallback
    return cleaned[:64]


def _atomic_write_text(target: Path, content: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _render_concept_note(engine: SynapseEngine, node: Any) -> str:
    edges = engine.semantic_memory.get_edges_for_node(node.node_id)
    links: list[str] = []
    seen_targets: set[str] = set()
    for edge in edges:
        other_id = (
            edge.target_node_id
            if edge.source_node_id == node.node_id
            else edge.source_node_id
        )
        if other_id in seen_targets:
            continue
        seen_targets.add(other_id)
        other_node = engine.semantic_memory.get_node(other_id)
        if other_node is not None:
            links.append(f"- `{edge.relation_type}` -> [[{other_node.label}]] (w={edge.weight:.2f})")

    triple_lines = [
        f"- `{t.subject}` — *{t.predicate}* → `{t.object}`"
        for t in node.canonical_triples
    ]
    lines = [
        "---",
        f"synapse_node_id: {node.node_id}",
        f"trust_bucket: {node.trust_bucket.value}",
        f"support_count: {node.support_count}",
        "---",
        "",
        f"# {node.label}",
        "",
        "## Fakten",
        *(triple_lines or ["- (keine kanonischen Fakten)"]),
        "",
        "## Verknüpfte Konzepte",
        *(links or ["- (keine Kanten)"]),
        "",
    ]
    return "\n".join(lines)


def sync_obsidian_vault(engine: SynapseEngine, vault_root: Path | str) -> dict[str, Any]:
    """Synchronisiert Live-Briefing, Übersicht und Konzept-Notizen atomar in 00_Synapse_Memory/."""
    if not engine._initialized:
        engine.initialize(hydrate=True)

    resolved_root = Path(vault_root).expanduser().resolve()
    memory_dir = (resolved_root / OBSIDIAN_MEMORY_DIRNAME).resolve()
    if not memory_dir.is_relative_to(resolved_root):
        raise ValueError("Ungültiges Vault-Zielverzeichnis.")

    concepts_dir = (memory_dir / "concepts").resolve()
    concepts_dir.mkdir(parents=True, exist_ok=True)

    briefing_md = build_agent_briefing(engine, max_chars=4000)
    overview_md = export_knowledge_markdown(engine)

    _atomic_write_text(memory_dir / "00_Live_Briefing.md", briefing_md.rstrip() + "\n")
    _atomic_write_text(memory_dir / "01_Knowledge_Overview.md", overview_md.rstrip() + "\n")

    active_files: set[Path] = set()
    nodes = engine.semantic_memory.list_nodes()
    for node in nodes:
        id_suffix = _safe_filename(node.node_id[-6:], fallback="node")
        filename = f"{_safe_filename(node.label)}__{id_suffix}.md"
        concept_path = (concepts_dir / filename).resolve()
        if not concept_path.is_relative_to(concepts_dir):
            raise ValueError(f"Ungültiger Konzept-Dateipfad: {filename}")
        _atomic_write_text(concept_path, _render_concept_note(engine, node))
        active_files.add(concept_path)

    stale_removed = 0
    for existing in concepts_dir.glob("*.md"):
        if existing.resolve() not in active_files:
            existing.unlink(missing_ok=True)
            stale_removed += 1

    return {
        "memory_dir": str(memory_dir),
        "notes_written": 2 + len(active_files),
        "concepts_written": len(active_files),
        "stale_concepts_removed": stale_removed,
    }
