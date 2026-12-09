from __future__ import annotations

import argparse
import json
import os
import secrets
import sqlite3
import stat
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse_cls.config import SynapseConfig
from synapse_cls.core.engine import SynapseEngine
from synapse_cls.ops import (
    CURRENT_SCHEMA_VERSION,
    OBSIDIAN_MEMORY_DIRNAME,
    create_online_backup,
    ensure_runtime_directories,
    is_loopback_host,
    resolve_runtime_paths,
    run_schema_migrations,
    sync_obsidian_vault,
)


def _add_path_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db-path", default=None, help="Pfad zur SQLite-WAL-Datenbank.")
    parser.add_argument("--config-dir", default=None, help="Konfigurations- und Secrets-Verzeichnis.")
    parser.add_argument("--backup-dir", default=None, help="Backup-Zielverzeichnis.")
    parser.add_argument("--vault-dir", default=None, help="Obsidian-Vault-Basisverzeichnis.")


def _cmd_init(args: argparse.Namespace) -> int:
    paths = resolve_runtime_paths(
        db_path=args.db_path,
        config_dir=args.config_dir,
        backup_dir=args.backup_dir,
        vault_dir=args.vault_dir,
    )
    ensure_runtime_directories(paths)

    env_file = paths.config_dir / ".env"
    env_created = False
    if not env_file.exists():
        generated_token = secrets.token_urlsafe(32)
        env_content = "\n".join(
            [
                f"SYNAPSE_DB_PATH={paths.db_path}",
                f"SYNAPSE_CONFIG_DIR={paths.config_dir}",
                f"SYNAPSE_BACKUP_DIR={paths.backup_dir}",
                f"SYNAPSE_VAULT_DIR={paths.vault_dir}",
                "SYNAPSE_HOST=127.0.0.1",
                "SYNAPSE_PORT=8000",
                f"SYNAPSE_API_TOKEN={generated_token}",
                "",
            ]
        )
        fd = os.open(env_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(env_content)
        env_created = True

    engine = SynapseEngine(db_path=paths.db_path, config=SynapseConfig())
    try:
        schema_version = run_schema_migrations(engine.storage, backup_dir=paths.backup_dir)
        engine.initialize(hydrate=True)
    finally:
        engine.close()

    print(
        json.dumps(
            {
                "status": "ok",
                "config_dir": str(paths.config_dir),
                "env_file": str(env_file),
                "env_created": env_created,
                "db_path": str(paths.db_path),
                "backup_dir": str(paths.backup_dir),
                "vault_dir": str(paths.vault_dir),
                "schema_version": schema_version,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    paths = resolve_runtime_paths(
        db_path=args.db_path,
        config_dir=args.config_dir,
        backup_dir=args.backup_dir,
        vault_dir=args.vault_dir,
    )
    ensure_runtime_directories(paths)

    non_loopback = not is_loopback_host(args.host)
    require_auth = bool(args.require_auth or non_loopback)
    if require_auth and not os.environ.get("SYNAPSE_API_TOKEN", "").strip():
        print(
            "Fehler: Nicht-Loopback-Host oder --require-auth erfordert gesetztes SYNAPSE_API_TOKEN.",
            file=sys.stderr,
        )
        return 2

    engine = SynapseEngine(db_path=paths.db_path, config=SynapseConfig())
    run_schema_migrations(engine.storage, backup_dir=paths.backup_dir)
    engine.initialize(hydrate=True)

    import uvicorn
    from fastapi.staticfiles import StaticFiles

    from synapse_cls.__main__ import _resolve_static_dir
    from synapse_cls.api.app import create_app

    vault_target = paths.vault_dir if (args.vault_dir or os.environ.get("SYNAPSE_VAULT_DIR", "").strip()) else None
    app = create_app(
        engine,
        require_auth=require_auth,
        vault_dir=vault_target,
    )
    static_dir = _resolve_static_dir(args.static_dir)
    if static_dir is not None:
        app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="observatory-ui")

    try:
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        engine.close()
    return 0


def _cmd_backup(args: argparse.Namespace) -> int:
    paths = resolve_runtime_paths(
        db_path=args.db_path,
        config_dir=args.config_dir,
        backup_dir=args.backup_dir,
        vault_dir=args.vault_dir,
    )
    backup_file = create_online_backup(
        paths.db_path,
        paths.backup_dir,
        keep_last=args.keep_last,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "db_path": str(paths.db_path),
                "backup_path": str(backup_file),
                "keep_last": args.keep_last,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_sync_obsidian(args: argparse.Namespace) -> int:
    paths = resolve_runtime_paths(
        db_path=args.db_path,
        config_dir=args.config_dir,
        backup_dir=args.backup_dir,
        vault_dir=args.vault or args.vault_dir,
    )
    ensure_runtime_directories(paths)
    engine = SynapseEngine(db_path=paths.db_path, config=SynapseConfig())
    try:
        engine.initialize(hydrate=True)
        summary = sync_obsidian_vault(engine, paths.vault_dir)
    finally:
        engine.close()
    print(json.dumps({"status": "ok", **summary}, ensure_ascii=False, indent=2))
    return 0


def _cmd_pre_update_check(args: argparse.Namespace) -> int:
    paths = resolve_runtime_paths(
        db_path=args.db_path,
        config_dir=args.config_dir,
        backup_dir=args.backup_dir,
        vault_dir=args.vault_dir,
    )
    ensure_runtime_directories(paths)

    if not paths.db_path.is_file():
        print(
            json.dumps(
                {
                    "status": "ok",
                    "db_exists": False,
                    "db_path": str(paths.db_path),
                    "message": "Noch keine Datenbank vorhanden; Update ist sicher.",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    engine = SynapseEngine(db_path=paths.db_path, config=SynapseConfig())
    try:
        try:
            engine.storage.wal_checkpoint("TRUNCATE")
        except Exception:
            pass
        backup_file = create_online_backup(paths.db_path, paths.backup_dir)
        schema_version = run_schema_migrations(engine.storage, backup_dir=paths.backup_dir)
        with engine.storage.read_connection(consistent_snapshot=False) as rconn:
            row = rconn.execute("PRAGMA integrity_check").fetchone()
            integrity = str(row[0]) if row else "unknown"
    finally:
        engine.close()

    ok = integrity.lower() == "ok"
    print(
        json.dumps(
            {
                "status": "ok" if ok else "error",
                "db_exists": True,
                "db_path": str(paths.db_path),
                "backup_path": str(backup_file),
                "schema_version": schema_version,
                "integrity_check": integrity,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if ok else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    paths = resolve_runtime_paths(
        db_path=args.db_path,
        config_dir=args.config_dir,
        backup_dir=args.backup_dir,
        vault_dir=args.vault_dir,
    )
    env_file = paths.config_dir / ".env"
    env_mode: str | None = None
    if env_file.is_file():
        env_mode = oct(stat.S_IMODE(env_file.stat().st_mode))

    db_exists = paths.db_path.is_file()
    integrity = "missing"
    journal_mode = "unknown"
    user_version = 0
    if db_exists:
        conn = sqlite3.connect(f"{paths.db_path.as_uri()}?mode=ro", uri=True, timeout=15.0)
        try:
            ic_row = conn.execute("PRAGMA integrity_check").fetchone()
            integrity = str(ic_row[0]) if ic_row else "unknown"
            jm_row = conn.execute("PRAGMA journal_mode").fetchone()
            journal_mode = str(jm_row[0]) if jm_row else "unknown"
            uv_row = conn.execute("PRAGMA user_version").fetchone()
            user_version = int(uv_row[0]) if uv_row else 0
        finally:
            conn.close()

    backups = (
        sorted(p.name for p in paths.backup_dir.glob("synapse-*.db") if p.is_file())
        if paths.backup_dir.is_dir()
        else []
    )
    memory_dir = paths.vault_dir / OBSIDIAN_MEMORY_DIRNAME

    healthy = (not db_exists) or (integrity.lower() == "ok")
    report: dict[str, Any] = {
        "status": "ok" if healthy else "error",
        "paths": {
            "app_dir": str(paths.app_dir),
            "config_dir": str(paths.config_dir),
            "data_dir": str(paths.data_dir),
            "db_path": str(paths.db_path),
            "backup_dir": str(paths.backup_dir),
            "vault_dir": str(paths.vault_dir),
        },
        "security": {
            "env_file_exists": env_file.is_file(),
            "env_file_mode": env_mode,
            "api_token_configured": bool(os.environ.get("SYNAPSE_API_TOKEN", "").strip()),
        },
        "database": {
            "exists": db_exists,
            "integrity_check": integrity,
            "journal_mode": journal_mode,
            "schema_version": user_version,
            "expected_schema_version": CURRENT_SCHEMA_VERSION,
        },
        "backups": {
            "count": len(backups),
            "latest": backups[-1] if backups else None,
        },
        "obsidian": {
            "memory_dir_exists": memory_dir.is_dir(),
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if healthy else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="synapse-ctl",
        description="SYNAPSE-CLS v5.0 Produktions-CLI (Init, Serve, Online-Backup, Migration & Obsidian-Sync)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialisiert getrennte Config-/Daten-/Backup-/Vault-Pfade & DB.")
    _add_path_args(p_init)

    p_serve = sub.add_parser("serve", help="Startet den API-Server mit Schema-Migration & Auth-Guard.")
    _add_path_args(p_serve)
    p_serve.add_argument("--host", default=os.environ.get("SYNAPSE_HOST", "127.0.0.1"))
    p_serve.add_argument("--port", type=int, default=int(os.environ.get("SYNAPSE_PORT", "8000")))
    p_serve.add_argument("--require-auth", action="store_true")
    p_serve.add_argument("--static-dir", default=None)

    p_backup = sub.add_parser("backup", help="Erstellt ein Online-Backup der aktiven SQLite-WAL-DB.")
    _add_path_args(p_backup)
    p_backup.add_argument("--keep-last", type=int, default=14)

    p_sync = sub.add_parser("sync-obsidian", help="Synchronisiert Wissensnotizen atomar in 00_Synapse_Memory/.")
    _add_path_args(p_sync)
    p_sync.add_argument("--vault", default=None, help="Ziel-Obsidian-Vault-Pfad.")

    p_pre = sub.add_parser("pre-update-check", help="Führt WAL-Checkpoint, Backup & Integritätsprüfung vor Updates aus.")
    _add_path_args(p_pre)

    p_doc = sub.add_parser("doctor", help="Prüft Laufzeitpfade, Dateiberechtigungen, DB-WAL & Backups.")
    _add_path_args(p_doc)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "init":
        return _cmd_init(args)
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "backup":
        return _cmd_backup(args)
    if args.command == "sync-obsidian":
        return _cmd_sync_obsidian(args)
    if args.command == "pre-update-check":
        return _cmd_pre_update_check(args)
    if args.command == "doctor":
        return _cmd_doctor(args)
    parser.error(f"Unbekannter Befehl: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
