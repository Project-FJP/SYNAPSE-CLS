from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse_cls.config import SynapseConfig
from synapse_cls.core.engine import SynapseEngine
from synapse_cls.core.extensions import multi_hop_reason
from synapse_cls.models import ContextMetadata, SemanticTriple
from synapse_cls.ops import (
    ensure_runtime_directories,
    is_loopback_host,
    resolve_runtime_paths,
    run_schema_migrations,
)


def _resolve_static_dir(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_dir() else None
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(str(meipass)) / "dist")
    candidates.append(Path.cwd() / "dist")
    candidates.append(Path(__file__).resolve().parents[2] / "dist")
    for cand in candidates:
        if cand.is_dir() and (cand / "index.html").is_file():
            return cand
    return None


def run_selftest() -> dict[str, Any]:
    """Führt einen deterministischen Offline-Selbsttest gegen das Paket synapse_cls durch."""
    with tempfile.TemporaryDirectory(prefix="synapse-cls-selftest-") as tmpdir:
        db_path = Path(tmpdir) / "selftest.db"
        engine = SynapseEngine(db_path=db_path, config=SynapseConfig())
        engine.initialize(hydrate=True)
        try:
            rem = engine.encode_episode(
                agent_id="system_admin",
                episode_id="ep_selftest_1",
                text="Gateway läuft auf port:8443 in datacenter_eu",
                symbols=["service:gateway", "port:8443"],
                triples=[
                    SemanticTriple(
                        subject="Gateway",
                        predicate="uses_port",
                        object="8443",
                    )
                ],
                context=ContextMetadata(location="datacenter_eu", agent_id="system_admin"),
                tags=["selftest"],
            )
            recall = engine.retrieve_and_reconstruct(query_text="Wo läuft das Gateway?")
            sleep_res = engine.consolidate_and_replay(batch_size=10, cycles=1)
            reason_res = multi_hop_reason(
                engine,
                query_text="Gateway",
                max_hops=2,
                use_quantum_walk=True,
            )
            purged = engine.purge_expired_soft_deletes()
            unlearned = engine.unlearn_tag(agent_id="system_admin", tag="selftest")
            return {
                "status": "ok",
                "version": "5.0.0",
                "semantic_backend": engine.encoder.semantic_encoder.backend_name,
                "accepted": rem.accepted,
                "recall_verdict": recall.verdict.value,
                "replayed": sleep_res.episodes_replayed,
                "quantum_hits": len(reason_res.quantum_walk_discoveries),
                "purged": purged,
                "deleted_episodes": unlearned.deleted_episodes,
            }
        finally:
            engine.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    paths = resolve_runtime_paths()
    parser = argparse.ArgumentParser(
        prog="synapse-cls",
        description="SYNAPSE-CLS v5.0 Daemon (FastAPI REST, MCP Server & Offline Selftest)",
    )
    parser.add_argument(
        "--mode",
        choices=["api", "mcp", "selftest"],
        default="api",
        help="Startmodus: 'api' (FastAPI/Uvicorn), 'mcp' (FastMCP stdio) oder 'selftest'.",
    )
    parser.add_argument(
        "--db-path",
        default=str(paths.db_path),
        help="Pfad zur SQLite-WAL-Datenbankdatei (Standard: XDG-Datenpfad / SYNAPSE_DB_PATH).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("SYNAPSE_HOST", "127.0.0.1"),
        help="Bind-Host im API-Modus (Standard: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SYNAPSE_PORT", "8000")),
        help="Bind-Port im API-Modus (Standard: 8000).",
    )
    parser.add_argument(
        "--vault-dir",
        default=os.environ.get("SYNAPSE_VAULT_DIR", ""),
        help="Optionales Obsidian-Vault-Verzeichnis für /api/obsidian/sync.",
    )
    parser.add_argument(
        "--require-auth",
        action="store_true",
        help="Erzwingt Bearer-Token-Authentifizierung auch auf Loopback.",
    )
    parser.add_argument(
        "--static-dir",
        default=None,
        help="Optionales Vite-dist-Verzeichnis für statische UI-Auslieferung im API-Modus.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.mode == "selftest":
        report = run_selftest()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("status") == "ok" else 1

    paths = resolve_runtime_paths(
        db_path=args.db_path,
        vault_dir=args.vault_dir.strip() or None,
    )
    ensure_runtime_directories(paths)

    non_loopback = not is_loopback_host(args.host)
    require_auth = bool(args.require_auth or non_loopback)
    if args.mode == "api" and require_auth and not os.environ.get("SYNAPSE_API_TOKEN", "").strip():
        print(
            "Fehler: Nicht-Loopback-Bindung oder --require-auth erfordert SYNAPSE_API_TOKEN.",
            file=sys.stderr,
        )
        return 2

    engine = SynapseEngine(db_path=paths.db_path, config=SynapseConfig())
    run_schema_migrations(engine.storage, backup_dir=paths.backup_dir)
    engine.initialize(hydrate=True)

    if args.mode == "mcp":
        from synapse_cls.mcp.server import create_mcp_server

        try:
            mcp_server = create_mcp_server(engine)
            mcp_server.run()
        finally:
            engine.close()
        return 0

    import uvicorn
    from fastapi.staticfiles import StaticFiles

    from synapse_cls.api.app import create_app

    vault_target = paths.vault_dir if args.vault_dir.strip() or os.environ.get("SYNAPSE_VAULT_DIR", "").strip() else None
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


if __name__ == "__main__":
    raise SystemExit(main())
