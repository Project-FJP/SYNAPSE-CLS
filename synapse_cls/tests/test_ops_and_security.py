from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import pytest

from synapse_cls import cli
from synapse_cls.core.engine import SynapseEngine
from synapse_cls.models import SemanticTriple
from synapse_cls.ops import (
    CURRENT_SCHEMA_VERSION,
    create_online_backup,
    is_loopback_host,
    resolve_runtime_paths,
    run_schema_migrations,
    sync_obsidian_vault,
)


def test_resolve_runtime_paths_xdg_separation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_home = tmp_path / "xdg_cfg"
    data_home = tmp_path / "xdg_data"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_home))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_home))
    for var in (
        "SYNAPSE_DB_PATH",
        "SYNAPSE_CONFIG_DIR",
        "SYNAPSE_BACKUP_DIR",
        "SYNAPSE_VAULT_DIR",
        "SYNAPSE_DATA_DIR",
    ):
        monkeypatch.delenv(var, raising=False)

    paths = resolve_runtime_paths()
    assert paths.app_dir == (data_home / "synapse-cls-app").resolve()
    assert paths.config_dir == (cfg_home / "synapse-cls").resolve()
    assert paths.data_dir == (data_home / "synapse-cls").resolve()
    assert paths.db_path == (data_home / "synapse-cls" / "synapse.db").resolve()
    assert paths.backup_dir == (data_home / "synapse-cls" / "backups").resolve()
    assert paths.vault_dir == (data_home / "synapse-cls" / "vault").resolve()
    assert is_loopback_host("127.0.0.1") is True
    assert is_loopback_host("localhost") is True
    assert is_loopback_host("0.0.0.0") is False


def test_online_backup_during_active_wal_writes_and_rotation(tmp_path: Path) -> None:
    db_path = tmp_path / "synapse.db"
    backup_dir = tmp_path / "backups"
    engine = SynapseEngine(db_path=db_path)
    engine.initialize(hydrate=True)

    stop_event = threading.Event()
    errors: list[Exception] = []

    def _writer() -> None:
        idx = 0
        while not stop_event.is_set() and idx < 20:
            try:
                engine.encode_episode(
                    agent_id="hermes",
                    episode_id=f"ep_wal_{idx}",
                    text=f"Service svc-{idx} läuft auf Port {8000 + idx}",
                    symbols=[f"service:svc-{idx}", f"port:{8000 + idx}"],
                    triples=[
                        SemanticTriple(
                            subject=f"svc-{idx}",
                            predicate="uses_port",
                            object=str(8000 + idx),
                        )
                    ],
                )
                idx += 1
            except Exception as exc:
                errors.append(exc)
                break

    thread = threading.Thread(target=_writer, daemon=True)
    thread.start()
    try:
        time.sleep(0.02)
        b1 = create_online_backup(db_path, backup_dir, keep_last=2)
        b2 = create_online_backup(db_path, backup_dir, keep_last=2)
        b3 = create_online_backup(db_path, backup_dir, keep_last=2)
    finally:
        stop_event.set()
        thread.join(timeout=5.0)
        engine.close()

    assert not errors
    assert b3.is_file()
    retained = sorted(backup_dir.glob("synapse-*.db"))
    assert len(retained) == 2
    assert b1 not in retained or len(retained) == 2

    conn = sqlite3.connect(str(b3))
    try:
        row = conn.execute("PRAGMA integrity_check").fetchone()
        assert row is not None and row[0] == "ok"
    finally:
        conn.close()


def test_schema_migrations_creates_pre_migration_backup_and_sets_user_version(tmp_path: Path) -> None:
    db_path = tmp_path / "synapse.db"
    backup_dir = tmp_path / "backups"
    engine = SynapseEngine(db_path=db_path)
    engine.initialize(hydrate=True)
    engine.encode_episode(
        agent_id="system_admin",
        episode_id="ep_mig_1",
        text="Migration test trace",
        triples=[SemanticTriple(subject="Migration", predicate="status", object="ready")],
    )
    engine.close()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA user_version = 0")
        conn.commit()
    finally:
        conn.close()

    engine2 = SynapseEngine(db_path=db_path)
    try:
        version = run_schema_migrations(engine2.storage, backup_dir=backup_dir)
        assert version == CURRENT_SCHEMA_VERSION
        pre_backups = list(backup_dir.glob("synapse-*.db"))
        assert len(pre_backups) == 1

        version_repeat = run_schema_migrations(engine2.storage, backup_dir=backup_dir)
        assert version_repeat == CURRENT_SCHEMA_VERSION
        assert len(list(backup_dir.glob("synapse-*.db"))) == 1
    finally:
        engine2.close()


def test_obsidian_sync_is_atomic_and_cleans_unlearned_concepts(tmp_path: Path) -> None:
    db_path = tmp_path / "synapse.db"
    vault_root = tmp_path / "obsidian_vault"
    (vault_root / ".obsidian").mkdir(parents=True)
    obsidian_cfg = vault_root / ".obsidian" / "app.json"
    obsidian_cfg.write_text('{"vimMode": true}', encoding="utf-8")
    user_note = vault_root / "PersonalNote.md"
    user_note.write_text("# Private Note\nDo not touch.\n", encoding="utf-8")

    engine = SynapseEngine(db_path=db_path)
    engine.initialize(hydrate=True)
    try:
        engine.encode_episode(
            agent_id="system_admin",
            episode_id="ep_obs_1",
            text="ObsidianVault connects via Syncthing",
            symbols=["tool:obsidian", "tool:syncthing"],
            triples=[SemanticTriple(subject="ObsidianVault", predicate="syncs_via", object="Syncthing")],
            tags=["obs_ephemeral"],
        )
        engine.consolidate_and_replay(batch_size=10, cycles=1)
        summary = sync_obsidian_vault(engine, vault_root)
        assert summary["concepts_written"] >= 1

        mem_dir = vault_root / "00_Synapse_Memory"
        assert (mem_dir / "00_Live_Briefing.md").is_file()
        assert (mem_dir / "01_Knowledge_Overview.md").is_file()
        concept_files = list((mem_dir / "concepts").glob("*.md"))
        assert len(concept_files) >= 1
        assert list(mem_dir.rglob("*.tmp")) == []
        assert obsidian_cfg.read_text(encoding="utf-8") == '{"vimMode": true}'
        assert user_note.read_text(encoding="utf-8") == "# Private Note\nDo not touch.\n"

        engine.unlearn_tag(agent_id="system_admin", tag="obs_ephemeral")
        summary_after = sync_obsidian_vault(engine, vault_root)
        assert summary_after["concepts_written"] == 0
        assert summary_after["stale_concepts_removed"] >= 1
        assert list((mem_dir / "concepts").glob("*.md")) == []
    finally:
        engine.close()


def test_api_bearer_auth_and_minimal_health_and_obsidian_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from synapse_cls.api.app import create_app

    monkeypatch.delenv("SYNAPSE_API_TOKEN", raising=False)
    engine = SynapseEngine(tmp_path / "synapse.db")
    try:
        with pytest.raises(ValueError):
            create_app(engine, require_auth=True)

        vault_root = tmp_path / "vault"
        app = create_app(
            engine,
            api_token="test-secret-token",
            require_auth=True,
            vault_dir=vault_root,
        )
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok"}

            assert client.get("/api/state").status_code == 401
            assert client.post("/api/obsidian/sync").status_code == 401
            assert (
                client.get("/api/state", headers={"Authorization": "Bearer wrong-token"}).status_code
                == 401
            )

            headers = {"Authorization": "Bearer test-secret-token"}
            assert client.get("/api/state", headers=headers).status_code == 200
            r_mem = client.post(
                "/remember",
                headers=headers,
                json={
                    "agent_id": "hermes",
                    "episode_id": "ep_auth_1",
                    "text": "API runs behind bearer auth",
                    "triples": [{"subject": "API", "predicate": "uses", "object": "BearerAuth"}],
                },
            )
            assert r_mem.status_code == 200
            assert client.post("/sleep", headers=headers, json={"cycles": 1}).status_code == 200

            sync_res = client.post("/api/obsidian/sync", headers=headers)
            assert sync_res.status_code == 200
            assert sync_res.json()["status"] == "ok"
            assert (vault_root / "00_Synapse_Memory" / "00_Live_Briefing.md").is_file()
    finally:
        engine.close()


def test_cli_init_backup_pre_update_and_doctor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("SYNAPSE_API_TOKEN", raising=False)
    cfg_dir = tmp_path / "config"
    db_path = tmp_path / "data" / "synapse.db"
    bkp_dir = tmp_path / "data" / "backups"
    vlt_dir = tmp_path / "data" / "vault"

    assert (
        cli.main(
            [
                "init",
                "--config-dir",
                str(cfg_dir),
                "--db-path",
                str(db_path),
                "--backup-dir",
                str(bkp_dir),
                "--vault-dir",
                str(vlt_dir),
            ]
        )
        == 0
    )
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["status"] == "ok"
    assert (cfg_dir / ".env").is_file()

    assert (
        cli.main(
            [
                "pre-update-check",
                "--db-path",
                str(db_path),
                "--backup-dir",
                str(bkp_dir),
            ]
        )
        == 0
    )
    pre_out = json.loads(capsys.readouterr().out)
    assert pre_out["status"] == "ok"
    assert pre_out["integrity_check"] == "ok"

    assert (
        cli.main(
            [
                "backup",
                "--db-path",
                str(db_path),
                "--backup-dir",
                str(bkp_dir),
                "--keep-last",
                "5",
            ]
        )
        == 0
    )
    bkp_out = json.loads(capsys.readouterr().out)
    assert Path(bkp_out["backup_path"]).is_file()

    assert (
        cli.main(
            [
                "doctor",
                "--config-dir",
                str(cfg_dir),
                "--db-path",
                str(db_path),
                "--backup-dir",
                str(bkp_dir),
                "--vault-dir",
                str(vlt_dir),
            ]
        )
        == 0
    )
    doc_out = json.loads(capsys.readouterr().out)
    assert doc_out["status"] == "ok"
    assert doc_out["database"]["schema_version"] == CURRENT_SCHEMA_VERSION

    assert (
        cli.main(
            [
                "serve",
                "--host",
                "0.0.0.0",
                "--db-path",
                str(db_path),
                "--backup-dir",
                str(bkp_dir),
            ]
        )
        == 2
    )
