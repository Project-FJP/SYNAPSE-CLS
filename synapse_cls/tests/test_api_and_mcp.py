from __future__ import annotations

from pathlib import Path

import pytest

from synapse_cls.core.engine import SynapseEngine
from synapse_cls.mcp.server import SynapseMCPTools, create_mcp_server


def test_mcp_tools_end_to_end(tmp_path: Path) -> None:
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        tools = SynapseMCPTools(engine)

        rem = tools.remember(
            agent_id="hermes",
            episode_id="ep_mcp_1",
            text="Billing-Service läuft auf port:8080",
            symbols=["port:8080", "service:billing"],
            triples=[{"subject": "Billing-Service", "predicate": "uses_port", "object": "8080"}],
            tags=["mcp_test"],
        )
        assert rem["accepted"] is True

        rec = tools.recall(query_text="Wo läuft der Billing-Service?")
        assert rec["verdict"] == "gesichert"
        assert any(t["object"] == "8080" for t in rec["semantic_triples"])

        recons = tools.reconsolidate(
            agent_id="hermes",
            target_episode_id="ep_mcp_1",
            new_triples=[{"subject": "Billing-Service", "predicate": "uses_port", "object": "9443"}],
            new_text="Billing-Service läuft auf port:9443",
            new_symbols=["port:9443", "service:billing"],
        )
        assert recons["episode_id"] == "ep_mcp_1"

        rec2 = tools.recall(query_text="Billing-Service")
        assert any(t["object"] == "9443" for t in rec2["semantic_triples"])

        unl = tools.unlearn_tag(agent_id="system_admin", tag="mcp_test")
        assert unl["deleted_episodes"] == 1
    finally:
        engine.close()


def test_optional_mcp_server_registration(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        server = create_mcp_server(engine)
        assert server is not None
    finally:
        engine.close()


def test_fastapi_endpoints_and_quarantine_governance(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from synapse_cls.api.app import create_app

    engine = SynapseEngine(tmp_path / "synapse.db")
    try:
        with TestClient(create_app(engine)) as client:
            health_res = client.get("/health")
            assert health_res.status_code == 200
            health_json = health_res.json()
            assert health_json["version"] == "5.0.0"
            assert health_json["sleep_scheduler_running"] is True

            r_mem = client.post(
                "/remember",
                json={
                    "agent_id": "hermes",
                    "episode_id": "ep_api_1",
                    "text": "Gateway läuft auf port:8443",
                    "symbols": ["port:8443", "service:gateway"],
                    "triples": [{"subject": "Gateway", "predicate": "uses_port", "object": "8443"}],
                    "tags": ["api_tag"],
                },
            )
            assert r_mem.status_code == 200
            assert r_mem.json()["accepted"] is True

            state_res = client.get("/api/state")
            assert state_res.status_code == 200
            assert state_res.json()["hms_trace_count"] >= 1

            recent_res = client.get("/api/episodes/recent?limit=10")
            assert recent_res.status_code == 200
            assert any(ep["trace_id"] == "ep_api_1" for ep in recent_res.json()["episodes"])

            r_rec = client.post("/recall", json={"query_text": "Wo läuft das Gateway?"})
            assert r_rec.status_code == 200
            assert r_rec.json()["verdict"] == "gesichert"

            assert client.post("/sleep", json={"cycles": 1}).status_code == 200
            pol_sel_res = client.post(
                "/api/policy/select",
                json={"context_cues": ["port:8443"], "goal": "Gateway"},
            )
            assert pol_sel_res.status_code == 200
            assert "policy" in pol_sel_res.json()

            assert client.post("/prune", json={"agent_id": "system_admin"}).status_code == 200
            assert client.get("/audit").status_code == 200
            assert client.get("/conflicts").status_code == 200

            r_pol = client.put(
                "/agents/chatgpt/policy",
                json={"admin_agent_id": "dashboard_ui", "is_quarantined": True},
            )
            assert r_pol.status_code == 200
            assert r_pol.json()["is_quarantined"] is True

            r_denied = client.post("/remember", json={"agent_id": "chatgpt", "text": "Gesperrt"})
            assert r_denied.status_code == 403

            r_unl = client.post("/unlearn", json={"agent_id": "system_admin", "tag": "api_tag"})
            assert r_unl.status_code == 200
            assert r_unl.json()["deleted_episodes"] == 1
    finally:
        engine.close()


def test_cli_selftest_mode() -> None:
    from synapse_cls.__main__ import _parse_args, run_selftest

    args = _parse_args(["--mode", "selftest", "--port", "9000"])
    assert args.mode == "selftest"
    assert args.port == 9000

    report = run_selftest()
    assert report["status"] == "ok"
    assert report["accepted"] is True
    assert report["deleted_episodes"] == 1

