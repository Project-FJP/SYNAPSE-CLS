from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

import synapse_server


@pytest.fixture
def client(tmp_path, monkeypatch):
    state_file = tmp_path / "ci_synapse_state.pkl"
    monkeypatch.setattr(synapse_server, "DEFAULT_STATE_PATH", state_file)
    monkeypatch.setattr(synapse_server, "_RUNTIME_INSTANCE", None)
    with TestClient(synapse_server.app) as test_client:
        yield test_client
    monkeypatch.setattr(synapse_server, "_RUNTIME_INSTANCE", None)


def test_health_and_initial_state(client: TestClient) -> None:
    r_health = client.get("/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["status"] == "ok"
    assert "semantic_backend" in health_data

    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    data = r_state.json()
    assert "hms_trace_count" in data
    assert "nsm_node_count" in data
    assert "nsm_edge_count" in data


def test_remember_recall_sleep_and_forget_roundtrip(client: TestClient) -> None:
    r_rem = client.post(
        "/api/remember",
        json={
            "facts": [{"subject": "pump_7", "predicate": "pressure_drop", "object": "14_percent"}],
            "tags": ["datacenter_b2"],
            "place_label": "datacenter_b2",
            "reward": 0.85,
            "trusted_internal": True,
        },
    )
    assert r_rem.status_code == 200
    rem_data = r_rem.json()
    assert rem_data["status"] in ("stored", "gated_out_low_salience")

    r_sleep = client.post("/api/sleep", json={"replay_steps": 4})
    assert r_sleep.status_code == 200

    r_rec = client.post(
        "/api/recall",
        json={"cues": [{"role": "subject", "value": "pump_7"}], "place_label": "datacenter_b2"},
    )
    assert r_rec.status_code == 200

    r_recent = client.get("/api/episodes/recent?limit=10")
    assert r_recent.status_code == 200
    assert len(r_recent.json()["episodes"]) >= 1

    r_forget = client.post("/api/forget", json={"tag": "datacenter_b2"})
    assert r_forget.status_code == 200
    assert r_forget.json()["remaining_traces"] == 0


def test_remember_text_recall_text_and_agents_roundtrip(client: TestClient) -> None:
    r_txt = client.post(
        "/api/remember_text",
        json={
            "text": "Der Kühlkreislauf in B2 hat einen Druckabfall",
            "tags": ["cooling_b2"],
            "trusted_internal": True,
            "prefer_llm": False,
        },
    )
    assert r_txt.status_code == 200
    assert r_txt.json()["status"] == "stored"
    tid = r_txt.json()["memory_result"]["trace_id"]

    r_rec_txt = client.post("/api/recall_text", json={"text": "Kühlungsproblem"})
    assert r_rec_txt.status_code == 200
    assert r_rec_txt.json()["matched_trace_id"] == tid

    r_agents = client.get("/api/agents")
    assert r_agents.status_code == 200
    assert len(r_agents.json()["agents"]) >= 1

    r_up = client.post(
        "/api/agents",
        json={"agent_id": "claude", "source_trust_tier": 0.92, "quarantined": False},
    )
    assert r_up.status_code == 200
    assert r_up.json()["agent"]["source_trust_tier"] == 0.92

    r_prune = client.post("/api/prune", json={"unlearn_tag": "cooling_b2"})
    assert r_prune.status_code == 200
    assert tid in r_prune.json()["pruned_trace_ids"]
