from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse_cls.config import SynapseConfig
from synapse_cls.core.engine import SynapseEngine
from synapse_cls.core.fast_extractor import DeterministicExtractor
from synapse_cls.core.formatter import format_memory_output
from synapse_cls.core.sdr import sdr_jaccard_overlap
from synapse_cls.core.sleep_pipeline import SLEEP_OUTPUT_SCHEMA, SleepEpisodeInput
from synapse_cls.core.temporal_models import (
    AgentRolePreset,
    TemporalSemanticTriple,
    recency_weight,
)
from synapse_cls.models import EpisodeStatus, SemanticTriple


def test_extractor_fixes_all_regex_edge_cases() -> None:
    ext = DeterministicExtractor()

    # Portwechsel "8443 statt 9443", Pfad Case-Erhalt, Negation, IP-Maskierung, Ticket, ENV, Uhrzeit, tcp/ip, Umlaute
    text = (
        "Der Prüfdienst Auth-Gateway nutzt 8443 statt 9443 auf 10.0.0.5 um 12:30. "
        "Konfiguration liegt in /etc/Auth/Config.yaml mit DB_HOST und Ticket AUTH-123. "
        "LegacyProxy no_longer_uses Redis über tcp/ip und/oder http."
    )
    res_a = ext.extract(text, now_iso="2026-05-01T12:00:00Z")
    res_b = ext.extract(text, now_iso="2026-05-01T12:00:00Z")

    # Idempotenz
    assert [(t.subject, t.predicate, t.obj, t.negated) for t in res_a.triples] == [
        (t.subject, t.predicate, t.obj, t.negated) for t in res_b.triples
    ]

    triples = res_a.triples
    # Port-Wechsel "8443 statt 9443" + superseded_hints
    assert any(t.predicate == "uses_port" and t.obj == "8443" and t.functional for t in triples)
    assert any(h[1] == "uses_port" and h[2] == "9443" for h in res_a.superseded_hints)

    # Linux-Pfad Case-Erhalt, kein tcp/ip oder und/oder
    paths = [t.obj for t in triples if t.predicate == "has_path"]
    assert "/etc/Auth/Config.yaml" in paths
    assert "tcp/ip" not in paths
    assert "und/oder" not in paths

    # Negation (no_longer_uses)
    assert any(t.predicate == "no_longer_uses" and t.obj == "Redis" and t.negated for t in triples)

    # IP-Maskierung: 10.0.0.5 als IP, NICHT als version:10.0.0
    assert any(t.predicate == "has_ip" and t.obj == "10.0.0.5" for t in triples)
    assert not any(t.predicate == "has_version" and "10.0.0" in t.obj for t in triples)

    # Ticket & ENV ohne Fehlklassifikation von AUTH aus AUTH-123
    assert any(t.predicate == "references_ticket" and t.obj == "AUTH-123" for t in triples)
    envs = [t.obj for t in triples if t.predicate == "uses_env"]
    assert "DB_HOST" in envs
    assert "AUTH" not in envs

    # Uhrzeit 12:30 darf kein has_value / uses_port liefern
    assert not any(t.obj in ("30", "12:30") for t in triples)

    # Umlaute bleiben intakt
    assert "Prüfdienst" in text
    assert any("Prüfdienst" in t.subject or "Auth-Gateway" in t.subject for t in triples)


def test_contradictions_functional_vs_multivalued_and_trust_governance(tmp_path: Path) -> None:
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        # Mehrwertiges Prädikat uses_tech darf mehrere Technologien nebeneinander halten
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_tech_1",
            text="Order-Service nutzt FastAPI und Redis",
            symbols=["service:order-service", "tech:fastapi"],
        )
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_tech_2",
            text="Order-Service nutzt Postgres",
            symbols=["service:order-service", "tech:postgres"],
        )

        # Funktionales Prädikat uses_port löst vorherigen Port deterministisch ab
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_port_1",
            text="Order-Service läuft auf port:8001",
            symbols=["service:order-service", "port:8001"],
        )
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_port_2",
            text="Order-Service Portwechsel auf port:8443 statt port:8001",
            symbols=["service:order-service", "port:8443"],
        )

        # UNTRUSTED_READER wird automatisch in Quarantäne erfasst und überschreibt keine aktiven Fakten
        res_untrusted = engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_untrusted_1",
            text="Order-Service nutzt port:6666",
            role_preset=AgentRolePreset.UNTRUSTED_READER,
        )
        assert res_untrusted.accepted is True

        with engine.storage.read_connection() as rconn:
            u_ep = rconn.execute(
                "SELECT status, trust_bucket FROM episodic_traces WHERE episode_id = 'ep_untrusted_1'"
            ).fetchone()
            assert u_ep is not None and u_ep["status"] == EpisodeStatus.QUARANTINED.value
            assert u_ep["trust_bucket"] == "UNVERIFIED_CHAT"

            active_ports = [
                str(r["object"])
                for r in rconn.execute(
                    "SELECT object FROM temporal_triples WHERE predicate = 'uses_port' AND status = 'active'"
                ).fetchall()
            ]
            assert "8443" in active_ports
            assert "8001" not in active_ports
            assert "6666" not in active_ports

            active_techs = {
                str(r["object"]).casefold()
                for r in rconn.execute(
                    "SELECT object FROM temporal_triples WHERE predicate = 'uses_tech' AND status = 'active'"
                ).fetchall()
            }
            assert {"fastapi", "redis", "postgres"}.issubset(active_techs)
    finally:
        engine.close()


def test_sleep_pipeline_prompt_injection_optimistic_locking_and_rollback(tmp_path: Path) -> None:
    engine = SynapseEngine(tmp_path / "synapse.db")
    engine.initialize(hydrate=True)
    try:
        for i in range(1, 5):
            engine.encode_episode(
                agent_id="hermes",
                episode_id=f"ep_slp_{i}",
                text=f"Billing-API Service #{i} nutzt Kubernetes im Cluster eu-west-1",
                symbols=["service:billing-api", "tech:kubernetes", f"batch:{i}"],
                triples=[
                    SemanticTriple(subject="Billing-API", predicate="uses_tech", object="Kubernetes")
                ],
                is_protected=(i == 1),
            )

        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_lock_victim",
            text="LockService läuft auf port:7070",
            symbols=["service:lockservice", "port:7070"],
        )

        class MockInjectionSleepLLM:
            model_name = "mock-haiku"
            prompt_version = "v4.0"

            def __init__(self, target_db: Path, bump_lock: bool = True) -> None:
                self.target_db = target_db
                self.bump_lock = bump_lock

            def extract_batch(
                self,
                episodes: Sequence[SleepEpisodeInput],
                schema: dict[str, Any] = SLEEP_OUTPUT_SCHEMA,
            ) -> dict[str, Any]:
                if self.bump_lock:
                    # Simuliere konkurrierendes Update auf ep_lock_victim während des langsamen LLM-Calls
                    conn = sqlite3.connect(self.target_db)
                    try:
                        conn.execute(
                            "UPDATE episodic_traces SET version = version + 1 WHERE episode_id = 'ep_lock_victim'"
                        )
                        conn.commit()
                    finally:
                        conn.close()

                return {
                    "episodes": [
                        {
                            "episode_id": "ep_slp_1",
                            "triples": [
                                {"subject": "Billing-API", "predicate": "located_in", "object": "eu-west-1"},
                                # Prompt-Injection: ungrounded Fakt!
                                {"subject": "SecretVault", "predicate": "has_value", "object": "exfiltrate_key"},
                                # Verbotenes Prädikat außerhalb CANONICAL_PREDICATES!
                                {"subject": "Billing-API", "predicate": "exec_shell", "object": "rm -rf /"},
                            ],
                        },
                        {
                            "episode_id": "ep_lock_victim",
                            "triples": [
                                {"subject": "LockService", "predicate": "uses_port", "object": "7070"}
                            ],
                        },
                    ],
                    "hypotheses": [
                        # < 3 Beleg-Episoden -> muss abgelehnt werden
                        {
                            "subject": "Billing-API",
                            "predicate": "depends_on",
                            "object": "Kubernetes",
                            "supporting_episode_ids": ["ep_slp_1", "ep_slp_2"],
                        },
                        # >= 3 Beleg-Episoden -> bleibt zunächst strikt status='hypothesis'
                        {
                            "subject": "Billing-API",
                            "predicate": "depends_on",
                            "object": "Kubernetes",
                            "supporting_episode_ids": ["ep_slp_1", "ep_slp_2", "ep_slp_3"],
                        },
                    ],
                }

        # 1. Normaler Sleep-Lauf mit Injection-Abwehr, Optimistic Locking & REM-Hypothesen
        res = engine.consolidate_and_replay(
            batch_size=20,
            sleep_llm=MockInjectionSleepLLM(tmp_path / "synapse.db", bump_lock=True),
        )
        assert res.sleep_cycle is not None
        sc = res.sleep_cycle
        assert sc["rejected_ungrounded"] >= 1
        assert sc["rejected_predicate"] >= 1
        assert sc["skipped_version_conflict"] >= 1
        assert sc["hypotheses_created"] == 1
        assert sc["hypotheses_rejected"] == 1

        hyps = engine.list_hypotheses(status="hypothesis")
        assert len(hyps) == 1
        hyp_id = hyps[0].triple_id

        # Vor Freigabe ist die Hypothese nicht als aktives Tripel abrufbar
        pre_recall = engine.recall(query_text="Billing-API depends_on")
        assert not any(t.predicate == "depends_on" and t.object == "Kubernetes" for t in pre_recall.semantic_triples)

        # Human-in-the-Loop Freigabe durch Supervisor -> schaltet auf active
        approved = engine.approve_hypothesis("system_admin", hyp_id, approve=True)
        assert approved.status == "active"
        assert engine.list_hypotheses(status="hypothesis") == []

        # 2. Circuit-Breaker-Rollback (> 4 % Fehleranstieg -> vollständiger SAVEPOINT-Rollback + RAM-Index unversehrt)
        before_indexed = len(engine.index)
        calls = {"n": 0}

        def _failing_measure(_conn: sqlite3.Connection) -> float:
            calls["n"] += 1
            return 0.02 if calls["n"] == 1 else 0.12  # +10 % > 4 %

        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_rb_probe",
            text="RollbackProbe läuft auf port:4040",
            symbols=["service:rollbackprobe", "port:4040"],
        )
        before_indexed = len(engine.index)

        rb_res = engine.consolidate_and_replay(
            batch_size=20,
            sleep_llm=MockInjectionSleepLLM(tmp_path / "synapse.db", bump_lock=False),
            measure_error_fn=_failing_measure,
        )
        assert rb_res.sleep_cycle is not None
        assert rb_res.sleep_cycle["rolled_back"] is True
        assert len(engine.index) == before_indexed
    finally:
        engine.close()


def test_paraphrase_stress_aliases_ttl_and_adaptive_formatting(tmp_path: Path) -> None:
    clock = [1_700_000_000.0]
    engine = SynapseEngine(tmp_path / "synapse.db", time_fn=lambda: clock[0])
    engine.initialize(hydrate=True)
    try:
        # Alias-Brücke: "Postgres Datenbank" <-> "DB"
        sdr_a = engine.encoder.encode(text="Postgres Datenbank für Abrechnung", symbols=["db"])
        sdr_b = engine.encoder.encode(text="DB für Rechnungen", symbols=["postgres"])
        assert sdr_jaccard_overlap(sdr_a.active_bits, sdr_b.active_bits) > 0.0

        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_alias_db",
            text="Die Postgres Datenbank läuft auf port:5432",
        )
        rec_alias = engine.recall(query_text="Welcher Port hat die DB?")
        assert any(t.object == "5432" for t in rec_alias.semantic_triples)

        # TTL-Ablauf: 10s gültig -> nach +15s im Standard-Recall unsichtbar
        engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_ephemeral",
            text="SessionCache nutzt port:6379",
            symbols=["service:sessioncache", "port:6379"],
            ttl_seconds=10.0,
        )
        assert any(
            t.object == "6379"
            for t in engine.recall(query_text="SessionCache", symbols=["service:sessioncache"]).semantic_triples
        )
        clock[0] += 15.0
        rec_expired = engine.recall(query_text="SessionCache", symbols=["service:sessioncache"])
        assert not any(t.object == "6379" for t in rec_expired.semantic_triples)

        # Recency-Weighting
        w_recent = recency_weight(int(clock[0] * 1000) - 60_000, int(clock[0] * 1000), half_life_hours=24.0)
        w_old = recency_weight(int(clock[0] * 1000) - 7 * 86_400_000, int(clock[0] * 1000), half_life_hours=24.0)
        assert w_recent > w_old

        # Token-Einsparung (markdown & yaml vs. json) & auto uniform_table (>= 5 Tripel)
        sample_triples = [
            TemporalSemanticTriple(
                subject=f"Service-{i}",
                predicate="uses_port",
                obj=str(8000 + i),
                functional=True,
            )
            for i in range(6)
        ]
        fmt_md = format_memory_output(sample_triples, mode="markdown")
        fmt_yaml = format_memory_output(sample_triples, mode="yaml")
        fmt_auto_table = format_memory_output(sample_triples, mode="auto", purpose="uniform_table")
        assert fmt_md["token_savings_vs_json_pct"] > 0.0
        assert fmt_yaml["token_savings_vs_json_pct"] > 0.0
        assert fmt_auto_table["format"] in ("toon", "markdown", "yaml")
        assert fmt_auto_table["tokens"] <= fmt_auto_table["json_baseline_tokens"]
    finally:
        engine.close()


def test_presets_mem0_vs_graphiti_end_to_end(tmp_path: Path) -> None:
    clock = [1_700_000_000.0]

    # 1. mem0_add_update: Invalidierte Vorgänger werden weich gelöscht (`soft_deleted_at_iso` gesetzt)
    mem0_engine = SynapseEngine(
        tmp_path / "mem0.db",
        config=SynapseConfig.from_preset("mem0_add_update"),
        time_fn=lambda: clock[0],
    )
    mem0_engine.initialize(hydrate=True)
    try:
        mem0_engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_m1",
            text="SearchAPI läuft auf port:8080",
            symbols=["service:searchapi", "port:8080"],
        )
        clock[0] += 10.0
        mem0_engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_m2",
            text="SearchAPI Portwechsel auf port:9443 statt port:8080",
            symbols=["service:searchapi", "port:9443"],
        )
        rec_mem0 = mem0_engine.recall(query_text="SearchAPI", include_history=True)
        objs_mem0 = {t.object for t in rec_mem0.semantic_triples}
        assert "9443" in objs_mem0
        assert "8080" not in objs_mem0
    finally:
        mem0_engine.close()

    # 2. graphiti_bitemporal: Invalidierte Vorgänger bleiben mit valid_to_iso erhalten (`include_history=True`)
    graphiti_engine = SynapseEngine(
        tmp_path / "graphiti.db",
        config=SynapseConfig.from_preset("graphiti_bitemporal"),
        time_fn=lambda: clock[0],
    )
    graphiti_engine.initialize(hydrate=True)
    try:
        graphiti_engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_g1",
            text="SearchAPI läuft auf port:8080",
            symbols=["service:searchapi", "port:8080"],
        )
        clock[0] += 10.0
        graphiti_engine.encode_episode(
            agent_id="hermes",
            episode_id="ep_g2",
            text="SearchAPI Portwechsel auf port:9443 statt port:8080",
            symbols=["service:searchapi", "port:9443"],
        )

        # Standard-Recall liefert nur den aktuellen Stand (9443)
        rec_curr = graphiti_engine.recall(
            query_text="SearchAPI", symbols=["service:searchapi"], include_history=False
        )
        assert any(t.object == "9443" for t in rec_curr.semantic_triples)
        assert not any(t.object == "8080" for t in rec_curr.semantic_triples)

        # Zeitreise mit include_history=True liefert auch den historischen Zustand (8080)
        rec_hist = graphiti_engine.recall(
            query_text="SearchAPI", symbols=["service:searchapi"], include_history=True
        )
        objs_hist = {t.object for t in rec_hist.semantic_triples}
        assert {"9443", "8080"}.issubset(objs_hist)
    finally:
        graphiti_engine.close()
