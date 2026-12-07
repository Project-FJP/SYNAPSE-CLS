from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path

from semantic_flyhash import (
    CharNGramFallbackEmbedder,
    FlyHashProjector,
    SemanticSDREncoder,
)
from synapse_cls import (
    CONTENT_DIM,
    SEMANTIC_OFFSET,
    SYMBOLIC_DIM,
    TOTAL_DIM,
    AmygdalaSalienceEvaluator,
    BasalGangliaProceduralMemory,
    HippocampalMemorySystem,
    NeocorticalSemanticMemory,
    NeuromodulatoryController,
    RawSensoryFrame,
    SemanticTriple,
    SensoryGatingAndEncoder,
    SpatioTemporalContextManager,
    SymbolCodebook,
    consolidate_and_replay,
    encode_episode,
    encode_natural_query,
    retrieve_and_reconstruct,
    sdr_overlap,
)


def _install_minimal_server_stubs_if_missing() -> None:
    """Installiert minimale FastAPI/Pydantic/FastMCP-Stubs nur falls Pakete im Container fehlen."""
    if "pydantic" not in sys.modules:
        try:
            import pydantic  # noqa: F401
        except ImportError:
            pyd_mod = types.ModuleType("pydantic")

            class BaseModel:
                def __init__(self, **kwargs):
                    annotations = {}
                    for cls in reversed(self.__class__.__mro__):
                        annotations.update(getattr(cls, "__annotations__", {}))
                    for k in annotations:
                        if k in kwargs:
                            val = kwargs[k]
                        elif hasattr(self.__class__, k):
                            default_attr = getattr(self.__class__, k)
                            val = default_attr() if callable(default_attr) else default_attr
                        else:
                            val = None
                        setattr(self, k, val)
                    for k, v in kwargs.items():
                        setattr(self, k, v)

                def model_dump(self):
                    return dict(self.__dict__)

            def Field(default=None, **_kwargs):
                if callable(default):
                    return default
                if "default_factory" in _kwargs:
                    return _kwargs["default_factory"]
                return default

            pyd_mod.BaseModel = BaseModel
            pyd_mod.Field = Field
            sys.modules["pydantic"] = pyd_mod

    if "fastapi" not in sys.modules:
        try:
            import fastapi  # noqa: F401
        except ImportError:
            fa_mod = types.ModuleType("fastapi")
            fa_cors = types.ModuleType("fastapi.middleware.cors")

            fa_sf = types.ModuleType("fastapi.staticfiles")

            class HTTPException(Exception):
                def __init__(self, status_code: int, detail: str):
                    self.status_code = status_code
                    self.detail = detail

            class FastAPI:
                def __init__(self, **_kwargs):
                    self.routes = {}

                def add_middleware(self, *_args, **_kwargs):
                    pass

                def mount(self, *_args, **_kwargs):
                    pass

                def get(self, path: str):
                    return lambda fn: self.routes.setdefault(("GET", path), fn)

                def post(self, path: str):
                    return lambda fn: self.routes.setdefault(("POST", path), fn)

            class CORSMiddleware:
                pass

            class StaticFiles:
                def __init__(self, **_kwargs):
                    pass

            fa_mod.FastAPI = FastAPI
            fa_mod.HTTPException = HTTPException
            fa_cors.CORSMiddleware = CORSMiddleware
            fa_sf.StaticFiles = StaticFiles
            sys.modules["fastapi"] = fa_mod
            sys.modules["fastapi.middleware"] = types.ModuleType("fastapi.middleware")
            sys.modules["fastapi.middleware.cors"] = fa_cors
            sys.modules["fastapi.staticfiles"] = fa_sf

    if "mcp.server.fastmcp" not in sys.modules:
        try:
            import mcp.server.fastmcp  # noqa: F401
        except ImportError:
            mcp_mod = types.ModuleType("mcp")
            mcp_srv = types.ModuleType("mcp.server")
            mcp_fm = types.ModuleType("mcp.server.fastmcp")

            from contextlib import asynccontextmanager

            class _StubSessionManager:
                @asynccontextmanager
                async def run(self):
                    yield

            class FastMCP:
                def __init__(self, _name: str, **_kwargs):
                    self.tools = {}
                    self.session_manager = _StubSessionManager()

                def tool(self):
                    def dec(fn):
                        self.tools[fn.__name__] = fn
                        return fn

                    return dec

                def streamable_http_app(self):
                    return object()

                def run(self):
                    pass

            mcp_fm.FastMCP = FastMCP
            sys.modules["mcp"] = mcp_mod
            sys.modules["mcp.server"] = mcp_srv
            sys.modules["mcp.server.fastmcp"] = mcp_fm


class TestSynapseV3FlyHash(unittest.TestCase):
    def test_three_subspace_partitioning_prevents_collisions(self) -> None:
        codebook = SymbolCodebook(bits_per_symbol=8)
        sym_sdr = codebook.encode_pairs([("subject", "api_srv"), ("object", "port:9443")])
        ctx_sdr = codebook.encode_pairs([("time", "today"), ("place_anchor", "prod_edge")])
        sem_encoder = SemanticSDREncoder(embedder=CharNGramFallbackEmbedder(), k_active=32)
        sem_sdr = sem_encoder.encode_text("Ingress TLS service running on port 9443")

        self.assertTrue(all(0 <= i < SYMBOLIC_DIM for i in sym_sdr.indices))
        self.assertTrue(all(SEMANTIC_OFFSET <= i < CONTENT_DIM for i in sem_sdr.indices))
        self.assertTrue(all(CONTENT_DIM <= i < TOTAL_DIM for i in ctx_sdr.indices))
        self.assertEqual(len(sem_sdr.indices), 32)
        self.assertEqual(len(sym_sdr.indices & sem_sdr.indices), 0)
        self.assertEqual(len(sem_sdr.indices & ctx_sdr.indices), 0)

    def test_exact_facts_port_9443_vs_port_8080_remain_cleanly_separated(self) -> None:
        codebook = SymbolCodebook(bits_per_symbol=8)
        sdr_8080 = codebook.encode_pairs([("object", "port:8080")])
        sdr_9443 = codebook.encode_pairs([("object", "port:9443")])
        self.assertLess(sdr_overlap(sdr_8080, sdr_9443), 0.15)

        hms = HippocampalMemorySystem()
        nsm = NeocorticalSemanticMemory()
        ctx_mgr = SpatioTemporalContextManager()
        sensory = SensoryGatingAndEncoder()
        amygdala = AmygdalaSalienceEvaluator()
        neuromod = NeuromodulatoryController()
        sem_encoder = SemanticSDREncoder(embedder=CharNGramFallbackEmbedder())

        now_ms = 1_700_000_000_000
        f8080 = RawSensoryFrame(
            frame_id="f_8080",
            timestamp_ms=now_ms,
            symbol_pairs=[("subject", "api_srv"), ("object", "port:8080")],
            triples=[SemanticTriple("api_srv", "runs_on", "port:8080")],
            reward=0.8,
            semantic_sdr=sem_encoder.encode_text("Service api_srv listens on port 8080"),
        )
        s8080 = sensory.process_frame(f8080, codebook, nsm, ctx_mgr)
        encode_episode(f8080, s8080, hms, nsm, amygdala, neuromod, ctx_mgr)

        f9443 = RawSensoryFrame(
            frame_id="f_9443",
            timestamp_ms=now_ms + 1000,
            symbol_pairs=[("subject", "edge_gw"), ("object", "port:9443")],
            triples=[SemanticTriple("edge_gw", "runs_on", "port:9443")],
            reward=0.8,
            semantic_sdr=sem_encoder.encode_text("Service edge_gw listens on port 9443"),
        )
        s9443 = sensory.process_frame(f9443, codebook, nsm, ctx_mgr)
        encode_episode(f9443, s9443, hms, nsm, amygdala, neuromod, ctx_mgr)

        cue_9443 = codebook.encode_pairs([("object", "port:9443")])
        rec = retrieve_and_reconstruct(cue_9443, hms, nsm)
        self.assertEqual([t.object for t in rec.semantic_triples], ["port:9443"])

    def test_paraphrased_natural_query_retrieves_episode_without_identical_keywords(self) -> None:
        codebook = SymbolCodebook(bits_per_symbol=8)
        hms = HippocampalMemorySystem()
        nsm = NeocorticalSemanticMemory()
        bgpm = BasalGangliaProceduralMemory()
        ctx_mgr = SpatioTemporalContextManager()
        sensory = SensoryGatingAndEncoder()
        amygdala = AmygdalaSalienceEvaluator()
        neuromod = NeuromodulatoryController()
        sem_encoder = SemanticSDREncoder(embedder=CharNGramFallbackEmbedder(), k_active=32)

        now_ms = 1_700_000_000_000
        # Episode 1: Kühlkreislauf (kein Wort "Kühlungsproblem")
        cooling_text = "Der Kühlkreislauf in B2 hat einen Druckabfall"
        f_cool = RawSensoryFrame(
            frame_id="f_cool",
            timestamp_ms=now_ms,
            symbol_pairs=[("subject", "kühlkreislauf"), ("object", "druckabfall")],
            triples=[SemanticTriple("kühlkreislauf", "hat", "druckabfall")],
            tags={"cooling", "b2"},
            reward=0.85,
            semantic_sdr=sem_encoder.encode_text(cooling_text),
            raw_text=cooling_text,
        )
        s_cool = sensory.process_frame(f_cool, codebook, nsm, ctx_mgr)
        tr_cool, _ = encode_episode(f_cool, s_cool, hms, nsm, amygdala, neuromod, ctx_mgr)
        self.assertIsNotNone(tr_cool)

        # Episode 2: Unrelated parking episode
        parking_text = "Auto steht im Parkhaus Ebene 2 Stellplatz 14"
        f_park = RawSensoryFrame(
            frame_id="f_park",
            timestamp_ms=now_ms + 500,
            symbol_pairs=[("subject", "auto"), ("object", "stellplatz_14")],
            triples=[SemanticTriple("auto", "steht", "stellplatz_14")],
            tags={"parking"},
            reward=0.85,
            semantic_sdr=sem_encoder.encode_text(parking_text),
            raw_text=parking_text,
        )
        s_park = sensory.process_frame(f_park, codebook, nsm, ctx_mgr)
        encode_episode(f_park, s_park, hms, nsm, amygdala, neuromod, ctx_mgr)

        consolidate_and_replay(hms, nsm, bgpm)

        # Paraphrase ohne identische Keywords: "Kühlungsproblem"
        cue_sdr = encode_natural_query("Kühlungsproblem", codebook, sem_encoder)
        # Sicherstellen, dass keine exakten Symbolbits [0..3071] im Cue gesetzt sind
        self.assertTrue(all(SEMANTIC_OFFSET <= i < CONTENT_DIM for i in cue_sdr.indices))

        rec = retrieve_and_reconstruct(cue_sdr, hms, nsm)
        self.assertEqual(rec.matched_trace_id, tr_cool.trace_id)
        self.assertIn("druckabfall", [t.object for t in rec.semantic_triples])

    def test_synapse_server_v3_runtime_end_to_end(self) -> None:
        _install_minimal_server_stubs_if_missing()
        import synapse_server  # noqa: E402

        with tempfile.TemporaryDirectory() as tmpdir:
            rt = synapse_server.SynapseRuntime(state_path=Path(tmpdir) / "state.pkl")
            try:
                rem = rt.remember_text(
                    synapse_server.RememberTextRequest(
                        text="Der Kühlkreislauf in B2 hat einen Druckabfall",
                        tags=["b2_ops"],
                        trusted_internal=True,
                    )
                )
                self.assertEqual(rem["status"], "stored")
                tid = rem["memory_result"]["trace_id"]
                self.assertGreater(rem["memory_result"]["semantic_bits"], 0)

                rec = rt.recall_text(synapse_server.RecallTextRequest(text="Kühlungsproblem"))
                self.assertEqual(rec["matched_trace_id"], tid)
                self.assertIn("Kühlkreislauf", rec["matched_text"])

                upd = rt.reconsolidate(
                    synapse_server.ReconsolidateRequest(
                        trace_id=tid,
                        new_facts=[synapse_server.FactTripleInput(subject="kühlkreislauf", predicate="status", object="stabilisiert")],
                    )
                )
                self.assertEqual(upd["status"], "reconsolidated")

                slp = rt.sleep_consolidate(synapse_server.SleepCycleRequest(replay_steps=4))
                self.assertFalse(slp["rolled_back"])

                recent = rt.recent_episodes(limit=5)
                self.assertEqual(len(recent), 1)
                self.assertEqual(recent[0]["trace_id"], tid)

                ag = rt.upsert_agent(
                    synapse_server.AgentUpdateRequest(agent_id="claude", source_trust_tier=0.91, quarantined=False)
                )
                self.assertEqual(ag["source_trust_tier"], 0.91)

                prn = rt.prune_or_unlearn(unlearn_tag="b2_ops")
                self.assertIn(tid, prn["pruned_trace_ids"])
                self.assertEqual(prn["remaining_traces"], 0)
            finally:
                rt.close()


if __name__ == "__main__":
    unittest.main()
