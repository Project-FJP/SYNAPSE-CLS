from __future__ import annotations

from typing import Any, Literal

from synapse_cls.core.engine import SynapseEngine
from synapse_cls.core.extensions import (
    build_agent_briefing,
    export_knowledge_markdown,
    multi_hop_reason,
    recall_temporal_window,
    resolve_conflict,
)
from synapse_cls.models import ContextMetadata, SemanticTriple


class SynapseMCPTools:
    """Transportunabhängige MCP-Tool-Implementierung für Claude & Hermes."""

    def __init__(self, engine: SynapseEngine) -> None:
        self.engine = engine

    def remember(
        self,
        agent_id: str,
        text: str | None = None,
        symbols: list[str] | None = None,
        triples: list[dict[str, Any]] | None = None,
        tags: list[str] | None = None,
        location: str | None = None,
        session_id: str | None = None,
        timestamp: int | None = None,
        episode_id: str | None = None,
        prev_episode_id: str | None = None,
        auto_extract: bool = True,
        ttl_seconds: float | None = None,
        role_preset: str | None = None,
    ) -> dict[str, Any]:
        parsed_triples = (
            [SemanticTriple.model_validate(t) for t in triples] if triples is not None else None
        )
        ctx = (
            ContextMetadata(
                timestamp=timestamp,
                location=location,
                session_id=session_id,
                agent_id=agent_id,
            )
            if (location is not None or session_id is not None or timestamp is not None)
            else None
        )
        res = self.engine.encode_episode(
            agent_id=agent_id,
            text=text,
            symbols=symbols,
            triples=parsed_triples,
            context=ctx,
            tags=tags,
            episode_id=episode_id,
            prev_episode_id=prev_episode_id,
            auto_extract=auto_extract,
            ttl_seconds=ttl_seconds,
            role_preset=role_preset,
        )
        return res.model_dump(mode="json")

    def recall(
        self,
        query_text: str | None = None,
        symbols: list[str] | None = None,
        location: str | None = None,
        session_id: str | None = None,
        timestamp: int | None = None,
        top_k: int = 5,
        include_history: bool = False,
        output_format: Literal["auto", "markdown", "yaml", "json", "toon"] | None = None,
        format_purpose: str = "rules_or_briefing",
    ) -> dict[str, Any]:
        ctx = (
            ContextMetadata(timestamp=timestamp, location=location, session_id=session_id)
            if (location is not None or session_id is not None or timestamp is not None)
            else None
        )
        res = self.engine.retrieve_and_reconstruct(
            query_text=query_text,
            symbols=symbols,
            context=ctx,
            top_k=top_k,
            include_history=include_history,
            output_format=output_format,
            format_purpose=format_purpose,
        )
        return res.model_dump(mode="json")

    def recall_formatted(
        self,
        query_text: str | None = None,
        symbols: list[str] | None = None,
        output_format: Literal["auto", "markdown", "yaml", "json", "toon"] = "auto",
        format_purpose: str = "rules_or_briefing",
        include_history: bool = False,
        top_k: int = 5,
    ) -> dict[str, Any]:
        res = self.engine.retrieve_and_reconstruct(
            query_text=query_text,
            symbols=symbols,
            top_k=top_k,
            include_history=include_history,
            output_format=output_format,
            format_purpose=format_purpose,
        )
        return res.model_dump(mode="json")

    def reconsolidate(
        self,
        agent_id: str,
        target_episode_id: str,
        new_triples: list[dict[str, Any]],
        new_text: str | None = None,
        new_symbols: list[str] | None = None,
        conflict_id: str | None = None,
    ) -> dict[str, Any]:
        parsed_triples = [SemanticTriple.model_validate(t) for t in new_triples]
        res = self.engine.reconsolidate(
            agent_id=agent_id,
            target_episode_id=target_episode_id,
            new_triples=parsed_triples,
            new_text=new_text,
            new_symbols=new_symbols,
            conflict_id=conflict_id,
        )
        return res.model_dump(mode="json")

    def unlearn_tag(self, agent_id: str, tag: str) -> dict[str, Any]:
        res = self.engine.unlearn_tag(agent_id=agent_id, tag=tag)
        return res.model_dump(mode="json")

    def query_timeline(
        self,
        start_ts: int,
        end_ts: int,
        location: str | None = None,
        include_quarantined: bool = False,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        events = recall_temporal_window(
            self.engine,
            start_ts=start_ts,
            end_ts=end_ts,
            location=location,
            include_quarantined=include_quarantined,
            limit=limit,
        )
        return [ev.model_dump(mode="json") for ev in events]

    def reason_multi_hop(
        self,
        query_text: str | None = None,
        symbols: list[str] | None = None,
        max_hops: int = 3,
        min_edge_weight: float = 0.25,
        max_paths: int = 10,
    ) -> dict[str, Any]:
        res = multi_hop_reason(
            self.engine,
            query_text=query_text,
            symbols=symbols,
            max_hops=max_hops,
            min_edge_weight=min_edge_weight,
            max_paths=max_paths,
        )
        return res.model_dump(mode="json")

    def resolve_memory_conflict(
        self,
        agent_id: str,
        conflict_id: str,
        decision: Literal[
            "keep_existing_quarantine_new",
            "accept_new_reconsolidate",
            "keep_both_separate",
        ],
        confirmed_triples: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        parsed = (
            [SemanticTriple.model_validate(t) for t in confirmed_triples]
            if confirmed_triples is not None
            else None
        )
        res = resolve_conflict(
            self.engine,
            agent_id=agent_id,
            conflict_id=conflict_id,
            decision=decision,
            confirmed_triples=parsed,
        )
        return res.model_dump(mode="json")

    def get_agent_briefing(self, max_chars: int = 2400) -> str:
        return build_agent_briefing(self.engine, max_chars=max_chars)

    def export_knowledge_markdown(self) -> str:
        return export_knowledge_markdown(self.engine)

    def set_memory_preset(
        self,
        preset_name: str,
        keep_invalidated_history: bool | None = None,
        recency_half_life_hours: float | None = None,
    ) -> dict[str, Any]:
        preset = self.engine.set_memory_preset(
            preset_name,
            keep_invalidated_history=keep_invalidated_history,
            recency_half_life_hours=recency_half_life_hours,
        )
        return preset.model_dump(mode="json")

    def review_hypothesis(
        self,
        agent_id: str,
        triple_id: str,
        approve: bool = True,
    ) -> dict[str, Any]:
        res = self.engine.approve_hypothesis(
            agent_id=agent_id,
            triple_id=triple_id,
            approve=approve,
        )
        return res.model_dump(mode="json")


def create_mcp_server(engine: SynapseEngine, name: str = "SYNAPSE-CLS") -> Any:
    try:
        from mcp.server import MCPServer as _ServerCls  # type: ignore[attr-defined]
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _ServerCls  # type: ignore[no-redef]

    tools = SynapseMCPTools(engine)
    mcp = _ServerCls(name)

    @mcp.tool()
    def remember(
        agent_id: str,
        text: str | None = None,
        symbols: list[str] | None = None,
        triples: list[dict[str, Any]] | None = None,
        tags: list[str] | None = None,
        location: str | None = None,
        session_id: str | None = None,
        timestamp: int | None = None,
        episode_id: str | None = None,
        prev_episode_id: str | None = None,
        auto_extract: bool = True,
        ttl_seconds: float | None = None,
        role_preset: str | None = None,
    ) -> dict[str, Any]:
        return tools.remember(
            agent_id=agent_id,
            text=text,
            symbols=symbols,
            triples=triples,
            tags=tags,
            location=location,
            session_id=session_id,
            timestamp=timestamp,
            episode_id=episode_id,
            prev_episode_id=prev_episode_id,
            auto_extract=auto_extract,
            ttl_seconds=ttl_seconds,
            role_preset=role_preset,
        )

    @mcp.tool()
    def recall(
        query_text: str | None = None,
        symbols: list[str] | None = None,
        location: str | None = None,
        session_id: str | None = None,
        timestamp: int | None = None,
        top_k: int = 5,
        include_history: bool = False,
        output_format: str | None = None,
        format_purpose: str = "rules_or_briefing",
    ) -> dict[str, Any]:
        return tools.recall(
            query_text=query_text,
            symbols=symbols,
            location=location,
            session_id=session_id,
            timestamp=timestamp,
            top_k=top_k,
            include_history=include_history,
            output_format=output_format,  # type: ignore[arg-type]
            format_purpose=format_purpose,
        )

    @mcp.tool()
    def recall_formatted(
        query_text: str | None = None,
        symbols: list[str] | None = None,
        output_format: str = "auto",
        format_purpose: str = "rules_or_briefing",
        include_history: bool = False,
        top_k: int = 5,
    ) -> dict[str, Any]:
        return tools.recall_formatted(
            query_text=query_text,
            symbols=symbols,
            output_format=output_format,  # type: ignore[arg-type]
            format_purpose=format_purpose,
            include_history=include_history,
            top_k=top_k,
        )

    @mcp.tool()
    def reconsolidate(
        agent_id: str,
        target_episode_id: str,
        new_triples: list[dict[str, Any]],
        new_text: str | None = None,
        new_symbols: list[str] | None = None,
        conflict_id: str | None = None,
    ) -> dict[str, Any]:
        return tools.reconsolidate(
            agent_id=agent_id,
            target_episode_id=target_episode_id,
            new_triples=new_triples,
            new_text=new_text,
            new_symbols=new_symbols,
            conflict_id=conflict_id,
        )

    @mcp.tool()
    def unlearn_tag(agent_id: str, tag: str) -> dict[str, Any]:
        return tools.unlearn_tag(agent_id=agent_id, tag=tag)

    @mcp.tool()
    def query_timeline(
        start_ts: int,
        end_ts: int,
        location: str | None = None,
        include_quarantined: bool = False,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        return tools.query_timeline(
            start_ts=start_ts,
            end_ts=end_ts,
            location=location,
            include_quarantined=include_quarantined,
            limit=limit,
        )

    @mcp.tool()
    def reason_multi_hop(
        query_text: str | None = None,
        symbols: list[str] | None = None,
        max_hops: int = 3,
        min_edge_weight: float = 0.25,
        max_paths: int = 10,
    ) -> dict[str, Any]:
        return tools.reason_multi_hop(
            query_text=query_text,
            symbols=symbols,
            max_hops=max_hops,
            min_edge_weight=min_edge_weight,
            max_paths=max_paths,
        )

    @mcp.tool()
    def resolve_memory_conflict(
        agent_id: str,
        conflict_id: str,
        decision: str,
        confirmed_triples: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return tools.resolve_memory_conflict(
            agent_id=agent_id,
            conflict_id=conflict_id,
            decision=decision,  # type: ignore[arg-type]
            confirmed_triples=confirmed_triples,
        )

    @mcp.tool()
    def get_agent_briefing(max_chars: int = 2400) -> str:
        return tools.get_agent_briefing(max_chars=max_chars)

    @mcp.tool()
    def export_knowledge_markdown() -> str:
        return tools.export_knowledge_markdown()

    @mcp.tool()
    def set_memory_preset(
        preset_name: str,
        keep_invalidated_history: bool | None = None,
        recency_half_life_hours: float | None = None,
    ) -> dict[str, Any]:
        return tools.set_memory_preset(
            preset_name=preset_name,
            keep_invalidated_history=keep_invalidated_history,
            recency_half_life_hours=recency_half_life_hours,
        )

    @mcp.tool()
    def review_hypothesis(
        agent_id: str,
        triple_id: str,
        approve: bool = True,
    ) -> dict[str, Any]:
        return tools.review_hypothesis(
            agent_id=agent_id,
            triple_id=triple_id,
            approve=approve,
        )

    @mcp.resource("synapse://context/briefing")
    def briefing_resource() -> str:
        return tools.get_agent_briefing()

    return mcp
