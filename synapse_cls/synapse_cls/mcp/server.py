from __future__ import annotations

from typing import Any

from synapse_cls.core.engine import SynapseEngine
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


def create_mcp_server(engine: SynapseEngine, name: str = "SYNAPSE-CLS") -> Any:
    try:
        from mcp.server import MCPServer as _ServerCls
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _ServerCls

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
        )

    @mcp.tool()
    def recall(
        query_text: str | None = None,
        symbols: list[str] | None = None,
        location: str | None = None,
        session_id: str | None = None,
        timestamp: int | None = None,
        top_k: int = 5,
    ) -> dict[str, Any]:
        return tools.recall(
            query_text=query_text,
            symbols=symbols,
            location=location,
            session_id=session_id,
            timestamp=timestamp,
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

    return mcp
