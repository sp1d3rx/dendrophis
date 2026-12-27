"""Memory event handlers: MEMORY_RETRIEVAL / THOUGHT_LOG / SESSION_STATS mapping."""

from __future__ import annotations

from dendrophis.events.types import (
    MemoryAssociationEvent,
    MemorySavedEvent,
    MemorySearchRequest,
    MemorySearchResponse,
    MemoryStatsUpdatedEvent,
)
from dendrophis.web.handlers.context import HandlerContext


def handle_memory_saved(context: HandlerContext, event: MemorySavedEvent) -> None:
    context.broadcast(
        "MEMORY_RETRIEVAL",
        {
            "id": event.memory_id,
            "content": event.content[:16000],
            "relevance": 1.0,
            "action": "saved",
            "tags": event.tags,
        },
    )
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"🧠 Memory saved [{', '.join(event.tags)}]: '{event.content[:80]}...'",
            "level": "info",
        },
    )


def handle_memory_association(context: HandlerContext, event: MemoryAssociationEvent) -> None:
    context.broadcast(
        "MEMORY_RETRIEVAL",
        {
            "id": event.memory_id,
            "content": (event.memory_content or event.memory_summary)[:16000],
            "summary": event.memory_summary,
            "relevance": event.relevance_score,
            "action": "association",
            "confidence": event.confidence,
            "tags": [event.confidence, event.source],
        },
    )
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"💡 Memory association ({event.confidence}): {event.memory_summary}",
            "level": "info",
        },
    )


def handle_memory_search_request(context: HandlerContext, event: MemorySearchRequest) -> None:
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"\U0001f50d Searching memories: '{event.query[:60]}' (limit {event.limit})",
            "level": "info",
        },
    )


def handle_memory_search(context: HandlerContext, event: MemorySearchResponse) -> None:
    for search_result in event.results[:8]:
        result_tags = search_result.get("tags") if isinstance(search_result, dict) else []
        context.broadcast(
            "MEMORY_RETRIEVAL",
            {
                # SearchMemoryTool serializes results as memory_id/summary;
                # fall back to the legacy id/content keys for older payloads.
                "id": str(search_result.get("memory_id") or search_result.get("id", "mem")),
                "content": str(search_result.get("content") or search_result.get("summary", ""))[:16000],
                "summary": str(search_result.get("summary", ""))[:400],
                "relevance": float(search_result.get("score", 0.8)),
                "action": "retrieved",
                "query": event.query,
                "tags": result_tags if isinstance(result_tags, list) else [],
            },
        )


def handle_memory_stats(context: HandlerContext, event: MemoryStatsUpdatedEvent) -> None:
    with context.state_lock:
        context.session_state.stats["total_memories"] = event.total_memories
        stats_snapshot = context.stats_snapshot()
    context.broadcast("SESSION_STATS", stats_snapshot)
