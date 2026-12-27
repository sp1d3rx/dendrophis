"""Primer, scout, and MCP-sync event handlers.

Primer and scout activity surface as MEMORY_RETRIEVAL packages so the sidebar
primer panel can track them; the MCP sync result updates the shared
``SessionState.mcp_status`` holder and broadcasts MCP_STATUS plus a THOUGHT_LOG
line.
"""

from __future__ import annotations

from dendrophis.events.types import McpSyncCompletedEvent, PrimerLoadedEvent, ScoutProgressEvent
from dendrophis.web.handlers.context import HandlerContext


def handle_primer_loaded(context: HandlerContext, event: PrimerLoadedEvent) -> None:
    project_name = event.project_name or "Project Primer"
    context.broadcast(
        "MEMORY_RETRIEVAL",
        {
            "id": f"primer-{event.project_id or 'default'}",
            "content": f"{project_name} ({event.file_count} files tracked)",
            "relevance": 0.95,
            "action": "primer",
            "tags": ["primer"],
            "stats": {
                "project_name": project_name,
                "file_count": event.file_count,
                "summarised_count": event.summarised_count,
                "stale_count": event.stale_count,
                "manifest_tokens": event.manifest_tokens,
            },
        },
    )
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"📚 Project primer loaded: {project_name} ({event.file_count} files)",
            "level": "info",
            "source": "primer",
        },
    )


def handle_scout_progress(context: HandlerContext, event: ScoutProgressEvent) -> None:
    # Scout activity lives in the sidebar primer panel only; feed it as a
    # primer MEMORY_RETRIEVAL so the panel's value line tracks scouting.
    context.broadcast(
        "MEMORY_RETRIEVAL",
        {
            "id": f"scout-{event.project_id or 'default'}",
            "content": f"Scouting {event.summarised_count}/{event.file_count} files…",
            "relevance": 0.9,
            "action": "primer",
            "tags": ["scout", "primer"],
            "stats": {
                "file_count": event.file_count,
                "summarised_count": event.summarised_count,
                "stale_count": event.stale_count,
            },
        },
    )


def handle_mcp_sync_completed(context: HandlerContext, event: McpSyncCompletedEvent) -> None:
    context.session_state.mcp_status = {
        "success": bool(event.success),
        "connected_servers": list(event.connected_servers),
        "tool_count": int(event.tool_count),
        "error": event.error or "",
    }
    context.broadcast("MCP_STATUS", dict(context.session_state.mcp_status))
    if event.success:
        log_level = "info"
        log_text = (
            f"\U0001f50c MCP sync complete: {len(event.connected_servers)} server(s) connected, "
            f"{event.tool_count} tool(s) registered"
        )
    else:
        log_level = "error"
        log_text = f"\U0001f50c MCP sync failed: {event.error or 'unknown error'}"
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": log_text,
            "level": log_level,
        },
    )
