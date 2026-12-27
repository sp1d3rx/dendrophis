"""Stream and turn-lifecycle event handlers.

Covers StreamingStarted/Finished, the buffered reasoning/text delta handlers,
the retry notice, and the terminal error path. Also owns ``update_agent_status``,
the shared SUBAGENT_STATE action=update helper the other handler modules import.
"""

from __future__ import annotations

from typing import Any

from dendrophis.events.types import (
    ErrorEvent,
    ReasoningDeltaEvent,
    RetryEvent,
    StreamingFinishedEvent,
    StreamingStartedEvent,
    TextDeltaEvent,
)
from dendrophis.web.handlers.context import HandlerContext


def update_agent_status(context: HandlerContext, agent_id: str, status: str, task: str = "") -> None:
    """Mutate one subagent node's status/task and broadcast the SUBAGENT_STATE."""
    with context.state_lock:
        if agent_id not in context.session_state.subagents:
            return
        context.session_state.subagents[agent_id]["status"] = status
        if task:
            context.session_state.subagents[agent_id]["task"] = task
        agents_snapshot = [dict(agent_info) for agent_info in context.session_state.subagents.values()]
    context.broadcast(
        "SUBAGENT_STATE",
        {
            "agents": agents_snapshot,
            "active_agent": agent_id,
            "action": "update",
        },
    )


def record_file_activity(
    context: HandlerContext,
    file_path: str,
    action: str,
    diff_text: str = "",
    tool_name: str = "",
) -> None:
    """Record file activity in the tracker and broadcast the incremental detail.

    Mirrors the original ``EventBridge._record_file_activity``: the tracker
    owns its own lock, and an empty path records nothing and broadcasts nothing.
    """
    detail_copy = context.filesystem.record_activity(file_path, action, diff_text, tool_name)
    if detail_copy is not None:
        context.broadcast(
            "FILESYSTEM_CHANGE",
            {
                "path": file_path,
                "action": action,
                "detail": detail_copy,
            },
        )


def handle_stream_start(context: HandlerContext, event: StreamingStartedEvent) -> None:
    context.reset_stream_buffers()
    prompt_preview = event.user_message[:120]
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"🚀 Turn started: {prompt_preview}",
            "level": "info",
            "phase": "turn_start",
        },
    )
    context.broadcast(
        "MEMORY_RETRIEVAL",
        {
            "id": f"prompt-ctx-{len(context.chat_history.entries)}",
            "content": f"Turn Context: '{event.user_message[:80]}'",
            "relevance": 0.9,
            "action": "retrieved",
            "tags": ["turn-prompt"],
        },
    )
    update_agent_status(context, "dendrophis-core", "thinking", task=event.user_message[:80])
    with context.state_lock:
        context.session_state.finalize_turn_tps(context.session_identity())
        context.session_state.stats["tps_history"] = []
        context.session_state.turn_tps_sum = 0.0
        context.session_state.turn_tps_samples = 0
        stats_snapshot = context.stats_snapshot()
    context.broadcast("SESSION_STATS", stats_snapshot)


def handle_stream_finish(context: HandlerContext, event: StreamingFinishedEvent) -> None:
    context.reset_stream_buffers()
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": "✅ Turn completed.",
            "level": "success",
            "phase": "turn_complete",
        },
    )
    cancelled_entries: list[dict[str, Any]] = []
    with context.state_lock:
        speed_stats_snapshot = context.session_state.finalize_turn_tps(context.session_identity())
        context.session_state.active_node_calls.clear()
        for node_id, node_data in context.session_state.subagents.items():
            if node_id != "dendrophis-core" and node_data.get("status") in ("executing", "thinking"):
                node_data["status"] = "idle"
                node_data["task"] = "Completed"
        for execution_entry in context.session_state.tool_executions:
            if execution_entry.get("status") == "running":
                execution_entry["status"] = "cancelled"
                cancelled_entries.append(dict(execution_entry))
    if speed_stats_snapshot is not None:
        context.broadcast("SESSION_STATS", speed_stats_snapshot)
    for cancelled_entry in cancelled_entries:
        context.broadcast(
            "TOOL_TIMELINE",
            {
                "execution": cancelled_entry,
                "action": "upsert",
            },
        )
    update_agent_status(context, "dendrophis-core", "idle", task="Waiting for input")


def handle_reasoning(context: HandlerContext, event: ReasoningDeltaEvent) -> None:
    if not event.delta:
        return
    with context.state_lock:
        closing_response = context.stream_buffers.active_response_stream_id is not None
    if closing_response:
        context.flush_pending_stream_deltas(dispatch=True)
        with context.state_lock:
            context.stream_buffers.active_response_stream_id = None
            context.stream_buffers.active_response_parts.clear()
            context.stream_buffers.pending_response_deltas.clear()
            context.stream_buffers.active_response_entry = None
    with context.state_lock:
        if context.stream_buffers.active_thought_stream_id is None:
            context.stream_buffers.stream_sequence += 1
            context.stream_buffers.active_thought_stream_id = f"thought-{context.stream_buffers.stream_sequence}"
            context.stream_buffers.active_thought_parts.clear()
            context.stream_buffers.pending_thought_deltas.clear()
            context.stream_buffers.active_thought_entry = None
        context.stream_buffers.active_thought_parts.append(event.delta)
        context.stream_buffers.pending_thought_deltas.append(event.delta)
    context.schedule_stream_flush()


def handle_text_delta(context: HandlerContext, event: TextDeltaEvent) -> None:
    if not event.delta:
        return
    with context.state_lock:
        closing_thought = context.stream_buffers.active_thought_stream_id is not None
    if closing_thought:
        context.flush_pending_stream_deltas(dispatch=True)
        with context.state_lock:
            context.stream_buffers.active_thought_stream_id = None
            context.stream_buffers.active_thought_parts.clear()
            context.stream_buffers.pending_thought_deltas.clear()
            context.stream_buffers.active_thought_entry = None
    with context.state_lock:
        if context.stream_buffers.active_response_stream_id is None:
            context.stream_buffers.stream_sequence += 1
            context.stream_buffers.active_response_stream_id = f"response-{context.stream_buffers.stream_sequence}"
            context.stream_buffers.active_response_parts.clear()
            context.stream_buffers.pending_response_deltas.clear()
            context.stream_buffers.active_response_entry = None
        context.stream_buffers.active_response_parts.append(event.delta)
        context.stream_buffers.pending_response_deltas.append(event.delta)
    context.schedule_stream_flush()


def handle_error(context: HandlerContext, event: ErrorEvent) -> None:
    context.reset_stream_buffers()
    failed_entries: list[dict[str, Any]] = []
    with context.state_lock:
        speed_stats_snapshot = context.session_state.finalize_turn_tps(context.session_identity())
        context.session_state.active_node_calls.clear()
        for execution_entry in context.session_state.tool_executions:
            if execution_entry.get("status") == "running":
                execution_entry["status"] = "error"
                failed_entries.append(dict(execution_entry))
        for node_id, node_data in context.session_state.subagents.items():
            if node_id != "dendrophis-core" and node_data.get("status") in ("executing", "thinking"):
                node_data["status"] = "error"
                node_data["task"] = "Interrupted by error"
        if "dendrophis-core" in context.session_state.subagents:
            context.session_state.subagents["dendrophis-core"]["status"] = "idle"
            context.session_state.subagents["dendrophis-core"]["task"] = "Waiting for input"
        agents_snapshot = [dict(agent_info) for agent_info in context.session_state.subagents.values()]
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"⚠ Error: {event.message}",
            "level": "error",
        },
    )
    if speed_stats_snapshot is not None:
        context.broadcast("SESSION_STATS", speed_stats_snapshot)
    context.broadcast(
        "SUBAGENT_STATE",
        {
            "agents": agents_snapshot,
            "active_agent": "dendrophis-core",
            "action": "update",
        },
    )
    for failed_entry in failed_entries:
        context.broadcast(
            "TOOL_TIMELINE",
            {
                "execution": failed_entry,
                "action": "upsert",
            },
        )


def handle_retry(context: HandlerContext, event: RetryEvent) -> None:
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"🔄 Retry #{event.attempt} in {event.delay:.1f}s: {event.message}",
            "level": "warning",
        },
    )
