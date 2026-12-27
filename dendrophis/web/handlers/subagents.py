"""Subagent lifecycle event handlers.

Covers SubagentTaskStarted (agent node + timeline entry), SubagentProgress
(log-line into the node's task field), and SubagentTaskFinished (node +
timeline close-out).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

from dendrophis.events.types import (
    SubagentProgressEvent,
    SubagentTaskFinishedEvent,
    SubagentTaskStartedEvent,
)
from dendrophis.web.handlers.context import HandlerContext


def handle_subagent_started(context: HandlerContext, event: SubagentTaskStartedEvent) -> None:
    context.reset_stream_buffers()
    node_id = f"agent-{event.agent_name}"
    task_summary = ""
    if isinstance(event.payload, dict):
        task_summary = str(
            event.payload.get("task")
            or event.payload.get("prompt")
            or event.payload.get("question")
            or event.payload.get("description")
            or ""
        )[:100]
    with context.state_lock:
        context.session_state.active_node_calls.setdefault(node_id, set()).add(event.task_id)
        existing_node = context.session_state.subagents.get(node_id, {})
        call_count = int(existing_node.get("calls", 0)) + 1
        context.session_state.subagents[node_id] = {
            "id": node_id,
            "name": f"Agent: {event.agent_name}",
            "kind": "subagent",
            "status": "executing",
            "task": task_summary or f"Task {event.task_id[:8]}",
            "parent": "dendrophis-core",
            "calls": call_count,
        }
        subagent_execution = {
            "id": event.task_id,
            "name": f"subagent:{event.agent_name}",
            "kind": "subagent",
            "status": "running",
            "arguments": json.dumps(event.payload, default=str)[:4000] if event.payload else "",
            "description": task_summary,
            "output": "",
            "diff": "",
            "duration_seconds": None,
            "started_at": datetime.now(UTC).isoformat(),
        }
        context.session_state.tool_executions.append(subagent_execution)
        agents_snapshot = [dict(agent_info) for agent_info in context.session_state.subagents.values()]
        execution_snapshot = dict(subagent_execution)
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"🤖 Subagent [{event.agent_name}] started: {task_summary}",
            "level": "subagent",
            "agent_name": event.agent_name,
        },
    )
    context.broadcast(
        "SUBAGENT_STATE",
        {
            "agents": agents_snapshot,
            "active_agent": node_id,
            "action": "update",
        },
    )
    context.broadcast(
        "TOOL_TIMELINE",
        {
            "execution": execution_snapshot,
            "action": "upsert",
        },
    )


def handle_subagent_progress(context: HandlerContext, event: SubagentProgressEvent) -> None:
    node_id = f"agent-{event.agent_name}"
    with context.state_lock:
        if node_id in context.session_state.subagents:
            context.session_state.subagents[node_id]["task"] = event.log_line[:80]
            context.session_state.subagents[node_id]["status"] = "thinking"
        agents_snapshot = [dict(agent_info) for agent_info in context.session_state.subagents.values()]
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"↳ [{event.agent_name}] {event.log_line}",
            "level": "subagent",
            "agent_name": event.agent_name,
        },
    )
    context.broadcast(
        "SUBAGENT_STATE",
        {
            "agents": agents_snapshot,
            "active_agent": node_id,
            "action": "update",
        },
    )


def handle_subagent_finished(context: HandlerContext, event: SubagentTaskFinishedEvent) -> None:
    node_id = f"agent-{event.agent_name}"
    with context.state_lock:
        active_call_ids = context.session_state.active_node_calls.get(node_id)
        if active_call_ids is not None:
            active_call_ids.discard(event.task_id)
            if not active_call_ids:
                context.session_state.active_node_calls.pop(node_id, None)
        if node_id in context.session_state.subagents and not context.session_state.active_node_calls.get(node_id):
            context.session_state.subagents[node_id]["status"] = "idle" if event.success else "error"
            context.session_state.subagents[node_id]["task"] = (
                "Completed" if event.success else (event.error_message or "Failed")[:80]
            )

        execution_snapshot = None
        for execution_entry in reversed(context.session_state.tool_executions):
            if execution_entry["id"] == event.task_id:
                execution_entry["status"] = "success" if event.success else "error"
                execution_entry["output"] = (
                    json.dumps(event.result, indent=2, default=str)[:8000]
                    if event.result
                    else (event.error_message or "")
                )
                execution_snapshot = dict(execution_entry)
                break
        agents_snapshot = [dict(agent_info) for agent_info in context.session_state.subagents.values()]

    status_icon = "✓" if event.success else "❌"
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"{status_icon} Subagent [{event.agent_name}] finished.",
            "level": "success" if event.success else "error",
            "agent_name": event.agent_name,
        },
    )
    context.broadcast(
        "SUBAGENT_STATE",
        {
            "agents": agents_snapshot,
            "active_agent": "dendrophis-core",
            "action": "update",
        },
    )
    if execution_snapshot is not None:
        context.broadcast(
            "TOOL_TIMELINE",
            {
                "execution": execution_snapshot,
                "action": "upsert",
            },
        )
