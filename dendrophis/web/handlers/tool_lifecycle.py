"""Tool-execution lifecycle event handlers.

Covers ToolCallStart (tool node + timeline entry), ToolExecutionStarted /
Finished (two-pass matching by tool_call_id), and ToolResult (timeline
close-out plus the FILE_TOOL_ACTIONS filesystem bookkeeping).
"""

from __future__ import annotations

from datetime import UTC, datetime

from dendrophis.events.types import (
    ToolCallStartEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
    ToolResultEvent,
)
from dendrophis.web.filesystem import (
    FILE_TOOL_ACTIONS,
    extract_diff_from_content,
    extract_file_path_from_args,
)
from dendrophis.web.handlers.context import HandlerContext
from dendrophis.web.handlers.stream import record_file_activity


def handle_tool_start(context: HandlerContext, event: ToolCallStartEvent) -> None:
    context.reset_stream_buffers()
    agent_id = f"subagent-{event.name}"
    short_call_id = (event.id or "unknown")[:8]
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"🛠️ Tool call [{event.name}] ({short_call_id})",
            "level": "tool",
            "tool_name": event.name,
            "tool_call_id": event.id,
            "index": event.index,
        },
    )
    with context.state_lock:
        if event.id:
            context.session_state.active_node_calls.setdefault(agent_id, set()).add(event.id)
        existing_node = context.session_state.subagents.get(agent_id, {})
        call_count = int(existing_node.get("calls", 0)) + 1
        context.session_state.subagents[agent_id] = {
            "id": agent_id,
            "name": f"Tool: {event.name}",
            "kind": "tool",
            "status": "executing",
            "task": f"Executing {event.name}",
            "parent": "dendrophis-core",
            "calls": call_count,
        }
        execution_record = {
            "id": event.id,
            "name": event.name,
            "kind": "tool",
            "status": "running",
            "arguments": "",
            "output": "",
            "diff": "",
            "duration_seconds": None,
            "started_at": datetime.now(UTC).isoformat(),
        }
        context.session_state.tool_executions.append(execution_record)
        agents_snapshot = [dict(agent_info) for agent_info in context.session_state.subagents.values()]
        execution_snapshot = dict(execution_record)
    context.broadcast(
        "SUBAGENT_STATE",
        {
            "agents": agents_snapshot,
            "active_agent": agent_id,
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


def handle_tool_exec_start(context: HandlerContext, event: ToolExecutionStartedEvent) -> None:
    tool_name = getattr(event, "tool_name", "tool")
    raw_arguments = getattr(event, "arguments", "") or ""
    description_text = getattr(event, "description", "") or ""
    tool_call_id = getattr(event, "tool_call_id", "") or ""
    agent_id = f"subagent-{tool_name}"
    extracted_path = extract_file_path_from_args(raw_arguments, description_text)
    task_label = f"{tool_name}: {extracted_path}" if extracted_path else (description_text or f"Running {tool_name}")

    # Match exact tool_call_id first so parallel same-name calls never cross-wire.
    with context.state_lock:
        matched_execution = None
        if tool_call_id:
            for execution_entry in reversed(context.session_state.tool_executions):
                if execution_entry["id"] == tool_call_id:
                    matched_execution = execution_entry
                    break
        if matched_execution is None:
            for execution_entry in reversed(context.session_state.tool_executions):
                if execution_entry["name"] == tool_name and not execution_entry.get("arguments"):
                    matched_execution = execution_entry
                    break
        if matched_execution is not None:
            matched_execution["arguments"] = raw_arguments
            matched_execution["description"] = description_text
        else:
            matched_execution = {
                # Use the provider call id when present so finish/result events
                # (which carry tool_call_id) pair exactly; fall back to a counter.
                "id": tool_call_id or f"exec-{len(context.session_state.tool_executions) + 1}",
                "name": tool_name,
                "kind": "tool",
                "status": "running",
                "arguments": raw_arguments,
                "description": description_text,
                "output": "",
                "diff": "",
                "duration_seconds": None,
                "started_at": datetime.now(UTC).isoformat(),
            }
            context.session_state.tool_executions.append(matched_execution)

        context.session_state.active_node_calls.setdefault(agent_id, set()).add(matched_execution["id"])
        if agent_id in context.session_state.subagents:
            context.session_state.subagents[agent_id]["status"] = "executing"
            context.session_state.subagents[agent_id]["task"] = task_label[:80]
        execution_snapshot = dict(matched_execution)

    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"⚡ Executing {task_label[:100]}",
            "level": "tool",
            "tool_name": tool_name,
            "tool_call_id": matched_execution["id"],
        },
    )
    context.broadcast(
        "TOOL_TIMELINE",
        {
            "execution": execution_snapshot,
            "action": "upsert",
        },
    )


def handle_tool_exec_finish(context: HandlerContext, event: ToolExecutionFinishedEvent) -> None:
    tool_name = getattr(event, "tool_name", "tool")
    agent_id = f"subagent-{tool_name}"

    with context.state_lock:
        # Two-pass match: exact tool_call_id first, fallback to name+running only if unmatched.
        updated_execution = None
        if event.tool_call_id:
            for execution_entry in reversed(context.session_state.tool_executions):
                if execution_entry["id"] == event.tool_call_id:
                    updated_execution = execution_entry
                    break
        if updated_execution is None:
            for execution_entry in reversed(context.session_state.tool_executions):
                if execution_entry["name"] == tool_name and execution_entry["status"] == "running":
                    updated_execution = execution_entry
                    break

        active_call_ids = context.session_state.active_node_calls.get(agent_id)
        if active_call_ids is not None:
            completed_call_id = updated_execution["id"] if updated_execution is not None else event.tool_call_id
            if completed_call_id:
                active_call_ids.discard(completed_call_id)
            if not active_call_ids:
                context.session_state.active_node_calls.pop(agent_id, None)
        if agent_id in context.session_state.subagents and not context.session_state.active_node_calls.get(agent_id):
            context.session_state.subagents[agent_id]["status"] = "idle"

        execution_snapshot = None
        if updated_execution is not None:
            updated_execution["status"] = "success" if event.success else "error"
            updated_execution["duration_seconds"] = round(float(event.duration_seconds or 0.0), 3)
            if event.error_message:
                updated_execution["error"] = event.error_message
            execution_snapshot = dict(updated_execution)
        agents_snapshot = [dict(agent_info) for agent_info in context.session_state.subagents.values()]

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


def handle_tool_result(context: HandlerContext, event: ToolResultEvent) -> None:
    level = "success" if event.consecutive_failures == 0 else "error"
    status_icon = "✓" if level == "success" else "❌"
    description_suffix = f" ({event.description})" if event.description else ""
    extracted_diff = extract_diff_from_content(event.content)

    # Two-pass match: exact tool_call_id first, fallback to name+empty-output only if unmatched.
    with context.state_lock:
        matched_entry = None
        if event.tool_call_id:
            for execution_entry in reversed(context.session_state.tool_executions):
                if execution_entry["id"] == event.tool_call_id:
                    matched_entry = execution_entry
                    break
        if matched_entry is None:
            for execution_entry in reversed(context.session_state.tool_executions):
                if execution_entry["name"] == event.name and not execution_entry.get("output"):
                    matched_entry = execution_entry
                    break

        if matched_entry is None:
            matched_entry = {
                "id": event.tool_call_id or f"res-{len(context.session_state.tool_executions) + 1}",
                "name": event.name,
                "kind": "tool",
                "status": level,
                "arguments": event.arguments or "",
                "description": event.description or "",
                "output": "",
                "diff": "",
                "duration_seconds": None,
                "started_at": datetime.now(UTC).isoformat(),
            }
            context.session_state.tool_executions.append(matched_entry)

        if event.arguments and not matched_entry.get("arguments"):
            matched_entry["arguments"] = event.arguments
        if matched_entry["status"] == "running" or level == "error":
            matched_entry["status"] = level
        matched_entry["output"] = (event.content or "")[:8000]
        if extracted_diff:
            matched_entry["diff"] = extracted_diff[:8000]
        execution_snapshot = dict(matched_entry)
        tool_node_id = f"subagent-{event.name}"
        active_call_ids = context.session_state.active_node_calls.get(tool_node_id)
        if active_call_ids is not None:
            completed_call_id = matched_entry.get("id") or event.tool_call_id
            if completed_call_id:
                active_call_ids.discard(completed_call_id)
            if not active_call_ids:
                context.session_state.active_node_calls.pop(tool_node_id, None)
        if tool_node_id in context.session_state.subagents and not context.session_state.active_node_calls.get(
            tool_node_id
        ):
            context.session_state.subagents[tool_node_id]["status"] = "idle"
            context.session_state.subagents[tool_node_id]["task"] = (
                "Completed" if matched_entry["status"] == "success" else "Failed"
            )
            subagent_snapshot = {
                "agents": [dict(agent_info) for agent_info in context.session_state.subagents.values()],
                "active_agent": "dendrophis-core",
                "action": "update",
            }
        else:
            subagent_snapshot = None

    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"{status_icon} Tool [{event.name}]{description_suffix} completed.",
            "level": level,
            "tool_name": event.name,
            "tool_call_id": event.tool_call_id,
        },
    )
    context.broadcast(
        "TOOL_TIMELINE",
        {
            "execution": execution_snapshot,
            "action": "upsert",
        },
    )
    if subagent_snapshot is not None:
        context.broadcast("SUBAGENT_STATE", subagent_snapshot)

    # File system tracking for all Dendrophis and legacy file tools
    if event.name in FILE_TOOL_ACTIONS:
        file_action = FILE_TOOL_ACTIONS[event.name]
        target_path = extract_file_path_from_args(event.arguments, event.description) or "workspace"
        record_file_activity(
            context,
            file_path=target_path,
            action=file_action,
            diff_text=extracted_diff,
            tool_name=event.name,
        )
