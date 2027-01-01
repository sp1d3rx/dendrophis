"""Session, stats, context, model, and compaction event handlers."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime

from dendrophis.events.types import (
    CompactionCompletedEvent,
    CompactionFailedEvent,
    CompactionStartedEvent,
    ContextUpdatedEvent,
    MessageSentEvent,
    ModelsUpdatedEvent,
    ModelSwitchedEvent,
    SessionResetEvent,
    StatsUpdatedEvent,
    TodoChangedEvent,
    TodoUpdatedEvent,
    UsageEvent,
)
from dendrophis.web.handlers.context import HandlerContext


def handle_model_switched(context: HandlerContext, event: ModelSwitchedEvent) -> None:
    try:
        context_window = int(event.context_window or 0)
    except (TypeError, ValueError):
        context_window = 0
    with context.state_lock:
        context.session_state.stats["model"] = event.model_id
        if context_window > 0:
            context.session_state.stats["context_limit"] = context_window
            context_tokens = int(context.session_state.stats.get("context_tokens", 0) or 0)
            context.session_state.stats["context_pct"] = round((context_tokens / context_window) * 100.0, 1)
        stats_snapshot = context.stats_snapshot()
    context.broadcast("SESSION_STATS", stats_snapshot)
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"🔄 Model switched to {event.model_id} (Context: {context_window:,} tokens)",
            "level": "info",
        },
    )


def handle_models_updated(context: HandlerContext, event: ModelsUpdatedEvent) -> None:
    context.broadcast(
        "MODELS",
        {
            "models": list(event.models),
            "active_model": event.active_model,
            "favorites": list(event.favorites),
        },
    )


def handle_message_sent(context: HandlerContext, event: MessageSentEvent) -> None:
    message_content = getattr(event, "message_text", "") or getattr(event, "message", "")
    # Multimodal messages carry a list of content blocks; echo their text parts.
    if isinstance(message_content, list):
        message_content = " ".join(
            block.get("text", "")
            for block in message_content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    # Context user messages carry a "[YYYY-MM-DD HH:MM TZ]" prefix from
    # make_user_message; strip it so the echo matches the client's
    # optimistic render and its duplicate-message dedup fires.
    message_content = re.sub(r"^\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*", "", message_content)
    # No truncation here: the client dedups its optimistic bubble by exact
    # text match, so a shortened echo would render a second, clipped bubble.
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"💬 User: {message_content}",
            "level": "user",
        },
    )


def reset_session_visual_state(context: HandlerContext) -> None:
    """Clear session-scoped transient graphs, timelines, files, and stats."""
    context.reset_stream_buffers()
    with context.state_lock:
        context.approvals.pending_kinds.clear()
        context.filesystem.clear()
        context.session_state.tool_executions.clear()
        context.session_state.active_node_calls.clear()
        context.session_state.reset_subagents()
        context.session_state.reset_stats()
        stats_snapshot = context.stats_snapshot()
        subagent_snapshot = {
            "agents": context.session_state.agents_snapshot(),
            "active_agent": "dendrophis-core",
            "action": "init",
        }
    context.broadcast("SUBAGENT_STATE", subagent_snapshot)
    context.broadcast("FILESYSTEM_CHANGE", {"files": {}, "details": {}, "action": "init"})
    context.broadcast("TOOL_TIMELINE", {"executions": [], "action": "init"})
    context.broadcast("SESSION_STATS", stats_snapshot)


def handle_session_reset(context: HandlerContext, event: SessionResetEvent) -> None:
    reset_session_visual_state(context)
    with context.state_lock:
        context.chat_history.reset_session()


def handle_stats_updated(context: HandlerContext, event: StatsUpdatedEvent) -> None:
    with context.state_lock:
        context.session_state.stats["prompt_tokens"] = event.prompt_tokens
        context.session_state.stats["completion_tokens"] = event.completion_tokens
        context.session_state.stats["cached_tokens"] = event.cached_tokens
        context.session_state.stats["total_cost_usd"] = round(float(event.total_cost_usd), 4)
        context.session_state.stats["tokens_per_sec"] = round(float(event.tokens_per_sec), 1)
        if event.tokens_per_sec > 0:
            rounded_tps = round(float(event.tokens_per_sec), 1)
            tps_history = list(context.session_state.stats.get("tps_history", []))
            tps_history.append(rounded_tps)
            context.session_state.stats["tps_history"] = tps_history[-30:]
            context.session_state.record_tps_sample(event.tokens_per_sec)
        context.session_state.stats["time_to_first_token"] = round(float(event.time_to_first_token), 2)
        if event.prompt_tokens > 0:
            context.session_state.stats["cache_hit_pct"] = round((event.cached_tokens / event.prompt_tokens) * 100.0, 1)
        else:
            context.session_state.stats["cache_hit_pct"] = 0.0
        stats_snapshot = context.stats_snapshot()
    context.broadcast("SESSION_STATS", stats_snapshot)


def handle_usage_updated(context: HandlerContext, event: UsageEvent) -> None:
    with context.state_lock:
        context.session_state.stats["prompt_tokens"] = event.prompt_tokens
        context.session_state.stats["completion_tokens"] = event.completion_tokens
        context.session_state.stats["cached_tokens"] = event.cached_tokens
        if event.prompt_tokens > 0:
            context.session_state.stats["cache_hit_pct"] = round((event.cached_tokens / event.prompt_tokens) * 100.0, 1)
        else:
            context.session_state.stats["cache_hit_pct"] = 0.0
        stats_snapshot = context.stats_snapshot()
    context.broadcast("SESSION_STATS", stats_snapshot)


def handle_context_updated(context: HandlerContext, event: ContextUpdatedEvent) -> None:
    if getattr(event, "full_chat_restored", False):
        reset_session_visual_state(context)
        replay_payload = context.chat_history.build_replay_payload() or {
            "session_id": context.session_identity()["session_id"],
            "messages": [],
            "total_messages": 0,
        }
        with context.state_lock:
            context.chat_history.clear_transient()
            context.chat_history.set_snapshot(replay_payload)
        context.broadcast("CHAT_HISTORY", replay_payload)
    with context.state_lock:
        context.session_state.stats["context_tokens"] = event.token_count
        context.session_state.stats["context_pct"] = round(float(event.token_pct) * 100.0, 1)
        context.session_state.stats["turn_count"] = event.turn_count
        stats_snapshot = context.stats_snapshot()
    context.broadcast("SESSION_STATS", stats_snapshot)


def handle_compaction_started(context: HandlerContext, event: CompactionStartedEvent) -> None:
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"⚙ Compacting context ({event.original_token_count:,} tokens)...",
            "level": "tool",
            "tool_name": "compact_context",
        },
    )


def handle_compaction_completed(context: HandlerContext, event: CompactionCompletedEvent) -> None:
    with context.state_lock:
        context.session_state.stats["compactions_count"] = (
            int(context.session_state.stats.get("compactions_count", 0)) + 1
        )
        context.session_state.stats["tokens_reclaimed"] = int(
            context.session_state.stats.get("tokens_reclaimed", 0)
        ) + int(event.tokens_reclaimed)
        context.session_state.stats["context_tokens"] = event.new_token_count
        context_limit = int(context.session_state.stats.get("context_limit") or 131072)
        if context_limit > 0:
            context.session_state.stats["context_pct"] = round((event.new_token_count / context_limit) * 100.0, 1)
        stats_snapshot = context.stats_snapshot()
        context.session_state.tool_executions.append(
            {
                "id": f"compact-{context.session_state.stats['compactions_count']}",
                "name": "compact_context",
                "kind": "compaction",
                "status": "success",
                "arguments": json.dumps(
                    {
                        "previous_token_count": event.previous_token_count,
                        "new_token_count": event.new_token_count,
                        "tokens_reclaimed": event.tokens_reclaimed,
                    }
                ),
                "description": f"{event.previous_token_count:,} -> {event.new_token_count:,} tokens",
                "output": event.summary,
                "diff": "",
                "duration_seconds": None,
                "started_at": datetime.now(UTC).isoformat(),
            }
        )
        executions_snapshot = [dict(execution_item) for execution_item in context.session_state.tool_executions]
    context.broadcast("SESSION_STATS", stats_snapshot)
    context.broadcast(
        "TOOL_TIMELINE",
        {
            "executions": executions_snapshot,
            "action": "update",
        },
    )
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": (
                f"✓ Context compacted: {event.previous_token_count:,} → {event.new_token_count:,} "
                f"(-{event.tokens_reclaimed:,} reclaimed)"
            ),
            "level": "success",
            "tool_name": "compact_context",
        },
    )


def handle_compaction_failed(context: HandlerContext, event: CompactionFailedEvent) -> None:
    context.broadcast(
        "THOUGHT_LOG",
        {
            "text": f"⚠ Compaction skipped: {event.reason}",
            "level": "warning",
            "tool_name": "compact_context",
        },
    )


def handle_todo_updated(context: HandlerContext, event: TodoUpdatedEvent | TodoChangedEvent) -> None:
    with context.state_lock:
        context.session_state.stats["todos"] = list(event.todos)
        stats_snapshot = context.stats_snapshot()
    context.broadcast("SESSION_STATS", stats_snapshot)
