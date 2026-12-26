"""Bridge between Dendrophis EventBus and WebSocket clients."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import re
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from dendrophis.events.bus import EventBus, Subscription
from dendrophis.events.types import (
    AppendApprovalEvent,
    AppendProposalEvent,
    AuthFailedEvent,
    CancelStreamingRequest,
    CompactionCompletedEvent,
    CompactionFailedEvent,
    CompactionStartedEvent,
    CompactRequest,
    ConfigChangeRequest,
    ConfigReloadedEvent,
    ContextUpdatedEvent,
    EditApprovalEvent,
    EditProposalEvent,
    ErrorEvent,
    FileCreatedEvent,
    FileModifiedEvent,
    HintEvent,
    McpSyncCompletedEvent,
    MemoryAssociationEvent,
    MemoryRecallRequestEvent,
    MemorySavedEvent,
    MemorySearchRequest,
    MemorySearchResponse,
    MemoryStatsUpdatedEvent,
    MessageSentEvent,
    ModelsUpdatedEvent,
    ModelSwitchedEvent,
    ModelSwitchRequest,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    PrimerLoadedEvent,
    PythonExecApprovalEvent,
    PythonExecProposalEvent,
    ReasoningDeltaEvent,
    ReasoningEffortChangedEvent,
    ReasoningEffortChangeRequest,
    RetryEvent,
    ScoutProgressEvent,
    SendMessageRequest,
    SessionLoadRequest,
    SessionResetEvent,
    SessionResetRequest,
    StatsUpdatedEvent,
    StreamingFinishedEvent,
    StreamingStartedEvent,
    SubagentProgressEvent,
    SubagentTaskFinishedEvent,
    SubagentTaskStartedEvent,
    TemperatureChangedEvent,
    TemperatureChangeRequest,
    TextDeltaEvent,
    TodoChangedEvent,
    TodoUpdatedEvent,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
    ToolCallStartEvent,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
    ToolResultEvent,
    TrackFileRequest,
    UntrackFileRequest,
    UsageEvent,
    WriteApprovalEvent,
    WriteProposalEvent,
)

logger = logging.getLogger(__name__)

# Bound on a single WebSocket send. A blackholed peer (a connection that never RSTs)
# would otherwise leave client.send_text() awaiting forever, so its done callback
# never fires and the client is never retired -> one stuck send task per broadcast
# (unbounded). After this many seconds the send is abandoned and the client dropped.
_SEND_TIMEOUT_S = 10.0
_MAX_TRACKED_FILES = 500
_STREAM_FLUSH_INTERVAL_S = 0.03
_CLIENT_QUEUE_MAX = 512
_STATE_SNAPSHOT_EVENT_TYPES = frozenset(
    {"SUBAGENT_STATE", "FILESYSTEM_CHANGE", "TOOL_TIMELINE", "SESSION_STATS", "CHAT_HISTORY"}
)
_CHAT_TRANSIENT_EVENT_TYPES = frozenset({"THOUGHT_LOG", "APPROVAL", "TOOL_CALL_DELTA", "TOOL_CALL_DONE"})
_USER_TIMESTAMP_PREFIX_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*")

_FILE_TOOL_ACTIONS: dict[str, str] = {
    "read": "accessed",
    "read_file": "accessed",
    "view_file": "accessed",
    "list_dir": "accessed",
    "edit": "modified",
    "edit_function": "modified",
    "replace_function": "modified",
    "patch": "modified",
    "replace_file_content": "modified",
    "multi_replace_file_content": "modified",
    "append": "modified",
    "write": "created",
    "write_file": "created",
    "write_to_file": "created",
}


def llm_settings_snapshot(llm_config: Any) -> dict[str, Any]:
    """Build the webui settings-screen snapshot from an LLMConfig instance."""
    return {
        "model": getattr(llm_config, "model", ""),
        "temperature": getattr(llm_config, "temperature", None),
        "reasoning_effort": getattr(llm_config, "reasoning_effort", None),
        "max_tokens": getattr(llm_config, "max_tokens", None),
        "top_k": getattr(llm_config, "top_k", None),
        "top_p": getattr(llm_config, "top_p", None),
        "min_p": getattr(llm_config, "min_p", None),
        "repetition_penalty": getattr(llm_config, "repetition_penalty", None),
        "presence_penalty": getattr(llm_config, "presence_penalty", None),
        "frequency_penalty": getattr(llm_config, "frequency_penalty", None),
        "context_limit": getattr(llm_config, "context_limit", None),
        "compaction_threshold": getattr(llm_config, "compaction_threshold", None),
        "timeout": getattr(llm_config, "timeout", None),
    }


def _extract_file_path_from_args(raw_arguments: str, fallback_description: str = "") -> str | None:
    """Extract a target file path from JSON tool arguments or fallback string."""
    if raw_arguments:
        stripped_arguments = raw_arguments.strip()
        if stripped_arguments.startswith("{"):
            try:
                parsed_args = json.loads(stripped_arguments)
                if isinstance(parsed_args, dict):
                    for key_name in ("file_path", "path", "target_file", "directory", "dir_path"):
                        candidate = parsed_args.get(key_name)
                        if isinstance(candidate, str) and candidate.strip():
                            return candidate.strip()
            except Exception:
                pass
        elif "\n" not in stripped_arguments and len(stripped_arguments) < 260:
            return stripped_arguments
    if fallback_description and "\n" not in fallback_description and len(fallback_description) < 260:
        return fallback_description.strip()
    return None


def _extract_diff_from_content(raw_content: str) -> str:
    """Extract unified diff string from a JSON tool result if present."""
    if not raw_content:
        return ""
    try:
        parsed_result = json.loads(raw_content)
        if isinstance(parsed_result, dict):
            diff_value = parsed_result.get("diff")
            if isinstance(diff_value, str):
                return diff_value
    except Exception:
        pass
    return ""


class _ClientConnectionState(StrEnum):
    PAUSED = "paused"
    ACTIVE = "active"
    CLOSING = "closing"


class EventBridge:
    """Subscribes to EventBus events and broadcasts formatted JSON to WebSocket clients."""

    def __init__(
        self,
        event_bus: EventBus | None = None,
        history_size: int = 200,
        initial_model: str = "dendrophis-agent",
        context_limit: int = 131072,
    ) -> None:
        self.event_bus = event_bus
        self._state_lock = threading.RLock()
        self._subscriptions: list[Subscription] = []
        self._clients: set[Any] = set()
        self._paused_clients: set[Any] = set()
        self._client_states: dict[Any, _ClientConnectionState] = {}
        self._client_queues: dict[Any, deque[str]] = {}
        self._client_send_tasks: dict[Any, asyncio.Task[Any]] = {}
        self._sse_queues: set[asyncio.Queue[str | None]] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._state_history_entries: dict[str, dict[str, Any]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        # Keep strong refs to in-flight send/close tasks so they aren't GC'd mid-flight.
        self._send_tasks: set[asyncio.Task[Any]] = set()
        self._close_tasks: set[asyncio.Task[Any]] = set()
        self._stream_flush_handle: asyncio.TimerHandle | None = None
        self._stream_flush_scheduled: bool = False
        # request_id -> approval kind (edit/write/append/python_exec/
        # tool_confirmation/multiple_choice) for proposals awaiting a browser
        # answer; consumed by respond_to_approval and cleared on resolution.
        self._pending_approval_kinds: dict[str, str] = {}
        # Optional callable returning the current settings dict for the
        # webui settings screen; pushed on connect and on every change.
        self._settings_provider: Callable[[], dict[str, Any]] | None = None
        # Session attached for the full schema-driven settings screen.
        self._config_session: Any = None
        # Last full chat replay payload built on session load/fork (or lazily on snapshot).
        self._chat_history_snapshot: dict[str, Any] | None = None
        self._mcp_status: dict[str, Any] = {
            "success": None,
            "connected_servers": [],
            "tool_count": 0,
            "error": "",
        }

        # State tracking for visualization graphs & file trees
        self._subagents: dict[str, dict[str, Any]] = {
            "dendrophis-core": {
                "id": "dendrophis-core",
                "name": "Dendrophis Root",
                "kind": "root",
                "status": "active",
                "task": "Coordinator",
                "parent": None,
                "calls": 0,
            }
        }
        self._tracked_files: dict[str, str] = {}
        self._file_details: dict[str, dict[str, Any]] = {}
        self._tool_executions: deque[dict[str, Any]] = deque(maxlen=100)
        self._active_node_calls: dict[str, set[str]] = {}
        self._calibration_task: asyncio.Task[Any] | None = None
        self._stream_sequence: int = 0
        self._active_thought_stream_id: str | None = None
        self._active_thought_parts: list[str] = []
        self._pending_thought_deltas: list[str] = []
        self._active_thought_entry: dict[str, Any] | None = None
        self._active_response_stream_id: str | None = None
        self._active_response_parts: list[str] = []
        self._pending_response_deltas: list[str] = []
        self._active_response_entry: dict[str, Any] | None = None

        self._turn_tps_sum: float = 0.0
        self._turn_tps_samples: int = 0
        self._speed_turn_count: int = 0

        self._session_stats: dict[str, Any] = {
            "model": initial_model,
            "context_limit": context_limit,
            "context_tokens": 0,
            "context_pct": 0.0,
            "turn_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "cache_hit_pct": 0.0,
            "total_cost_usd": 0.0,
            "tokens_per_sec": 0.0,
            "avg_tokens_per_sec": 0.0,
            "tps_history": [],
            "time_to_first_token": 0.0,
            "compactions_count": 0,
            "tokens_reclaimed": 0,
            "total_memories": 0,
            "todos": [],
        }

    def set_settings_provider(self, provider: Callable[[], dict[str, Any]]) -> None:
        """Register the settings snapshot provider used by the settings screen."""
        self._settings_provider = provider

    def set_config_session(self, session: Any) -> None:
        """Attach the session so the full settings screen can read/apply config."""
        self._config_session = session

    def _session_identity(self) -> dict[str, str]:
        """Current session id and saved-file path, read live from the attached session."""
        config_session = self._config_session
        if config_session is None:
            return {"session_id": "", "session_file": ""}
        session_file = getattr(config_session, "_session_file", None)
        return {
            "session_id": str(getattr(config_session, "session_id", "") or ""),
            "session_file": str(session_file) if session_file else "",
        }

    def _stats_snapshot(self) -> dict[str, Any]:
        """SESSION_STATS payload copy, always carrying the live session identity."""
        stats_snapshot = dict(self._session_stats)
        stats_snapshot["tps_history"] = list(self._session_stats.get("tps_history", []))
        stats_snapshot.update(self._session_identity())
        return stats_snapshot

    def _broadcast_settings_schema(self) -> None:
        if self._config_session is None:
            return
        try:
            from dendrophis.web.settings import build_settings_payload

            self.broadcast("SETTINGS_SCHEMA", build_settings_payload(self._config_session))
        except Exception:
            logger.debug("Settings schema broadcast failed", exc_info=True)

    def has_connected_clients(self) -> bool:
        """True when at least one WebSocket or SSE browser client is attached."""
        return bool(self._clients or self._sse_queues)

    def _current_settings(self) -> dict[str, Any] | None:
        if self._settings_provider is None:
            return None
        try:
            return self._settings_provider()
        except Exception:
            logger.debug("Settings provider failed", exc_info=True)
            return None

    def _bind_loop(self, candidate_loop: asyncio.AbstractEventLoop | None) -> None:
        if candidate_loop is None or candidate_loop.is_closed():
            return
        with self._state_lock:
            self._loop = candidate_loop

    def _resolve_target_loop_locked(self) -> asyncio.AbstractEventLoop | None:
        if self._loop is not None:
            if not self._loop.is_closed():
                return self._loop
            self._loop = None
        bus_loop = getattr(self.event_bus, "_loop", None)
        if bus_loop is not None and not bus_loop.is_closed():
            return bus_loop
        return None

    def _resolve_target_loop(self) -> asyncio.AbstractEventLoop | None:
        with self._state_lock:
            return self._resolve_target_loop_locked()

    def attach_event_bus(self, event_bus: EventBus) -> None:
        """Attach to an EventBus instance and register event handlers."""
        self.detach_event_bus()
        self.event_bus = event_bus
        try:
            self._bind_loop(asyncio.get_running_loop())
        except RuntimeError:
            self._bind_loop(getattr(event_bus, "_loop", None))

        handlers: list[tuple[type[Any], Any]] = [
            # Stream & turn lifecycle
            (StreamingStartedEvent, self._handle_stream_start),
            (StreamingFinishedEvent, self._handle_stream_finish),
            (ReasoningDeltaEvent, self._handle_reasoning),
            (TextDeltaEvent, self._handle_text_delta),
            (ErrorEvent, self._handle_error),
            (RetryEvent, self._handle_retry),
            # Tool lifecycle
            (ToolCallStartEvent, self._handle_tool_start),
            (ToolExecutionStartedEvent, self._handle_tool_exec_start),
            (ToolExecutionFinishedEvent, self._handle_tool_exec_finish),
            (ToolResultEvent, self._handle_tool_result),
            # Subagent lifecycle
            (SubagentTaskStartedEvent, self._handle_subagent_started),
            (SubagentProgressEvent, self._handle_subagent_progress),
            (SubagentTaskFinishedEvent, self._handle_subagent_finished),
            # Memory & primer events
            (MemorySavedEvent, self._handle_memory_saved),
            (MemorySearchRequest, self._handle_memory_search_request),
            (MemoryAssociationEvent, self._handle_memory_association),
            (MemorySearchResponse, self._handle_memory_search),
            (MemoryStatsUpdatedEvent, self._handle_memory_stats),
            (PrimerLoadedEvent, self._handle_primer_loaded),
            (ScoutProgressEvent, self._handle_scout_progress),
            (McpSyncCompletedEvent, self._handle_mcp_sync_completed),
            # Filesystem events
            (TrackFileRequest, self._handle_track_file),
            (UntrackFileRequest, self._handle_untrack_file),
            (WriteProposalEvent, self._handle_file_write_proposal),
            (EditProposalEvent, self._handle_file_edit_proposal),
            (FileCreatedEvent, self._handle_file_created),
            (FileModifiedEvent, self._handle_file_modified),
            # Session, stats, context & compaction events
            (SessionResetEvent, self._handle_session_reset),
            (ModelSwitchedEvent, self._handle_model_switched),
            (ModelsUpdatedEvent, self._handle_models_updated),
            (MessageSentEvent, self._handle_message_sent),
            (StatsUpdatedEvent, self._handle_stats_updated),
            (UsageEvent, self._handle_usage_updated),
            (ContextUpdatedEvent, self._handle_context_updated),
            (CompactionStartedEvent, self._handle_compaction_started),
            (CompactionCompletedEvent, self._handle_compaction_completed),
            (CompactionFailedEvent, self._handle_compaction_failed),
            (TodoUpdatedEvent, self._handle_todo_updated),
            (TodoChangedEvent, self._handle_todo_updated),
            # Tool-call streaming (argument deltas + completed calls)
            (ToolCallDeltaEvent, self._handle_tool_call_delta),
            (ToolCallDoneEvent, self._handle_tool_call_done),
            # Hints, config reload, auth failures
            (HintEvent, self._handle_hint),
            (ConfigReloadedEvent, self._handle_config_reloaded),
            (AuthFailedEvent, self._handle_auth_failed),
            # Settings screen live updates
            (TemperatureChangedEvent, self._handle_settings_changed),
            (ReasoningEffortChangedEvent, self._handle_settings_changed),
            # Approval / confirmation lifecycle
            (EditApprovalEvent, self._handle_approval_response),
            (WriteApprovalEvent, self._handle_approval_response),
            (AppendApprovalEvent, self._handle_approval_response),
            (PythonExecApprovalEvent, self._handle_approval_response),
            (AppendProposalEvent, self._handle_file_append_proposal),
            (PythonExecProposalEvent, self._handle_python_exec_proposal),
            (ToolConfirmationRequestEvent, self._handle_tool_confirmation_request),
            (ToolConfirmationResponseEvent, self._handle_tool_confirmation_response),
            (ToolConfirmationCancelledEvent, self._handle_tool_confirmation_cancelled),
            (MultipleChoiceRequestEvent, self._handle_multiple_choice_request),
            (MultipleChoiceResponseEvent, self._handle_multiple_choice_response),
        ]
        self._subscriptions = [event_bus.subscribe(event_cls, handler_fn) for event_cls, handler_fn in handlers]

    def detach_event_bus(self) -> None:
        """Unsubscribe all registered EventBus handlers and cancel active calibration."""
        for subscription in self._subscriptions:
            subscription.unsubscribe()
        self._subscriptions.clear()
        with self._state_lock:
            calibration_task = self._calibration_task
            self._calibration_task = None
        if calibration_task is not None and not calibration_task.done():
            calibration_task.cancel()

    def _build_snapshot_locked(self) -> list[dict[str, Any]]:
        """Build snapshot payload; caller must hold ``self._state_lock``."""
        now_iso = datetime.now(UTC).isoformat()
        initial_states = [
            {
                "type": "SUBAGENT_STATE",
                "payload": {
                    "agents": [dict(agent_info) for agent_info in self._subagents.values()],
                    "action": "snapshot",
                },
                "timestamp": now_iso,
            },
            {
                "type": "FILESYSTEM_CHANGE",
                "payload": {
                    "files": dict(self._tracked_files),
                    "details": dict(self._file_details),
                    "action": "snapshot",
                },
                "timestamp": now_iso,
            },
            {
                "type": "SESSION_STATS",
                "payload": self._stats_snapshot(),
                "timestamp": now_iso,
            },
            {
                "type": "TOOL_TIMELINE",
                "payload": {
                    "executions": [dict(execution_item) for execution_item in self._tool_executions],
                    "action": "snapshot",
                },
                "timestamp": now_iso,
            },
            {
                "type": "MEMORY_RETRIEVAL",
                "payload": {
                    "id": "mem-core-sys",
                    "content": "System Prompt & Core Directives",
                    "relevance": 1.0,
                    "action": "primer",
                    "tags": ["system", "core"],
                },
                "timestamp": now_iso,
            },
            {
                "type": "MEMORY_RETRIEVAL",
                "payload": {
                    "id": "mem-session-state",
                    "content": "Active Session Context",
                    "relevance": 0.85,
                    "action": "retrieved",
                    "tags": ["session", "context"],
                },
                "timestamp": now_iso,
            },
        ]
        current_settings = self._current_settings()
        if current_settings is not None:
            initial_states.append(
                {
                    "type": "SETTINGS",
                    "payload": {"settings": current_settings},
                    "timestamp": now_iso,
                }
            )
        models_payload = self._models_payload()
        if models_payload is not None:
            initial_states.append(
                {
                    "type": "MODELS",
                    "payload": models_payload,
                    "timestamp": now_iso,
                }
            )
        if self._config_session is not None:
            try:
                from dendrophis.web.settings import build_settings_payload

                initial_states.append(
                    {
                        "type": "SETTINGS_SCHEMA",
                        "payload": build_settings_payload(self._config_session),
                        "timestamp": now_iso,
                    }
                )
            except Exception:
                logger.debug("Settings schema snapshot failed", exc_info=True)
        skills_payload = self.get_skills_payload()
        if skills_payload is not None:
            initial_states.append(
                {
                    "type": "SKILLS",
                    "payload": skills_payload,
                    "timestamp": now_iso,
                }
            )
        if self._mcp_status["success"] is not None:
            initial_states.append(
                {
                    "type": "MCP_STATUS",
                    "payload": dict(self._mcp_status),
                    "timestamp": now_iso,
                }
            )
        chat_history_payload = self._chat_history_snapshot
        if chat_history_payload is None and not any(entry.get("type") == "THOUGHT_LOG" for entry in self._history):
            candidate_payload = self._build_chat_history_payload()
            if candidate_payload and candidate_payload.get("messages"):
                chat_history_payload = candidate_payload
        if chat_history_payload is not None:
            initial_states.append(
                {
                    "type": "CHAT_HISTORY",
                    "payload": dict(chat_history_payload),
                    "timestamp": now_iso,
                }
            )
        # Exclude coalesced state-snapshot entries from history tail because
        # initial_states already provides fresh authoritative snapshots.
        # Copy each entry dict so subsequent in-place coalescing in _history
        # cannot mutate a snapshot already handed to a connecting client.
        tail_history = [
            {
                **entry,
                "payload": dict(entry["payload"]) if isinstance(entry.get("payload"), dict) else entry.get("payload"),
            }
            for entry in self._history
            if entry.get("type") not in _STATE_SNAPSHOT_EVENT_TYPES
        ]
        return initial_states + tail_history

    def get_snapshot(self) -> list[dict[str, Any]]:
        """Return initial graph, file, stats, timeline, and memory states plus recent event history."""
        # Dispatch pending deltas to already-connected clients rather than silently
        # clearing them, so polling /api/snapshot never drops live streaming tokens.
        self._flush_pending_stream_deltas(dispatch=True)
        with self._state_lock:
            return self._build_snapshot_locked()

    def register_client(self, websocket: Any, *, defer_drain: bool = False) -> list[dict[str, Any]]:
        """Register a connected WebSocket client and return recent event history.

        When ``defer_drain`` is True, live broadcasts queue behind the initial
        snapshot until the caller invokes ``resume_client(websocket)`` so the
        handshake never races ``_drain_client_queue`` on ``websocket.send_text``.
        """
        with contextlib.suppress(RuntimeError):
            self._bind_loop(asyncio.get_running_loop())
        # Flush buffered stream deltas to existing clients *before* registering the
        # newcomer so existing clients never drop tokens and the newcomer doesn't
        # receive those deltas twice (once in snapshot, once as live deltas).
        self._flush_pending_stream_deltas(dispatch=True)
        with self._state_lock:
            snapshot = self._build_snapshot_locked()
            self._clients.add(websocket)
            self._client_queues.setdefault(websocket, deque())
            if defer_drain:
                self._paused_clients.add(websocket)
                self._client_states[websocket] = _ClientConnectionState.PAUSED
            else:
                self._paused_clients.discard(websocket)
                self._client_states[websocket] = _ClientConnectionState.ACTIVE
        return snapshot

    def resume_client(self, websocket: Any) -> None:
        """Start draining queued live messages for a client after initial snapshot send."""
        should_drain = False
        with self._state_lock:
            if websocket not in self._clients:
                return
            self._paused_clients.discard(websocket)
            self._client_states[websocket] = _ClientConnectionState.ACTIVE
            should_drain = bool(self._client_queues.get(websocket))
        if should_drain:
            self._ensure_client_drainer(websocket)

    def send_to_client(self, websocket: Any, message: str) -> None:
        """Enqueue a message for a single client through its serialized send drainer."""
        overflowed = False
        should_drain = False
        with self._state_lock:
            if websocket not in self._clients:
                return
            client_queue = self._client_queues.get(websocket)
            if client_queue is None:
                client_queue = deque()
                self._client_queues[websocket] = client_queue
            if len(client_queue) >= _CLIENT_QUEUE_MAX:
                overflowed = True
            else:
                client_queue.append(message)
                should_drain = self._client_states.get(websocket) is _ClientConnectionState.ACTIVE
        if overflowed:
            self._drop_client(websocket, close_code=1008, close_reason="Client queue overflow")
            return
        if should_drain:
            self._ensure_client_drainer(websocket)

    # -------------------------------------------------------------------------
    # Inbound browser commands (WS + REST)
    # -------------------------------------------------------------------------

    def submit_chat(self, text: str, images: list[str] | None = None) -> bool:
        """Publish a user chat message to the session through the EventBus.

        Returns False when no event bus is attached or both the text and the
        image attachments are blank. ``images`` carries data-URI strings.
        """
        stripped_text = text.strip()
        cleaned_images = tuple(image_uri for image_uri in (images or ()) if isinstance(image_uri, str) and image_uri)
        if self.event_bus is None or (not stripped_text and not cleaned_images):
            return False
        self.event_bus.publish(SendMessageRequest(text=stripped_text, images=cleaned_images))
        return True

    def run_slash_command(self, command_text: str) -> str | None:
        """Dispatch a slash command to the matching EventBus request.

        Returns an error string for unknown commands, or None on success.
        """
        if self.event_bus is None:
            return "No event bus attached; commands are unavailable."
        parts = command_text.strip().split(maxsplit=1)
        command_name = parts[0].lstrip("/").lower()
        argument = parts[1].strip() if len(parts) > 1 else ""
        if command_name == "hello":
            self.broadcast("THOUGHT_LOG", {"text": "Hello! 👋 I'm Dendrophis, your coding assistant.", "level": "info"})
        elif command_name == "help":
            self.broadcast(
                "THOUGHT_LOG",
                {
                    "text": (
                        "Commands: /hello, /help, /clear, /fresh, /reset, /compact, /interrupt, "
                        "/model <id>, /fork [name], /origin, /export, /theme, /recall [hint], "
                        "/set <text>, or /<skill-name>."
                    ),
                    "level": "info",
                },
            )
        elif command_name == "clear":
            self.event_bus.publish(SessionResetRequest())
            self.clear_screen()
            if self._config_session is not None and hasattr(self._config_session, "inject_primer_files"):
                with contextlib.suppress(Exception):
                    injection_result = self._config_session.inject_primer_files()
                    if injection_result.get("injected"):
                        tracked_count = len(injection_result.get("injected_files", []))
                        self.broadcast(
                            "THOUGHT_LOG",
                            {
                                "text": f"Scout directive re-injected — {tracked_count} file(s) tracked.",
                                "level": "info",
                            },
                        )
        elif command_name == "fresh":
            self.event_bus.publish(SessionResetRequest())
            self.clear_screen()
            self.broadcast("THOUGHT_LOG", {"text": "Started fresh session (no primer injected).", "level": "info"})
        elif command_name == "reset":
            self.event_bus.publish(SessionResetRequest())
        elif command_name == "compact":
            self.event_bus.publish(CompactRequest())
        elif command_name == "interrupt":
            self.event_bus.publish(CancelStreamingRequest())
        elif command_name == "model":
            if not argument:
                return "Usage: /model <model-id>"
            self.event_bus.publish(ModelSwitchRequest(model_id=argument))
        elif command_name == "recall":
            self.event_bus.publish(MemoryRecallRequestEvent(trigger=argument))
        elif command_name == "fork":
            if self._config_session is None or not hasattr(self._config_session, "fork"):
                return "Fork unavailable: no session attached."
            if not self._config_session.context.messages:
                return "Context is empty — write some messages before forking."
            new_session_id = self._config_session.fork(name=argument or None)
            with self._state_lock:
                stats_snapshot = self._stats_snapshot()
            self.broadcast("SESSION_STATS", stats_snapshot)
            self.broadcast(
                "THOUGHT_LOG",
                {
                    "text": f"🍴 Context forked into session {new_session_id[:8]}"
                    + (f" ({argument})" if argument else ""),
                    "level": "success",
                },
            )
        elif command_name == "origin":
            if self._config_session is None or not hasattr(self._config_session, "go_to_origin"):
                return "Origin switch unavailable: no session attached."
            origin_result = self._config_session.go_to_origin()
            if not origin_result:
                return "No origin session for this fork."
            with self._state_lock:
                stats_snapshot = self._stats_snapshot()
            self.broadcast("SESSION_STATS", stats_snapshot)
            self.broadcast(
                "THOUGHT_LOG",
                {"text": f"↩ Switched to origin session {str(self._config_session.session_id)[:8]}", "level": "info"},
            )
        elif command_name == "set":
            if not argument:
                return "Usage: /set <replacement_text>"
            if self._config_session is None:
                return "Override unavailable: no session attached."
            if self._config_session.context.replace_last_assistant(argument):
                self.broadcast("THOUGHT_LOG", {"text": "Last assistant response overridden.", "level": "info"})
            else:
                return "No text-only assistant message to override."
        elif command_name == "export":
            self.broadcast("OPEN_MODAL", {"modal": "export"})
        elif command_name == "theme":
            self.broadcast("OPEN_MODAL", {"modal": "theme"})
        else:
            skill_manager = getattr(self._config_session, "_skill_manager", None)
            if skill_manager is not None and command_name in skill_manager.list_skills():
                skill_instance = skill_manager.get_skill(command_name)
                if skill_instance is not None:
                    self.event_bus.publish(
                        SendMessageRequest(text=f"[Activated skill /{command_name}]\n\n{skill_instance.instructions}")
                    )
                    return None
            return f"Unknown command: /{command_name}"
        return None

    def interrupt(self) -> bool:
        """Cancel the in-flight streaming turn (Escape equivalent)."""
        if self.event_bus is None:
            return False
        self.event_bus.publish(CancelStreamingRequest())
        return True

    def clear_screen(self) -> None:
        """Drop buffered history, pending stream deltas, and tell every client to wipe its view."""
        self._reset_stream_buffers(flush=False)
        with self._state_lock:
            self._history.clear()
            self._state_history_entries.clear()
            self._pending_approval_kinds.clear()
            self._chat_history_snapshot = None
        self.broadcast("SCREEN_CLEAR", {})

    def load_session(self, path: str, fork: bool = False) -> str | None:
        """Ask the session to load (or fork) a session file; error string or None.

        The session re-emits stats/context events after loading, so every
        client's session identity refreshes through the normal SESSION_STATS
        broadcast without a dedicated resume event.
        """
        if self.event_bus is None:
            return "No event bus attached; session loading is unavailable."
        stripped_path = path.strip()
        if not stripped_path:
            return "Session load path is missing."
        self.event_bus.publish(SessionLoadRequest(path=stripped_path, fork=fork))
        return None

    def switch_session(self, path: str) -> bool:
        """Ask the session to load another session file."""
        return self.load_session(path) is None

    async def handle_client_message(self, websocket: Any, raw_message: str) -> None:
        """Route one inbound browser message (JSON command or plain chat text).

        Accepted JSON shapes: {"type": "chat"|"command"|"interrupt"|"clear"|"session_switch", ...}.
        Non-JSON text is treated as a chat message. Errors are sent back to the
        originating client as {"type": "ERROR", ...} packages.
        """
        payload: dict[str, Any] | None = None
        stripped_message = raw_message.strip()
        if stripped_message.startswith("{"):
            try:
                decoded_message = json.loads(stripped_message)
            except json.JSONDecodeError:
                decoded_message = None
            if isinstance(decoded_message, dict):
                payload = decoded_message

        if payload is None:
            # Plain text (and the legacy "ping" string) falls through as chat.
            if stripped_message == "ping":
                self.send_to_client(websocket, "pong")
                return
            if not self.submit_chat(stripped_message):
                self._send_error(websocket, "Chat unavailable: no event bus attached.")
            return

        message_type = str(payload.get("type", ""))
        if message_type == "ping":
            self.send_to_client(websocket, "pong")
        elif message_type == "chat":
            chat_text = str(payload.get("text", ""))
            raw_images = payload.get("images")
            chat_images = raw_images if isinstance(raw_images, list) else None
            if not self.submit_chat(chat_text, images=chat_images):
                self._send_error(websocket, "Chat unavailable or empty message.")
        elif message_type == "command":
            command_text = str(payload.get("text", ""))
            command_error = self.run_slash_command(command_text)
            if command_error:
                self._send_error(websocket, command_error)
        elif message_type == "interrupt":
            if not self.interrupt():
                self._send_error(websocket, "Interrupt unavailable: no event bus attached.")
        elif message_type == "settings":
            settings_key = str(payload.get("key", ""))
            settings_error = self.apply_settings(settings_key, payload.get("value"))
            if settings_error:
                self._send_error(websocket, settings_error)
        elif message_type == "settings_save":
            self._handle_settings_save(payload)
        elif message_type == "settings_calibrate":
            calibrate_error = self.start_calibration(payload)
            if calibrate_error:
                self._send_error(websocket, calibrate_error)
        elif message_type == "settings_switch_config":
            self._handle_settings_switch_config(str(payload.get("path", "")))
        elif message_type == "approval":
            approval_error = self.respond_to_approval(websocket, payload)
            if approval_error:
                self._send_error(websocket, approval_error)
        elif message_type == "clear":
            self.clear_screen()
        elif message_type == "session_switch":
            if not self.switch_session(str(payload.get("path", ""))):
                self._send_error(websocket, "Session switch unavailable or path missing.")
        elif message_type == "session_load":
            load_error = self.load_session(str(payload.get("path", "")), fork=bool(payload.get("fork", False)))
            if load_error:
                self._send_error(websocket, load_error)
        else:
            self._send_error(websocket, f"Unknown message type: {message_type!r}")

    def respond_to_approval(self, websocket: Any, payload: dict[str, Any]) -> str | None:
        """Answer a pending approval from the browser with the matching response event.

        The proposal handlers record each request's kind in
        ``_pending_approval_kinds``; this maps that kind back onto the
        concrete response event the session's tools are waiting for. An
        unknown or already-resolved request_id yields an error string
        (sent to ``websocket`` by the caller, or returned as a JSON error
        by the REST fallback), never a silent drop.
        """
        request_id = str(payload.get("request_id", ""))
        with self._state_lock:
            approval_kind = self._pending_approval_kinds.get(request_id)
        if not request_id or approval_kind is None:
            return f"No pending approval for request {request_id!r}."
        if self.event_bus is None:
            return "Approval unavailable: no event bus attached."
        approved = bool(payload.get("approved", False))
        response_event: Any
        if approval_kind == "tool_confirmation":
            response_event = ToolConfirmationResponseEvent(request_id=request_id, approved=approved)
        elif approval_kind == "edit":
            response_event = EditApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "write":
            response_event = WriteApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "append":
            response_event = AppendApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "python_exec":
            response_event = PythonExecApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "multiple_choice":
            selected_option = payload.get("selected_option")
            response_event = MultipleChoiceResponseEvent(
                request_id=request_id,
                selected_option=str(selected_option) if selected_option is not None else None,
            )
        else:
            return f"Unknown approval kind: {approval_kind!r}"
        with self._state_lock:
            popped_kind = self._pending_approval_kinds.pop(request_id, None)
        if popped_kind is None:
            return f"No pending approval for request {request_id!r}."
        self.event_bus.publish(response_event)
        return None

    def _send_error(self, websocket: Any, message: str) -> None:
        """Send an ERROR package to one client through its serialized drainer."""
        self.send_to_client(
            websocket,
            json.dumps(
                {
                    "type": "ERROR",
                    "payload": {"message": message},
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            ),
        )

    def unregister_client(self, websocket: Any) -> None:
        """Unregister a disconnected WebSocket client."""
        active_task: asyncio.Task[Any] | None = None
        with self._state_lock:
            self._clients.discard(websocket)
            self._paused_clients.discard(websocket)
            self._client_states.pop(websocket, None)
            self._client_queues.pop(websocket, None)
            active_task = self._client_send_tasks.pop(websocket, None)
            if active_task is not None:
                self._send_tasks.discard(active_task)
        if active_task is not None and not active_task.done():
            active_task.cancel()

    def _drop_client(
        self,
        client: Any,
        *,
        close_code: int = 1011,
        close_reason: str = "Connection closed",
    ) -> None:
        """Unregister a client and best-effort close its underlying WebSocket."""
        with self._state_lock:
            if client in self._clients:
                self._client_states[client] = _ClientConnectionState.CLOSING
        self.unregister_client(client)
        self._schedule_client_close(client, close_code=close_code, close_reason=close_reason)

    def _schedule_client_close(self, client: Any, *, close_code: int, close_reason: str) -> None:
        """Schedule closing a dropped WebSocket without blocking or leaking tasks."""
        close_fn = getattr(client, "close", None)
        if not callable(close_fn):
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if running_loop.is_closed():
            return
        close_task = running_loop.create_task(
            self._close_client_socket(client, close_code=close_code, close_reason=close_reason)
        )
        self._close_tasks.add(close_task)
        close_task.add_done_callback(self._close_tasks.discard)

    async def _close_client_socket(self, client: Any, *, close_code: int, close_reason: str) -> None:
        """Best-effort close of a dropped client socket."""
        close_fn = getattr(client, "close", None)
        if not callable(close_fn):
            return
        with contextlib.suppress(Exception):
            close_result = close_fn(code=close_code, reason=close_reason)
            if inspect.isawaitable(close_result):
                await close_result

    def register_sse_client(self) -> tuple[asyncio.Queue[str | None], list[dict[str, Any]]]:
        """Register a Server-Sent Events client queue and return initial snapshot."""
        with contextlib.suppress(RuntimeError):
            self._bind_loop(asyncio.get_running_loop())
        self._flush_pending_stream_deltas(dispatch=True)
        sse_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=256)
        with self._state_lock:
            snapshot = self._build_snapshot_locked()
            self._sse_queues.add(sse_queue)
        return sse_queue, snapshot

    def unregister_sse_client(self, sse_queue: asyncio.Queue[str | None]) -> None:
        """Unregister a disconnected Server-Sent Events client queue."""
        with self._state_lock:
            self._sse_queues.discard(sse_queue)

    def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        """Construct a standardized event package and send to all connected clients."""
        now_iso = datetime.now(UTC).isoformat()
        event_data = {
            "type": event_type,
            "payload": payload,
            "timestamp": now_iso,
        }

        with self._state_lock:
            if event_type in _STATE_SNAPSHOT_EVENT_TYPES:
                # Keep at most one coalesced entry per state event type in _history
                # so reconnect snapshots and history buffers don't accumulate redundant copies.
                existing_state_entry = self._state_history_entries.get(event_type)
                if existing_state_entry is not None and existing_state_entry in self._history:
                    existing_state_entry["payload"] = payload
                    existing_state_entry["timestamp"] = now_iso
                else:
                    self._history.append(event_data)
                    self._state_history_entries[event_type] = event_data
            else:
                # Coalesce streaming THOUGHT_LOG deltas with the same stream_id in history
                stream_identifier = payload.get("stream_id") if event_type == "THOUGHT_LOG" else None
                updated_existing = False
                if stream_identifier and self._history:
                    for history_entry in reversed(self._history):
                        if (
                            history_entry.get("type") == "THOUGHT_LOG"
                            and history_entry.get("payload", {}).get("stream_id") == stream_identifier
                        ):
                            history_entry["payload"] = payload
                            history_entry["timestamp"] = now_iso
                            updated_existing = True
                            break

                if not updated_existing:
                    self._history.append(event_data)
            has_listeners = bool(self._clients or self._sse_queues)

        if not has_listeners:
            return

        message = json.dumps(event_data)
        self._dispatch_message(message)

    def _dispatch_message(self, message: str) -> None:
        """Schedule WebSocket sends and SSE queue puts on the event loop."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is None:
            target_loop = self._resolve_target_loop()
            if target_loop is not None:
                with contextlib.suppress(RuntimeError):
                    target_loop.call_soon_threadsafe(self._dispatch_on_loop, message)
            return

        self._dispatch_on_loop(message)

    def _dispatch_on_loop(self, message: str) -> None:
        """Send serialized event JSON to all active WebSocket and SSE clients on the event loop."""
        overflowed_clients: list[Any] = []
        active_clients: list[Any] = []
        with self._state_lock:
            sse_snapshot = list(self._sse_queues)
            for sse_queue in sse_snapshot:
                try:
                    sse_queue.put_nowait(message)
                except asyncio.QueueFull:
                    self._sse_queues.discard(sse_queue)
                    with contextlib.suppress(asyncio.QueueEmpty):
                        sse_queue.get_nowait()
                    with contextlib.suppress(asyncio.QueueFull):
                        sse_queue.put_nowait(None)

            for client in list(self._clients):
                client_queue = self._client_queues.get(client)
                if client_queue is None:
                    client_queue = deque()
                    self._client_queues[client] = client_queue
                if len(client_queue) >= _CLIENT_QUEUE_MAX:
                    overflowed_clients.append(client)
                    continue
                client_queue.append(message)
                if self._client_states.get(client) is _ClientConnectionState.ACTIVE:
                    active_clients.append(client)

        for overflowed_client in overflowed_clients:
            logger.debug("WebSocket client queue overflowed (%d); closing for resync", _CLIENT_QUEUE_MAX)
            self._drop_client(overflowed_client, close_code=1008, close_reason="Client queue overflow")

        for active_client in active_clients:
            self._ensure_client_drainer(active_client)

    def _ensure_client_drainer(self, client: Any) -> None:
        """Start the per-client queue drainer task if not already running."""
        with self._state_lock:
            if client not in self._clients or self._client_states.get(client) is not _ClientConnectionState.ACTIVE:
                return
            existing_task = self._client_send_tasks.get(client)
            if existing_task is not None and not existing_task.done():
                return
            try:
                drainer_task = asyncio.create_task(self._drain_client_queue(client))
            except Exception:
                should_drop = True
            else:
                should_drop = False
                self._client_send_tasks[client] = drainer_task
                self._send_tasks.add(drainer_task)
                drainer_task.add_done_callback(
                    lambda done_task, target_client=client: self._on_send_done(target_client, done_task)
                )
        if should_drop:
            self._drop_client(client, close_code=1011, close_reason="Failed to schedule send")

    async def _drain_client_queue(self, client: Any) -> None:
        """Drain queued messages for a single client in order with bounded per-send timeout."""
        while True:
            with self._state_lock:
                if client not in self._clients or self._client_states.get(client) is not _ClientConnectionState.ACTIVE:
                    return
                client_queue = self._client_queues.get(client)
                if not client_queue:
                    return
                next_message = client_queue.popleft()
            await asyncio.wait_for(client.send_text(next_message), timeout=_SEND_TIMEOUT_S)

    def _on_send_done(self, client: Any, task: asyncio.Task[Any]) -> None:
        """Done callback for a per-client queue drainer."""
        with self._state_lock:
            self._send_tasks.discard(task)
            if self._client_send_tasks.get(client) is task:
                self._client_send_tasks.pop(client, None)
        if task.cancelled():
            return
        send_exception = task.exception()
        if send_exception is not None:
            logger.debug("WebSocket send failed, dropping client: %s", send_exception)
            self._drop_client(client, close_code=1011, close_reason="Send timeout or failure")

    def _cancel_timer_handle(self, flush_handle: asyncio.TimerHandle | None) -> None:
        """Cancel a TimerHandle safely from either its owning loop or another thread."""
        if flush_handle is None:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        target_loop = self._resolve_target_loop()
        if running_loop is not None and (target_loop is None or running_loop is target_loop):
            flush_handle.cancel()
        elif target_loop is not None:
            with contextlib.suppress(RuntimeError):
                target_loop.call_soon_threadsafe(flush_handle.cancel)

    def _schedule_stream_flush(self) -> None:
        """Coalesce high-frequency token deltas into ~30ms incremental flushes."""
        flush_now = False
        with self._state_lock:
            if self._stream_flush_handle is not None or self._stream_flush_scheduled:
                return
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            if running_loop is not None and not running_loop.is_closed():
                self._stream_flush_scheduled = True
                self._stream_flush_handle = running_loop.call_later(
                    _STREAM_FLUSH_INTERVAL_S,
                    self._flush_pending_stream_deltas,
                )
                return

            target_loop = self._resolve_target_loop_locked()
            if target_loop is not None:
                try:
                    self._stream_flush_scheduled = True
                    target_loop.call_soon_threadsafe(self._schedule_stream_flush_on_loop, target_loop)
                    return
                except RuntimeError:
                    self._stream_flush_scheduled = False

            flush_now = True

        if flush_now:
            self._flush_pending_stream_deltas()

    def _schedule_stream_flush_on_loop(self, target_loop: asyncio.AbstractEventLoop) -> None:
        with self._state_lock:
            if (
                target_loop.is_closed()
                or self._stream_flush_handle is not None
                or not self._stream_flush_scheduled
                or (not self._pending_thought_deltas and not self._pending_response_deltas)
            ):
                self._stream_flush_scheduled = False
                return
            self._stream_flush_handle = target_loop.call_later(
                _STREAM_FLUSH_INTERVAL_S,
                self._flush_pending_stream_deltas,
            )

    def _flush_pending_stream_deltas(self, *, dispatch: bool = True) -> None:
        """Flush buffered reasoning/response deltas once to history and connected clients."""
        wire_messages: list[str] = []
        now_iso = datetime.now(UTC).isoformat()

        with self._state_lock:
            flush_handle = self._stream_flush_handle
            self._stream_flush_handle = None
            self._stream_flush_scheduled = False
            has_listeners = bool(self._clients or self._sse_queues)
            for stream_kind in ("thought", "assistant"):
                if stream_kind == "thought":
                    stream_id = self._active_thought_stream_id
                    all_parts = self._active_thought_parts
                    pending_deltas = self._pending_thought_deltas
                    history_entry = self._active_thought_entry
                else:
                    stream_id = self._active_response_stream_id
                    all_parts = self._active_response_parts
                    pending_deltas = self._pending_response_deltas
                    history_entry = self._active_response_entry

                if not stream_id or not pending_deltas:
                    continue

                delta_chunk = "".join(pending_deltas)
                pending_deltas.clear()
                full_text = "".join(all_parts)
                if len(all_parts) > 1:
                    all_parts[:] = [full_text]

                if history_entry is None or history_entry not in self._history:
                    history_entry = {
                        "type": "THOUGHT_LOG",
                        "payload": {
                            "text": full_text,
                            "delta": delta_chunk,
                            "stream_id": stream_id,
                            "level": stream_kind,
                        },
                        "timestamp": now_iso,
                    }
                    self._history.append(history_entry)
                    if stream_kind == "thought":
                        self._active_thought_entry = history_entry
                    else:
                        self._active_response_entry = history_entry
                else:
                    history_entry["payload"] = {
                        "text": full_text,
                        "delta": delta_chunk,
                        "stream_id": stream_id,
                        "level": stream_kind,
                    }
                    history_entry["timestamp"] = now_iso

                if dispatch and has_listeners:
                    # Send only the incremental delta over the wire (O(1) per flush, not O(N^2)).
                    wire_messages.append(
                        json.dumps(
                            {
                                "type": "THOUGHT_LOG",
                                "payload": {
                                    "delta": delta_chunk,
                                    "stream_id": stream_id,
                                    "level": stream_kind,
                                },
                                "timestamp": now_iso,
                            }
                        )
                    )

        self._cancel_timer_handle(flush_handle)
        for serialized_message in wire_messages:
            self._dispatch_message(serialized_message)

    def _reset_stream_buffers(self, *, flush: bool = True) -> None:
        """Reset active thought/response accumulators at turn or clear boundaries."""
        flush_handle: asyncio.TimerHandle | None = None
        if flush:
            self._flush_pending_stream_deltas(dispatch=True)
        with self._state_lock:
            if not flush:
                flush_handle = self._stream_flush_handle
                self._stream_flush_handle = None
                self._stream_flush_scheduled = False
            self._active_thought_stream_id = None
            self._active_thought_parts.clear()
            self._pending_thought_deltas.clear()
            self._active_thought_entry = None
            self._active_response_stream_id = None
            self._active_response_parts.clear()
            self._pending_response_deltas.clear()
            self._active_response_entry = None
        if flush_handle is not None:
            self._cancel_timer_handle(flush_handle)

    def _record_file_activity(
        self,
        file_path: str,
        action: str,
        diff_text: str = "",
        tool_name: str = "",
    ) -> None:
        """Record file activity in tracked files and broadcast the incremental file detail."""
        if not file_path:
            return
        with self._state_lock:
            # Prune tracked paths whose files vanished from disk (rm'd temp
            # files and the like) so the tracker never shows ghosts.
            for stale_path in [tracked_path for tracked_path in self._tracked_files if not Path(tracked_path).exists()]:
                self._tracked_files.pop(stale_path, None)
                self._file_details.pop(stale_path, None)
            if file_path not in self._tracked_files and len(self._tracked_files) >= _MAX_TRACKED_FILES:
                oldest_file = next(iter(self._tracked_files))
                self._tracked_files.pop(oldest_file, None)
                self._file_details.pop(oldest_file, None)
            self._tracked_files[file_path] = action
            existing_detail = self._file_details.get(file_path, {})
            touch_count = int(existing_detail.get("touch_count", 0)) + 1
            updated_diff = diff_text or existing_detail.get("diff", "")
            detail_record = {
                "path": file_path,
                "action": action,
                "touch_count": touch_count,
                "tool_name": tool_name or existing_detail.get("tool_name", ""),
                "diff": updated_diff[:8000] if updated_diff else "",
                "updated_at": datetime.now(UTC).isoformat(),
            }
            self._file_details[file_path] = detail_record
            detail_copy = dict(detail_record)
        self.broadcast(
            "FILESYSTEM_CHANGE",
            {
                "path": file_path,
                "action": action,
                "detail": detail_copy,
            },
        )

    # -------------------------------------------------------------------------
    # Event Handlers
    # -------------------------------------------------------------------------

    def _finalize_turn_tps_locked(self) -> dict[str, Any] | None:
        """Roll accumulated turn TPS samples into the running average; caller holds _state_lock."""
        if self._turn_tps_samples <= 0:
            return None
        turn_mean = self._turn_tps_sum / self._turn_tps_samples
        if self._speed_turn_count == 0:
            updated_avg = turn_mean
        else:
            updated_avg = (
                self._speed_turn_count * float(self._session_stats.get("avg_tokens_per_sec", 0.0)) + turn_mean
            ) / (self._speed_turn_count + 1)
        self._session_stats["avg_tokens_per_sec"] = round(updated_avg, 1)
        self._speed_turn_count += 1
        self._turn_tps_sum = 0.0
        self._turn_tps_samples = 0
        return self._stats_snapshot()

    def _handle_stream_start(self, event: StreamingStartedEvent) -> None:
        self._reset_stream_buffers()
        prompt_preview = event.user_message[:120]
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🚀 Turn started: {prompt_preview}",
                "level": "info",
                "phase": "turn_start",
            },
        )
        self.broadcast(
            "MEMORY_RETRIEVAL",
            {
                "id": f"prompt-ctx-{len(self._history)}",
                "content": f"Turn Context: '{event.user_message[:80]}'",
                "relevance": 0.9,
                "action": "retrieved",
                "tags": ["turn-prompt"],
            },
        )
        self._update_agent_status("dendrophis-core", "thinking", task=event.user_message[:80])
        with self._state_lock:
            self._finalize_turn_tps_locked()
            self._session_stats["tps_history"] = []
            self._turn_tps_sum = 0.0
            self._turn_tps_samples = 0
            stats_snapshot = self._stats_snapshot()
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _handle_stream_finish(self, event: StreamingFinishedEvent) -> None:
        self._reset_stream_buffers()
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": "✅ Turn completed.",
                "level": "success",
                "phase": "turn_complete",
            },
        )
        cancelled_entries: list[dict[str, Any]] = []
        with self._state_lock:
            speed_stats_snapshot = self._finalize_turn_tps_locked()
            self._active_node_calls.clear()
            for node_id, node_data in self._subagents.items():
                if node_id != "dendrophis-core" and node_data.get("status") in ("executing", "thinking"):
                    node_data["status"] = "idle"
                    node_data["task"] = "Completed"
            for execution_entry in self._tool_executions:
                if execution_entry.get("status") == "running":
                    execution_entry["status"] = "cancelled"
                    cancelled_entries.append(dict(execution_entry))
        if speed_stats_snapshot is not None:
            self.broadcast("SESSION_STATS", speed_stats_snapshot)
        for cancelled_entry in cancelled_entries:
            self.broadcast(
                "TOOL_TIMELINE",
                {
                    "execution": cancelled_entry,
                    "action": "upsert",
                },
            )
        self._update_agent_status("dendrophis-core", "idle", task="Waiting for input")

    def _handle_reasoning(self, event: ReasoningDeltaEvent) -> None:
        if not event.delta:
            return
        with self._state_lock:
            closing_response = self._active_response_stream_id is not None
        if closing_response:
            self._flush_pending_stream_deltas(dispatch=True)
            with self._state_lock:
                self._active_response_stream_id = None
                self._active_response_parts.clear()
                self._pending_response_deltas.clear()
                self._active_response_entry = None
        with self._state_lock:
            if self._active_thought_stream_id is None:
                self._stream_sequence += 1
                self._active_thought_stream_id = f"thought-{self._stream_sequence}"
                self._active_thought_parts.clear()
                self._pending_thought_deltas.clear()
                self._active_thought_entry = None
            self._active_thought_parts.append(event.delta)
            self._pending_thought_deltas.append(event.delta)
        self._schedule_stream_flush()

    def _handle_text_delta(self, event: TextDeltaEvent) -> None:
        if not event.delta:
            return
        with self._state_lock:
            closing_thought = self._active_thought_stream_id is not None
        if closing_thought:
            self._flush_pending_stream_deltas(dispatch=True)
            with self._state_lock:
                self._active_thought_stream_id = None
                self._active_thought_parts.clear()
                self._pending_thought_deltas.clear()
                self._active_thought_entry = None
        with self._state_lock:
            if self._active_response_stream_id is None:
                self._stream_sequence += 1
                self._active_response_stream_id = f"response-{self._stream_sequence}"
                self._active_response_parts.clear()
                self._pending_response_deltas.clear()
                self._active_response_entry = None
            self._active_response_parts.append(event.delta)
            self._pending_response_deltas.append(event.delta)
        self._schedule_stream_flush()

    def _handle_error(self, event: ErrorEvent) -> None:
        self._reset_stream_buffers()
        failed_entries: list[dict[str, Any]] = []
        with self._state_lock:
            speed_stats_snapshot = self._finalize_turn_tps_locked()
            self._active_node_calls.clear()
            for execution_entry in self._tool_executions:
                if execution_entry.get("status") == "running":
                    execution_entry["status"] = "error"
                    failed_entries.append(dict(execution_entry))
            for node_id, node_data in self._subagents.items():
                if node_id != "dendrophis-core" and node_data.get("status") in ("executing", "thinking"):
                    node_data["status"] = "error"
                    node_data["task"] = "Interrupted by error"
            if "dendrophis-core" in self._subagents:
                self._subagents["dendrophis-core"]["status"] = "idle"
                self._subagents["dendrophis-core"]["task"] = "Waiting for input"
            agents_snapshot = [dict(agent_info) for agent_info in self._subagents.values()]
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"⚠ Error: {event.message}",
                "level": "error",
            },
        )
        if speed_stats_snapshot is not None:
            self.broadcast("SESSION_STATS", speed_stats_snapshot)
        self.broadcast(
            "SUBAGENT_STATE",
            {
                "agents": agents_snapshot,
                "active_agent": "dendrophis-core",
                "action": "update",
            },
        )
        for failed_entry in failed_entries:
            self.broadcast(
                "TOOL_TIMELINE",
                {
                    "execution": failed_entry,
                    "action": "upsert",
                },
            )

    def _handle_retry(self, event: RetryEvent) -> None:
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🔄 Retry #{event.attempt} in {event.delay:.1f}s: {event.message}",
                "level": "warning",
            },
        )

    def _handle_tool_start(self, event: ToolCallStartEvent) -> None:
        self._reset_stream_buffers()
        agent_id = f"subagent-{event.name}"
        short_call_id = (event.id or "unknown")[:8]
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🛠️ Tool call [{event.name}] ({short_call_id})",
                "level": "tool",
                "tool_name": event.name,
                "tool_call_id": event.id,
                "index": event.index,
            },
        )
        with self._state_lock:
            if event.id:
                self._active_node_calls.setdefault(agent_id, set()).add(event.id)
            existing_node = self._subagents.get(agent_id, {})
            call_count = int(existing_node.get("calls", 0)) + 1
            self._subagents[agent_id] = {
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
            self._tool_executions.append(execution_record)
            agents_snapshot = [dict(agent_info) for agent_info in self._subagents.values()]
            execution_snapshot = dict(execution_record)
        self.broadcast(
            "SUBAGENT_STATE",
            {
                "agents": agents_snapshot,
                "active_agent": agent_id,
                "action": "update",
            },
        )
        self.broadcast(
            "TOOL_TIMELINE",
            {
                "execution": execution_snapshot,
                "action": "upsert",
            },
        )

    def _handle_tool_exec_start(self, event: ToolExecutionStartedEvent) -> None:
        tool_name = getattr(event, "tool_name", "tool")
        raw_arguments = getattr(event, "arguments", "") or ""
        description_text = getattr(event, "description", "") or ""
        tool_call_id = getattr(event, "tool_call_id", "") or ""
        agent_id = f"subagent-{tool_name}"
        extracted_path = _extract_file_path_from_args(raw_arguments, description_text)
        task_label = (
            f"{tool_name}: {extracted_path}" if extracted_path else (description_text or f"Running {tool_name}")
        )

        # Match exact tool_call_id first so parallel same-name calls never cross-wire.
        with self._state_lock:
            matched_execution = None
            if tool_call_id:
                for execution_entry in reversed(self._tool_executions):
                    if execution_entry["id"] == tool_call_id:
                        matched_execution = execution_entry
                        break
            if matched_execution is None:
                for execution_entry in reversed(self._tool_executions):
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
                    "id": tool_call_id or f"exec-{len(self._tool_executions) + 1}",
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
                self._tool_executions.append(matched_execution)

            self._active_node_calls.setdefault(agent_id, set()).add(matched_execution["id"])
            if agent_id in self._subagents:
                self._subagents[agent_id]["status"] = "executing"
                self._subagents[agent_id]["task"] = task_label[:80]
            execution_snapshot = dict(matched_execution)

        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"⚡ Executing {task_label[:100]}",
                "level": "tool",
                "tool_name": tool_name,
                "tool_call_id": matched_execution["id"],
            },
        )
        self.broadcast(
            "TOOL_TIMELINE",
            {
                "execution": execution_snapshot,
                "action": "upsert",
            },
        )

    def _handle_tool_exec_finish(self, event: ToolExecutionFinishedEvent) -> None:
        tool_name = getattr(event, "tool_name", "tool")
        agent_id = f"subagent-{tool_name}"

        with self._state_lock:
            # Two-pass match: exact tool_call_id first, fallback to name+running only if unmatched.
            updated_execution = None
            if event.tool_call_id:
                for execution_entry in reversed(self._tool_executions):
                    if execution_entry["id"] == event.tool_call_id:
                        updated_execution = execution_entry
                        break
            if updated_execution is None:
                for execution_entry in reversed(self._tool_executions):
                    if execution_entry["name"] == tool_name and execution_entry["status"] == "running":
                        updated_execution = execution_entry
                        break

            active_call_ids = self._active_node_calls.get(agent_id)
            if active_call_ids is not None:
                completed_call_id = updated_execution["id"] if updated_execution is not None else event.tool_call_id
                if completed_call_id:
                    active_call_ids.discard(completed_call_id)
                if not active_call_ids:
                    self._active_node_calls.pop(agent_id, None)
            if agent_id in self._subagents and not self._active_node_calls.get(agent_id):
                self._subagents[agent_id]["status"] = "idle"

            execution_snapshot = None
            if updated_execution is not None:
                updated_execution["status"] = "success" if event.success else "error"
                updated_execution["duration_seconds"] = round(float(event.duration_seconds or 0.0), 3)
                if event.error_message:
                    updated_execution["error"] = event.error_message
                execution_snapshot = dict(updated_execution)
            agents_snapshot = [dict(agent_info) for agent_info in self._subagents.values()]

        self.broadcast(
            "SUBAGENT_STATE",
            {
                "agents": agents_snapshot,
                "active_agent": "dendrophis-core",
                "action": "update",
            },
        )
        if execution_snapshot is not None:
            self.broadcast(
                "TOOL_TIMELINE",
                {
                    "execution": execution_snapshot,
                    "action": "upsert",
                },
            )

    def _handle_tool_result(self, event: ToolResultEvent) -> None:
        level = "success" if event.consecutive_failures == 0 else "error"
        status_icon = "✓" if level == "success" else "❌"
        description_suffix = f" ({event.description})" if event.description else ""
        extracted_diff = _extract_diff_from_content(event.content)

        # Two-pass match: exact tool_call_id first, fallback to name+empty-output only if unmatched.
        with self._state_lock:
            matched_entry = None
            if event.tool_call_id:
                for execution_entry in reversed(self._tool_executions):
                    if execution_entry["id"] == event.tool_call_id:
                        matched_entry = execution_entry
                        break
            if matched_entry is None:
                for execution_entry in reversed(self._tool_executions):
                    if execution_entry["name"] == event.name and not execution_entry.get("output"):
                        matched_entry = execution_entry
                        break

            if matched_entry is None:
                matched_entry = {
                    "id": event.tool_call_id or f"res-{len(self._tool_executions) + 1}",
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
                self._tool_executions.append(matched_entry)

            if event.arguments and not matched_entry.get("arguments"):
                matched_entry["arguments"] = event.arguments
            if matched_entry["status"] == "running" or level == "error":
                matched_entry["status"] = level
            matched_entry["output"] = (event.content or "")[:8000]
            if extracted_diff:
                matched_entry["diff"] = extracted_diff[:8000]
            execution_snapshot = dict(matched_entry)
            tool_node_id = f"subagent-{event.name}"
            active_call_ids = self._active_node_calls.get(tool_node_id)
            if active_call_ids is not None:
                completed_call_id = matched_entry.get("id") or event.tool_call_id
                if completed_call_id:
                    active_call_ids.discard(completed_call_id)
                if not active_call_ids:
                    self._active_node_calls.pop(tool_node_id, None)
            if tool_node_id in self._subagents and not self._active_node_calls.get(tool_node_id):
                self._subagents[tool_node_id]["status"] = "idle"
                self._subagents[tool_node_id]["task"] = (
                    "Completed" if matched_entry["status"] == "success" else "Failed"
                )
                subagent_snapshot = {
                    "agents": [dict(agent_info) for agent_info in self._subagents.values()],
                    "active_agent": "dendrophis-core",
                    "action": "update",
                }
            else:
                subagent_snapshot = None

        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"{status_icon} Tool [{event.name}]{description_suffix} completed.",
                "level": level,
                "tool_name": event.name,
                "tool_call_id": event.tool_call_id,
            },
        )
        self.broadcast(
            "TOOL_TIMELINE",
            {
                "execution": execution_snapshot,
                "action": "upsert",
            },
        )
        if subagent_snapshot is not None:
            self.broadcast("SUBAGENT_STATE", subagent_snapshot)

        # File system tracking for all Dendrophis and legacy file tools
        if event.name in _FILE_TOOL_ACTIONS:
            file_action = _FILE_TOOL_ACTIONS[event.name]
            target_path = _extract_file_path_from_args(event.arguments, event.description) or "workspace"
            self._record_file_activity(
                file_path=target_path,
                action=file_action,
                diff_text=extracted_diff,
                tool_name=event.name,
            )

    def _handle_subagent_started(self, event: SubagentTaskStartedEvent) -> None:
        self._reset_stream_buffers()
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
        with self._state_lock:
            self._active_node_calls.setdefault(node_id, set()).add(event.task_id)
            existing_node = self._subagents.get(node_id, {})
            call_count = int(existing_node.get("calls", 0)) + 1
            self._subagents[node_id] = {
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
            self._tool_executions.append(subagent_execution)
            agents_snapshot = [dict(agent_info) for agent_info in self._subagents.values()]
            execution_snapshot = dict(subagent_execution)
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🤖 Subagent [{event.agent_name}] started: {task_summary}",
                "level": "subagent",
                "agent_name": event.agent_name,
            },
        )
        self.broadcast(
            "SUBAGENT_STATE",
            {
                "agents": agents_snapshot,
                "active_agent": node_id,
                "action": "update",
            },
        )
        self.broadcast(
            "TOOL_TIMELINE",
            {
                "execution": execution_snapshot,
                "action": "upsert",
            },
        )

    def _handle_subagent_progress(self, event: SubagentProgressEvent) -> None:
        node_id = f"agent-{event.agent_name}"
        with self._state_lock:
            if node_id in self._subagents:
                self._subagents[node_id]["task"] = event.log_line[:80]
                self._subagents[node_id]["status"] = "thinking"
            agents_snapshot = [dict(agent_info) for agent_info in self._subagents.values()]
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"↳ [{event.agent_name}] {event.log_line}",
                "level": "subagent",
                "agent_name": event.agent_name,
            },
        )
        self.broadcast(
            "SUBAGENT_STATE",
            {
                "agents": agents_snapshot,
                "active_agent": node_id,
                "action": "update",
            },
        )

    def _handle_subagent_finished(self, event: SubagentTaskFinishedEvent) -> None:
        node_id = f"agent-{event.agent_name}"
        with self._state_lock:
            active_call_ids = self._active_node_calls.get(node_id)
            if active_call_ids is not None:
                active_call_ids.discard(event.task_id)
                if not active_call_ids:
                    self._active_node_calls.pop(node_id, None)
            if node_id in self._subagents and not self._active_node_calls.get(node_id):
                self._subagents[node_id]["status"] = "idle" if event.success else "error"
                self._subagents[node_id]["task"] = (
                    "Completed" if event.success else (event.error_message or "Failed")[:80]
                )

            execution_snapshot = None
            for execution_entry in reversed(self._tool_executions):
                if execution_entry["id"] == event.task_id:
                    execution_entry["status"] = "success" if event.success else "error"
                    execution_entry["output"] = (
                        json.dumps(event.result, indent=2, default=str)[:8000]
                        if event.result
                        else (event.error_message or "")
                    )
                    execution_snapshot = dict(execution_entry)
                    break
            agents_snapshot = [dict(agent_info) for agent_info in self._subagents.values()]

        status_icon = "✓" if event.success else "❌"
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"{status_icon} Subagent [{event.agent_name}] finished.",
                "level": "success" if event.success else "error",
                "agent_name": event.agent_name,
            },
        )
        self.broadcast(
            "SUBAGENT_STATE",
            {
                "agents": agents_snapshot,
                "active_agent": "dendrophis-core",
                "action": "update",
            },
        )
        if execution_snapshot is not None:
            self.broadcast(
                "TOOL_TIMELINE",
                {
                    "execution": execution_snapshot,
                    "action": "upsert",
                },
            )

    def _handle_memory_saved(self, event: MemorySavedEvent) -> None:
        self.broadcast(
            "MEMORY_RETRIEVAL",
            {
                "id": event.memory_id,
                "content": event.content[:16000],
                "relevance": 1.0,
                "action": "saved",
                "tags": event.tags,
            },
        )
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🧠 Memory saved [{', '.join(event.tags)}]: '{event.content[:80]}...'",
                "level": "info",
            },
        )

    def _handle_memory_association(self, event: MemoryAssociationEvent) -> None:
        self.broadcast(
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
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"💡 Memory association ({event.confidence}): {event.memory_summary}",
                "level": "info",
            },
        )

    def _handle_memory_search_request(self, event: MemorySearchRequest) -> None:
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"\U0001f50d Searching memories: '{event.query[:60]}' (limit {event.limit})",
                "level": "info",
            },
        )

    def _handle_memory_search(self, event: MemorySearchResponse) -> None:
        for search_result in event.results[:8]:
            result_tags = search_result.get("tags") if isinstance(search_result, dict) else []
            self.broadcast(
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

    def _handle_memory_stats(self, event: MemoryStatsUpdatedEvent) -> None:
        with self._state_lock:
            self._session_stats["total_memories"] = event.total_memories
            stats_snapshot = self._stats_snapshot()
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _handle_primer_loaded(self, event: PrimerLoadedEvent) -> None:
        project_name = event.project_name or "Project Primer"
        self.broadcast(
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
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"📚 Project primer loaded: {project_name} ({event.file_count} files)",
                "level": "info",
                "source": "primer",
            },
        )

    def _handle_scout_progress(self, event: ScoutProgressEvent) -> None:
        # Scout activity lives in the sidebar primer panel only; feed it as a
        # primer MEMORY_RETRIEVAL so the panel's value line tracks scouting.
        self.broadcast(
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

    def _handle_mcp_sync_completed(self, event: McpSyncCompletedEvent) -> None:
        self._mcp_status = {
            "success": bool(event.success),
            "connected_servers": list(event.connected_servers),
            "tool_count": int(event.tool_count),
            "error": event.error or "",
        }
        self.broadcast("MCP_STATUS", dict(self._mcp_status))
        if event.success:
            log_level = "info"
            log_text = (
                f"\U0001f50c MCP sync complete: {len(event.connected_servers)} server(s) connected, "
                f"{event.tool_count} tool(s) registered"
            )
        else:
            log_level = "error"
            log_text = f"\U0001f50c MCP sync failed: {event.error or 'unknown error'}"
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": log_text,
                "level": log_level,
            },
        )

    def _handle_track_file(self, event: TrackFileRequest) -> None:
        self._record_file_activity(event.path, "tracked")

    def _handle_untrack_file(self, event: UntrackFileRequest) -> None:
        with self._state_lock:
            self._tracked_files.pop(event.path, None)
            self._file_details.pop(event.path, None)
            files_snapshot = dict(self._tracked_files)
            details_snapshot = dict(self._file_details)
        self.broadcast(
            "FILESYSTEM_CHANGE",
            {
                "path": event.path,
                "action": "untracked",
                "files": files_snapshot,
                "details": details_snapshot,
            },
        )

    def _handle_file_write_proposal(self, event: WriteProposalEvent) -> None:
        self._record_file_activity(event.file_path, "proposal", tool_name="write")
        with self._state_lock:
            self._pending_approval_kinds[event.request_id] = "write"
        self.broadcast(
            "APPROVAL",
            {
                "kind": "write",
                "phase": "proposal",
                "request_id": event.request_id,
                "file_path": event.file_path,
                "content": event.content[:4000],
            },
        )

    def _handle_file_edit_proposal(self, event: EditProposalEvent) -> None:
        self._record_file_activity(event.file_path, "proposal", diff_text=event.diff, tool_name="edit")
        with self._state_lock:
            self._pending_approval_kinds[event.request_id] = "edit"
        self.broadcast(
            "APPROVAL",
            {
                "kind": "edit",
                "phase": "proposal",
                "request_id": event.request_id,
                "file_path": event.file_path,
                "diff": event.diff[:4000],
            },
        )

    def _handle_file_append_proposal(self, event: AppendProposalEvent) -> None:
        self._record_file_activity(event.file_path, "proposal", tool_name="append")
        with self._state_lock:
            self._pending_approval_kinds[event.request_id] = "append"
        self.broadcast(
            "APPROVAL",
            {
                "kind": "append",
                "phase": "proposal",
                "request_id": event.request_id,
                "file_path": event.file_path,
                "content": event.content[:4000],
            },
        )

    def _handle_python_exec_proposal(self, event: PythonExecProposalEvent) -> None:
        with self._state_lock:
            self._pending_approval_kinds[event.request_id] = "python_exec"
        self.broadcast(
            "APPROVAL",
            {
                "kind": "python_exec",
                "phase": "proposal",
                "request_id": event.request_id,
                "code": event.code[:4000],
            },
        )

    def _handle_approval_response(self, event: Any) -> None:
        """Bridge Edit/Write/Append/PythonExec approval responses onto the APPROVAL wire type."""
        with self._state_lock:
            self._pending_approval_kinds.pop(event.request_id, None)
        kind_by_event_type = {
            "EditApprovalEvent": "edit",
            "WriteApprovalEvent": "write",
            "AppendApprovalEvent": "append",
            "PythonExecApprovalEvent": "python_exec",
        }
        self.broadcast(
            "APPROVAL",
            {
                "kind": kind_by_event_type.get(type(event).__name__, "unknown"),
                "phase": "approved" if event.approved else "rejected",
                "request_id": event.request_id,
            },
        )

    def _handle_tool_confirmation_request(self, event: ToolConfirmationRequestEvent) -> None:
        with self._state_lock:
            self._pending_approval_kinds[event.request_id] = "tool_confirmation"
        self.broadcast(
            "APPROVAL",
            {
                "kind": "tool_confirmation",
                "phase": "request",
                "request_id": event.request_id,
                "tool_name": event.tool_name,
                "arguments": event.arguments[:4000],
                "reason": event.reason,
            },
        )

    def _handle_tool_confirmation_response(self, event: ToolConfirmationResponseEvent) -> None:
        with self._state_lock:
            self._pending_approval_kinds.pop(event.request_id, None)
        self.broadcast(
            "APPROVAL",
            {
                "kind": "tool_confirmation",
                "phase": "approved" if event.approved else "rejected",
                "request_id": event.request_id,
            },
        )

    def _handle_tool_confirmation_cancelled(self, event: ToolConfirmationCancelledEvent) -> None:
        with self._state_lock:
            self._pending_approval_kinds.pop(event.request_id, None)
        self.broadcast(
            "APPROVAL",
            {
                "kind": "tool_confirmation",
                "phase": "cancelled",
                "request_id": event.request_id,
                "reason": event.reason,
            },
        )

    def _handle_multiple_choice_request(self, event: MultipleChoiceRequestEvent) -> None:
        with self._state_lock:
            self._pending_approval_kinds[event.request_id] = "multiple_choice"
        self.broadcast(
            "APPROVAL",
            {
                "kind": "multiple_choice",
                "phase": "request",
                "request_id": event.request_id,
                "question": event.question,
                "options": list(event.options),
            },
        )

    def _handle_multiple_choice_response(self, event: MultipleChoiceResponseEvent) -> None:
        with self._state_lock:
            self._pending_approval_kinds.pop(event.request_id, None)
        self.broadcast(
            "APPROVAL",
            {
                "kind": "multiple_choice",
                "phase": "answered",
                "request_id": event.request_id,
                "selected_option": event.selected_option,
            },
        )

    def _handle_tool_call_delta(self, event: ToolCallDeltaEvent) -> None:
        if not event.arguments_delta:
            return
        self.broadcast("TOOL_CALL_DELTA", {"index": event.index, "delta": event.arguments_delta})

    def _handle_tool_call_done(self, event: ToolCallDoneEvent) -> None:
        tool_call = event.tool_call
        self.broadcast(
            "TOOL_CALL_DONE",
            {
                "index": tool_call.index,
                "id": tool_call.id,
                "name": tool_call.name,
                "arguments": tool_call.arguments,
            },
        )

    def _handle_hint(self, event: HintEvent) -> None:
        self.broadcast("HINT", {"text": event.text, "icon": event.icon})

    def _handle_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        self.broadcast("CONFIG_RELOADED", {"external": event.external})
        self._handle_settings_changed(None)
        self._broadcast_settings_schema()

    def _handle_settings_changed(self, event: Any) -> None:
        """Re-broadcast the settings snapshot after any settings change."""
        current_settings = self._current_settings()
        if current_settings is not None:
            self.broadcast("SETTINGS", {"settings": current_settings})

    def broadcast_settings_schema(self) -> None:
        """Broadcast the current settings schema snapshot to all connected clients."""
        self._broadcast_settings_schema()

    def switch_config_file(self, path: str) -> str | None:
        """Switch the active config file and broadcast the refreshed schema."""
        if self._config_session is None:
            return "No session attached"
        if not path:
            return "Missing config path"
        try:
            self._config_session.switch_config(path)
        except Exception as switch_error:
            return f"Config switch failed: {switch_error}"
        self._broadcast_settings_schema()
        return None

    def _handle_settings_save(self, payload: dict[str, Any]) -> None:
        """Apply a full settings-screen save and re-broadcast the schema."""
        error = self.save_settings(payload)
        self.broadcast("SETTINGS_SAVE_RESULT", {"error": error} if error else {"error": None})
        if not error:
            self._broadcast_settings_schema()

    def _handle_settings_switch_config(self, path: str) -> None:
        """Switch the active config file from the settings screen header."""
        if self._config_session is None or not path:
            return
        error = self.switch_config_file(path)
        if error:
            self.broadcast("SETTINGS_SAVE_RESULT", {"error": error})

    def get_skills_payload(self) -> dict[str, Any] | None:
        """Build the list of available skills for sidebar and autocomplete."""
        skill_manager = getattr(self._config_session, "_skill_manager", None)
        if skill_manager is None:
            return None
        skills_list: list[dict[str, str]] = []
        for skill_name in skill_manager.list_skills():
            skill_instance = skill_manager.get_skill(skill_name)
            if skill_instance is None:
                continue
            first_line = (skill_instance.description or "").splitlines()[0] if skill_instance.description else ""
            skills_list.append({"name": skill_name, "description": first_line})
        return {"skills": skills_list}

    def get_memories_payload(self, query: str = "", limit: int = 50) -> dict[str, Any]:
        """List or search memories from the attached session's MemoryStore."""
        memory_store = getattr(self._config_session, "memory_store", None) or getattr(
            self._config_session, "_memory_store", None
        )
        if memory_store is None:
            return {"memories": [], "available": False}
        cleaned_query = query.strip()
        try:
            if cleaned_query:
                if hasattr(memory_store, "list_memories"):
                    from dendrophis.memory.search import MemorySearcher

                    search_results = MemorySearcher(memory_store).search(query=cleaned_query, limit=limit)
                    memories = [
                        {
                            "id": str(getattr(result_item.memory, "id", "") or ""),
                            "content": str(getattr(result_item.memory, "content", "")),
                            "summary": str(getattr(result_item.memory, "summary", "") or ""),
                            "tags": list(getattr(result_item.memory, "tags", []) or []),
                            "source": str(getattr(result_item.memory, "source", "") or ""),
                            "project_id": str(getattr(result_item.memory, "project_id", "") or ""),
                            "session_id": str(getattr(result_item.memory, "session_id", "") or ""),
                            "created_at": str(getattr(result_item.memory, "created_at", "") or ""),
                            "updated_at": str(getattr(result_item.memory, "updated_at", "") or ""),
                            "score": float(getattr(result_item, "score", 0.0) or 0.0),
                        }
                        for result_item in search_results
                    ]
                else:
                    rows = memory_store.search(cleaned_query, limit=limit)
                    memories = [
                        {
                            "id": str(getattr(row, "memory_id", "") or getattr(row, "id", "")),
                            "content": str(getattr(row, "content", "")),
                            "summary": str(getattr(row, "summary", "") or ""),
                            "tags": list(getattr(row, "tags", []) or []),
                            "source": str(getattr(row, "source", "") or ""),
                            "project_id": str(getattr(row, "project_id", "") or ""),
                            "session_id": str(getattr(row, "session_id", "") or ""),
                            "created_at": str(getattr(row, "created_at", "") or ""),
                            "updated_at": str(getattr(row, "updated_at", "") or ""),
                            "score": float(getattr(row, "score", 0.0) or 0.0),
                        }
                        for row in rows
                    ]
            else:
                if hasattr(memory_store, "list_memories"):
                    rows = memory_store.list_memories(limit=limit, include_embeddings=False)
                elif hasattr(memory_store, "list_recent"):
                    rows = memory_store.list_recent(limit=limit)
                else:
                    rows = []
                memories = [
                    {
                        "id": str(getattr(row, "id", "") or getattr(row, "memory_id", "")),
                        "content": str(getattr(row, "content", "")),
                        "summary": str(getattr(row, "summary", "") or ""),
                        "tags": list(getattr(row, "tags", []) or []),
                        "source": str(getattr(row, "source", "") or ""),
                        "project_id": str(getattr(row, "project_id", "") or ""),
                        "session_id": str(getattr(row, "session_id", "") or ""),
                        "created_at": str(getattr(row, "created_at", "") or ""),
                        "updated_at": str(getattr(row, "updated_at", "") or ""),
                    }
                    for row in rows
                ]
            return {"memories": memories, "available": True}
        except Exception as memory_error:
            logger.debug("Memory query failed: %s", memory_error)
            return {"memories": [], "available": False, "error": str(memory_error)}

    def get_memory_by_id(self, memory_id: str) -> dict[str, Any] | None:
        """Return a single full memory record (without embedding blob) or None."""
        memory_store = getattr(self._config_session, "memory_store", None) or getattr(
            self._config_session, "_memory_store", None
        )
        if memory_store is None or not memory_id:
            return None
        try:
            if hasattr(memory_store, "get_memory"):
                entry = memory_store.get_memory(memory_id)
                if entry is None:
                    return None
                if hasattr(entry, "to_dict"):
                    record = entry.to_dict()
                    record.pop("embedding_blob", None)
                    return record
                return {
                    "id": str(getattr(entry, "id", "") or memory_id),
                    "content": str(getattr(entry, "content", "")),
                    "summary": str(getattr(entry, "summary", "") or ""),
                    "tags": list(getattr(entry, "tags", []) or []),
                    "source": str(getattr(entry, "source", "") or ""),
                    "project_id": str(getattr(entry, "project_id", "") or ""),
                    "session_id": str(getattr(entry, "session_id", "") or ""),
                    "created_at": str(getattr(entry, "created_at", "") or ""),
                    "updated_at": str(getattr(entry, "updated_at", "") or ""),
                }
        except Exception as lookup_error:
            logger.debug("Memory lookup failed for %s: %s", memory_id, lookup_error)
        return None

    def delete_memory(self, memory_id: str) -> str | None:
        """Delete a memory by ID; returns error string or None on success."""
        memory_store = getattr(self._config_session, "memory_store", None) or getattr(
            self._config_session, "_memory_store", None
        )
        if memory_store is None:
            return "Memory store unavailable."
        if not memory_id:
            return "Missing memory id."
        deleted = memory_store.delete_memory(memory_id)
        if not deleted:
            return f"Memory not found: {memory_id}"
        return None

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        tags: list[str] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Update a memory's content and/or tags; returns (record, error_message)."""
        memory_store = getattr(self._config_session, "memory_store", None) or getattr(
            self._config_session, "_memory_store", None
        )
        if memory_store is None:
            return None, "Memory store unavailable."
        if not memory_id:
            return None, "Missing memory id."
        update_fields: dict[str, Any] = {}
        if content is not None:
            cleaned_content = content.strip()
            if not cleaned_content:
                return None, "Memory content cannot be empty."
            update_fields["content"] = cleaned_content
        if tags is not None:
            normalized_tags: list[str] = []
            seen_tags: set[str] = set()
            for raw_tag in tags:
                cleaned_tag = str(raw_tag).strip()
                if cleaned_tag and cleaned_tag not in seen_tags:
                    seen_tags.add(cleaned_tag)
                    normalized_tags.append(cleaned_tag)
            update_fields["tags"] = normalized_tags
        if not update_fields:
            return None, "No fields to update."
        try:
            updated_entry = memory_store.update_memory(memory_id, **update_fields)
        except ValueError as validation_error:
            return None, str(validation_error)
        except Exception as update_error:
            logger.debug("Memory update failed for %s: %s", memory_id, update_error)
            return None, f"Update failed: {update_error}"
        if updated_entry is None:
            return None, f"Memory not found: {memory_id}"
        if hasattr(updated_entry, "to_dict"):
            record = updated_entry.to_dict()
            record.pop("embedding_blob", None)
            return record, None
        return {
            "id": str(getattr(updated_entry, "id", "") or memory_id),
            "content": str(getattr(updated_entry, "content", "")),
            "summary": str(getattr(updated_entry, "summary", "") or ""),
            "tags": list(getattr(updated_entry, "tags", []) or []),
            "source": str(getattr(updated_entry, "source", "") or ""),
            "project_id": str(getattr(updated_entry, "project_id", "") or ""),
            "session_id": str(getattr(updated_entry, "session_id", "") or ""),
            "created_at": str(getattr(updated_entry, "created_at", "") or ""),
            "updated_at": str(getattr(updated_entry, "updated_at", "") or ""),
        }, None

    def get_primer_payload(self) -> dict[str, Any]:
        """Return tracked primer files and metadata from the attached session."""
        if self._config_session is None:
            return {"available": False, "files": [], "project_name": ""}
        primer_manager = getattr(self._config_session, "_primer", None)
        tracked_files: list[str] = []
        if primer_manager is not None and hasattr(primer_manager, "get_tracked_files"):
            with contextlib.suppress(Exception):
                tracked_files = list(primer_manager.get_tracked_files())
        elif hasattr(self._config_session, "_tracked_files"):
            with contextlib.suppress(Exception):
                tracked_files = list(self._config_session._tracked_files)
        return {
            "available": True,
            "project_name": str(getattr(primer_manager, "project_name", "") or Path.cwd().name),
            "files": tracked_files,
        }

    def track_primer_file(self, file_path: str) -> str | None:
        if self._config_session is None or not hasattr(self._config_session, "track_file"):
            return "Primer unavailable."
        cleaned_path = file_path.strip()
        if not cleaned_path:
            return "Missing file path."
        if not self._config_session.track_file(cleaned_path):
            return f"Could not track file: {cleaned_path}"
        return None

    def untrack_primer_file(self, file_path: str) -> str | None:
        if self._config_session is None or not hasattr(self._config_session, "untrack_file"):
            return "Primer unavailable."
        cleaned_path = file_path.strip()
        if not cleaned_path:
            return "Missing file path."
        if not self._config_session.untrack_file(cleaned_path):
            return f"Could not untrack file: {cleaned_path}"
        return None

    def export_session_markdown(self) -> tuple[str, str]:
        """Render the current session conversation as Markdown and return (filename, content)."""
        session_id = str(getattr(self._config_session, "session_id", "") or "session")[:8]
        filename = f"dendrophis-{session_id}.md"
        context_obj = getattr(self._config_session, "context", None)
        messages = getattr(context_obj, "messages", []) if context_obj is not None else []
        lines: list[str] = [f"# Dendrophis Session `{session_id}`", ""]
        for message_entry in messages:
            if not isinstance(message_entry, dict):
                continue
            role = str(message_entry.get("role", "unknown")).capitalize()
            content = message_entry.get("content", "")
            if isinstance(content, list):
                text_parts = [
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                body = "\n".join(text_parts)
            else:
                body = str(content or "")
            if not body.strip():
                continue
            lines.append(f"## {role}")
            lines.append("")
            lines.append(body)
            lines.append("")
        return filename, "\n".join(lines)

    def get_debug_log(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return recent buffered events for the Debug Log modal."""
        with self._state_lock:
            return list(self._history)[-limit:]

    def start_calibration(self, payload: dict[str, Any]) -> str | None:
        """Kick off background model calibration for the settings screen.

        Returns an error string when calibration cannot start; the result
        itself arrives asynchronously as SETTINGS_CALIBRATION_DONE.
        """
        if self._config_session is None:
            return "No session attached"
        model_id = str(payload.get("model_id") or "").strip()
        if not model_id:
            return "Please specify a model name to calibrate."
        llm_config = getattr(self._config_session.config, "llm", None)
        base_url = str(payload.get("base_url") or "").strip() or getattr(llm_config, "base_url", "")
        api_key = str(payload.get("api_key") or "").strip() or getattr(llm_config, "api_key", "")
        try:
            target_loop = asyncio.get_running_loop()
        except RuntimeError:
            target_loop = self._resolve_target_loop()
        if target_loop is None or target_loop.is_closed():
            return "Calibration unavailable: no event loop."
        with self._state_lock:
            if self._calibration_task is not None and not self._calibration_task.done():
                return "Calibration already in progress."
            calibration_task = target_loop.create_task(self._run_calibration(model_id, base_url, api_key))
            self._calibration_task = calibration_task
        return None

    async def _run_calibration(self, model_id: str, base_url: str, api_key: str) -> None:
        """Run calibration in the background and push the populated form back to clients."""
        from dendrophis.llm.calibration import (
            calibrate_model,
            diff_calibration_changes,
            format_calibration_changes,
            format_calibration_summary,
        )

        try:
            capabilities = await calibrate_model(model_id=model_id, base_url=base_url, api_key=api_key, force=True)
            summary_text = format_calibration_summary(capabilities)
            saved_llm = self._config_session.config_loader._raw.get("llm") or {}
            changes_text = format_calibration_changes(diff_calibration_changes(capabilities, saved_llm))
            from dendrophis.web.settings import apply_calibration_to_payload, build_settings_payload

            refreshed_payload = build_settings_payload(self._config_session)
            apply_calibration_to_payload(refreshed_payload, capabilities)
            self.broadcast("SETTINGS_SCHEMA", refreshed_payload)
            if changes_text:
                message = f"Calibrated {model_id} — changes vs saved config: {changes_text}. Review and Save."
            else:
                message = f"Calibrated {model_id} — config already matches ({summary_text})."
            self.broadcast("SETTINGS_CALIBRATION_DONE", {"model": model_id, "message": message})
        except asyncio.CancelledError:
            raise
        except Exception as calibration_error:
            logger.debug("Calibration failed", exc_info=True)
            self.broadcast("SETTINGS_CALIBRATION_DONE", {"model": model_id, "error": str(calibration_error)})
        finally:
            current_task = asyncio.current_task()
            with self._state_lock:
                if self._calibration_task is current_task:
                    self._calibration_task = None

    def save_settings(self, payload: dict[str, Any]) -> str | None:
        """Apply a settings save synchronously; returns an error string or None."""
        if self._config_session is None:
            return "No session attached"
        from dendrophis.web.settings import apply_settings_changes

        try:
            return apply_settings_changes(self._config_session, payload)
        except Exception as save_exception:
            logger.debug("Settings save failed", exc_info=True)
            return f"Save failed: {save_exception}"

    def apply_settings(self, key: str, value: Any) -> str | None:
        """Apply one settings-screen change; returns an error string or None.

        temperature and reasoning_effort go through their dedicated request
        events (which persist and emit change notifications); everything else
        uses the generic ConfigChangeRequest setter.
        """
        if self.event_bus is None:
            return "No event bus attached; settings are unavailable."
        if key == "temperature":
            try:
                parsed_value = float(value)
            except (TypeError, ValueError):
                return f"Invalid temperature: {value!r}"
            self.event_bus.publish(TemperatureChangeRequest(temperature=parsed_value))
        elif key == "reasoning_effort":
            normalized = str(value).strip().lower() if value is not None else ""
            if normalized == "default":
                normalized = None
            self.event_bus.publish(ReasoningEffortChangeRequest(reasoning_effort=normalized or None))
        elif key in ("max_tokens", "top_k", "context_limit"):
            try:
                parsed_value = int(value)
            except (TypeError, ValueError):
                return f"Invalid {key}: {value!r}"
            self.event_bus.publish(ConfigChangeRequest(key=key, value=parsed_value))
        else:
            return f"Unknown setting: {key!r}"
        return None

    def _handle_auth_failed(self, event: AuthFailedEvent) -> None:
        self.broadcast("AUTH_FAILED", {"url": event.url})
        self.broadcast(
            "THOUGHT_LOG",
            {"text": f"🔑 Authentication failed for {event.url} — check your API key.", "level": "error"},
        )

    def _handle_file_created(self, event: FileCreatedEvent) -> None:
        self._record_file_activity(event.file_path, "created", tool_name="write")

    def _handle_file_modified(self, event: FileModifiedEvent) -> None:
        self._record_file_activity(event.file_path, "modified", diff_text=event.diff, tool_name="edit")

    def _handle_model_switched(self, event: ModelSwitchedEvent) -> None:
        with self._state_lock:
            self._session_stats["model"] = event.model_id
            if event.context_window:
                self._session_stats["context_limit"] = event.context_window
                context_tokens = int(self._session_stats.get("context_tokens", 0) or 0)
                self._session_stats["context_pct"] = round((context_tokens / event.context_window) * 100.0, 1)
            stats_snapshot = self._stats_snapshot()
        self.broadcast("SESSION_STATS", stats_snapshot)
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🔄 Model switched to {event.model_id} (Context: {event.context_window:,} tokens)",
                "level": "info",
            },
        )

    def _models_payload(self) -> dict[str, Any] | None:
        """Build the MODELS event payload (catalog + active model + favorites) or None."""
        if self._config_session is None:
            return None
        try:
            models_snapshot = [
                {
                    "id": model_info.id,
                    "context_window": model_info.context_window,
                    "cost_per_1m": model_info.cost_per_1m,
                    "supports_tools": model_info.supports_tools,
                    "is_text_generation": model_info.is_text_generation,
                }
                for model_info in (getattr(self._config_session, "models", None) or [])
            ]
            if not models_snapshot:
                return None
            return {
                "models": models_snapshot,
                "active_model": self._session_stats.get("model", "") or self._config_session.config.llm.model,
                "favorites": list(self._config_session.config.llm.favorite_models),
            }
        except Exception:
            logger.debug("Models payload build failed", exc_info=True)
            return None

    def toggle_favorite(self, model_id: str) -> tuple[bool, list[str]] | None:
        """Toggle a model id as favorite and rebroadcast MODELS; returns (new_state, favorites)."""
        if self._config_session is None:
            return None
        is_favorite = self._config_session.toggle_favorite_model(model_id)
        models_payload = self._models_payload()
        if models_payload is not None:
            self.broadcast("MODELS", models_payload)
        return is_favorite, list(self._config_session.config.llm.favorite_models)

    def _handle_models_updated(self, event: ModelsUpdatedEvent) -> None:
        self.broadcast(
            "MODELS",
            {
                "models": list(event.models),
                "active_model": event.active_model,
                "favorites": list(event.favorites),
            },
        )

    def _handle_message_sent(self, event: MessageSentEvent) -> None:
        message_content = getattr(event, "message_text", "") or getattr(event, "message", "")
        # Context user messages carry a "[YYYY-MM-DD HH:MM TZ]" prefix from
        # make_user_message; strip it so the echo matches the client's
        # optimistic render and its duplicate-message dedup fires.
        message_content = re.sub(r"^\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*", "", message_content)
        # No truncation here: the client dedups its optimistic bubble by exact
        # text match, so a shortened echo would render a second, clipped bubble.
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"💬 User: {message_content}",
                "level": "user",
            },
        )

    def _reset_session_visual_state(self) -> None:
        """Clear session-scoped transient graphs, timelines, files, and stats."""
        self._reset_stream_buffers()
        with self._state_lock:
            self._pending_approval_kinds.clear()
            self._tracked_files.clear()
            self._file_details.clear()
            self._tool_executions.clear()
            self._active_node_calls.clear()
            self._subagents = {
                "dendrophis-core": {
                    "id": "dendrophis-core",
                    "name": "Dendrophis Root",
                    "kind": "root",
                    "status": "active",
                    "task": "Coordinator",
                    "parent": None,
                    "calls": 0,
                }
            }
            self._session_stats["prompt_tokens"] = 0
            self._session_stats["completion_tokens"] = 0
            self._session_stats["cached_tokens"] = 0
            self._session_stats["cache_hit_pct"] = 0.0
            self._session_stats["total_cost_usd"] = 0.0
            self._session_stats["tokens_per_sec"] = 0.0
            self._session_stats["avg_tokens_per_sec"] = 0.0
            self._session_stats["tps_history"] = []
            self._turn_tps_sum = 0.0
            self._turn_tps_samples = 0
            self._speed_turn_count = 0
            self._session_stats["time_to_first_token"] = 0.0
            self._session_stats["context_tokens"] = 0
            self._session_stats["context_pct"] = 0.0
            self._session_stats["turn_count"] = 0
            self._session_stats["compactions_count"] = 0
            self._session_stats["tokens_reclaimed"] = 0
            self._session_stats["todos"] = []
            stats_snapshot = self._stats_snapshot()
            subagent_snapshot = {
                "agents": [dict(agent_info) for agent_info in self._subagents.values()],
                "active_agent": "dendrophis-core",
                "action": "init",
            }
        self.broadcast("SUBAGENT_STATE", subagent_snapshot)
        self.broadcast("FILESYSTEM_CHANGE", {"files": {}, "details": {}, "action": "init"})
        self.broadcast("TOOL_TIMELINE", {"executions": [], "action": "init"})
        self.broadcast("SESSION_STATS", stats_snapshot)

    @staticmethod
    def _extract_message_text(raw_content: Any) -> str:
        """Extract displayable text from a message content string or block list."""
        if isinstance(raw_content, list):
            return " ".join(
                str(part.get("text", "")) for part in raw_content if isinstance(part, dict) and part.get("text")
            )
        return str(raw_content or "")

    @staticmethod
    def _is_tool_error_content(raw_text: str) -> bool:
        """Detect whether a persisted tool result represents an error."""
        stripped_text = raw_text.strip()
        if not stripped_text:
            return False
        if stripped_text.startswith(("Error:", "❌")):
            return True
        if stripped_text.startswith("{"):
            try:
                parsed_body = json.loads(stripped_text)
                if isinstance(parsed_body, dict) and parsed_body.get("error"):
                    return True
            except Exception:
                return False
        return False

    def _build_chat_history_payload(self) -> dict[str, Any] | None:
        """Build a normalized CHAT_HISTORY replay payload from the attached session context."""
        config_session = self._config_session
        context = getattr(config_session, "context", None) if config_session is not None else None
        if context is None:
            return None
        replay_source = getattr(context, "transcript", None) or getattr(context, "messages", None) or []
        raw_scrollback = getattr(getattr(getattr(config_session, "config", None), "ui", None), "scrollback_limit", 200)
        try:
            scrollback_limit = max(20, min(int(raw_scrollback or 200), 500))
        except (TypeError, ValueError):
            scrollback_limit = 200

        pending_tool_calls: dict[str, dict[str, str]] = {}
        normalized_messages: list[dict[str, Any]] = []
        for message_index, message in enumerate(replay_source):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "")
            raw_text = self._extract_message_text(message.get("content"))
            cleaned_text = raw_text
            if role == "system":
                if message_index == 0 or not cleaned_text.strip():
                    continue
                normalized_messages.append({"role": "system", "content": cleaned_text})
            elif role == "user":
                cleaned_text = _USER_TIMESTAMP_PREFIX_RE.sub("", raw_text)
                if cleaned_text.strip():
                    normalized_messages.append({"role": "user", "content": cleaned_text})
            elif role == "assistant":
                reasoning_text = str(message.get("reasoning_content") or "")
                tool_calls_payload: list[dict[str, str]] = []
                for tool_call in message.get("tool_calls") or []:
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = str(tool_call.get("id") or "")
                    function_dict = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
                    tool_name = str(function_dict.get("name") or "tool")
                    tool_arguments = str(function_dict.get("arguments") or "")
                    if call_id:
                        pending_tool_calls[call_id] = {"name": tool_name, "arguments": tool_arguments}
                    tool_calls_payload.append({"id": call_id, "name": tool_name, "arguments": tool_arguments[:4000]})
                if reasoning_text or cleaned_text or tool_calls_payload:
                    normalized_messages.append(
                        {
                            "role": "assistant",
                            "reasoning": reasoning_text,
                            "content": cleaned_text,
                            "tool_calls": tool_calls_payload,
                        }
                    )
            elif role == "tool":
                call_id = str(message.get("tool_call_id") or "")
                matched_call = pending_tool_calls.pop(call_id, None) if call_id else None
                tool_name = matched_call["name"] if matched_call is not None else str(message.get("name") or "tool")
                tool_arguments = matched_call["arguments"] if matched_call is not None else ""
                normalized_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "tool_name": tool_name,
                        "arguments": tool_arguments[:4000],
                        "is_error": self._is_tool_error_content(raw_text),
                    }
                )

        windowed_messages = normalized_messages[-scrollback_limit:]
        return {
            "session_id": self._session_identity()["session_id"],
            "messages": windowed_messages,
            "total_messages": len(normalized_messages),
            "cwd": str(Path.cwd()),
        }

    def _clear_chat_history_locked(self) -> None:
        """Remove prior session's transient chat/approval entries from history under _state_lock."""
        kept_entries = [entry for entry in self._history if entry.get("type") not in _CHAT_TRANSIENT_EVENT_TYPES]
        self._history = deque(kept_entries, maxlen=self._history.maxlen)
        self._state_history_entries = {
            event_type: entry
            for event_type, entry in self._state_history_entries.items()
            if event_type in _STATE_SNAPSHOT_EVENT_TYPES and entry in self._history
        }
        self._chat_history_snapshot = None
        self._state_history_entries.pop("CHAT_HISTORY", None)

    def _handle_session_reset(self, event: SessionResetEvent) -> None:
        self._reset_session_visual_state()
        with self._state_lock:
            self._chat_history_snapshot = None
            self._state_history_entries.pop("CHAT_HISTORY", None)

    def _handle_stats_updated(self, event: StatsUpdatedEvent) -> None:
        with self._state_lock:
            self._session_stats["prompt_tokens"] = event.prompt_tokens
            self._session_stats["completion_tokens"] = event.completion_tokens
            self._session_stats["cached_tokens"] = event.cached_tokens
            self._session_stats["total_cost_usd"] = round(float(event.total_cost_usd), 4)
            self._session_stats["tokens_per_sec"] = round(float(event.tokens_per_sec), 1)
            if event.tokens_per_sec > 0:
                rounded_tps = round(float(event.tokens_per_sec), 1)
                tps_history = list(self._session_stats.get("tps_history", []))
                tps_history.append(rounded_tps)
                self._session_stats["tps_history"] = tps_history[-30:]
                self._turn_tps_sum += float(event.tokens_per_sec)
                self._turn_tps_samples += 1
            self._session_stats["time_to_first_token"] = round(float(event.time_to_first_token), 2)
            if event.prompt_tokens > 0:
                self._session_stats["cache_hit_pct"] = round((event.cached_tokens / event.prompt_tokens) * 100.0, 1)
            else:
                self._session_stats["cache_hit_pct"] = 0.0
            stats_snapshot = self._stats_snapshot()
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _handle_usage_updated(self, event: UsageEvent) -> None:
        with self._state_lock:
            self._session_stats["prompt_tokens"] = event.prompt_tokens
            self._session_stats["completion_tokens"] = event.completion_tokens
            self._session_stats["cached_tokens"] = event.cached_tokens
            if event.prompt_tokens > 0:
                self._session_stats["cache_hit_pct"] = round((event.cached_tokens / event.prompt_tokens) * 100.0, 1)
            else:
                self._session_stats["cache_hit_pct"] = 0.0
            stats_snapshot = self._stats_snapshot()
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _handle_context_updated(self, event: ContextUpdatedEvent) -> None:
        if getattr(event, "full_chat_restored", False):
            self._reset_session_visual_state()
            replay_payload = self._build_chat_history_payload() or {
                "session_id": self._session_identity()["session_id"],
                "messages": [],
                "total_messages": 0,
            }
            with self._state_lock:
                self._clear_chat_history_locked()
                self._chat_history_snapshot = replay_payload
            self.broadcast("CHAT_HISTORY", replay_payload)
        with self._state_lock:
            self._session_stats["context_tokens"] = event.token_count
            self._session_stats["context_pct"] = round(float(event.token_pct) * 100.0, 1)
            self._session_stats["turn_count"] = event.turn_count
            stats_snapshot = self._stats_snapshot()
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _handle_compaction_started(self, event: CompactionStartedEvent) -> None:
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"⚙ Compacting context ({event.original_token_count:,} tokens)...",
                "level": "tool",
                "tool_name": "compact_context",
            },
        )

    def _handle_compaction_completed(self, event: CompactionCompletedEvent) -> None:
        with self._state_lock:
            self._session_stats["compactions_count"] = int(self._session_stats.get("compactions_count", 0)) + 1
            self._session_stats["tokens_reclaimed"] = int(self._session_stats.get("tokens_reclaimed", 0)) + int(
                event.tokens_reclaimed
            )
            self._session_stats["context_tokens"] = event.new_token_count
            context_limit = int(self._session_stats.get("context_limit") or 131072)
            if context_limit > 0:
                self._session_stats["context_pct"] = round((event.new_token_count / context_limit) * 100.0, 1)
            stats_snapshot = self._stats_snapshot()
            self._tool_executions.append(
                {
                    "id": f"compact-{self._session_stats['compactions_count']}",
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
            executions_snapshot = [dict(execution_item) for execution_item in self._tool_executions]
        self.broadcast("SESSION_STATS", stats_snapshot)
        self.broadcast(
            "TOOL_TIMELINE",
            {
                "executions": executions_snapshot,
                "action": "update",
            },
        )
        self.broadcast(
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

    def _handle_compaction_failed(self, event: CompactionFailedEvent) -> None:
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"⚠ Compaction skipped: {event.reason}",
                "level": "warning",
                "tool_name": "compact_context",
            },
        )

    def _handle_todo_updated(self, event: TodoUpdatedEvent | TodoChangedEvent) -> None:
        with self._state_lock:
            self._session_stats["todos"] = list(event.todos)
            stats_snapshot = self._stats_snapshot()
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _update_agent_status(self, agent_id: str, status: str, task: str = "") -> None:
        with self._state_lock:
            if agent_id not in self._subagents:
                return
            self._subagents[agent_id]["status"] = status
            if task:
                self._subagents[agent_id]["task"] = task
            agents_snapshot = [dict(agent_info) for agent_info in self._subagents.values()]
        self.broadcast(
            "SUBAGENT_STATE",
            {
                "agents": agents_snapshot,
                "active_agent": agent_id,
                "action": "update",
            },
        )
