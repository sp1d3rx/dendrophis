"""Bridge between Dendrophis EventBus and WebSocket clients."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
from collections import deque
from datetime import UTC, datetime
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
    MemorySavedEvent,
    MemorySearchRequest,
    MemorySearchResponse,
    MemoryStatsUpdatedEvent,
    MessageSentEvent,
    ModelSwitchedEvent,
    ModelSwitchRequest,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    PrimerLoadedEvent,
    PythonExecApprovalEvent,
    PythonExecProposalEvent,
    ReasoningDeltaEvent,
    RetryEvent,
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
_STATE_SNAPSHOT_EVENT_TYPES = frozenset({"SUBAGENT_STATE", "FILESYSTEM_CHANGE", "TOOL_TIMELINE", "SESSION_STATS"})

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
        self._client_queues: dict[Any, deque[str]] = {}
        self._client_send_tasks: dict[Any, asyncio.Task[Any]] = {}
        self._sse_queues: set[asyncio.Queue[str | None]] = set()
        self._history: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._state_history_entries: dict[str, dict[str, Any]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        # Keep strong refs to in-flight send tasks so they aren't GC'd mid-send.
        self._send_tasks: set[asyncio.Task[Any]] = set()
        self._stream_flush_handle: asyncio.TimerHandle | None = None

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
        self._active_tool_id: str | None = None
        self._stream_sequence: int = 0
        self._active_thought_stream_id: str | None = None
        self._active_thought_parts: list[str] = []
        self._pending_thought_deltas: list[str] = []
        self._active_thought_entry: dict[str, Any] | None = None
        self._active_response_stream_id: str | None = None
        self._active_response_parts: list[str] = []
        self._pending_response_deltas: list[str] = []
        self._active_response_entry: dict[str, Any] | None = None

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
            "time_to_first_token": 0.0,
            "compactions_count": 0,
            "tokens_reclaimed": 0,
            "total_memories": 0,
            "todos": [],
        }

    def attach_event_bus(self, event_bus: EventBus) -> None:
        """Attach to an EventBus instance and register event handlers."""
        self.detach_event_bus()
        self.event_bus = event_bus
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = getattr(event_bus, "_loop", None)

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
        """Unsubscribe all registered EventBus handlers."""
        for subscription in self._subscriptions:
            subscription.unsubscribe()
        self._subscriptions.clear()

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
                "payload": dict(self._session_stats),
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
            self._loop = asyncio.get_running_loop()
        # Flush buffered stream deltas to existing clients *before* registering the
        # newcomer so existing clients never drop tokens and the newcomer doesn't
        # receive those deltas twice (once in snapshot, once as live deltas).
        self._flush_pending_stream_deltas(dispatch=True)
        with self._state_lock:
            snapshot = self._build_snapshot_locked()
            self._clients.add(websocket)
            self._client_queues.setdefault(websocket, deque(maxlen=_CLIENT_QUEUE_MAX))
            if defer_drain:
                self._paused_clients.add(websocket)
        return snapshot

    def resume_client(self, websocket: Any) -> None:
        """Start draining queued live messages for a client after initial snapshot send."""
        self._paused_clients.discard(websocket)
        if websocket in self._clients and self._client_queues.get(websocket):
            self._ensure_client_drainer(websocket)

    def send_to_client(self, websocket: Any, message: str) -> None:
        """Enqueue a message for a single client through its serialized send drainer."""
        if websocket not in self._clients:
            return
        client_queue = self._client_queues.get(websocket)
        if client_queue is None:
            client_queue = deque(maxlen=_CLIENT_QUEUE_MAX)
            self._client_queues[websocket] = client_queue
        client_queue.append(message)
        if websocket not in self._paused_clients:
            self._ensure_client_drainer(websocket)

    # -------------------------------------------------------------------------
    # Inbound browser commands (WS + REST)
    # -------------------------------------------------------------------------

    def submit_chat(self, text: str) -> bool:
        """Publish a user chat message to the session through the EventBus.

        Returns False when no event bus is attached or the text is blank.
        """
        stripped_text = text.strip()
        if self.event_bus is None or not stripped_text:
            return False
        self.event_bus.publish(SendMessageRequest(text=stripped_text))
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
        if command_name == "clear":
            self.event_bus.publish(SessionResetRequest())
            self.clear_screen()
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
        else:
            return f"Unknown command: /{command_name}"
        return None

    def interrupt(self) -> bool:
        """Cancel the in-flight streaming turn (Escape equivalent)."""
        if self.event_bus is None:
            return False
        self.event_bus.publish(CancelStreamingRequest())
        return True

    def clear_screen(self) -> None:
        """Drop buffered history and tell every client to wipe its view."""
        with self._state_lock:
            self._history.clear()
            self._state_history_entries.clear()
        self.broadcast("SCREEN_CLEAR", {})

    def switch_session(self, path: str) -> bool:
        """Ask the session to load another session file."""
        if self.event_bus is None or not path.strip():
            return False
        self.event_bus.publish(SessionLoadRequest(path=path.strip()))
        return True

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
            if not self.submit_chat(chat_text):
                self._send_error(websocket, "Chat unavailable or empty message.")
        elif message_type == "command":
            command_text = str(payload.get("text", ""))
            command_error = self.run_slash_command(command_text)
            if command_error:
                self._send_error(websocket, command_error)
        elif message_type == "interrupt":
            if not self.interrupt():
                self._send_error(websocket, "Interrupt unavailable: no event bus attached.")
        elif message_type == "clear":
            self.clear_screen()
        elif message_type == "session_switch":
            if not self.switch_session(str(payload.get("path", ""))):
                self._send_error(websocket, "Session switch unavailable or path missing.")
        else:
            self._send_error(websocket, f"Unknown message type: {message_type!r}")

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
        self._clients.discard(websocket)
        self._paused_clients.discard(websocket)
        self._client_queues.pop(websocket, None)
        active_task = self._client_send_tasks.pop(websocket, None)
        if active_task is not None:
            self._send_tasks.discard(active_task)
            if not active_task.done():
                active_task.cancel()

    def register_sse_client(self) -> tuple[asyncio.Queue[str | None], list[dict[str, Any]]]:
        """Register a Server-Sent Events client queue and return initial snapshot."""
        with contextlib.suppress(RuntimeError):
            self._loop = asyncio.get_running_loop()
        self._flush_pending_stream_deltas(dispatch=True)
        sse_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=256)
        with self._state_lock:
            snapshot = self._build_snapshot_locked()
            self._sse_queues.add(sse_queue)
        return sse_queue, snapshot

    def unregister_sse_client(self, sse_queue: asyncio.Queue[str | None]) -> None:
        """Unregister a disconnected Server-Sent Events client queue."""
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

        if not self._clients and not self._sse_queues:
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
            target_loop = self._loop or getattr(self.event_bus, "_loop", None)
            if target_loop is not None and not target_loop.is_closed():
                target_loop.call_soon_threadsafe(self._dispatch_on_loop, message)
            return

        self._dispatch_on_loop(message)

    def _dispatch_on_loop(self, message: str) -> None:
        """Send serialized event JSON to all active WebSocket and SSE clients on the event loop."""
        for sse_queue in list(self._sse_queues):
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
                client_queue = deque(maxlen=_CLIENT_QUEUE_MAX)
                self._client_queues[client] = client_queue
            client_queue.append(message)
            if client not in self._paused_clients:
                self._ensure_client_drainer(client)

    def _ensure_client_drainer(self, client: Any) -> None:
        """Start the per-client queue drainer task if not already running."""
        existing_task = self._client_send_tasks.get(client)
        if existing_task is None or existing_task.done():
            try:
                drainer_task = asyncio.create_task(self._drain_client_queue(client))
            except Exception:
                self.unregister_client(client)
                return
            self._client_send_tasks[client] = drainer_task
            self._send_tasks.add(drainer_task)
            drainer_task.add_done_callback(
                lambda done_task, target_client=client: self._on_send_done(target_client, done_task)
            )

    async def _drain_client_queue(self, client: Any) -> None:
        """Drain queued messages for a single client in order with bounded per-send timeout."""
        while client in self._clients and client not in self._paused_clients:
            client_queue = self._client_queues.get(client)
            if not client_queue:
                return
            next_message = client_queue.popleft()
            await asyncio.wait_for(client.send_text(next_message), timeout=_SEND_TIMEOUT_S)

    def _on_send_done(self, client: Any, task: asyncio.Task[Any]) -> None:
        """Done callback for a per-client queue drainer."""
        self._send_tasks.discard(task)
        if self._client_send_tasks.get(client) is task:
            self._client_send_tasks.pop(client, None)
        if task.cancelled():
            return
        send_exception = task.exception()
        if send_exception is not None:
            logger.debug("WebSocket send failed, dropping client: %s", send_exception)
            self.unregister_client(client)

    def _schedule_stream_flush(self) -> None:
        """Coalesce high-frequency token deltas into ~30ms incremental flushes."""
        if self._stream_flush_handle is not None:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is not None and not running_loop.is_closed():
            self._stream_flush_handle = running_loop.call_later(
                _STREAM_FLUSH_INTERVAL_S,
                self._flush_pending_stream_deltas,
            )
            return

        target_loop = self._loop or getattr(self.event_bus, "_loop", None)
        if target_loop is not None and not target_loop.is_closed():
            target_loop.call_soon_threadsafe(self._schedule_stream_flush_on_loop, target_loop)
            return

        self._flush_pending_stream_deltas()

    def _schedule_stream_flush_on_loop(self, target_loop: asyncio.AbstractEventLoop) -> None:
        if self._stream_flush_handle is not None or target_loop.is_closed():
            return
        self._stream_flush_handle = target_loop.call_later(
            _STREAM_FLUSH_INTERVAL_S,
            self._flush_pending_stream_deltas,
        )

    def _flush_pending_stream_deltas(self, *, dispatch: bool = True) -> None:
        """Flush buffered reasoning/response deltas once to history and connected clients."""
        flush_handle = self._stream_flush_handle
        self._stream_flush_handle = None
        if flush_handle is not None:
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            target_loop = self._loop or getattr(self.event_bus, "_loop", None)
            if running_loop is not None and (target_loop is None or running_loop is target_loop):
                flush_handle.cancel()
            elif target_loop is not None and not target_loop.is_closed():
                target_loop.call_soon_threadsafe(flush_handle.cancel)

        wire_messages: list[str] = []
        now_iso = datetime.now(UTC).isoformat()

        with self._state_lock:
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

        for serialized_message in wire_messages:
            self._dispatch_message(serialized_message)

    def _reset_stream_buffers(self) -> None:
        """Flush pending deltas and reset active thought/response accumulators at boundaries."""
        self._flush_pending_stream_deltas()
        with self._state_lock:
            self._active_thought_stream_id = None
            self._active_thought_parts.clear()
            self._pending_thought_deltas.clear()
            self._active_thought_entry = None
            self._active_response_stream_id = None
            self._active_response_parts.clear()
            self._pending_response_deltas.clear()
            self._active_response_entry = None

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

    def _handle_stream_start(self, event: StreamingStartedEvent) -> None:
        self._reset_stream_buffers()
        prompt_preview = event.user_message[:120]
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🚀 Turn started: {prompt_preview}",
                "level": "info",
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

    def _handle_stream_finish(self, event: StreamingFinishedEvent) -> None:
        self._reset_stream_buffers()
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": "✅ Turn completed.",
                "level": "success",
            },
        )
        cancelled_entries: list[dict[str, Any]] = []
        with self._state_lock:
            for node_id, node_data in self._subagents.items():
                if node_id != "dendrophis-core" and node_data.get("status") in ("executing", "thinking"):
                    node_data["status"] = "idle"
                    node_data["task"] = "Completed"
            for execution_entry in self._tool_executions:
                if execution_entry.get("status") == "running":
                    execution_entry["status"] = "cancelled"
                    cancelled_entries.append(dict(execution_entry))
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
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"⚠ Error: {event.message}",
                "level": "error",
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
        self._active_tool_id = event.id
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🛠️ Tool call [{event.name}] ({short_call_id})",
                "level": "tool",
                "tool_name": event.name,
                "tool_call_id": event.id,
            },
        )
        with self._state_lock:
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
            if agent_id in self._subagents:
                self._subagents[agent_id]["status"] = "idle"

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
            matched_entry["status"] = level
            matched_entry["output"] = (event.content or "")[:8000]
            if extracted_diff:
                matched_entry["diff"] = extracted_diff[:8000]
            execution_snapshot = dict(matched_entry)
            tool_node_id = f"subagent-{event.name}"
            if tool_node_id in self._subagents:
                self._subagents[tool_node_id]["status"] = "idle"
                self._subagents[tool_node_id]["task"] = "Completed" if level == "success" else "Failed"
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

        # Memory tracking if memory tool
        if "memory" in event.name or event.name in ("save_memory", "search_memory", "recall_memory", "remember"):
            short_tool_id = (event.tool_call_id or "unknown")[:8]
            self.broadcast(
                "MEMORY_RETRIEVAL",
                {
                    "id": f"mem-tool-{short_tool_id}",
                    "content": (event.content or event.arguments or "Memory Query Results")[:160],
                    "relevance": 0.88,
                    "action": "retrieved",
                    "tags": [event.name],
                },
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
            if node_id in self._subagents:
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
                "content": event.content[:240],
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
                "content": event.memory_summary or event.memory_content[:200],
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
                    "content": str(search_result.get("summary") or search_result.get("content", ""))[:240],
                    "relevance": float(search_result.get("score", 0.8)),
                    "action": "retrieved",
                    "tags": result_tags if isinstance(result_tags, list) else [],
                },
            )

    def _handle_memory_stats(self, event: MemoryStatsUpdatedEvent) -> None:
        with self._state_lock:
            self._session_stats["total_memories"] = event.total_memories
            stats_snapshot = dict(self._session_stats)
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
            },
        )
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"📚 Project primer loaded: {project_name} ({event.file_count} files)",
                "level": "info",
            },
        )

    def _handle_mcp_sync_completed(self, event: McpSyncCompletedEvent) -> None:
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
        self.broadcast(
            "APPROVAL",
            {
                "kind": "tool_confirmation",
                "phase": "approved" if event.approved else "rejected",
                "request_id": event.request_id,
            },
        )

    def _handle_tool_confirmation_cancelled(self, event: ToolConfirmationCancelledEvent) -> None:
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
            stats_snapshot = dict(self._session_stats)
        self.broadcast("SESSION_STATS", stats_snapshot)
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"🔄 Model switched to {event.model_id} (Context: {event.context_window:,} tokens)",
                "level": "info",
            },
        )

    def _handle_message_sent(self, event: MessageSentEvent) -> None:
        message_content = getattr(event, "message_text", "") or getattr(event, "message", "")
        self.broadcast(
            "THOUGHT_LOG",
            {
                "text": f"💬 User: {message_content[:160]}",
                "level": "user",
            },
        )

    def _reset_session_visual_state(self) -> None:
        """Clear session-scoped transient graphs, timelines, files, and stats."""
        self._reset_stream_buffers()
        with self._state_lock:
            self._tracked_files.clear()
            self._file_details.clear()
            self._tool_executions.clear()
            self._active_tool_id = None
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
            self._session_stats["time_to_first_token"] = 0.0
            self._session_stats["context_tokens"] = 0
            self._session_stats["context_pct"] = 0.0
            self._session_stats["turn_count"] = 0
            self._session_stats["compactions_count"] = 0
            self._session_stats["tokens_reclaimed"] = 0
            self._session_stats["todos"] = []
            stats_snapshot = dict(self._session_stats)
            subagent_snapshot = {
                "agents": [dict(agent_info) for agent_info in self._subagents.values()],
                "active_agent": "dendrophis-core",
                "action": "init",
            }
        self.broadcast("SUBAGENT_STATE", subagent_snapshot)
        self.broadcast("FILESYSTEM_CHANGE", {"files": {}, "details": {}, "action": "init"})
        self.broadcast("TOOL_TIMELINE", {"executions": [], "action": "init"})
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _handle_session_reset(self, event: SessionResetEvent) -> None:
        self._reset_session_visual_state()

    def _handle_stats_updated(self, event: StatsUpdatedEvent) -> None:
        with self._state_lock:
            self._session_stats["prompt_tokens"] = event.prompt_tokens
            self._session_stats["completion_tokens"] = event.completion_tokens
            self._session_stats["cached_tokens"] = event.cached_tokens
            self._session_stats["total_cost_usd"] = round(float(event.total_cost_usd), 4)
            self._session_stats["tokens_per_sec"] = round(float(event.tokens_per_sec), 1)
            self._session_stats["time_to_first_token"] = round(float(event.time_to_first_token), 2)
            if event.prompt_tokens > 0:
                self._session_stats["cache_hit_pct"] = round((event.cached_tokens / event.prompt_tokens) * 100.0, 1)
            else:
                self._session_stats["cache_hit_pct"] = 0.0
            stats_snapshot = dict(self._session_stats)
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
            stats_snapshot = dict(self._session_stats)
        self.broadcast("SESSION_STATS", stats_snapshot)

    def _handle_context_updated(self, event: ContextUpdatedEvent) -> None:
        if getattr(event, "full_chat_restored", False):
            self._reset_session_visual_state()
        with self._state_lock:
            self._session_stats["context_tokens"] = event.token_count
            self._session_stats["context_pct"] = round(float(event.token_pct) * 100.0, 1)
            self._session_stats["turn_count"] = event.turn_count
            stats_snapshot = dict(self._session_stats)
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
            stats_snapshot = dict(self._session_stats)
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
            stats_snapshot = dict(self._session_stats)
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
