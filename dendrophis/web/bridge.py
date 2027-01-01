"""Bridge between Dendrophis EventBus and WebSocket clients."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from dendrophis import client_errors
from dendrophis.events.bus import EventBus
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
from dendrophis.web import memories
from dendrophis.web.approvals import ApprovalRegistry
from dendrophis.web.connection import ConnectionRegistry
from dendrophis.web.filesystem import FilesystemTracker
from dendrophis.web.handlers import filesystem as filesystem_handlers
from dendrophis.web.handlers import memory as memory_handlers
from dendrophis.web.handlers import misc as misc_handlers
from dendrophis.web.handlers import primer as primer_handlers
from dendrophis.web.handlers import session as session_handlers
from dendrophis.web.handlers import stream as stream_handlers
from dendrophis.web.handlers import subagents as subagent_handlers
from dendrophis.web.handlers import tool_lifecycle as tool_lifecycle_handlers
from dendrophis.web.handlers import tools as tool_handlers
from dendrophis.web.handlers.context import HandlerContext
from dendrophis.web.history import ChatHistory
from dendrophis.web.session_state import SessionState
from dendrophis.web.settings_screen import (
    WebSettingsScreen,
)
from dendrophis.web.settings_screen import (
    export_session_markdown as build_export_markdown,
)
from dendrophis.web.settings_screen import (
    models_payload as build_models_payload,
)
from dendrophis.web.settings_screen import (
    primer_payload as build_primer_payload,
)
from dendrophis.web.settings_screen import (
    skills_payload as build_skills_payload,
)
from dendrophis.web.settings_screen import (
    track_primer_file as build_track_primer_file,
)
from dendrophis.web.settings_screen import (
    untrack_primer_file as build_untrack_primer_file,
)
from dendrophis.web.stream_buffers import StreamBuffers

logger = logging.getLogger(__name__)

# Bound on a single WebSocket send. A blackholed peer (a connection that never RSTs)
# would otherwise leave client.send_text() awaiting forever, so its done callback
# never fires and the client is never retired -> one stuck send task per broadcast
# (unbounded). After this many seconds the send is abandoned and the client dropped.
# Both knobs are consumed by ConnectionRegistry at construction and are the names
# the web tests monkeypatch on this module — keep them here.
_SEND_TIMEOUT_S = 10.0
_CLIENT_QUEUE_MAX = 512
# Exact-repeat suppression window for inbound chat messages: the same text
# arriving twice within this many seconds is treated as a duplicate delivery
# and not re-published to the session.
_CHAT_DEDUPE_WINDOW_S = 5.0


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
        # Extracted lock-free holders (bridge.py split, Phase A step 2). The bridge
        # keeps the single _state_lock above: ConnectionRegistry reuses it at the
        # points the original client-lifecycle methods locked, and ChatHistory is
        # caller-locked (every call site holds _state_lock). Neither owns a lock.
        self._connections = ConnectionRegistry(
            state_lock=self._state_lock,
            event_bus_provider=lambda: self.event_bus,
            send_timeout_s=_SEND_TIMEOUT_S,
            client_queue_max=_CLIENT_QUEUE_MAX,
        )
        self._chat_history = ChatHistory(
            history_size,
            session_provider=lambda: self._config_session,
            session_id_provider=lambda: self._session_identity()["session_id"],
        )
        # Settings screen domain (bridge.py split, Phase A step 3): the
        # provider callable, the attached config session, and the calibration
        # task live in WebSettingsScreen. The bridge keeps the
        # _config_session / _settings_provider / _calibration_task properties
        # forwarding to it so server.py, the inbound router, and the web tests
        # keep their attribute names.
        self._settings = WebSettingsScreen(
            state_lock=self._state_lock,
            broadcast=self.broadcast,
            event_bus_provider=lambda: self.event_bus,
            resolve_target_loop=self._resolve_target_loop,
        )

        # Extracted lock-free state objects (bridge.py split, Phase A step 1).
        # The bridge keeps the single _state_lock above; these holders own the
        # data and are mutated inside its critical sections. None of them owns
        # a lock of their own.
        self._session_state = SessionState(initial_model, context_limit)
        self._stream_buffers = StreamBuffers(
            state_lock=self._state_lock,
            history=self._chat_history.entries,
            has_listeners=lambda: self._connections.has_listeners(),
            dispatch_message=self._dispatch_message,
            resolve_target_loop=self._resolve_target_loop,
            resolve_target_loop_locked=self._resolve_target_loop_locked,
        )
        self._approvals = ApprovalRegistry(self._state_lock)
        # Last inbound chat text + monotonic receive time for duplicate suppression.
        self._last_chat_text = ""
        self._last_chat_at = 0.0
        self._filesystem = FilesystemTracker(self._state_lock)
        # One frozen bundle of the services the extracted handler functions
        # need (bridge.py split, Phase A steps 3-4); handlers never touch the
        # bridge object itself.
        self._handler_context = HandlerContext(
            broadcast=self.broadcast,
            state_lock=self._state_lock,
            session_state=self._session_state,
            stats_snapshot=self._stats_snapshot,
            approvals=self._approvals,
            chat_history=self._chat_history,
            filesystem=self._filesystem,
            reset_stream_buffers=lambda: self._reset_stream_buffers(),
            session_identity=self._session_identity,
            stream_buffers=self._stream_buffers,
            schedule_stream_flush=self._schedule_stream_flush,
            flush_pending_stream_deltas=self._flush_pending_stream_deltas,
        )

    @property
    def _session_stats(self) -> dict[str, Any]:
        """Session stats dict (owned by SessionState); kept for tests and REST builders."""
        return self._session_state.stats

    @property
    def _subagents(self) -> dict[str, dict[str, Any]]:
        """Subagent graph (owned by SessionState)."""
        return self._session_state.subagents

    @property
    def _tool_executions(self) -> deque[dict[str, Any]]:
        """Tool-execution timeline (owned by SessionState)."""
        return self._session_state.tool_executions

    @property
    def _speed_turn_count(self) -> int:
        """Completed-turn counter feeding the TPS running average (owned by SessionState)."""
        return self._session_state.speed_turn_count

    @property
    def _pending_approval_kinds(self) -> dict[str, str]:
        """Pending approval kind map (owned by ApprovalRegistry)."""
        return self._approvals.pending_kinds

    @property
    def _tracked_files(self) -> dict[str, str]:
        """Tracked file paths (owned by FilesystemTracker)."""
        return self._filesystem.tracked_files

    @property
    def _file_details(self) -> dict[str, dict[str, Any]]:
        """Per-file detail records (owned by FilesystemTracker)."""
        return self._filesystem.file_details

    @property
    def _clients(self) -> set[Any]:
        """Connected WebSocket clients (owned by ConnectionRegistry); kept for tests."""
        return self._connections.clients

    @property
    def _send_tasks(self) -> set[asyncio.Task[Any]]:
        """In-flight send tasks (owned by ConnectionRegistry); kept for tests."""
        return self._connections.send_tasks

    @property
    def _loop(self) -> asyncio.AbstractEventLoop | None:
        """Event loop broadcasts dispatch on (owned by ConnectionRegistry)."""
        return self._connections.loop

    @_loop.setter
    def _loop(self, candidate_loop: asyncio.AbstractEventLoop | None) -> None:
        self._connections.loop = candidate_loop

    @property
    def _history(self) -> deque[dict[str, Any]]:
        """Live chat-history event buffer (owned by ChatHistory); kept for tests."""
        return self._chat_history.entries

    @property
    def _config_session(self) -> Any:
        """Session attached for the settings screen (owned by WebSettingsScreen)."""
        return self._settings.config_session

    @_config_session.setter
    def _config_session(self, session: Any) -> None:
        self._settings.config_session = session

    @property
    def _settings_provider(self) -> Callable[[], dict[str, Any]] | None:
        """Settings snapshot provider (owned by WebSettingsScreen)."""
        return self._settings.settings_provider

    @property
    def _calibration_task(self) -> asyncio.Task[Any] | None:
        """In-flight calibration task (owned by WebSettingsScreen)."""
        return self._settings.calibration_task

    @_calibration_task.setter
    def _calibration_task(self, task: asyncio.Task[Any] | None) -> None:
        self._settings.calibration_task = task

    def set_settings_provider(self, provider: Callable[[], dict[str, Any]]) -> None:
        """Register the settings snapshot provider used by the settings screen."""
        self._settings.set_settings_provider(provider)

    def set_config_session(self, session: Any) -> None:
        """Attach the session so the full settings screen can read/apply config."""
        self._settings.set_config_session(session)
        if not getattr(self, "_os_sandbox_warned", False) and session is not None:
            from dendrophis.tools.seatbelt import format_os_sandbox_unavailable_warning

            tools_cfg = getattr(getattr(session, "config", None), "tools", None)
            sandbox_enabled = bool(getattr(tools_cfg, "os_sandbox", True))
            warning_text = format_os_sandbox_unavailable_warning(sandbox_enabled)
            if warning_text:
                self._os_sandbox_warned = True
                self._broadcast("HINT", {"text": warning_text, "icon": "⚠️"})
        if session is not None:
            active_model = str(getattr(getattr(getattr(session, "config", None), "llm", None), "model", "") or "")
            self._maybe_warn_model_injection_resilience(active_model)

    def _maybe_warn_model_injection_resilience(self, model_id: str) -> None:
        """Broadcast a warning in Web/headless mode if the model failed calibration red-teaming."""
        if not model_id:
            return
        warned_models: set[str] = getattr(self, "_injection_warned_models", set())
        if model_id in warned_models:
            return
        try:
            from dendrophis.llm.calibration import ModelOverrideStore, format_injection_warning

            cached_caps = ModelOverrideStore().get(model_id)
            if cached_caps is None:
                return
            warning_text = format_injection_warning(model_id, cached_caps)
            if warning_text:
                warned_models.add(model_id)
                self._injection_warned_models = warned_models
                self._broadcast("HINT", {"text": warning_text, "icon": "⚠️"})
        except Exception:
            return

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
        return self._session_state.stats_snapshot(self._session_identity())

    def _broadcast_settings_schema(self) -> None:
        self._settings.broadcast_settings_schema()

    def has_connected_clients(self) -> bool:
        """True when at least one WebSocket or SSE browser client is attached."""
        return self._connections.has_listeners()

    def _current_settings(self) -> dict[str, Any] | None:
        return self._settings.current_settings()

    def _bind_loop(self, candidate_loop: asyncio.AbstractEventLoop | None) -> None:
        self._connections.bind_loop(candidate_loop)

    def _resolve_target_loop_locked(self) -> asyncio.AbstractEventLoop | None:
        return self._connections.resolve_target_loop_locked()

    def _resolve_target_loop(self) -> asyncio.AbstractEventLoop | None:
        return self._connections.resolve_target_loop()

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
        self._connections.replace_subscriptions(
            [event_bus.subscribe(event_cls, handler_fn) for event_cls, handler_fn in handlers]
        )

    def detach_event_bus(self) -> None:
        """Unsubscribe all registered EventBus handlers and cancel active calibration."""
        for subscription in self._connections.take_subscriptions():
            subscription.unsubscribe()
        with self._state_lock:
            calibration_task = self._calibration_task
            self._calibration_task = None
        if calibration_task is not None and not calibration_task.done():
            calibration_task.cancel()

    def _build_snapshot_locked(self) -> list[dict[str, Any]]:
        """Build snapshot payload; caller must hold ``self._state_lock``."""
        now_iso = datetime.now(UTC).isoformat()
        files_snapshot, details_snapshot = self._filesystem.snapshot()
        initial_states = [
            {
                "type": "SUBAGENT_STATE",
                "payload": {
                    "agents": self._session_state.agents_snapshot(),
                    "action": "snapshot",
                },
                "timestamp": now_iso,
            },
            {
                "type": "FILESYSTEM_CHANGE",
                "payload": {
                    "files": files_snapshot,
                    "details": details_snapshot,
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
                    "executions": self._session_state.executions_snapshot(),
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
        models_payload = build_models_payload(self._config_session, self._session_state.stats.get("model", ""))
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
        if self._session_state.mcp_status["success"] is not None:
            initial_states.append(
                {
                    "type": "MCP_STATUS",
                    "payload": dict(self._session_state.mcp_status),
                    "timestamp": now_iso,
                }
            )
        # Rebuild from the live transcript on every connection: the cached
        # snapshot is only fresh as of session load/fork, and the client clears
        # the panel before replaying, so a stale snapshot would wipe live messages.
        chat_history_payload = self._chat_history.build_replay_payload()
        if not chat_history_payload or not chat_history_payload.get("messages"):
            chat_history_payload = self._chat_history.snapshot_payload
        if chat_history_payload is not None:
            initial_states.append(
                {
                    "type": "CHAT_HISTORY",
                    "payload": dict(chat_history_payload),
                    "timestamp": now_iso,
                }
            )
        # Exclude coalesced state-snapshot entries from history tail because
        # initial_states already provides fresh authoritative snapshots; the
        # builder copies each entry so later in-place coalescing cannot mutate
        # a snapshot already handed to a connecting client.
        tail_history = self._chat_history.snapshot_tail()
        if chat_history_payload is not None:
            # Chat-level thought logs (user/assistant/thought) are fully
            # represented by the CHAT_HISTORY replay; re-sending them would
            # render every message twice on reconnect. APPROVAL entries are
            # likewise dropped: the replay has no position info for them, so
            # replaying them would pile every approval card at the bottom.
            _chat_level_thoughts = {"user", "assistant", "thought"}
            tail_history = [
                entry
                for entry in tail_history
                if entry.get("type") != "APPROVAL"
                and not (
                    entry.get("type") == "THOUGHT_LOG" and entry.get("payload", {}).get("level") in _chat_level_thoughts
                )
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
        handshake never races the queue drainer on ``websocket.send_text``.
        """
        with contextlib.suppress(RuntimeError):
            self._bind_loop(asyncio.get_running_loop())
        # Flush buffered stream deltas to existing clients *before* registering the
        # newcomer so existing clients never drop tokens and the newcomer doesn't
        # receive those deltas twice (once in snapshot, once as live deltas).
        self._flush_pending_stream_deltas(dispatch=True)
        with self._state_lock:
            snapshot = self._build_snapshot_locked()
            self._connections.register(websocket, defer_drain=defer_drain)
        return snapshot

    def resume_client(self, websocket: Any) -> None:
        """Start draining queued live messages for a client after initial snapshot send."""
        self._connections.resume(websocket)

    def send_to_client(self, websocket: Any, message: str) -> None:
        """Enqueue a message for a single client through its serialized send drainer."""
        self._connections.send(websocket, message)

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
        now_monotonic = time.monotonic()
        if (
            stripped_text
            and stripped_text == self._last_chat_text
            and now_monotonic - self._last_chat_at < _CHAT_DEDUPE_WINDOW_S
        ):
            logger.debug("Suppressed duplicate chat message within %.1fs window", _CHAT_DEDUPE_WINDOW_S)
            return True
        self._last_chat_text = stripped_text
        self._last_chat_at = now_monotonic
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
        elif command_name in ("normal", "stop"):
            self.event_bus.publish(SendMessageRequest(text=f"/{command_name}"))
        else:
            skill_manager = getattr(self._config_session, "_skill_manager", None)
            if skill_manager is not None:
                resolved_skill = skill_manager.get_skill(command_name)
                if resolved_skill is not None:
                    normalized_command = f"/{resolved_skill.name}" + (f" {argument}" if argument else "")
                    self.event_bus.publish(SendMessageRequest(text=normalized_command))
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
            self._chat_history.clear()
            self._approvals.pending_kinds.clear()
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
        elif message_type == "client_error":
            client_errors.record_client_error(
                str(payload.get("message", "")),
                source=str(payload.get("source", "")),
                line=int(payload.get("line", 0) or 0),
                column=int(payload.get("column", 0) or 0),
                stack=str(payload.get("stack", "")),
                kind=str(payload.get("kind", "error")),
            )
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

        The proposal handlers record each request's kind in the approval
        registry; this maps that kind back onto the concrete response event
        the session's tools are waiting for. An unknown or already-resolved
        request_id yields an error string (sent to ``websocket`` by the
        caller, or returned as a JSON error by the REST fallback), never a
        silent drop. ``websocket`` is unused; the signature is kept for the
        inbound-command router and the REST fallback in server.py.
        """
        request_id = str(payload.get("request_id", ""))
        approval_meta = self._approvals.get_meta(request_id)
        auto_approve_scope = str(payload.get("auto_approve") or "").strip().lower()
        if payload.get("approved") and auto_approve_scope in ("session", "always"):
            self._apply_auto_approve(approval_meta, scope=auto_approve_scope)
        return self._approvals.respond_to_approval(payload, self.event_bus)

    def _apply_auto_approve(self, approval_meta: dict[str, Any], *, scope: str) -> None:
        """Add an approved tool (or non-destructive bash categories) to session or persistent auto-approve."""
        session = self._config_session
        if session is None or not approval_meta:
            return
        kind = str(approval_meta.get("kind") or "")
        kind_to_tool = {
            "edit": "edit",
            "write": "write",
            "append": "append",
            "python_exec": "execute_code",
        }
        tool_name = str(approval_meta.get("tool_name") or kind_to_tool.get(kind, "")).strip()
        if not tool_name:
            return

        permissions = session.config.permissions
        config_loader = getattr(session, "config_loader", None)
        scope_label = "permanently in config.yaml" if scope == "always" else "for this session"

        if tool_name == "bash":
            from dendrophis.tools.bash_sandbox import BashSandbox, CommandCategory

            raw_arguments = str(approval_meta.get("arguments") or "")
            command_str = ""
            if raw_arguments.strip():
                with contextlib.suppress(Exception):
                    parsed_args = json.loads(raw_arguments)
                    if isinstance(parsed_args, dict):
                        command_str = str(parsed_args.get("command") or "")
            sim = BashSandbox().simulate(command_str) if command_str else None
            categories = [
                cat.value
                for cat in (sim.categories if sim else set())
                if cat != CommandCategory.SYSTEM_DESTRUCTIVE
            ]
            if not categories:
                categories = ["unknown"]
            current_cats = list(permissions.bash.auto_approve_categories)
            added_cats = [cat for cat in categories if cat not in current_cats]
            if added_cats:
                updated_cats = [*current_cats, *added_cats]
                permissions.bash.auto_approve_categories = updated_cats
                if scope == "always" and config_loader is not None:
                    with contextlib.suppress(Exception):
                        config_loader.set_config_value(["permissions", "bash", "auto_approve_categories"], updated_cats)
                        self._settings.broadcast_settings_schema()
                self.broadcast(
                    "HINT",
                    {"text": f"Auto-approved bash categories ({', '.join(added_cats)}) {scope_label}.", "icon": "✓"},
                )
            return

        current_auto = list(permissions.auto_approve_tools)
        if tool_name not in current_auto:
            updated_auto = [*current_auto, tool_name]
            permissions.auto_approve_tools = updated_auto
            if tool_name in permissions.require_confirmation:
                permissions.require_confirmation = [
                    item for item in permissions.require_confirmation if item != tool_name
                ]
            if scope == "always" and config_loader is not None:
                with contextlib.suppress(Exception):
                    config_loader.set_config_value(["permissions", "auto_approve_tools"], updated_auto)
                    config_loader.set_config_value(
                        ["permissions", "require_confirmation"], list(permissions.require_confirmation)
                    )
                    self._settings.broadcast_settings_schema()
            self.broadcast("HINT", {"text": f"Auto-approved '{tool_name}' {scope_label}.", "icon": "✓"})

    def _send_error(self, websocket: Any, message: str) -> None:
        """Send an ERROR package to one client through its serialized drainer."""
        self._connections.send_error(websocket, message)

    def unregister_client(self, websocket: Any) -> None:
        """Unregister a disconnected WebSocket client."""
        self._connections.unregister(websocket)

    def register_sse_client(self) -> tuple[asyncio.Queue[str | None], list[dict[str, Any]]]:
        """Register a Server-Sent Events client queue and return initial snapshot."""
        with contextlib.suppress(RuntimeError):
            self._bind_loop(asyncio.get_running_loop())
        self._flush_pending_stream_deltas(dispatch=True)
        with self._state_lock:
            snapshot = self._build_snapshot_locked()
            sse_queue = self._connections.add_sse_queue()
        return sse_queue, snapshot

    def unregister_sse_client(self, sse_queue: asyncio.Queue[str | None]) -> None:
        """Unregister a disconnected Server-Sent Events client queue."""
        self._connections.remove_sse(sse_queue)

    def broadcast(self, event_type: str, payload: dict[str, Any]) -> None:
        """Construct a standardized event package and send to all connected clients."""
        now_iso = datetime.now(UTC).isoformat()
        event_data = {
            "type": event_type,
            "payload": payload,
            "timestamp": now_iso,
        }

        with self._state_lock:
            # History coalescing (state-entry dedupe + THOUGHT_LOG stream merge)
            # lives in ChatHistory; dispatch lives in ConnectionRegistry.
            self._chat_history.record(event_data, now_iso=now_iso)
            has_listeners = self._connections.has_listeners()

        if not has_listeners:
            return

        self._connections.dispatch(json.dumps(event_data))

    def _dispatch_message(self, message: str) -> None:
        """Schedule WebSocket sends and SSE queue puts on the event loop."""
        self._connections.dispatch(message)

    def _schedule_stream_flush(self) -> None:
        """Coalesce high-frequency token deltas into ~30ms incremental flushes."""
        self._stream_buffers.schedule_flush()

    def _flush_pending_stream_deltas(self, *, dispatch: bool = True) -> None:
        """Flush buffered reasoning/response deltas once to history and connected clients."""
        self._stream_buffers.flush_pending(dispatch=dispatch)

    def _reset_stream_buffers(self, *, flush: bool = True) -> None:
        """Reset active thought/response accumulators at turn or clear boundaries."""
        self._stream_buffers.reset(flush=flush)

    # -------------------------------------------------------------------------
    # Event Handlers
    # -------------------------------------------------------------------------

    def _handle_stream_start(self, event: StreamingStartedEvent) -> None:
        stream_handlers.handle_stream_start(self._handler_context, event)

    def _handle_stream_finish(self, event: StreamingFinishedEvent) -> None:
        stream_handlers.handle_stream_finish(self._handler_context, event)

    def _handle_reasoning(self, event: ReasoningDeltaEvent) -> None:
        stream_handlers.handle_reasoning(self._handler_context, event)

    def _handle_text_delta(self, event: TextDeltaEvent) -> None:
        stream_handlers.handle_text_delta(self._handler_context, event)

    def _handle_error(self, event: ErrorEvent) -> None:
        stream_handlers.handle_error(self._handler_context, event)

    def _handle_retry(self, event: RetryEvent) -> None:
        stream_handlers.handle_retry(self._handler_context, event)

    def _handle_tool_start(self, event: ToolCallStartEvent) -> None:
        tool_lifecycle_handlers.handle_tool_start(self._handler_context, event)

    def _handle_tool_exec_start(self, event: ToolExecutionStartedEvent) -> None:
        tool_lifecycle_handlers.handle_tool_exec_start(self._handler_context, event)

    def _handle_tool_exec_finish(self, event: ToolExecutionFinishedEvent) -> None:
        tool_lifecycle_handlers.handle_tool_exec_finish(self._handler_context, event)

    def _handle_tool_result(self, event: ToolResultEvent) -> None:
        tool_lifecycle_handlers.handle_tool_result(self._handler_context, event)

    def _handle_subagent_started(self, event: SubagentTaskStartedEvent) -> None:
        subagent_handlers.handle_subagent_started(self._handler_context, event)

    def _handle_subagent_progress(self, event: SubagentProgressEvent) -> None:
        subagent_handlers.handle_subagent_progress(self._handler_context, event)

    def _handle_subagent_finished(self, event: SubagentTaskFinishedEvent) -> None:
        subagent_handlers.handle_subagent_finished(self._handler_context, event)

    def _handle_memory_saved(self, event: MemorySavedEvent) -> None:
        memory_handlers.handle_memory_saved(self._handler_context, event)

    def _handle_memory_association(self, event: MemoryAssociationEvent) -> None:
        memory_handlers.handle_memory_association(self._handler_context, event)

    def _handle_memory_search_request(self, event: MemorySearchRequest) -> None:
        memory_handlers.handle_memory_search_request(self._handler_context, event)

    def _handle_memory_search(self, event: MemorySearchResponse) -> None:
        memory_handlers.handle_memory_search(self._handler_context, event)

    def _handle_memory_stats(self, event: MemoryStatsUpdatedEvent) -> None:
        memory_handlers.handle_memory_stats(self._handler_context, event)

    def _handle_primer_loaded(self, event: PrimerLoadedEvent) -> None:
        primer_handlers.handle_primer_loaded(self._handler_context, event)

    def _handle_scout_progress(self, event: ScoutProgressEvent) -> None:
        primer_handlers.handle_scout_progress(self._handler_context, event)

    def _handle_mcp_sync_completed(self, event: McpSyncCompletedEvent) -> None:
        primer_handlers.handle_mcp_sync_completed(self._handler_context, event)

    def _handle_track_file(self, event: TrackFileRequest) -> None:
        filesystem_handlers.handle_track_file(self._handler_context, event)

    def _handle_untrack_file(self, event: UntrackFileRequest) -> None:
        filesystem_handlers.handle_untrack_file(self._handler_context, event)

    def _handle_file_write_proposal(self, event: WriteProposalEvent) -> None:
        filesystem_handlers.handle_file_write_proposal(self._handler_context, event)

    def _handle_file_edit_proposal(self, event: EditProposalEvent) -> None:
        filesystem_handlers.handle_file_edit_proposal(self._handler_context, event)

    def _handle_file_append_proposal(self, event: AppendProposalEvent) -> None:
        filesystem_handlers.handle_file_append_proposal(self._handler_context, event)

    def _handle_python_exec_proposal(self, event: PythonExecProposalEvent) -> None:
        filesystem_handlers.handle_python_exec_proposal(self._handler_context, event)

    def _handle_approval_response(self, event: Any) -> None:
        """Bridge Edit/Write/Append/PythonExec approval responses onto the APPROVAL wire type."""
        tool_handlers.handle_approval_response(self._handler_context, event)

    def _handle_tool_confirmation_request(self, event: ToolConfirmationRequestEvent) -> None:
        tool_handlers.handle_tool_confirmation_request(self._handler_context, event)

    def _handle_tool_confirmation_response(self, event: ToolConfirmationResponseEvent) -> None:
        tool_handlers.handle_tool_confirmation_response(self._handler_context, event)

    def _handle_tool_confirmation_cancelled(self, event: ToolConfirmationCancelledEvent) -> None:
        tool_handlers.handle_tool_confirmation_cancelled(self._handler_context, event)

    def _handle_multiple_choice_request(self, event: MultipleChoiceRequestEvent) -> None:
        tool_handlers.handle_multiple_choice_request(self._handler_context, event)

    def _handle_multiple_choice_response(self, event: MultipleChoiceResponseEvent) -> None:
        tool_handlers.handle_multiple_choice_response(self._handler_context, event)

    def _handle_tool_call_delta(self, event: ToolCallDeltaEvent) -> None:
        tool_handlers.handle_tool_call_delta(self._handler_context, event)

    def _handle_tool_call_done(self, event: ToolCallDoneEvent) -> None:
        tool_handlers.handle_tool_call_done(self._handler_context, event)

    def _handle_hint(self, event: HintEvent) -> None:
        misc_handlers.handle_hint(self._handler_context, event)

    def _handle_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        self._settings.handle_config_reloaded(event)

    def _handle_settings_changed(self, event: Any) -> None:
        """Re-broadcast the settings snapshot after any settings change."""
        self._settings.handle_settings_changed(event)

    def broadcast_settings_schema(self) -> None:
        """Broadcast the current settings schema snapshot to all connected clients."""
        self._settings.broadcast_settings_schema()

    def switch_config_file(self, path: str) -> str | None:
        """Switch the active config file and broadcast the refreshed schema."""
        return self._settings.switch_config_file(path)

    def _handle_settings_save(self, payload: dict[str, Any]) -> None:
        """Apply a full settings-screen save and re-broadcast the schema."""
        self._settings.handle_settings_save(payload)

    def _handle_settings_switch_config(self, path: str) -> None:
        """Switch the active config file from the settings screen header."""
        self._settings.handle_settings_switch_config(path)

    def get_skills_payload(self) -> dict[str, Any] | None:
        """Build the list of available skills for sidebar and autocomplete."""
        return build_skills_payload(self._config_session)

    def get_memories_payload(self, query: str = "", limit: int = 50) -> dict[str, Any]:
        """List or search memories from the attached session's MemoryStore."""
        return memories.memories_payload(self._config_session, query, limit)

    def get_memory_by_id(self, memory_id: str) -> dict[str, Any] | None:
        """Return a single full memory record (without embedding blob) or None."""
        return memories.memory_by_id(self._config_session, memory_id)

    def delete_memory(self, memory_id: str) -> str | None:
        """Delete a memory by ID; returns error string or None on success."""
        return memories.delete_memory_record(self._config_session, memory_id)

    def update_memory(
        self,
        memory_id: str,
        *,
        content: str | None = None,
        tags: list[str] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Update a memory's content and/or tags; returns (record, error_message)."""
        return memories.update_memory_record(self._config_session, memory_id, content=content, tags=tags)

    def get_primer_payload(self) -> dict[str, Any]:
        """Return tracked primer files and metadata from the attached session."""
        return build_primer_payload(self._config_session)

    def track_primer_file(self, file_path: str) -> str | None:
        return build_track_primer_file(self._config_session, file_path)

    def untrack_primer_file(self, file_path: str) -> str | None:
        return build_untrack_primer_file(self._config_session, file_path)

    def export_session_markdown(self) -> tuple[str, str]:
        """Render the current session conversation as Markdown and return (filename, content)."""
        return build_export_markdown(self._config_session)

    def get_debug_log(self, limit: int = 200) -> list[dict[str, Any]]:
        """Return recent buffered events for the Debug Log modal."""
        with self._state_lock:
            return list(self._history)[-limit:]

    def start_calibration(self, payload: dict[str, Any]) -> str | None:
        """Kick off background model calibration for the settings screen.

        Returns an error string when calibration cannot start; the result
        itself arrives asynchronously as SETTINGS_CALIBRATION_DONE.
        """
        return self._settings.start_calibration(payload, run_calibration=self._run_calibration)

    async def _run_calibration(self, model_id: str, base_url: str, api_key: str) -> None:
        """Run calibration in the background and push the populated form back to clients."""
        await self._settings.run_calibration(model_id, base_url, api_key)

    def save_settings(self, payload: dict[str, Any]) -> str | None:
        """Apply a settings save synchronously; returns an error string or None."""
        return self._settings.save_settings(payload)

    def apply_settings(self, key: str, value: Any) -> str | None:
        """Apply one settings-screen change; returns an error string or None.

        temperature and reasoning_effort go through their dedicated request
        events (which persist and emit change notifications); everything else
        uses the generic ConfigChangeRequest setter.
        """
        return self._settings.apply_settings(key, value)

    def _handle_auth_failed(self, event: AuthFailedEvent) -> None:
        misc_handlers.handle_auth_failed(self._handler_context, event)

    def _handle_file_created(self, event: FileCreatedEvent) -> None:
        filesystem_handlers.handle_file_created(self._handler_context, event)

    def _handle_file_modified(self, event: FileModifiedEvent) -> None:
        filesystem_handlers.handle_file_modified(self._handler_context, event)

    def _handle_model_switched(self, event: ModelSwitchedEvent) -> None:
        session_handlers.handle_model_switched(self._handler_context, event)
        self._maybe_warn_model_injection_resilience(str(getattr(event, "model_id", "") or ""))

    def toggle_favorite(self, model_id: str) -> tuple[bool, list[str]] | None:
        """Toggle a model id as favorite and rebroadcast MODELS; returns (new_state, favorites)."""
        if self._config_session is None:
            return None
        is_favorite = self._config_session.toggle_favorite_model(model_id)
        models_payload = build_models_payload(self._config_session, self._session_state.stats.get("model", ""))
        if models_payload is not None:
            self.broadcast("MODELS", models_payload)
        return is_favorite, list(self._config_session.config.llm.favorite_models)

    def _handle_models_updated(self, event: ModelsUpdatedEvent) -> None:
        session_handlers.handle_models_updated(self._handler_context, event)

    def _handle_message_sent(self, event: MessageSentEvent) -> None:
        session_handlers.handle_message_sent(self._handler_context, event)

    def _reset_session_visual_state(self) -> None:
        """Clear session-scoped transient graphs, timelines, files, and stats."""
        session_handlers.reset_session_visual_state(self._handler_context)

    def _handle_session_reset(self, event: SessionResetEvent) -> None:
        session_handlers.handle_session_reset(self._handler_context, event)

    def _handle_stats_updated(self, event: StatsUpdatedEvent) -> None:
        session_handlers.handle_stats_updated(self._handler_context, event)

    def _handle_usage_updated(self, event: UsageEvent) -> None:
        session_handlers.handle_usage_updated(self._handler_context, event)

    def _handle_context_updated(self, event: ContextUpdatedEvent) -> None:
        session_handlers.handle_context_updated(self._handler_context, event)

    def _handle_compaction_started(self, event: CompactionStartedEvent) -> None:
        session_handlers.handle_compaction_started(self._handler_context, event)

    def _handle_compaction_completed(self, event: CompactionCompletedEvent) -> None:
        session_handlers.handle_compaction_completed(self._handler_context, event)
        # Advance the pending user message's delivery ticks (compaction emits
        # no assistant thought log, so the blue "responded" check never fires).
        self.broadcast("THOUGHT_LOG", {"text": "", "level": "info", "phase": "turn_complete"})

    def _handle_compaction_failed(self, event: CompactionFailedEvent) -> None:
        session_handlers.handle_compaction_failed(self._handler_context, event)

    def _handle_todo_updated(self, event: TodoUpdatedEvent | TodoChangedEvent) -> None:
        session_handlers.handle_todo_updated(self._handler_context, event)
