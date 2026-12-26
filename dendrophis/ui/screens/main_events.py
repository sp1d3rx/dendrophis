"""Event handling and EventBus subscription adapter for MainScreen."""

from __future__ import annotations

import contextlib
import json
import time
import traceback
import uuid
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from textual.css.query import NoMatches

from dendrophis.events import (
    AppendProposalEvent,
    CompactionCompletedEvent,
    CompactionFailedEvent,
    CompactionStartedEvent,
    ConfigReloadedEvent,
    ContextUpdatedEvent,
    EditProposalEvent,
    ErrorEvent,
    HintEvent,
    ModelSwitchedEvent,
    MultipleChoiceRequestEvent,
    PrimerScreenRequest,
    PythonExecProposalEvent,
    ReasoningDeltaEvent,
    RetryEvent,
    StreamingFinishedEvent,
    StreamingStartedEvent,
    TextDeltaEvent,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
    ToolCallStartEvent,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolExecutionStartedEvent,
    ToolResultEvent,
    WriteProposalEvent,
    listen,
)
from dendrophis.permissions import explain_confirmation

# Screen classes are imported at module level (no import cycles: the screens
# only depend on dendrophis.events / textual widgets). They are still
# CONSTRUCTED lazily at push time via _push_screen_later so construction
# happens in the app's UI context.
from dendrophis.ui.screens.append_confirmation import AppendConfirmationScreen
from dendrophis.ui.screens.edit_confirmation import EditConfirmationScreen
from dendrophis.ui.screens.multiple_choice import MultipleChoiceScreen
from dendrophis.ui.screens.primer_screen import PrimerScreen
from dendrophis.ui.screens.python_exec_confirmation import PythonExecConfirmationScreen
from dendrophis.ui.screens.tool_confirmation import ToolConfirmationScreen
from dendrophis.ui.screens.write_confirmation import WriteConfirmationScreen
from dendrophis.ui.widgets.chat.flattened_history import flatten_message
from dendrophis.ui.widgets.chat_view import ChatView
from dendrophis.ui.widgets.input_bar import InputBar
from dendrophis.ui.widgets.sidebar import Sidebar

_CONFIRMATION_SCREEN_TYPES = (
    ToolConfirmationScreen,
    EditConfirmationScreen,
    WriteConfirmationScreen,
    AppendConfirmationScreen,
    PythonExecConfirmationScreen,
    MultipleChoiceScreen,
)

if TYPE_CHECKING:
    from dendrophis.events import EventBus
    from dendrophis.session.session import Session


class MainScreenEventHandler:
    """Mixin containing all EventBus listeners for MainScreen."""

    _session: Session
    _event_bus: EventBus
    _streaming: bool
    _tool_call_stream_tokens: dict[int, int]
    # Per-index wall-clock generation state for tool calls still streaming args
    _tool_call_started_at: dict[int, float]
    _tool_call_generating_timers: dict[int, object]
    _tool_call_saw_delta: set[int]
    # Silence watchdog: some providers buffer whole tool calls and emit them in
    # one burst after generation, so no deltas arrive during the generation
    # window; a ticking "generating (Ns)" line covers those silent gaps.
    _last_stream_activity: float
    _silence_watchdog: object

    def _setup_event_handlers(self) -> None:
        """Subscribe this screen to relevant events."""
        self._events = self._event_bus.bind(self)
        # Baseline the sidebar layout against the config the screen was
        # composed from. session.config is mutated *before* ConfigReloadedEvent
        # fires, so a lazily-adopted baseline would swallow the first live
        # change after startup (e.g. toggling position on the first save).
        self._sidebar_layout_snapshot_value = MainScreenEventHandler._sidebar_layout_snapshot(
            self._session.config.ui.sidebar
        )

    def on_unmount(self) -> None:
        """Unsubscribe all event handlers and stop timers to prevent leaks."""
        self._stop_silence_watchdog(hide_status=False)
        self._reset_tool_call_progress_state()
        if hasattr(self, "_events"):
            self._events.unsubscribe_all()

    def _get_chat_view(self) -> ChatView:
        """Return the mounted ChatView, caching the lookup to avoid DOM queries per token."""
        cached_view = getattr(self, "_cached_chat_view", None)
        if cached_view is not None:
            return cached_view
        chat_view = self.query_one(ChatView)
        if getattr(self, "is_mounted", False):
            self._cached_chat_view = chat_view
        return chat_view

    @listen
    def _on_text_delta(self, event: TextDeltaEvent) -> None:
        """Handle text delta events."""
        self._note_stream_activity()
        self._get_chat_view().append_text_delta(event.delta)

    @listen
    def _on_reasoning_delta(self, event: ReasoningDeltaEvent) -> None:
        """Handle reasoning delta events."""
        self._note_stream_activity()
        self._get_chat_view().append_reasoning_delta(event.delta)

    @listen
    def _on_hint(self, event: HintEvent) -> None:
        """Display a startup hint in the chat area."""
        self.query_one(ChatView).add_hint(event.text, event.icon)

    @listen
    def _on_error(self, event: ErrorEvent) -> None:
        """Handle error events."""
        self.query_one(ChatView).add_error(event.message)
        self.app.debug_log(f"[ERROR] {event.message}")
        if getattr(self, "_stream_state", None) == "launching":
            self._reset_streaming_ui_state(clear_worker=True)

    @listen
    def _on_retry(self, event: RetryEvent) -> None:
        """Handle retry events."""
        self.query_one(ChatView).show_retry_status(event.message, event.delay)

    @listen
    def _on_tool_result(self, event: ToolResultEvent) -> None:
        """Handle tool result events."""
        self.query_one(ChatView).add_tool_result(
            event.name,
            event.content,
            event.description,
            event.arguments,
            event.consecutive_failures,
            tool_call_id=event.tool_call_id,
        )

    @listen
    def _on_streaming_started(self, event: StreamingStartedEvent) -> None:
        """Handle streaming started events."""
        if hasattr(self, "_mark_stream_active"):
            self._mark_stream_active()
        else:
            self._streaming = True
        self._reset_tool_call_progress_state()
        self._last_stream_activity = time.monotonic()
        self._start_silence_watchdog()
        self.query_one(InputBar).set_streaming(True)
        model_identifier = self._session.config.llm.model
        self.query_one(ChatView).start_assistant_message(model_id=model_identifier)

    # Silence beyond this (seconds) is treated as "provider is generating but
    # buffering" and gets the ticking generating indicator.
    _SILENCE_THRESHOLD_SECONDS = 2.0

    def _start_silence_watchdog(self) -> None:
        if self._silence_watchdog is not None:
            return

        def _tick() -> None:
            if not self._streaming:
                return
            silent_for = time.monotonic() - self._last_stream_activity
            try:
                chat = self.query_one(ChatView)
            except NoMatches:
                return
            if silent_for >= self._SILENCE_THRESHOLD_SECONDS:
                chat.show_generating_status(silent_for)
            else:
                chat.hide_generating_status()

        self._silence_watchdog = self.set_interval(1.0, _tick)

    def _stop_silence_watchdog(self, *, hide_status: bool = True) -> None:
        if self._silence_watchdog is not None:
            with contextlib.suppress(Exception):
                self._silence_watchdog.stop()
            self._silence_watchdog = None
        if hide_status:
            with contextlib.suppress(NoMatches):
                self.query_one(ChatView).hide_generating_status()

    def _note_stream_activity(self) -> None:
        """Record that a delta just arrived (resets the silence watchdog)."""
        self._last_stream_activity = time.monotonic()

    # Minimum interval / token jump between live tool-call progress UI updates
    # so small high-frequency SSE chunks don't repaint on every token.
    _TOOL_PROGRESS_THROTTLE_SECONDS = 0.08
    _TOOL_PROGRESS_TOKEN_JUMP = 32

    def _reset_tool_call_progress_state(self) -> None:
        """Clear per-stream tool-call progress tracking (indices restart at 0 each turn)."""
        for timer in self._tool_call_generating_timers.values():
            with contextlib.suppress(Exception):
                timer.stop()
        self._tool_call_generating_timers.clear()
        self._tool_call_stream_tokens.clear()
        last_ui_update = getattr(self, "_tool_call_last_ui_update", None)
        if isinstance(last_ui_update, dict):
            last_ui_update.clear()
        last_ui_tokens = getattr(self, "_tool_call_last_ui_tokens", None)
        if isinstance(last_ui_tokens, dict):
            last_ui_tokens.clear()
        self._tool_call_started_at.clear()
        self._tool_call_saw_delta.clear()

    def _start_tool_call_generating_timer(self, index: int) -> None:
        """Begin ticking an elapsed-time indicator for a tool call that is slow to stream.

        Providers like oMLX buffer the whole tool-call payload into a single
        SSE chunk, so a token count has nothing to tick between. After a short
        grace period without deltas, show wall-clock generation time instead so
        the placeholder never looks hung.
        """
        self._stop_tool_call_generating_timer(index)
        self._tool_call_started_at[index] = time.monotonic()
        self._tool_call_saw_delta.discard(index)

        def _tick() -> None:
            if index in self._tool_call_generating_timers and index not in self._tool_call_saw_delta:
                elapsed = time.monotonic() - self._tool_call_started_at.get(index, time.monotonic())
                with contextlib.suppress(NoMatches):
                    self.query_one(ChatView).update_tool_call_generating(index, elapsed)

        timer = self.set_interval(1.0, _tick)
        self._tool_call_generating_timers[index] = timer

    def _stop_tool_call_generating_timer(self, index: int) -> None:
        timer = self._tool_call_generating_timers.pop(index, None)
        if timer is not None:
            with contextlib.suppress(Exception):
                timer.stop()

    @listen
    def _on_tool_call_done(self, event: ToolCallDoneEvent) -> None:
        """Stop progress tracking once a tool call's arguments are complete."""
        call_index = event.tool_call.index
        self._stop_tool_call_generating_timer(call_index)
        final_tokens = self._tool_call_stream_tokens.get(call_index)
        last_ui_tokens = getattr(self, "_tool_call_last_ui_tokens", None)
        if final_tokens is not None and (
            not isinstance(last_ui_tokens, dict) or last_ui_tokens.get(call_index) != final_tokens
        ):
            if isinstance(last_ui_tokens, dict):
                last_ui_tokens[call_index] = final_tokens
            with contextlib.suppress(NoMatches):
                self._get_chat_view().update_tool_call_progress(call_index, final_tokens)

    @listen
    def _on_streaming_finished(self, event: StreamingFinishedEvent) -> None:
        """Handle streaming finished events."""
        if hasattr(self, "_reset_streaming_ui_state"):
            self._reset_streaming_ui_state(clear_worker=True)
        else:
            self._streaming = False
            self._stream_worker = None
            self._stop_silence_watchdog()
            self._reset_tool_call_progress_state()
            self.query_one(InputBar).set_streaming(False)
        chat = self.query_one(ChatView)
        chat.remove_retry_status()
        chat.finish_assistant_message()
        # Refresh sidebar
        sidebar_list = self.query(Sidebar)
        if sidebar_list:
            sidebar_list.first().refresh_all()

        # Process queued inputs
        if self._input_queue:
            next_event = self._input_queue.popleft()
            remaining_text = f" ({len(self._input_queue)} remaining)" if self._input_queue else ""
            notification_message = f"Processing queued prompt...{remaining_text}"
            self._debug_widget.write(f"[NOTIFY] {notification_message}")
            self.notify(notification_message, severity="information")
            self._process_input(next_event)

    @listen
    def _on_tool_execution_started(self, event: ToolExecutionStartedEvent) -> None:
        self.query_one(ChatView).add_tool_status(
            event.tool_name, event.description, event.arguments, index=event.tool_call_index
        )

    @listen
    def _on_tool_call_start(self, event: ToolCallStartEvent) -> None:
        self._note_stream_activity()
        self.query_one(ChatView).add_tool_placeholder(event.index, event.name, tool_call_id=event.id)
        self._start_tool_call_generating_timer(event.index)

    @listen
    def _on_tool_call_delta(self, event: ToolCallDeltaEvent) -> None:
        """Show a live token count while a tool call's arguments are still streaming.

        Argument generation for large payloads (file writes, long commands)
        can run tens of seconds with no visible output; without this the
        placeholder sits static and looks hung. The count is replaced by the
        real argument summary once execution starts. On providers that buffer
        the whole payload into one chunk the first delta cancels the elapsed
        timer and lands the final count immediately.
        """
        self._note_stream_activity()
        self._tool_call_saw_delta.add(event.index)
        self._stop_tool_call_generating_timer(event.index)
        delta_len = len(event.arguments_delta)
        delta_tokens = max(1, (delta_len + 3) // 4) if delta_len else 0
        token_estimate = self._tool_call_stream_tokens.get(event.index, 0) + delta_tokens
        self._tool_call_stream_tokens[event.index] = token_estimate

        last_ui_update = getattr(self, "_tool_call_last_ui_update", None)
        if not isinstance(last_ui_update, dict):
            last_ui_update = {}
            self._tool_call_last_ui_update = last_ui_update
        last_ui_tokens = getattr(self, "_tool_call_last_ui_tokens", None)
        if not isinstance(last_ui_tokens, dict):
            last_ui_tokens = {}
            self._tool_call_last_ui_tokens = last_ui_tokens

        now = time.monotonic()
        previous_emit_time = last_ui_update.get(event.index)
        previous_emit_tokens = last_ui_tokens.get(event.index, 0)
        if (
            previous_emit_time is None
            or (now - previous_emit_time) >= self._TOOL_PROGRESS_THROTTLE_SECONDS
            or (token_estimate - previous_emit_tokens) >= self._TOOL_PROGRESS_TOKEN_JUMP
        ):
            last_ui_update[event.index] = now
            last_ui_tokens[event.index] = token_estimate
            self._get_chat_view().update_tool_call_progress(event.index, token_estimate)

    def _cancelled_request_ids(self) -> deque[str]:
        """Return bounded deque of confirmation request IDs cancelled before push."""
        cancelled = getattr(self, "_cancelled_confirmation_ids", None)
        if cancelled is None:
            cancelled = deque(maxlen=64)
            self._cancelled_confirmation_ids = cancelled
        return cancelled

    def _push_screen_later(self, screen_factory: Callable[[], Any], *, request_id: str | None = None) -> None:
        """Schedule a screen push on the UI thread.

        ``screen_factory`` is invoked at push time (inside ``call_later``), so
        the screen is constructed in the app's UI context rather than on
        whatever thread published the event. When ``request_id`` is provided,
        a cancellation that arrived before the deferred callback ran skips the
        push instead of stranding a zombie confirmation modal.
        """

        def _push_if_active() -> None:
            if request_id is not None:
                cancelled = MainScreenEventHandler._cancelled_request_ids(self)
                if request_id in cancelled:
                    cancelled.remove(request_id)
                    return
            self.app.push_screen(screen_factory())

        self.call_later(_push_if_active)

    @listen
    def _on_tool_confirmation_request(self, event: ToolConfirmationRequestEvent) -> None:
        """Handle human approval request for sensitive tools."""
        # Prefer the reason attached by the executor; re-derive only if an
        # emitter left it empty.
        reason = event.reason or explain_confirmation(self._session.config, event.tool_name, event.arguments)
        self._push_screen_later(
            lambda: ToolConfirmationScreen(
                event.request_id, event.tool_name, event.arguments, self._event_bus, reason=reason
            ),
            request_id=event.request_id,
        )

    @listen
    def _on_tool_confirmation_cancelled(self, event: ToolConfirmationCancelledEvent) -> None:
        """Dismiss or cancel the confirmation modal when its request times out or is cancelled.

        If the modal is currently on top, pop it immediately. If it is buried
        in the stack, mark it cancelled so it cannot submit a stale approval and
        auto-dismisses when uncovered. If it has not been pushed yet (still
        queued in ``call_later``), record its ID so the deferred push is skipped.
        """
        screen_stack = getattr(self.app, "screen_stack", None)
        candidates = screen_stack if screen_stack else (self.app.screen,)
        for stack_screen in candidates:
            if isinstance(stack_screen, _CONFIRMATION_SCREEN_TYPES) and stack_screen.request_id == event.request_id:
                stack_screen.mark_cancelled()
                if stack_screen is self.app.screen:
                    with contextlib.suppress(Exception):
                        self.app.pop_screen()
                return
        cancelled = MainScreenEventHandler._cancelled_request_ids(self)
        if event.request_id not in cancelled:
            cancelled.append(event.request_id)

    @listen
    def _on_multiple_choice_request(self, event: MultipleChoiceRequestEvent) -> None:
        """Handle human multiple choice question request."""
        self._push_screen_later(
            lambda: MultipleChoiceScreen(event.request_id, event.question, event.options, self._event_bus),
            request_id=event.request_id,
        )

    @listen
    def _on_edit_proposal(self, event: EditProposalEvent) -> None:
        """Handle request for file edit approval with diff."""
        self._push_screen_later(lambda: EditConfirmationScreen(event, self._event_bus), request_id=event.request_id)

    @listen
    def _on_write_proposal(self, event: WriteProposalEvent) -> None:
        """Handle request for new file write approval with content preview."""
        self._push_screen_later(lambda: WriteConfirmationScreen(event, self._event_bus), request_id=event.request_id)

    @listen
    def _on_append_proposal(self, event: AppendProposalEvent) -> None:
        """Handle request for file append approval with content preview."""
        self._push_screen_later(lambda: AppendConfirmationScreen(event, self._event_bus), request_id=event.request_id)

    @listen
    def _on_python_exec_proposal(self, event: PythonExecProposalEvent) -> None:
        """Handle request for Python code execution approval with code preview."""
        self._push_screen_later(
            lambda: PythonExecConfirmationScreen(event, self._event_bus),
            request_id=event.request_id,
        )

    @listen
    def _on_primer_screen_request(self, event: PrimerScreenRequest) -> None:
        """Handle request to open the project primer screen."""
        self._push_screen_later(lambda: PrimerScreen(self._session))

    @listen
    def _on_context_updated(self, event: ContextUpdatedEvent) -> None:
        """Handle context updated events."""
        # Sidebar will refresh via StatsUpdatedEvent
        if getattr(event, "full_chat_restored", False):
            chat = self.query_one(ChatView)
            chat.clear()
            self._replay_context(chat)

    @staticmethod
    def _message_text(message: dict[str, Any]) -> str:
        """Extract displayable text from a message (handles list content parts)."""
        raw_content = message.get("content", "")
        if isinstance(raw_content, list):
            return " ".join(part.get("text", "") for part in raw_content if isinstance(part, dict))
        return raw_content or ""

    def _replay_context(self, chat: ChatView) -> None:
        """Replay the persisted conversation into the chat view.

        Source is the full-fidelity transcript (falling back to the LLM
        working set for contexts built before transcript mirroring existed).
        Messages older than the chat's scrollback window are skipped;
        messages inside the window but beyond the live keep-window are
        mounted as pre-flattened read-only statics (fast path — no live
        widget construction); only the newest keep-window messages are built
        as live interactive widgets. Tool calls are tracked by tool_call_id
        across the WHOLE transcript so tool results anywhere in the window
        match back to their arguments.
        """
        context = self._session.context
        replay_source = context.transcript or context.messages
        window_start = max(0, len(replay_source) - chat.max_scrollback)
        live_start = max(window_start, len(replay_source) - chat.keep_window)

        pending_tool_calls: dict[str, dict[str, Any]] = {}
        for index, message in enumerate(replay_source):
            try:
                role = message.get("role", "unknown")
                content = self._message_text(message)
                in_window = index >= window_start
                live = index >= live_start
                if role == "user":
                    if live:
                        chat.add_user_message(content)
                    elif in_window:
                        self._mount_flattened(chat, message)
                elif role == "assistant":
                    self._track_tool_calls(message, pending_tool_calls)
                    if live:
                        self._replay_assistant_message(chat, message, content)
                    elif in_window:
                        self._mount_flattened(chat, message)
                elif role == "tool":
                    call_arguments = self._match_tool_arguments(message, pending_tool_calls)
                    if live:
                        self._replay_tool_message(chat, message, call_arguments)
                    elif in_window:
                        self._mount_flattened(chat, message, call_arguments)
                elif role == "system":
                    if live:
                        chat.add_system_message(content)
                    elif in_window:
                        self._mount_flattened(chat, message)
            except Exception as replay_error:
                self._debug_widget.write(f"MESSAGE REPLAY ERROR: {type(replay_error).__name__}: {replay_error!s}")
                self._debug_widget.write(f"TRACEBACK: {traceback.format_exc()}")
        chat.snap_to_latest()

    def _track_tool_calls(self, message: dict[str, Any], pending_tool_calls: dict[str, dict[str, Any]]) -> None:
        """Remember an assistant message's tool calls by id for later result matching."""
        for tool_call in message.get("tool_calls", []):
            tool_call_id = tool_call.get("id")
            if tool_call_id:
                pending_tool_calls[tool_call_id] = tool_call

    def _match_tool_arguments(self, message: dict[str, Any], pending_tool_calls: dict[str, dict[str, Any]]) -> str:
        """Pop the matched tool-call arguments for a tool-result message."""
        tool_call_identifier = message.get("tool_call_id")
        if tool_call_identifier and tool_call_identifier in pending_tool_calls:
            function_dict = pending_tool_calls[tool_call_identifier].get("function", {})
            del pending_tool_calls[tool_call_identifier]
            return function_dict.get("arguments", "")
        return ""

    def _mount_flattened(self, chat: ChatView, message: dict[str, Any], tool_arguments: str = "") -> None:
        """Mount a transcript message as a pre-flattened read-only static."""
        flattened = flatten_message(message, tool_arguments)
        if flattened is not None:
            chat.add_flattened_message(flattened)

    def _replay_assistant_message(
        self,
        chat: ChatView,
        message: dict[str, Any],
        content: str,
    ) -> None:
        """Replay one assistant message live: reasoning, text, and tool-call status lines."""
        chat.start_assistant_message(loading=False)
        reasoning = message.get("reasoning_content")
        if reasoning:
            chat.append_reasoning_delta(reasoning)
        if content:
            chat.append_text_delta(content)
        for call_index, tool_call in enumerate(message.get("tool_calls", [])):
            tool_call_id = tool_call.get("id")
            function_info = tool_call.get("function", {})
            chat.add_tool_status(
                tool_name=function_info.get("name", "unknown"),
                description="",
                arguments=function_info.get("arguments", ""),
                index=call_index,
                tool_call_id=tool_call_id,
            )
        chat.finish_assistant_message()

    def _replay_tool_message(
        self,
        chat: ChatView,
        message: dict[str, Any],
        call_arguments: str,
    ) -> None:
        """Replay one tool-result message live, with its matched call arguments."""
        chat.add_tool_result(
            message.get("name", "unknown"),
            message.get("content", ""),
            description="",
            arguments=call_arguments,
            consecutive_failures=0,
            tool_call_id=message.get("tool_call_id"),
        )

    @listen
    def _on_model_switched(self, event: ModelSwitchedEvent) -> None:
        """Handle model switched events."""
        self.query_one(ChatView).add_system_message(f"Model switched to {event.model_id}")

        # Return focus to input bar after switching models
        def focus_input() -> None:
            with contextlib.suppress(Exception):
                self.query_one(InputBar).focus()

        self.call_later(focus_input)

    def _compaction_call_id_queue(self) -> deque[str]:
        call_id_queue = getattr(self, "_compaction_call_ids", None)
        if call_id_queue is None:
            call_id_queue = deque()
            self._compaction_call_ids = call_id_queue
        return call_id_queue

    @listen
    def _on_compaction_started(self, event: CompactionStartedEvent) -> None:
        """Render context compaction start inline as a tool call."""
        compaction_call_id = f"compact_{uuid.uuid4().hex[:8]}"
        call_id_queue = self._compaction_call_id_queue()
        call_id_queue.append(compaction_call_id)
        self._compaction_call_id = compaction_call_id
        self._is_compacting = True
        self.query_one(ChatView).add_tool_status(
            "compact_context",
            description="",
            arguments=json.dumps({"tokens": event.original_token_count}),
            index=-1,
            tool_call_id=compaction_call_id,
        )

    @listen
    def _on_compaction_completed(self, event: CompactionCompletedEvent) -> None:
        """Render context compaction completion inline as a tool result."""
        call_id_queue = self._compaction_call_id_queue()
        compaction_call_id = call_id_queue.popleft() if call_id_queue else getattr(self, "_compaction_call_id", None)
        self._compaction_call_id = call_id_queue[0] if call_id_queue else None
        self._is_compacting = bool(call_id_queue)
        self.query_one(ChatView).add_tool_result(
            "compact_context",
            event.summary,
            description="",
            arguments=json.dumps(
                {
                    "previous_token_count": event.previous_token_count,
                    "new_token_count": event.new_token_count,
                    "tokens_reclaimed": event.tokens_reclaimed,
                }
            ),
            consecutive_failures=0,
            tool_call_id=compaction_call_id,
        )

    @listen
    def _on_compaction_failed(self, event: CompactionFailedEvent) -> None:
        """Render context compaction failure or skip inline as a tool result."""
        call_id_queue = self._compaction_call_id_queue()
        compaction_call_id = call_id_queue.popleft() if call_id_queue else getattr(self, "_compaction_call_id", None)
        self._compaction_call_id = call_id_queue[0] if call_id_queue else None
        self._is_compacting = bool(call_id_queue)
        self.query_one(ChatView).add_tool_result(
            "compact_context",
            event.reason,
            description="",
            arguments=json.dumps({"reason": event.reason}),
            consecutive_failures=1,
            tool_call_id=compaction_call_id,
        )

    @listen
    def _on_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        """Rebuild the sidebar only when its layout-affecting config changed."""
        self.call_later(self._rebuild_sidebar_if_changed)
        self.call_later(self._apply_scrollback_limit)

    def _apply_scrollback_limit(self) -> None:
        """Hot-apply ui.scrollback_limit so edits take effect without a restart."""
        if not self.is_mounted:
            return
        try:
            chat = self.query_one(ChatView)
        except NoMatches:
            return
        with contextlib.suppress(Exception):
            chat.apply_max_scrollback(self._session.config.ui.scrollback_limit)

    @staticmethod
    def _sidebar_layout_snapshot(sidebar_config) -> tuple[str, int, tuple[str, ...]]:
        """The sidebar config values that affect layout; changes need a remount."""
        return (sidebar_config.position, sidebar_config.width, tuple(sidebar_config.panels))

    def _rebuild_sidebar_if_changed(self) -> None:
        """Remount the sidebar only when position/width/panel list actually changed.

        A full remove-and-remount on every config save makes the sidebar
        visibly disappear and reappear even when nothing layout-related was
        edited; theme-only or stats-only changes should be no-ops here.
        """
        if not self.is_mounted:
            return
        current_snapshot = MainScreenEventHandler._sidebar_layout_snapshot(self._session.config.ui.sidebar)
        previous_snapshot = getattr(self, "_sidebar_layout_snapshot_value", current_snapshot)
        if previous_snapshot == current_snapshot:
            return
        self._sidebar_layout_snapshot_value = current_snapshot
        self._rebuild_sidebar()

    def _rebuild_sidebar(self) -> None:
        """Remove the existing sidebar and mount a fresh one from updated config."""
        layout = self.query_one("#main-layout")
        # Remove old sidebar if present
        for old_sidebar in self.query(Sidebar):
            old_sidebar.remove()
        # Mount a new one if panels are configured and the sidebar is enabled
        if Sidebar.should_render(self._session.config.ui.sidebar):
            new_sidebar = Sidebar(
                session=self._session,
                event_bus=self._event_bus,
            )
            layout.mount(new_sidebar)
