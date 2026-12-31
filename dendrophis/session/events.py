"""Event handlers for Session."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dendrophis.caching.understanding import UnderstandingPhaseDetector
from dendrophis.config.loader import ConfigLoader
from dendrophis.context.manager import ContextManager
from dendrophis.events import (
    CancelStreamingRequest,
    CompactRequest,
    ConfigChangeRequest,
    ContextUpdatedEvent,
    ErrorEvent,
    EventBus,
    MemoryRecallRequestEvent,
    ModelSwitchRequest,
    PrimerInjectRequest,
    PrimerLoadRequest,
    ReasoningEffortChangedEvent,
    ReasoningEffortChangeRequest,
    SendMessageRequest,
    SessionLoadRequest,
    SessionResetRequest,
    SessionSaveRequest,
    StatsUpdatedEvent,
    TemperatureChangedEvent,
    TemperatureChangeRequest,
    ToolConfirmationResponseEvent,
    TrackFileRequest,
    UntrackFileRequest,
    listen,
)
from dendrophis.llm.client import LLMClient

if TYPE_CHECKING:
    from dendrophis.session.session import Session, SessionStats

# Exact-repeat suppression window for inbound messages: identical text within
# this many seconds is treated as a duplicate delivery and skipped.
_MESSAGE_DEDUPE_WINDOW_S = 5.0


class SessionEventHandler:
    """Handles event bus subscriptions and request handling for Session."""

    def __init__(
        self,
        session: Session,
        event_bus: EventBus,
        config_loader: ConfigLoader,
        context: ContextManager,
        llm: LLMClient,
        stats: SessionStats,
        understanding_detector: UnderstandingPhaseDetector,
        debug_logger: Callable[[str], None] | None,
        stream_lock: threading.Lock,
        cancel_flag: threading.Event,
        pending_confirmations: dict[str, bool],
        confirmation_results: dict[str, bool],
    ) -> None:
        self._session = session
        self._event_bus = event_bus
        self._config_loader = config_loader
        self._context = context
        self._llm = llm
        self._stats = stats
        self._understanding_detector = understanding_detector
        self._debug_logger = debug_logger
        self._stream_lock = stream_lock
        self._cancel_flag = cancel_flag
        self._pending_confirmations = pending_confirmations
        self._confirmation_results = confirmation_results
        # Last accepted message text + monotonic receive time for duplicate
        # suppression: identical text within the window is a re-delivery.
        self._last_message_text = ""
        self._last_message_at = 0.0

        self._subscribe_to_events()

    def _subscribe_to_events(self) -> None:
        """Subscribe to all request events from the event bus."""
        self._events = self._event_bus.bind(self)

    def close(self) -> None:
        """Unsubscribe all event handlers to prevent memory leaks."""
        self._events.unsubscribe_all()

    def _emit(self, event: Any) -> None:
        """Publish an event to the event bus."""
        if self._event_bus:
            self._event_bus.publish(event)

    # -- Event handlers -----------------------------------------------------------

    @listen
    def _on_confirmation_response(self, event: ToolConfirmationResponseEvent) -> None:
        """Handle human approval response."""
        executor = getattr(self._session, "_tool_executor_session", None)
        if executor is not None and hasattr(executor, "respond_to_confirmation"):
            executor.respond_to_confirmation(event.request_id, event.approved)
        else:
            self._confirmation_results[event.request_id] = event.approved

    @listen
    def _on_model_switch_request(self, event: ModelSwitchRequest) -> None:
        """Handle model switch request from UI."""
        self._session.switch_model(event.model_id)

    @listen
    async def _on_memory_recall_request(self, event: MemoryRecallRequestEvent) -> None:
        """Force a memory association right now (the /recall slash command) off the event loop."""
        recall_async = getattr(self._session, "recall_memory_async", None)
        if callable(recall_async):
            await recall_async(event.trigger)
        else:
            await asyncio.to_thread(self._session.recall_memory, event.trigger)

    @listen
    def _on_temperature_change_request(self, event: TemperatureChangeRequest) -> None:
        """Handle temperature change request from UI."""
        self._session.set_llm_sampling_param("temperature", event.temperature)
        self._emit(TemperatureChangedEvent(temperature=event.temperature))

    @listen
    def _on_reasoning_effort_change_request(self, event: ReasoningEffortChangeRequest) -> None:
        """Handle reasoning effort change request from UI."""
        self._session.set_llm_sampling_param("reasoning_effort", event.reasoning_effort)
        self._emit(ReasoningEffortChangedEvent(reasoning_effort=event.reasoning_effort))

    @listen
    def _on_session_reset_request(self, event: SessionResetRequest) -> None:
        """Handle session reset request from UI."""
        if self._session.is_streaming():
            self._emit(ErrorEvent(message="Cannot reset session while streaming — cancel the turn first."))
            return
        self._session.reset()

        self._emit(
            ContextUpdatedEvent(
                token_count=self._context.token_count,
                token_pct=self._context.token_pct,
                turn_count=self._context.get_turn_count(),
                full_chat_restored=False,
            )
        )
        self._emit(
            StatsUpdatedEvent(
                prompt_tokens=self._stats.prompt_tokens,
                completion_tokens=self._stats.completion_tokens,
                total_cost_usd=self._stats.total_cost_usd,
                tokens_per_sec=0.0,
                time_to_first_token=0.0,
                cached_tokens=self._stats.cached_tokens,
            )
        )

    @listen
    async def _on_send_message_request(self, event: SendMessageRequest) -> None:
        """Handle send message request from UI."""
        message_text = event.text
        now_monotonic = time.monotonic()
        if (
            message_text
            and message_text == self._last_message_text
            and now_monotonic - self._last_message_at < _MESSAGE_DEDUPE_WINDOW_S
        ):
            return
        self._last_message_text = message_text
        self._last_message_at = now_monotonic
        await self._session.send_message(message_text, images=event.images)

    @listen
    def _on_session_save_request(self, event: SessionSaveRequest) -> None:
        """Handle session save request from UI."""
        target_path = Path(event.path) if event.path else None
        self._session.save_session(target_path=target_path)

    @listen
    def _on_session_load_request(self, event: SessionLoadRequest) -> None:
        """Handle session load request from UI."""
        if self._session.is_streaming():
            self._emit(ErrorEvent(message="Cannot load session while streaming — cancel the turn first."))
            return
        self._session.load_session(event.path, fork=event.fork)

    @listen
    async def _on_compact_request(self, event: CompactRequest) -> None:
        """Handle compaction request from UI."""
        await self._session.compact()

    @listen
    def _on_primer_load_request(self, event: PrimerLoadRequest) -> None:
        """Handle primer load request from UI."""
        self._session.load_project_primer()

    @listen
    def _on_primer_inject_request(self, event: PrimerInjectRequest) -> None:
        """Handle primer inject request from UI."""
        self._session.inject_primer_files()

    @listen
    def _on_config_change_request(self, event: ConfigChangeRequest) -> None:
        """Handle generic config change request from UI."""
        self._config_loader.set_llm_value(event.key, event.value)
        self._session.apply_loaded_config(external=False)

    @listen
    def _on_cancel_streaming_request(self, event: CancelStreamingRequest) -> None:
        """Handle cancel streaming request from UI."""
        self._session.cancel_streaming()

    @listen
    def _on_track_file_request(self, event: TrackFileRequest) -> None:
        """Handle track file request from UI."""
        self._session.track_file(event.path)

    @listen
    def _on_untrack_file_request(self, event: UntrackFileRequest) -> None:
        """Handle untrack file request from UI."""
        self._session.untrack_file(event.path)
