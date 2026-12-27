"""Lock-free stream-buffer holder for the web bridge.

Owns the thought/response delta accumulators, the stream sequence counter,
and the ~30ms coalescing flush timer. The flush machinery is moved here
verbatim from ``EventBridge``; it reaches the outside world only through the
collaborators injected at construction (the shared state lock, the history
deque, a listener predicate, and a wire-dispatch callable), so the module
stays testable and free of bridge imports.

Lock discipline mirrors the original methods exactly: ``schedule_flush``,
``schedule_flush_on_loop``, ``flush_pending``, and ``reset`` acquire the
injected ``_state_lock`` around their critical sections, and nothing else
does. No new per-object lock is created.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

_STREAM_FLUSH_INTERVAL_S = 0.03


class StreamBuffers:
    """Thought/response accumulators plus the coalescing flush timer."""

    def __init__(
        self,
        *,
        state_lock: threading.RLock,
        history: deque[dict[str, Any]],
        has_listeners: Callable[[], bool],
        dispatch_message: Callable[[str], None],
        resolve_target_loop: Callable[[], asyncio.AbstractEventLoop | None],
        resolve_target_loop_locked: Callable[[], asyncio.AbstractEventLoop | None],
    ) -> None:
        self._state_lock = state_lock
        self._history = history
        self._has_listeners = has_listeners
        self._dispatch_message = dispatch_message
        self._resolve_target_loop = resolve_target_loop
        self._resolve_target_loop_locked = resolve_target_loop_locked
        self.stream_sequence: int = 0
        self.active_thought_stream_id: str | None = None
        self.active_thought_parts: list[str] = []
        self.pending_thought_deltas: list[str] = []
        self.active_thought_entry: dict[str, Any] | None = None
        self.active_response_stream_id: str | None = None
        self.active_response_parts: list[str] = []
        self.pending_response_deltas: list[str] = []
        self.active_response_entry: dict[str, Any] | None = None
        self._flush_handle: asyncio.TimerHandle | None = None
        self._flush_scheduled: bool = False

    def _cancel_timer_handle(self, flush_handle: asyncio.TimerHandle | None) -> None:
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

    def schedule_flush(self) -> None:
        """Coalesce high-frequency token deltas into ~30ms incremental flushes."""
        flush_now = False
        with self._state_lock:
            if self._flush_handle is not None or self._flush_scheduled:
                return
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            if running_loop is not None and not running_loop.is_closed():
                self._flush_scheduled = True
                self._flush_handle = running_loop.call_later(
                    _STREAM_FLUSH_INTERVAL_S,
                    self.flush_pending,
                )
                return

            target_loop = self._resolve_target_loop_locked()
            if target_loop is not None:
                try:
                    self._flush_scheduled = True
                    target_loop.call_soon_threadsafe(self.schedule_flush_on_loop, target_loop)
                    return
                except RuntimeError:
                    self._flush_scheduled = False

            flush_now = True

        if flush_now:
            self.flush_pending()

    def schedule_flush_on_loop(self, target_loop: asyncio.AbstractEventLoop) -> None:
        with self._state_lock:
            if (
                target_loop.is_closed()
                or self._flush_handle is not None
                or not self._flush_scheduled
                or (not self.pending_thought_deltas and not self.pending_response_deltas)
            ):
                self._flush_scheduled = False
                return
            self._flush_handle = target_loop.call_later(
                _STREAM_FLUSH_INTERVAL_S,
                self.flush_pending,
            )

    def flush_pending(self, *, dispatch: bool = True) -> None:
        """Flush buffered reasoning/response deltas once to history and connected clients."""
        wire_messages: list[str] = []
        now_iso = datetime.now(UTC).isoformat()

        with self._state_lock:
            flush_handle = self._flush_handle
            self._flush_handle = None
            self._flush_scheduled = False
            has_listeners = self._has_listeners()
            for stream_kind in ("thought", "assistant"):
                if stream_kind == "thought":
                    stream_id = self.active_thought_stream_id
                    all_parts = self.active_thought_parts
                    pending_deltas = self.pending_thought_deltas
                    history_entry = self.active_thought_entry
                else:
                    stream_id = self.active_response_stream_id
                    all_parts = self.active_response_parts
                    pending_deltas = self.pending_response_deltas
                    history_entry = self.active_response_entry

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
                        self.active_thought_entry = history_entry
                    else:
                        self.active_response_entry = history_entry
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

    def reset(self, *, flush: bool = True) -> None:
        """Reset active thought/response accumulators at turn or clear boundaries."""
        flush_handle: asyncio.TimerHandle | None = None
        if flush:
            self.flush_pending(dispatch=True)
        with self._state_lock:
            if not flush:
                flush_handle = self._flush_handle
                self._flush_handle = None
                self._flush_scheduled = False
            self.active_thought_stream_id = None
            self.active_thought_parts.clear()
            self.pending_thought_deltas.clear()
            self.active_thought_entry = None
            self.active_response_stream_id = None
            self.active_response_parts.clear()
            self.pending_response_deltas.clear()
            self.active_response_entry = None
        if flush_handle is not None:
            self._cancel_timer_handle(flush_handle)
