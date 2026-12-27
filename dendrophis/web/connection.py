"""WebSocket/SSE client registry and message-dispatch machinery for the web bridge.

Extracted from bridge.py (Phase A step 2 of the bridge split). The registry owns
the client sets, per-client send queues and drainer tasks, SSE queues, the bound
event loop, and the EventBus subscription list. It owns no lock of its own: the
single shared RLock created by the bridge is injected here and taken at exactly
the points the original EventBridge methods locked. The send-timeout and
queue-cap tuning knobs stay in bridge.py (the web tests monkeypatch them there)
and are passed in at construction time.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import threading
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from dendrophis.events.bus import Subscription

logger = logging.getLogger(__name__)


class _ClientConnectionState(StrEnum):
    PAUSED = "paused"
    ACTIVE = "active"
    CLOSING = "closing"


class ConnectionRegistry:
    """Connected-client registry, per-client send queues, and dispatch machinery.

    Lock-free data holder: every mutating method takes the injected shared RLock
    exactly where the original bridge methods locked, and methods the bridge
    calls while already holding that lock (``register``, ``add_sse_queue``) rely
    on RLock reentrancy rather than re-locking around the caller.
    """

    def __init__(
        self,
        *,
        state_lock: threading.RLock,
        event_bus_provider: Callable[[], Any],
        send_timeout_s: float,
        client_queue_max: int,
    ) -> None:
        self._state_lock = state_lock
        self._event_bus_provider = event_bus_provider
        self._send_timeout_s = send_timeout_s
        self._client_queue_max = client_queue_max
        self._clients: set[Any] = set()
        self._paused_clients: set[Any] = set()
        self._client_states: dict[Any, _ClientConnectionState] = {}
        self._client_queues: dict[Any, deque[str]] = {}
        self._client_send_tasks: dict[Any, asyncio.Task[Any]] = {}
        self._sse_queues: set[asyncio.Queue[str | None]] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        # Keep strong refs to in-flight send/close tasks so they aren't GC'd mid-flight.
        self._send_tasks: set[asyncio.Task[Any]] = set()
        self._close_tasks: set[asyncio.Task[Any]] = set()
        self._subscriptions: list[Subscription] = []

    @property
    def loop(self) -> asyncio.AbstractEventLoop | None:
        """The event loop broadcasts are dispatched on, if bound and alive."""
        return self._loop

    @loop.setter
    def loop(self, candidate_loop: asyncio.AbstractEventLoop | None) -> None:
        self._loop = candidate_loop

    @property
    def clients(self) -> set[Any]:
        """The live connected-client set (bridge exposes it as ``_clients`` for tests)."""
        return self._clients

    @property
    def send_tasks(self) -> set[asyncio.Task[Any]]:
        """The live in-flight send-task set (bridge exposes it as ``_send_tasks``)."""
        return self._send_tasks

    def has_listeners(self) -> bool:
        """True when at least one WebSocket or SSE browser client is attached."""
        return bool(self._clients or self._sse_queues)

    def bind_loop(self, candidate_loop: asyncio.AbstractEventLoop | None) -> None:
        if candidate_loop is None or candidate_loop.is_closed():
            return
        with self._state_lock:
            self._loop = candidate_loop

    def resolve_target_loop_locked(self) -> asyncio.AbstractEventLoop | None:
        if self._loop is not None:
            if not self._loop.is_closed():
                return self._loop
            self._loop = None
        bus_loop = getattr(self._event_bus_provider(), "_loop", None)
        if bus_loop is not None and not bus_loop.is_closed():
            return bus_loop
        return None

    def resolve_target_loop(self) -> asyncio.AbstractEventLoop | None:
        with self._state_lock:
            return self.resolve_target_loop_locked()

    def register(self, websocket: Any, *, defer_drain: bool = False) -> None:
        """Add a connected client to the registry; caller must hold the state lock.

        When ``defer_drain`` is True the client starts paused so live broadcasts
        queue behind the initial snapshot until ``resume`` is invoked.
        """
        self._clients.add(websocket)
        self._client_queues.setdefault(websocket, deque())
        if defer_drain:
            self._paused_clients.add(websocket)
            self._client_states[websocket] = _ClientConnectionState.PAUSED
        else:
            self._paused_clients.discard(websocket)
            self._client_states[websocket] = _ClientConnectionState.ACTIVE

    def resume(self, websocket: Any) -> None:
        """Start draining queued live messages for a client after initial snapshot send."""
        should_drain = False
        with self._state_lock:
            if websocket not in self._clients:
                return
            self._paused_clients.discard(websocket)
            self._client_states[websocket] = _ClientConnectionState.ACTIVE
            should_drain = bool(self._client_queues.get(websocket))
        if should_drain:
            self.ensure_drainer(websocket)

    def send(self, websocket: Any, message: str) -> None:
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
            if len(client_queue) >= self._client_queue_max:
                overflowed = True
            else:
                client_queue.append(message)
                should_drain = self._client_states.get(websocket) is _ClientConnectionState.ACTIVE
        if overflowed:
            self.drop(websocket, close_code=1008, close_reason="Client queue overflow")
            return
        if should_drain:
            self.ensure_drainer(websocket)

    def send_error(self, websocket: Any, message: str) -> None:
        """Send an ERROR package to one client through its serialized drainer."""
        self.send(
            websocket,
            json.dumps(
                {
                    "type": "ERROR",
                    "payload": {"message": message},
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            ),
        )

    def unregister(self, websocket: Any) -> None:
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

    def drop(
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
        self.unregister(client)
        self.schedule_close(client, close_code=close_code, close_reason=close_reason)

    def schedule_close(self, client: Any, *, close_code: int, close_reason: str) -> None:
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
            self.close_socket(client, close_code=close_code, close_reason=close_reason)
        )
        self._close_tasks.add(close_task)
        close_task.add_done_callback(self._close_tasks.discard)

    async def close_socket(self, client: Any, *, close_code: int, close_reason: str) -> None:
        """Best-effort close of a dropped client socket."""
        close_fn = getattr(client, "close", None)
        if not callable(close_fn):
            return
        with contextlib.suppress(Exception):
            close_result = close_fn(code=close_code, reason=close_reason)
            if inspect.isawaitable(close_result):
                await close_result

    def add_sse_queue(self) -> asyncio.Queue[str | None]:
        """Register a Server-Sent Events client queue; caller must hold the state lock."""
        sse_queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=256)
        self._sse_queues.add(sse_queue)
        return sse_queue

    def remove_sse(self, sse_queue: asyncio.Queue[str | None]) -> None:
        """Unregister a disconnected Server-Sent Events client queue."""
        with self._state_lock:
            self._sse_queues.discard(sse_queue)

    def dispatch(self, message: str) -> None:
        """Schedule WebSocket sends and SSE queue puts on the event loop."""
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None

        if running_loop is None:
            target_loop = self.resolve_target_loop()
            if target_loop is not None:
                with contextlib.suppress(RuntimeError):
                    target_loop.call_soon_threadsafe(self.dispatch_on_loop, message)
            return

        self.dispatch_on_loop(message)

    def dispatch_on_loop(self, message: str) -> None:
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
                if len(client_queue) >= self._client_queue_max:
                    overflowed_clients.append(client)
                    continue
                client_queue.append(message)
                if self._client_states.get(client) is _ClientConnectionState.ACTIVE:
                    active_clients.append(client)

        for overflowed_client in overflowed_clients:
            logger.debug("WebSocket client queue overflowed (%d); closing for resync", self._client_queue_max)
            self.drop(overflowed_client, close_code=1008, close_reason="Client queue overflow")

        for active_client in active_clients:
            self.ensure_drainer(active_client)

    def ensure_drainer(self, client: Any) -> None:
        """Start the per-client queue drainer task if not already running."""
        with self._state_lock:
            if client not in self._clients or self._client_states.get(client) is not _ClientConnectionState.ACTIVE:
                return
            existing_task = self._client_send_tasks.get(client)
            if existing_task is not None and not existing_task.done():
                return
            try:
                drainer_task = asyncio.create_task(self.drain_queue(client))
            except Exception:
                should_drop = True
            else:
                should_drop = False
                self._client_send_tasks[client] = drainer_task
                self._send_tasks.add(drainer_task)
                drainer_task.add_done_callback(
                    lambda done_task, target_client=client: self.on_send_done(target_client, done_task)
                )
        if should_drop:
            self.drop(client, close_code=1011, close_reason="Failed to schedule send")

    async def drain_queue(self, client: Any) -> None:
        """Drain queued messages for a single client in order with bounded per-send timeout."""
        while True:
            with self._state_lock:
                if client not in self._clients or self._client_states.get(client) is not _ClientConnectionState.ACTIVE:
                    return
                client_queue = self._client_queues.get(client)
                if not client_queue:
                    return
                next_message = client_queue.popleft()
            await asyncio.wait_for(client.send_text(next_message), timeout=self._send_timeout_s)

    def on_send_done(self, client: Any, task: asyncio.Task[Any]) -> None:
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
            self.drop(client, close_code=1011, close_reason="Send timeout or failure")

    def replace_subscriptions(self, subscriptions: list[Subscription]) -> None:
        """Install the current EventBus subscription list (previous list is dropped by caller)."""
        self._subscriptions = subscriptions

    def take_subscriptions(self) -> list[Subscription]:
        """Remove and return all registered subscriptions for unsubscribing."""
        subscriptions = self._subscriptions
        self._subscriptions = []
        return subscriptions
