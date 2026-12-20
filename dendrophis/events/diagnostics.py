"""Loop-backlog diagnostics for the event bus.

Samples the asyncio loop's ready-callback deque — the de-facto dispatch
queue for bus events, since ``publish()`` hands every handler to the loop
via ``call_soon_threadsafe`` — plus callback lateness, so UI saturation can
be observed without a debugger.

Opt-in: ``DebugPanel`` starts the probe lazily on first render, or call
``start_loop_backlog_probe()`` directly. Stop with ``stop_loop_backlog_probe()``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from dendrophis.events.bus import EventBus


class LoopBacklogProbe:
    """Periodically samples event-loop dispatch pressure.

    Each tick records the length of the loop's ready-callback deque
    (callbacks queued but not yet run — for bus events this is the actual
    'queue length') and how late the tick fired relative to its deadline
    (lag). Sustained lag or a growing deque means handlers are outrunning
    the loop and priorities/load-shedding would start to matter.

    Snapshots are safe to read from any thread; the probe itself only
    ticks on the attached loop's thread.
    """

    def __init__(self, interval: float = 0.05) -> None:
        self._interval = max(interval, 0.001)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._handle: asyncio.TimerHandle | None = None
        self._running = False
        self._last_due: float | None = None
        self._lock = threading.Lock()
        self._samples = 0
        self._ready_latest = -1
        self._ready_max = -1
        self._lag_latest_ms = 0.0
        self._lag_max_ms = 0.0

    @property
    def running(self) -> bool:
        return self._running

    def attach(self, loop: asyncio.AbstractEventLoop) -> None:
        """Begin sampling on *loop*. Idempotent; safe to call from any thread."""
        with self._lock:
            if self._running:
                return
            self._loop = loop
            self._running = True
            self._last_due = time.monotonic() + self._interval
        try:
            loop.call_soon_threadsafe(self._tick)
        except RuntimeError:  # loop already closed
            with self._lock:
                self._running = False

    def stop(self) -> None:
        """Cancel the pending tick. Safe to call multiple times."""
        with self._lock:
            if not self._running:
                return
            self._running = False
            handle, self._handle = self._handle, None
        if handle is not None:
            handle.cancel()

    def snapshot(self) -> dict[str, object]:
        """Current best-effort stats; safe from any thread."""
        with self._lock:
            return {
                "samples": self._samples,
                "ready_latest": self._ready_latest,
                "ready_max": self._ready_max,
                "lag_latest_ms": round(self._lag_latest_ms, 3),
                "lag_max_ms": round(self._lag_max_ms, 3),
                "running": self._running,
            }

    def _tick(self) -> None:
        loop = self._loop
        if loop is None or not self._running:
            return
        now = time.monotonic()
        with self._lock:
            lag_ms = 0.0
            if self._last_due is not None:
                lag_ms = max(0.0, (now - self._last_due) * 1000.0)
            ready = self._sample_ready(loop)
            self._samples += 1
            self._ready_latest = ready
            if ready > self._ready_max:
                self._ready_max = ready
            self._lag_latest_ms = lag_ms
            if lag_ms > self._lag_max_ms:
                self._lag_max_ms = lag_ms
            self._last_due = now + self._interval
        try:
            self._handle = loop.call_later(self._interval, self._tick)
        except RuntimeError:  # loop closed between sample and reschedule
            with self._lock:
                self._running = False

    @staticmethod
    def _sample_ready(loop: asyncio.AbstractEventLoop) -> int:
        """Length of the loop's ready deque; -1 when unavailable (e.g. uvloop)."""
        ready = getattr(loop, "_ready", None)
        if ready is None:
            return -1
        try:
            return len(ready)
        except TypeError:
            return -1


_probe: LoopBacklogProbe | None = None
_probe_lock = threading.Lock()


def get_loop_backlog_probe() -> LoopBacklogProbe | None:
    """The process-wide probe, if started."""
    return _probe


def start_loop_backlog_probe(
    target: EventBus | asyncio.AbstractEventLoop,
    *,
    interval: float = 0.05,
) -> LoopBacklogProbe:
    """Start (or return the existing) probe attached to *target*'s loop.

    Accepts an ``EventBus`` (uses its attached loop) or a raw loop. If the
    bus has no loop yet, the probe stays unattached and can be attached by a
    later call once ``set_event_loop()`` has run.
    """
    global _probe
    with _probe_lock:
        if _probe is None:
            _probe = LoopBacklogProbe(interval=interval)
        loop = target if isinstance(target, asyncio.AbstractEventLoop) else getattr(target, "_loop", None)
        if loop is not None:
            _probe.attach(loop)
        return _probe


def stop_loop_backlog_probe() -> None:
    """Stop and discard the process-wide probe. Safe when none is running."""
    global _probe
    with _probe_lock:
        if _probe is not None:
            _probe.stop()
        _probe = None
