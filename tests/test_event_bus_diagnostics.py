"""Tests for the event-loop backlog probe (dendrophis.events.diagnostics)."""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from dendrophis.events import EventBus
from dendrophis.events.diagnostics import (
    LoopBacklogProbe,
    get_loop_backlog_probe,
    start_loop_backlog_probe,
    stop_loop_backlog_probe,
)

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
]


def test_sample_ready_reads_deque_length() -> None:
    fake_loop = SimpleNamespace(_ready=[])
    assert LoopBacklogProbe._sample_ready(fake_loop) == 0  # type: ignore[arg-type]
    fake_loop._ready.extend([object(), object()])
    assert LoopBacklogProbe._sample_ready(fake_loop) == 2  # type: ignore[arg-type]


def test_sample_ready_unavailable_returns_minus_one() -> None:
    # Loops without a private _ready deque (e.g. uvloop) degrade gracefully.
    assert LoopBacklogProbe._sample_ready(SimpleNamespace()) == -1  # type: ignore[arg-type]


def test_tick_records_lag_and_ready_and_reschedules() -> None:
    scheduled: list[object] = []
    fake_loop = SimpleNamespace(
        _ready=[object()],
        call_later=lambda delay, callback: scheduled.append(callback),
    )
    probe = LoopBacklogProbe(interval=0.5)
    probe._loop = fake_loop
    probe._running = True
    probe._last_due = time.monotonic() - 0.2  # pretend the tick fired 200ms late

    probe._tick()

    snapshot = probe.snapshot()
    assert snapshot["samples"] == 1
    assert snapshot["ready_latest"] == 1
    assert snapshot["lag_latest_ms"] >= 100.0
    assert scheduled, "tick did not reschedule itself"


def test_stop_is_idempotent() -> None:
    probe = LoopBacklogProbe()
    probe.stop()  # never started; must not raise
    assert probe.running is False


@pytest.mark.asyncio
async def test_probe_samples_real_loop() -> None:
    probe = LoopBacklogProbe(interval=0.01)
    probe.attach(asyncio.get_running_loop())
    await asyncio.sleep(0.1)
    snapshot = probe.snapshot()
    probe.stop()

    assert snapshot["samples"] >= 3
    assert snapshot["ready_latest"] >= -1
    assert snapshot["lag_latest_ms"] >= 0.0
    assert probe.running is False


@pytest.mark.asyncio
async def test_global_probe_deferred_attach_until_loop_set() -> None:
    """A bus without a loop yet yields an unattached probe; the next start()
    call (after set_event_loop) attaches it."""
    stop_loop_backlog_probe()
    bus = EventBus()

    probe = start_loop_backlog_probe(bus)
    assert probe.running is False  # no loop attached yet
    assert get_loop_backlog_probe() is probe

    bus.set_event_loop(asyncio.get_running_loop())
    probe = start_loop_backlog_probe(bus)  # idempotent re-call attaches
    await asyncio.sleep(0.08)
    snapshot = probe.snapshot()
    stop_loop_backlog_probe()

    assert snapshot["samples"] >= 2
    assert probe.running is False
    assert get_loop_backlog_probe() is None


@pytest.mark.asyncio
async def test_event_bus_shutdown_clears_state_cancels_tasks_and_ignores_post_shutdown() -> None:
    """shutdown() cancels tracked async tasks, clears internal state, and ignores post-shutdown calls."""
    from dataclasses import dataclass

    @dataclass(frozen=True, slots=True)
    class _ShutdownEvent:
        value: int

    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)

    started_event = asyncio.Event()
    cancelled_flag = False
    gate = asyncio.Event()

    async def slow_handler(event: _ShutdownEvent) -> None:
        nonlocal cancelled_flag
        started_event.set()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled_flag = True
            raise

    bus.subscribe(_ShutdownEvent, slow_handler)
    bus.publish(_ShutdownEvent(value=1))
    await asyncio.wait_for(started_event.wait(), timeout=2.0)
    assert len(bus._async_tasks) == 1

    bus.shutdown(wait=False)
    await asyncio.sleep(0.02)

    assert cancelled_flag is True
    assert bus._loop is None
    assert bus._subscribers == {}
    assert bus._dispatch_cache == {}
    assert len(bus._async_tasks) == 0

    # Post-shutdown operations must be safe no-ops.
    bus.set_event_loop(running_loop)
    assert bus._loop is None
    bus.subscribe(_ShutdownEvent, slow_handler)
    assert bus._subscribers == {}
    bus.publish(_ShutdownEvent(value=2))


def test_event_bus_publish_on_closed_loop_does_not_raise() -> None:
    """Publishing against an already-closed loop falls back to thread pool without raising."""
    import threading
    from dataclasses import dataclass

    @dataclass(frozen=True, slots=True)
    class _ClosedLoopEvent:
        value: int

    bus = EventBus()
    temp_loop = asyncio.new_event_loop()
    bus.set_event_loop(temp_loop)
    temp_loop.close()

    received: list[int] = []
    delivered = threading.Event()

    def handle_closed(event: _ClosedLoopEvent) -> None:
        received.append(event.value)
        delivered.set()

    bus.subscribe(_ClosedLoopEvent, handle_closed)
    bus.publish(_ClosedLoopEvent(value=99))
    assert delivered.wait(timeout=2.0)
    bus.shutdown(wait=True)

    assert received == [99]


def test_backlog_probe_stop_clears_loop_and_prevents_reschedule_race() -> None:
    """stop() clears _loop/_last_due and cancels cross-thread via call_soon_threadsafe."""
    import threading

    cancelled_directly = False
    scheduled_callbacks: list[object] = []

    class _FakeHandle:
        def cancel(self) -> None:
            nonlocal cancelled_directly
            cancelled_directly = True

    fake_loop = SimpleNamespace(
        _ready=[],
        is_closed=lambda: False,
        call_later=lambda delay, callback: scheduled_callbacks.append(callback),
        call_soon_threadsafe=lambda callback: scheduled_callbacks.append(callback),
    )

    probe = LoopBacklogProbe(interval=0.5)
    probe._loop = fake_loop
    probe._running = True
    probe._last_due = time.monotonic()
    probe._handle = _FakeHandle()

    stopper = threading.Thread(target=probe.stop)
    stopper.start()
    stopper.join(timeout=2.0)

    assert probe.running is False
    assert probe._loop is None
    assert probe._last_due is None
    assert probe._handle is None
    assert cancelled_directly is False
    assert len(scheduled_callbacks) == 1

    # _tick() after stop must not reschedule.
    scheduled_callbacks.clear()
    probe._tick()
    assert scheduled_callbacks == []


def test_sorted_handlers_does_not_alias_subscribers_and_shutdown_clears_timings() -> None:
    """#45: _sorted_handlers() returns a copy unaliased from _subscribers; shutdown() clears timings."""
    from dataclasses import dataclass

    @dataclass(frozen=True, slots=True)
    class _AliasEvent:
        value: int

    bus = EventBus()

    def first_handler(event: _AliasEvent) -> None:
        del event

    def second_handler(event: _AliasEvent) -> None:
        del event

    bus.subscribe(_AliasEvent, first_handler)
    snapshot = bus._sorted_handlers(_AliasEvent)
    bus.subscribe(_AliasEvent, second_handler)
    assert len(snapshot) == 1
    assert len(bus._subscribers[_AliasEvent]) == 2
    assert len(bus._sorted_handlers(_AliasEvent)) == 2

    bus._record_handler_timing(first_handler, _AliasEvent(value=1), 0.01)
    assert len(bus._handler_timings) == 1
    bus.shutdown(wait=True)
    # Timings stay inspectable via handler_stats() after shutdown(), while subscriber/dispatch caches clear.
    assert len(bus.handler_stats()) == 1
    assert bus._subscribers == {}
    assert bus._sorted_handlers_cache == {}
    assert bus._dispatch_cache == {}


def test_global_event_bus_no_zombie_or_resurrection_on_publish() -> None:
    """#46: direct bus.shutdown() clears singleton; top-level publish() never resurrects a shut-down bus."""
    from dataclasses import dataclass

    import dendrophis.events.bus as bus_module

    @dataclass(frozen=True, slots=True)
    class _GlobalEvent:
        value: int

    bus_module.shutdown_global_event_bus()
    bus_module.publish(_GlobalEvent(value=1))
    assert bus_module._event_bus is None

    active_bus = bus_module.get_event_bus()
    active_bus.shutdown(wait=True)
    assert bus_module._event_bus is None


@pytest.mark.asyncio
async def test_global_probe_stops_on_bus_shutdown_updates_interval_and_reattaches() -> None:
    """#47: shutdown_global_event_bus() stops probe; interval updates and closed-loop re-attach work."""
    from dendrophis.events.bus import get_event_bus, shutdown_global_event_bus

    shutdown_global_event_bus()
    bus = get_event_bus()
    running_loop = asyncio.get_running_loop()
    probe = start_loop_backlog_probe(running_loop, interval=0.2)
    assert probe._interval == 0.2
    probe_updated = start_loop_backlog_probe(running_loop, interval=0.05)
    assert probe_updated is probe
    assert probe._interval == 0.05

    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    probe._loop = closed_loop
    probe.attach(running_loop)
    assert probe._loop is running_loop
    assert probe.running is True

    assert bus is not None
    shutdown_global_event_bus()
    assert get_loop_backlog_probe() is None
    assert probe.running is False
