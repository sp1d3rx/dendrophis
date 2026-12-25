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
