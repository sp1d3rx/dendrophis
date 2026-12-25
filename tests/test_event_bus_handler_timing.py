"""EventBus handler-duration attribution (DebugPanel 'slow:' line source)."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass

import pytest

from dendrophis.events import EventBus

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
]


@dataclass
class TimedEvent:
    value: int


def test_sync_handler_duration_recorded() -> None:
    bus = EventBus()

    def slow_handler(event: TimedEvent) -> None:
        time.sleep(0.02)

    bus.subscribe(TimedEvent, slow_handler)
    bus.publish(TimedEvent(value=1))
    time.sleep(0.1)  # thread pool dispatch

    rows = bus.handler_stats()
    assert len(rows) == 1
    assert rows[0]["event"] == "TimedEvent"
    assert rows[0]["count"] == 1
    assert rows[0]["max_ms"] >= 15.0
    bus.shutdown()


def test_handler_stats_sorted_worst_first() -> None:
    bus = EventBus()

    def fast_handler(event: TimedEvent) -> None:
        pass

    def slow_handler(event: TimedEvent) -> None:
        time.sleep(0.02)

    bus.subscribe(TimedEvent, fast_handler)
    bus.subscribe(TimedEvent, slow_handler)
    bus.publish(TimedEvent(value=1))
    time.sleep(0.1)

    rows = bus.handler_stats()
    assert next(row["handler"] for row in rows).endswith("slow_handler")
    bus.shutdown()


@pytest.mark.asyncio
async def test_async_handler_duration_recorded() -> None:
    bus = EventBus()
    bus.set_event_loop(asyncio.get_running_loop())

    async def async_handler(event: TimedEvent) -> None:
        await asyncio.sleep(0.02)

    bus.subscribe(TimedEvent, async_handler)
    bus.publish(TimedEvent(value=1))
    await asyncio.sleep(0.15)

    rows = bus.handler_stats()
    assert len(rows) == 1
    assert rows[0]["count"] == 1
    assert rows[0]["max_ms"] >= 15.0
    bus.shutdown()


@pytest.mark.asyncio
async def test_multi_sync_batch_priority_error_isolation_and_stats() -> None:
    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)
    call_order: list[str] = []

    def first_failing_handler(event: TimedEvent) -> None:
        call_order.append(f"first:{event.value}")
        raise RuntimeError("expected test failure")

    def second_healthy_handler(event: TimedEvent) -> None:
        call_order.append(f"second:{event.value}")

    bus.subscribe(TimedEvent, second_healthy_handler, priority=10)
    bus.subscribe(TimedEvent, first_failing_handler, priority=0)

    # Populating cache before publish must not expose zero-count entries in handler_stats.
    assert bus.handler_stats() == []

    bus.publish(TimedEvent(value=7))
    done_event = asyncio.Event()
    running_loop.call_soon(done_event.set)
    await done_event.wait()

    assert call_order == ["first:7", "second:7"]
    assert bus._error_count == 1
    counts_by_handler = {row["handler"].split(".")[-1]: row["count"] for row in bus.handler_stats()}
    assert counts_by_handler == {"first_failing_handler": 1, "second_healthy_handler": 1}
    bus.shutdown()


@pytest.mark.asyncio
async def test_cross_thread_publish_sync_and_async_handlers() -> None:
    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)
    loop_thread_id = threading.get_ident()
    seen: list[tuple[str, int, int]] = []
    async_finished = asyncio.Event()

    def sync_listener(event: TimedEvent) -> None:
        seen.append(("sync", event.value, threading.get_ident()))

    async def async_listener(event: TimedEvent) -> None:
        seen.append(("async", event.value, threading.get_ident()))
        async_finished.set()

    bus.subscribe(TimedEvent, sync_listener, priority=0)
    bus.subscribe(TimedEvent, async_listener, priority=5)

    def publish_from_worker() -> None:
        bus.publish(TimedEvent(value=99))

    worker_thread = threading.Thread(target=publish_from_worker)
    worker_thread.start()
    worker_thread.join()

    await asyncio.wait_for(async_finished.wait(), timeout=2.0)

    assert seen == [("sync", 99, loop_thread_id), ("async", 99, loop_thread_id)]
    counts_by_handler = {row["handler"].split(".")[-1]: row["count"] for row in bus.handler_stats()}
    assert counts_by_handler == {"sync_listener": 1, "async_listener": 1}
    bus.shutdown()


@pytest.mark.asyncio
async def test_async_handler_exception_is_counted_and_timed() -> None:
    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)
    executed = asyncio.Event()

    async def failing_async_handler(event: TimedEvent) -> None:
        executed.set()
        raise ValueError("async boom")

    bus.subscribe(TimedEvent, failing_async_handler)
    bus.publish(TimedEvent(value=3))
    await asyncio.wait_for(executed.wait(), timeout=2.0)
    await asyncio.sleep(0.01)

    assert bus._error_count == 1
    rows = bus.handler_stats()
    assert len(rows) == 1
    assert rows[0]["count"] == 1
    bus.shutdown()


def test_fallback_pool_mixed_handlers_runs_sync_and_drops_async() -> None:
    bus = EventBus()
    received: list[int] = []

    def sync_listener(event: TimedEvent) -> None:
        received.append(event.value)

    async def async_listener(event: TimedEvent) -> None:
        received.append(-event.value)

    bus.subscribe(TimedEvent, sync_listener, priority=0)
    bus.subscribe(TimedEvent, async_listener, priority=1)
    bus.publish(TimedEvent(value=12))
    bus.shutdown(wait=True)

    assert received == [12]
    rows = bus.handler_stats()
    assert len(rows) == 1
    assert rows[0]["handler"].endswith("sync_listener")
    assert rows[0]["count"] == 1
