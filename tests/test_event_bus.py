"""Tests for the event bus system."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass

import pytest

from dendrophis.events import EventBus

pytestmark = [
        pytest.mark.subsystem_events,
]


@dataclass
class DummyEvent:
    """Test event for verification."""

    value: int


@pytest.mark.tier1
def test_basic_publish_subscribe():
    """Test basic publish/subscribe functionality."""
    bus = EventBus()
    received = []

    def handler(event: DummyEvent) -> None:
        received.append(event.value)

    bus.subscribe(DummyEvent, handler)
    bus.publish(DummyEvent(value=1))
    bus.publish(DummyEvent(value=2))
    bus.publish(DummyEvent(value=3))

    # Give thread pool time to process
    time.sleep(0.1)

    # Order not guaranteed with thread pool, check set equality
    assert set(received) == {1, 2, 3}, f"Expected {{1, 2, 3}}, got {set(received)}"
    assert len(received) == 3, f"Expected 3 events, got {len(received)}"
    bus.shutdown()
    print("✓ Basic publish/subscribe test passed")


@pytest.mark.tier2
def test_multiple_subscribers():
    """Test multiple subscribers to same event."""
    bus = EventBus()
    received1 = []
    received2 = []

    def handler1(event: DummyEvent) -> None:
        received1.append(event.value)

    def handler2(event: DummyEvent) -> None:
        received2.append(event.value * 2)

    bus.subscribe(DummyEvent, handler1)
    bus.subscribe(DummyEvent, handler2)
    bus.publish(DummyEvent(value=5))

    time.sleep(0.1)

    assert received1 == [5], f"Expected [5], got {received1}"
    assert received2 == [10], f"Expected [10], got {received2}"
    bus.shutdown()
    print("✓ Multiple subscribers test passed")


@pytest.mark.tier1
async def test_async_handler():
    """Test async event handlers."""
    bus = EventBus()
    loop = asyncio.get_event_loop()
    bus.set_event_loop(loop)
    received = []

    async def async_handler(event: DummyEvent) -> None:
        await asyncio.sleep(0.01)
        received.append(event.value)

    bus.subscribe(DummyEvent, async_handler)
    bus.publish(DummyEvent(value=42))

    # Wait for async handler to complete
    await asyncio.sleep(0.1)

    assert received == [42], f"Expected [42], got {received}"
    bus.shutdown()
    print("✓ Async handler test passed")


@pytest.mark.tier2
def test_inheritance():
    """Test that base class subscribers receive derived events."""
    bus = EventBus()

    @dataclass
    class BaseEvent:
        value: int

    @dataclass
    class DerivedEvent(BaseEvent):
        extra: str = ""

    base_received = []
    derived_received = []

    def base_handler(event: BaseEvent) -> None:
        base_received.append(event.value)

    def derived_handler(event: DerivedEvent) -> None:
        derived_received.append((event.value, event.extra))

    bus.subscribe(BaseEvent, base_handler)
    bus.subscribe(DerivedEvent, derived_handler)

    # Publish derived event - both handlers should receive it
    bus.publish(DerivedEvent(value=10, extra="test"))

    time.sleep(0.1)

    assert base_received == [10], f"Expected [10], got {base_received}"
    assert derived_received == [(10, "test")], f"Expected [(10, 'test')], got {derived_received}"
    bus.shutdown()
    print("✓ Inheritance test passed")


@pytest.mark.tier1
def test_thread_safety():
    """Test thread-safe publishing."""
    import threading

    bus = EventBus()
    received = []
    lock = threading.Lock()

    def handler(event: DummyEvent) -> None:
        with lock:
            received.append(event.value)

    bus.subscribe(DummyEvent, handler)

    def publisher(thread_id: int) -> None:
        for i in range(10):
            bus.publish(DummyEvent(value=thread_id * 100 + i))

    # Start multiple threads
    threads = [threading.Thread(target=publisher, args=(i,)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    time.sleep(0.1)

    assert len(received) == 50, f"Expected 50 events, got {len(received)}"
    bus.shutdown()
    print("✓ Thread safety test passed")


@pytest.mark.tier2
def test_on_decorator_type_inference():
    """Test that @on decorator correctly infers event types from signature annotations."""
    from dendrophis.events import EventBus

    bus = EventBus()

    @bus.on
    def handle_dummy(event: DummyEvent) -> None:
        pass

    sorted_subs = bus._sorted_handlers(DummyEvent)
    handlers = [sub.handler for sub in sorted_subs]
    assert handlers == [handle_dummy]


@pytest.mark.tier2
def test_on_decorator_with_priority():
    """Test that @on decorator respects priority when registered."""
    from dendrophis.events import EventBus

    bus = EventBus()

    @bus.on(priority=2)
    def handle_dummy_low_priority(event: DummyEvent) -> None:
        pass

    @bus.on(priority=1)
    def handle_dummy_high_priority(event: DummyEvent) -> None:
        pass

    sorted_subs = bus._sorted_handlers(DummyEvent)
    handlers = [sub.handler for sub in sorted_subs]
    assert handlers == [handle_dummy_high_priority, handle_dummy_low_priority]


@pytest.mark.tier2
def test_subscription_context_manager():
    """Test using subscribe as a context manager for automatic cleanup."""
    from dendrophis.events import EventBus

    bus = EventBus()

    def handler(event: DummyEvent) -> None:
        pass

    with bus.subscribe(DummyEvent, handler):
        assert len(bus._sorted_handlers(DummyEvent)) == 1

    assert len(bus._sorted_handlers(DummyEvent)) == 0


@pytest.mark.tier2
def test_subscription_group():
    """Test that SubscriptionGroup aggregates subscriptions and cleans up correctly."""
    from dendrophis.events import EventBus

    bus = EventBus()

    def handler_one(event: DummyEvent) -> None:
        pass

    def handler_two(event: DummyEvent) -> None:
        pass

    with bus.group() as group:
        group.subscribe(DummyEvent, handler_one)
        group.subscribe(DummyEvent, handler_two)
        assert len(bus._sorted_handlers(DummyEvent)) == 2

    assert len(bus._sorted_handlers(DummyEvent)) == 0


@pytest.mark.tier2
def test_class_binding():
    """Test that @listen and bind() automatically register and unregister instance methods."""
    from dendrophis.events import EventBus, listen

    bus = EventBus()

    class MockService:
        def __init__(self) -> None:
            self.events = bus.bind(self)

        @listen
        def on_dummy_event(self, event: DummyEvent) -> None:
            pass

        def shutdown(self) -> None:
            self.events.unsubscribe_all()

    service = MockService()
    assert len(bus._sorted_handlers(DummyEvent)) == 1

    service.shutdown()
    assert len(bus._sorted_handlers(DummyEvent)) == 0


@pytest.mark.tier2
def test_subclass_cache_invalidated_when_base_class_subscribed() -> None:
    """Subscribing to a base event after publishing a derived event must invalidate the derived cache."""
    bus = EventBus()

    @dataclass
    class ParentEvent:
        number: int

    @dataclass
    class ChildEvent(ParentEvent):
        label: str = ""

    child_values: list[int] = []
    parent_values: list[int] = []

    bus.subscribe(ChildEvent, lambda event: child_values.append(event.number))
    assert len(bus._sorted_handlers(ChildEvent)) == 1

    # Subscribe to ParentEvent AFTER ChildEvent cache was already populated
    parent_sub = bus.subscribe(ParentEvent, lambda event: parent_values.append(event.number))
    assert len(bus._sorted_handlers(ChildEvent)) == 2

    parent_sub.unsubscribe()
    assert len(bus._sorted_handlers(ChildEvent)) == 1
    bus.shutdown()


@pytest.mark.tier2
async def test_dispatch_cache_mode_transitions_under_churn() -> None:
    """Subscribe/unsubscribe churn across all dispatch modes (0 -> 1 sync -> N sync -> mixed -> 1 async -> 0)."""
    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)
    log: list[str] = []

    def sync_alpha(event: DummyEvent) -> None:
        log.append(f"alpha:{event.value}")

    def sync_beta(event: DummyEvent) -> None:
        log.append(f"beta:{event.value}")

    async def async_gamma(event: DummyEvent) -> None:
        log.append(f"gamma:{event.value}")

    async def flush_loop() -> None:
        done = asyncio.Event()
        running_loop.call_soon(done.set)
        await done.wait()
        await asyncio.sleep(0)

    # Mode: empty (0 subscribers) -> populates empty dispatch plan
    bus.publish(DummyEvent(value=0))
    await flush_loop()
    assert log == []

    # Mode: single sync
    sub_alpha = bus.subscribe(DummyEvent, sync_alpha, priority=1)
    bus.publish(DummyEvent(value=1))
    await flush_loop()
    assert log == ["alpha:1"]

    # Mode: multi sync
    sub_beta = bus.subscribe(DummyEvent, sync_beta, priority=0)
    bus.publish(DummyEvent(value=2))
    await flush_loop()
    assert log == ["alpha:1", "beta:2", "alpha:2"]

    # Mode: mixed (sync + async)
    sub_gamma = bus.subscribe(DummyEvent, async_gamma, priority=2)
    bus.publish(DummyEvent(value=3))
    await flush_loop()
    assert log == ["alpha:1", "beta:2", "alpha:2", "beta:3", "alpha:3", "gamma:3"]

    # Mode: single async (after removing both sync handlers)
    sub_alpha.unsubscribe()
    sub_beta.unsubscribe()
    bus.publish(DummyEvent(value=4))
    await flush_loop()
    assert log == ["alpha:1", "beta:2", "alpha:2", "beta:3", "alpha:3", "gamma:3", "gamma:4"]

    # Mode: back to empty
    sub_gamma.unsubscribe()
    bus.publish(DummyEvent(value=5))
    await flush_loop()
    assert log == ["alpha:1", "beta:2", "alpha:2", "beta:3", "alpha:3", "gamma:3", "gamma:4"]
    bus.shutdown()


@pytest.mark.tier2
async def test_mro_base_class_churn_invalidates_dispatch_cache() -> None:
    """Subscribing/unsubscribing a base event must bust cached dispatch plans for already-published subclasses."""
    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)

    @dataclass(frozen=True, slots=True)
    class BaseChurnEvent:
        number: int

    @dataclass(frozen=True, slots=True)
    class DerivedChurnEvent(BaseChurnEvent):
        pass

    seen: list[str] = []

    def derived_handler(event: DerivedChurnEvent) -> None:
        seen.append(f"derived:{event.number}")

    def base_handler(event: BaseChurnEvent) -> None:
        seen.append(f"base:{event.number}")

    async def flush_loop() -> None:
        done = asyncio.Event()
        running_loop.call_soon(done.set)
        await done.wait()

    bus.subscribe(DerivedChurnEvent, derived_handler, priority=1)
    # Warm dispatch cache for DerivedChurnEvent before base_handler exists
    bus.publish(DerivedChurnEvent(number=1))
    await flush_loop()
    assert seen == ["derived:1"]

    # Subscribe base class -> must bust DerivedChurnEvent's dispatch cache
    base_sub = bus.subscribe(BaseChurnEvent, base_handler, priority=0)
    bus.publish(DerivedChurnEvent(number=2))
    await flush_loop()
    assert seen == ["derived:1", "base:2", "derived:2"]

    # Unsubscribe base class -> must bust DerivedChurnEvent's dispatch cache again
    base_sub.unsubscribe()
    bus.publish(DerivedChurnEvent(number=3))
    await flush_loop()
    assert seen == ["derived:1", "base:2", "derived:2", "derived:3"]
    bus.shutdown()


@pytest.mark.tier2
async def test_reentrant_unsubscribe_inside_handler_during_batch() -> None:
    """A handler unsubscribing itself mid-batch must not break sibling handlers or leak into future publishes."""
    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)

    seen: list[str] = []
    token_holder: list[object] = []

    def one_shot_handler(event: DummyEvent) -> None:
        seen.append(f"oneshot:{event.value}")
        bus.unsubscribe(token_holder[0])

    def steady_handler(event: DummyEvent) -> None:
        seen.append(f"steady:{event.value}")

    token_holder.append(bus.subscribe(DummyEvent, one_shot_handler, priority=0))
    bus.subscribe(DummyEvent, steady_handler, priority=1)

    bus.publish(DummyEvent(value=1))
    bus.publish(DummyEvent(value=2))
    done = asyncio.Event()
    running_loop.call_soon(done.set)
    await done.wait()

    # Event 2 was queued before event 1 ran, so event 2 had already captured the 2-handler plan;
    # event 3 is published after unsubscribe and must only invoke steady_handler.
    seen_before_third = list(seen)
    bus.publish(DummyEvent(value=3))
    done_third = asyncio.Event()
    running_loop.call_soon(done_third.set)
    await done_third.wait()

    assert seen_before_third[0:2] == ["oneshot:1", "steady:1"]
    assert seen[len(seen_before_third) :] == ["steady:3"]
    bus.shutdown()


@pytest.mark.tier2
async def test_concurrent_multithreaded_churn_and_publish() -> None:
    """Concurrent background subscribe/unsubscribe churn during publishing leaves zero stale handlers."""
    bus = EventBus()
    running_loop = asyncio.get_running_loop()
    bus.set_event_loop(running_loop)

    @dataclass(frozen=True, slots=True)
    class BaseConcurrentEvent:
        number: int

    @dataclass(frozen=True, slots=True)
    class LeafConcurrentEvent(BaseConcurrentEvent):
        pass

    steady_deliveries = [0]
    churn_deliveries = [0]
    worker_errors: list[Exception] = []
    worker_count = 4
    start_barrier = threading.Barrier(worker_count + 1)
    stop_event = threading.Event()

    def steady_handler(event: LeafConcurrentEvent) -> None:
        steady_deliveries[0] += 1

    bus.subscribe(LeafConcurrentEvent, steady_handler)

    def churn_worker(worker_index: int) -> None:
        def temp_handler(event: BaseConcurrentEvent) -> None:
            churn_deliveries[0] += 1

        temp_handler.__qualname__ = f"temp_handler_{worker_index}"
        target_type = BaseConcurrentEvent if worker_index % 2 == 0 else LeafConcurrentEvent
        try:
            start_barrier.wait(timeout=5.0)
            while not stop_event.is_set():
                token = bus.subscribe(target_type, temp_handler, priority=worker_index)
                time.sleep(0.0002)
                token.unsubscribe()
        except Exception as exc:
            worker_errors.append(exc)

    workers = [threading.Thread(target=churn_worker, args=(idx,)) for idx in range(worker_count)]
    for worker in workers:
        worker.start()

    start_barrier.wait(timeout=5.0)
    published_count = 4_000
    for seq in range(published_count):
        bus.publish(LeafConcurrentEvent(number=seq))
        if (seq + 1) % 200 == 0:
            tick = asyncio.Event()
            running_loop.call_soon(tick.set)
            await tick.wait()

    stop_event.set()
    for worker in workers:
        worker.join(timeout=5.0)

    drain = asyncio.Event()
    running_loop.call_soon_threadsafe(drain.set)
    await drain.wait()

    assert not worker_errors
    assert steady_deliveries[0] == published_count
    assert churn_deliveries[0] > 0
    assert len(bus._sorted_handlers(LeafConcurrentEvent)) == 1
    assert len(bus._sorted_handlers(BaseConcurrentEvent)) == 0

    # Confirm no stale churn handler fires after churn has stopped
    churn_count_after_stop = churn_deliveries[0]
    bus.publish(LeafConcurrentEvent(number=999_999))
    final_tick = asyncio.Event()
    running_loop.call_soon(final_tick.set)
    await final_tick.wait()

    assert churn_deliveries[0] == churn_count_after_stop
    assert steady_deliveries[0] == published_count + 1
    bus.shutdown()


if __name__ == "__main__":
    test_basic_publish_subscribe()
    test_multiple_subscribers()
    asyncio.run(test_async_handler())
    test_inheritance()
    test_thread_safety()
    test_on_decorator_type_inference()
    test_on_decorator_with_priority()
    test_subscription_context_manager()
    test_subscription_group()
    test_class_binding()
    print("\n✅ All tests passed!")
