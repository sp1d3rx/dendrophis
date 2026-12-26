"""Event bus system for decoupled communication between components."""

from __future__ import annotations

import asyncio
import bisect
import contextlib
import heapq
import inspect
import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, TypeVar, get_type_hints

from dendrophis.events.protocol import IEventBus
from dendrophis.events.types import AnyEvent

EventType = TypeVar("EventType", bound=AnyEvent)

logger = logging.getLogger(__name__)

_perf_counter = time.perf_counter
_get_running_loop = asyncio._get_running_loop

_MODE_SINGLE_SYNC = 1
_MODE_MULTI_SYNC = 2
_MODE_SINGLE_ASYNC = 3
_MODE_MIXED = 4

# Type alias for event handlers
EventHandler = Callable[[AnyEvent], None]
AsyncEventHandler = Callable[[AnyEvent], Coroutine[Any, Any, None]]
SyncDispatchEntry = tuple[EventHandler, list[float]]
MixedDispatchEntry = tuple[EventHandler | AsyncEventHandler, bool, list[float]]
DispatchPlan = tuple[()] | tuple[int, Any, Any]


def _safe_call_fast(
    bus: EventBus,
    handler: EventHandler,
    event: AnyEvent,
    timing_entry: list[float],
) -> None:
    """Safely invoke a single sync handler on the event loop thread."""
    if bus._shutdown:
        return
    started = _perf_counter()
    try:
        handler(event)
    except Exception:
        with bus._lock:
            bus._error_count += 1
            current_errors = bus._error_count
        handler_name = getattr(handler, "__qualname__", None) or repr(handler)
        logger.exception(
            "Event handler error (event=%s, handler=%s, errors_so_far=%d)",
            type(event).__name__,
            handler_name,
            current_errors,
        )
    finally:
        duration = _perf_counter() - started
        with bus._lock:
            timing_entry[0] += 1
            timing_entry[1] += duration
            if duration > timing_entry[2]:
                timing_entry[2] = duration


def _dispatch_sync_batch(
    bus: EventBus,
    entries: tuple[SyncDispatchEntry, ...],
    event: AnyEvent,
) -> None:
    """Invoke all sync handlers for an event in priority order on the event loop thread."""
    if bus._shutdown:
        return
    started = _perf_counter()
    for handler, timing_entry in entries:
        if bus._shutdown:
            return
        failed = False
        try:
            handler(event)
        except Exception:
            failed = True
            ended = _perf_counter()
            duration = ended - started
            with bus._lock:
                timing_entry[0] += 1
                timing_entry[1] += duration
                if duration > timing_entry[2]:
                    timing_entry[2] = duration
                bus._error_count += 1
                current_errors = bus._error_count
            handler_name = getattr(handler, "__qualname__", None) or repr(handler)
            logger.exception(
                "Event handler error (event=%s, handler=%s, errors_so_far=%d)",
                type(event).__name__,
                handler_name,
                current_errors,
            )
            started = _perf_counter()
        if not failed:
            ended = _perf_counter()
            duration = ended - started
            with bus._lock:
                timing_entry[0] += 1
                timing_entry[1] += duration
                if duration > timing_entry[2]:
                    timing_entry[2] = duration
            started = ended


def _dispatch_mixed_batch(
    bus: EventBus,
    loop: asyncio.AbstractEventLoop,
    entries: tuple[MixedDispatchEntry, ...],
    event: AnyEvent,
) -> None:
    """Invoke sync handlers and schedule async handlers in priority order on the event loop thread."""
    if bus._shutdown:
        return
    for handler, is_async, timing_entry in entries:
        if bus._shutdown:
            return
        if is_async:
            bus._schedule_async_task(loop, handler, event, timing_entry)
        else:
            _safe_call_fast(bus, handler, event, timing_entry)


def _safe_call_locked(
    bus: EventBus,
    handler: EventHandler,
    event: AnyEvent,
    timing_entry: list[float],
) -> None:
    """Safely invoke a sync handler on a worker thread with locked timing updates."""
    if bus._shutdown:
        return
    started = _perf_counter()
    try:
        handler(event)
    except Exception:
        with bus._lock:
            bus._error_count += 1
            current_errors = bus._error_count
        handler_name = getattr(handler, "__qualname__", None) or repr(handler)
        logger.exception(
            "Event handler error (event=%s, handler=%s, errors_so_far=%d)",
            type(event).__name__,
            handler_name,
            current_errors,
        )
    finally:
        duration = _perf_counter() - started
        with bus._lock:
            timing_entry[0] += 1
            timing_entry[1] += duration
            if duration > timing_entry[2]:
                timing_entry[2] = duration


def _dispatch_sync_batch_locked(
    bus: EventBus,
    entries: tuple[SyncDispatchEntry, ...],
    event: AnyEvent,
) -> None:
    """Invoke all sync handlers for an event in priority order on a worker thread."""
    if bus._shutdown:
        return
    for handler, timing_entry in entries:
        if bus._shutdown:
            return
        _safe_call_locked(bus, handler, event, timing_entry)


@dataclass(frozen=True, slots=True)
class Subscription:
    """A token representing an active subscription that can be disposed of or used as a context manager."""

    event_bus: EventBus
    event_type: type[AnyEvent]
    handler: EventHandler | AsyncEventHandler
    priority: int
    insertion_order: int
    is_async: bool = False
    handler_name: str = field(default="", compare=False)

    def unsubscribe(self) -> None:
        """Unsubscribe the handler from the event bus."""
        self.event_bus.unsubscribe(self)

    def __lt__(self, other: Subscription) -> bool:
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.insertion_order < other.insertion_order

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, exception_type: Any, exception_value: Any, traceback: Any) -> None:
        self.unsubscribe()


class SubscriptionGroup:
    """Manages a collection of active subscriptions for bulk cleanup."""

    def __init__(self, event_bus: EventBus) -> None:
        self.event_bus = event_bus
        self._subscriptions: list[Subscription] = []

    def subscribe(
        self,
        event_type: type[AnyEvent],
        handler: EventHandler | AsyncEventHandler,
        *,
        priority: int = 0,
    ) -> Subscription:
        """Subscribe a handler and register it for group cleanup."""
        subscription = self.event_bus.subscribe(event_type, handler, priority=priority)
        self._subscriptions.append(subscription)
        return subscription

    def unsubscribe_all(self) -> None:
        """Dispose of all subscriptions tracked by this group."""
        for subscription in self._subscriptions:
            subscription.unsubscribe()
        self._subscriptions.clear()

    def __enter__(self) -> SubscriptionGroup:
        return self

    def __exit__(self, exception_type: Any, exception_value: Any, traceback: Any) -> None:
        self.unsubscribe_all()


def resolve_event_type_from_signature(handler: Callable[..., Any], parameter_index: int = 0) -> type[AnyEvent]:
    """Extract the annotated event type from a handler's signature."""
    try:
        type_hints = get_type_hints(handler)
    except Exception:
        type_hints = {}

    signature = inspect.signature(handler)
    parameters = list(signature.parameters.values())
    if len(parameters) <= parameter_index:
        raise ValueError(f"Handler function {handler.__name__} must accept at least {parameter_index + 1} argument(s).")

    event_parameter = parameters[parameter_index]
    parameter_name = event_parameter.name

    resolved_type = type_hints.get(parameter_name)
    if resolved_type is not None:
        return resolved_type

    annotation = event_parameter.annotation
    if annotation is inspect.Parameter.empty:
        raise ValueError(
            f"Could not auto-detect event type for {handler.__name__}. "
            f"Please provide a type hint for the event argument."
        )

    if isinstance(annotation, str):
        raise ValueError(
            f"Type hint for parameter '{parameter_name}' in {handler.__name__} is a string ('{annotation}') "
            f"and could not be resolved. Please ensure the event class is imported and defined."
        )

    return annotation


class EventBus(IEventBus):
    """Thread-safe event bus for publishing and subscribing to events.

    Supports both sync and async handlers with priority ordering.
    When an asyncio event loop is attached via set_event_loop(), both sync
    and async handlers are dispatched onto that loop in priority order;
    when no loop is attached, sync handlers execute in a fallback thread pool.
    """

    __slots__ = (
        "_async_tasks",
        "_dispatch_cache",
        "_error_count",
        "_handler_timings",
        "_insertion_counter",
        "_lock",
        "_loop",
        "_shutdown",
        "_sorted_handlers_cache",
        "_subscribers",
        "_thread_pool",
    )

    def __init__(self, max_workers: int = 4) -> None:
        self._subscribers: dict[type[AnyEvent], list[Subscription]] = defaultdict(list)
        self._sorted_handlers_cache: dict[type[AnyEvent], list[Subscription]] = {}
        self._dispatch_cache: dict[type[AnyEvent], DispatchPlan] = {}
        self._lock = threading.RLock()
        self._thread_pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="event-bus")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._async_tasks: set[asyncio.Task[Any]] = set()
        self._shutdown = False
        self._error_count: int = 0
        self._insertion_counter: int = 0
        # (event class name, handler qualname) -> [count, total_seconds, max_seconds]
        self._handler_timings: dict[tuple[str, str], list[float]] = {}

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Set the event loop for handler execution."""
        with self._lock:
            if self._shutdown:
                return
            self._loop = loop

    def subscribe(
        self,
        event_type: type[EventType],
        handler: EventHandler | AsyncEventHandler,
        *,
        priority: int = 0,
    ) -> Subscription:
        """Subscribe to an event type."""
        is_async = inspect.iscoroutinefunction(handler)
        handler_name = getattr(handler, "__qualname__", None)
        if handler_name is None:
            handler_name = repr(handler)
        with self._lock:
            if self._shutdown:
                return Subscription(
                    event_bus=self,
                    event_type=event_type,
                    handler=handler,
                    priority=priority,
                    insertion_order=0,
                    is_async=is_async,
                    handler_name=handler_name,
                )
            self._insertion_counter += 1
            subscription = Subscription(
                event_bus=self,
                event_type=event_type,
                handler=handler,
                priority=priority,
                insertion_order=self._insertion_counter,
                is_async=is_async,
                handler_name=handler_name,
            )
            subscribers = self._subscribers[event_type]
            bisect.insort(subscribers, subscription)
            self._invalidate_cache(event_type)
            return subscription

    def unsubscribe(
        self,
        subscription_or_event_type: Subscription | type[AnyEvent],
        handler: EventHandler | AsyncEventHandler | None = None,
    ) -> None:
        """Unsubscribe a subscriber.

        Can accept either a Subscription object or the (event_type, handler) pair.
        """
        with self._lock:
            if isinstance(subscription_or_event_type, Subscription):
                subscription = subscription_or_event_type
                event_type = subscription.event_type
                if event_type in self._subscribers:
                    self._subscribers[event_type] = [
                        sub for sub in self._subscribers[event_type] if sub is not subscription
                    ]
                    if not self._subscribers[event_type]:
                        del self._subscribers[event_type]
                    self._invalidate_cache(event_type)
            else:
                event_type = subscription_or_event_type
                if handler is None:
                    raise ValueError("handler must be provided when event_type is passed.")
                if event_type in self._subscribers:
                    self._subscribers[event_type] = [
                        sub for sub in self._subscribers[event_type] if sub.handler is not handler
                    ]
                    if not self._subscribers[event_type]:
                        del self._subscribers[event_type]
                    self._invalidate_cache(event_type)

    def unsubscribe_all(self, event_type: type[AnyEvent]) -> None:
        """Remove all subscribers for an event type."""
        with self._lock:
            self._subscribers.pop(event_type, None)
            self._invalidate_cache(event_type)

    def _invalidate_cache(self, event_type: type[AnyEvent]) -> None:
        """Invalidate the sorted handlers cache for an event type and all of its cached subclasses."""
        stale_sorted_types = [
            cached_type
            for cached_type in self._sorted_handlers_cache
            if cached_type is event_type or (isinstance(cached_type, type) and issubclass(cached_type, event_type))
        ]
        for invalidated_type in stale_sorted_types:
            self._sorted_handlers_cache.pop(invalidated_type, None)

        self._dispatch_cache = {
            cached_type: plan
            for cached_type, plan in self._dispatch_cache.items()
            if not (
                cached_type is event_type or (isinstance(cached_type, type) and issubclass(cached_type, event_type))
            )
        }

    def _sorted_handlers(self, event_type: type[AnyEvent]) -> list[Subscription]:
        """Get handlers sorted by priority (lower = first). Uses cache and heapq.merge for performance."""
        with self._lock:
            cached_subscriptions = self._sorted_handlers_cache.get(event_type)
            if cached_subscriptions is not None:
                return list(cached_subscriptions)

            # Collect all sorted lists (each is already sorted by priority via bisect.insort)
            sorted_lists: list[list[Subscription]] = []
            if event_type in self._subscribers:
                sorted_lists.append(self._subscribers[event_type])
            sorted_lists.extend(
                self._subscribers[base_type] for base_type in event_type.__mro__[1:] if base_type in self._subscribers
            )

            # Always copy so subsequent bisect.insort() mutations never alias cached/returned lists.
            if not sorted_lists:
                merged: list[Subscription] = []
            elif len(sorted_lists) == 1:
                merged = list(sorted_lists[0])
            else:
                merged = list(heapq.merge(*sorted_lists))
            self._sorted_handlers_cache[event_type] = merged
            return list(merged)

    def _build_dispatch_plan(self, event_type: type[AnyEvent]) -> DispatchPlan:
        """Build and cache a pre-classified dispatch plan with timing buckets for an event type."""
        event_name = event_type.__name__
        with self._lock:
            subscriptions = self._sorted_handlers(event_type)
            if not subscriptions:
                empty_plan: DispatchPlan = ()
                if len(self._dispatch_cache) < 256:
                    updated_cache = dict(self._dispatch_cache)
                    updated_cache[event_type] = empty_plan
                    self._dispatch_cache = updated_cache
                return empty_plan

            resolved_entries: list[MixedDispatchEntry] = []
            has_async = False
            for subscription in subscriptions:
                if subscription.is_async:
                    has_async = True
                handler_name = subscription.handler_name
                if not handler_name:
                    resolved_name = getattr(subscription.handler, "__qualname__", None)
                    handler_name = resolved_name if resolved_name is not None else repr(subscription.handler)
                timing_key = (event_name, handler_name)
                timing_entry = self._handler_timings.get(timing_key)
                if timing_entry is None:
                    timing_entry = [0.0, 0.0, 0.0]
                    self._handler_timings[timing_key] = timing_entry
                resolved_entries.append((subscription.handler, subscription.is_async, timing_entry))

            plan: DispatchPlan
            if not has_async:
                if len(resolved_entries) == 1:
                    single_handler, _is_async, single_timing = resolved_entries[0]
                    plan = (_MODE_SINGLE_SYNC, single_handler, single_timing)
                else:
                    sync_entries: tuple[SyncDispatchEntry, ...] = tuple(
                        (entry_handler, entry_timing) for entry_handler, _is_async, entry_timing in resolved_entries
                    )
                    plan = (_MODE_MULTI_SYNC, sync_entries, None)
            elif len(resolved_entries) == 1:
                single_handler, _is_async, single_timing = resolved_entries[0]
                plan = (_MODE_SINGLE_ASYNC, single_handler, single_timing)
            else:
                plan = (_MODE_MIXED, tuple(resolved_entries), None)

            updated_cache = dict(self._dispatch_cache)
            updated_cache[event_type] = plan
            self._dispatch_cache = updated_cache
            return plan

    def _schedule_async_task(
        self,
        loop: asyncio.AbstractEventLoop,
        handler: AsyncEventHandler,
        event: AnyEvent,
        timing_entry: list[float],
    ) -> None:
        """Create and track an async handler task so it is neither GC'd nor leaked on shutdown."""
        with self._lock:
            if self._shutdown or loop.is_closed():
                return
            try:
                task = loop.create_task(self._run_async_handler(handler, event, timing_entry))
            except RuntimeError:
                return
            self._async_tasks.add(task)

        def _discard_task(done_task: asyncio.Task[Any]) -> None:
            with self._lock:
                self._async_tasks.discard(done_task)

        task.add_done_callback(_discard_task)

    def _submit_to_pool(self, fn: Callable[..., Any], *args: Any) -> None:
        """Submit a sync dispatch job, ignoring races with concurrent shutdown()."""
        if self._shutdown:
            return
        try:
            self._thread_pool.submit(fn, *args)
        except RuntimeError:
            if self._shutdown:
                return
            raise

    def publish(self, event: AnyEvent) -> None:
        """Publish an event to all subscribers.

        Thread-safe and non-blocking. Handlers are sorted by priority
        before dispatch.
        """
        if self._shutdown:
            return

        event_type = type(event)
        dispatch_plan = self._dispatch_cache.get(event_type)
        if dispatch_plan is None:
            dispatch_plan = self._build_dispatch_plan(event_type)
        if not dispatch_plan:
            return

        mode, payload, extra = dispatch_plan
        loop = self._loop
        if loop is not None:
            if _get_running_loop() is loop:
                # On the loop thread: loop is actively running (not closed), so
                # call_soon / create_task avoids the call_soon_threadsafe self-pipe syscall.
                try:
                    if mode == _MODE_SINGLE_SYNC:
                        loop.call_soon(_safe_call_fast, self, payload, event, extra)
                    elif mode == _MODE_MULTI_SYNC:
                        loop.call_soon(_dispatch_sync_batch, self, payload, event)
                    elif mode == _MODE_SINGLE_ASYNC:
                        self._schedule_async_task(loop, payload, event, extra)
                    else:
                        loop.call_soon(_dispatch_mixed_batch, self, loop, payload, event)
                except RuntimeError:
                    if self._shutdown:
                        return
                    raise
                return

            if not loop.is_closed():
                # Off-thread publish: one call_soon_threadsafe per event rather than per subscriber.
                try:
                    if mode == _MODE_SINGLE_SYNC:
                        loop.call_soon_threadsafe(_safe_call_fast, self, payload, event, extra)
                    elif mode == _MODE_MULTI_SYNC:
                        loop.call_soon_threadsafe(_dispatch_sync_batch, self, payload, event)
                    elif mode == _MODE_SINGLE_ASYNC:
                        loop.call_soon_threadsafe(self._start_async_handler, loop, payload, event, extra)
                    else:
                        loop.call_soon_threadsafe(_dispatch_mixed_batch, self, loop, payload, event)
                    return
                except RuntimeError:
                    if self._shutdown:
                        return
                    # Loop closed concurrently; fall through to thread-pool fallback.

        # Fallback: no running/open event loop attached.
        if mode == _MODE_SINGLE_SYNC:
            self._submit_to_pool(_safe_call_locked, self, payload, event, extra)
        elif mode == _MODE_MULTI_SYNC:
            self._submit_to_pool(_dispatch_sync_batch_locked, self, payload, event)
        elif mode == _MODE_SINGLE_ASYNC:
            logger.warning("No event loop set; dropping async handler for %s", event_type.__name__)
        else:
            sync_entries: tuple[SyncDispatchEntry, ...] = tuple(
                (entry_handler, entry_timing) for entry_handler, is_async, entry_timing in payload if not is_async
            )
            dropped_count = len(payload) - len(sync_entries)
            for _dropped_index in range(dropped_count):
                logger.warning("No event loop set; dropping async handler for %s", event_type.__name__)
            if len(sync_entries) == 1:
                single_handler, single_timing = sync_entries[0]
                self._submit_to_pool(_safe_call_locked, self, single_handler, event, single_timing)
            elif sync_entries:
                self._submit_to_pool(_dispatch_sync_batch_locked, self, sync_entries, event)

    def _start_async_handler(
        self,
        loop: asyncio.AbstractEventLoop,
        handler: AsyncEventHandler,
        event: AnyEvent,
        timing_entry: list[float],
    ) -> None:
        """Schedule an async handler task onto the loop (used for off-thread publishes)."""
        self._schedule_async_task(loop, handler, event, timing_entry)

    async def _run_async_handler(
        self,
        handler: AsyncEventHandler,
        event: AnyEvent,
        timing_entry: list[float],
    ) -> None:
        """Execute an async event handler, recording duration and logging errors."""
        if self._shutdown:
            return
        started = _perf_counter()
        try:
            await handler(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            with self._lock:
                self._error_count += 1
                current_errors = self._error_count
            logger.exception(
                "Event handler error (event=Async, errors_so_far=%d)",
                current_errors,
            )
        finally:
            duration = _perf_counter() - started
            with self._lock:
                timing_entry[0] += 1
                timing_entry[1] += duration
                if duration > timing_entry[2]:
                    timing_entry[2] = duration

    def _async_safe_call(self, task: asyncio.Task) -> None:
        """Handle exceptions from async event handlers."""
        try:
            task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            with self._lock:
                self._error_count += 1
                current_errors = self._error_count
            logger.exception(
                "Event handler error (event=Async, errors_so_far=%d)",
                current_errors,
            )

    def _record_handler_timing(self, handler: Callable[..., Any], event: AnyEvent, duration_seconds: float) -> None:
        """Accumulate per-handler durations so slow handlers can be attributed."""
        handler_name = getattr(handler, "__qualname__", None)
        if handler_name is None:
            handler_name = repr(handler)
        key = (type(event).__name__, handler_name)
        with self._lock:
            entry = self._handler_timings.get(key)
            if entry is None:
                entry = [0.0, 0.0, 0.0]
                self._handler_timings[key] = entry
            entry[0] += 1
            entry[1] += duration_seconds
            if duration_seconds > entry[2]:
                entry[2] = duration_seconds

    def handler_stats(self) -> list[dict[str, Any]]:
        """Per-handler timing snapshot, worst max-duration first."""
        with self._lock:
            rows = [
                {
                    "event": event_name,
                    "handler": handler_name,
                    "count": int(entry[0]),
                    "total_ms": round(entry[1] * 1000.0, 3),
                    "max_ms": round(entry[2] * 1000.0, 3),
                }
                for (event_name, handler_name), entry in self._handler_timings.items()
                if entry[0] > 0
            ]
        rows.sort(key=lambda row: row["max_ms"], reverse=True)
        return rows

    def _safe_call(self, handler: EventHandler, event: AnyEvent) -> None:
        """Safely call a handler, catching and logging exceptions."""
        started = _perf_counter()
        try:
            handler(event)
        except Exception:
            with self._lock:
                self._error_count += 1
                current_errors = self._error_count
            handler_name = getattr(handler, "__qualname__", None) or repr(handler)
            logger.exception(
                "Event handler error (event=%s, handler=%s, errors_so_far=%d)",
                type(event).__name__,
                handler_name,
                current_errors,
            )
        finally:
            self._record_handler_timing(handler, event, _perf_counter() - started)

    def shutdown(self, wait: bool = True) -> None:
        """Shutdown the event bus, cancelling tracked async tasks and clearing state."""
        with self._lock:
            if self._shutdown:
                return
            self._shutdown = True
            attached_loop = self._loop
            pending_tasks = list(self._async_tasks)
            self._loop = None
            self._subscribers.clear()
            self._sorted_handlers_cache.clear()
            self._dispatch_cache = {}
            self._async_tasks.clear()

        if attached_loop is not None and not attached_loop.is_closed():
            on_attached_loop = _get_running_loop() is attached_loop
            for pending_task in pending_tasks:
                if pending_task.done():
                    continue
                if on_attached_loop:
                    pending_task.cancel()
                else:
                    with contextlib.suppress(RuntimeError):
                        attached_loop.call_soon_threadsafe(pending_task.cancel)

        self._thread_pool.shutdown(wait=wait)
        global _event_bus
        with _event_bus_lock:
            if _event_bus is self:
                _event_bus = None

    def __enter__(self) -> EventBus:
        return self

    def __exit__(self, exception_type: Any, exception_value: Any, traceback: Any) -> None:
        self.shutdown(wait=True)

    def on(
        self,
        event_type_or_handler: type[AnyEvent] | Callable[[AnyEvent], Any] | None = None,
        *,
        priority: int = 0,
    ) -> Any:
        """Decorator to subscribe to an event."""

        def decorator(handler: Callable[[AnyEvent], Any]) -> Callable[[AnyEvent], Any]:
            resolved_event_type = event_type_or_handler
            if resolved_event_type is None or not isinstance(resolved_event_type, type):
                resolved_event_type = resolve_event_type_from_signature(handler)

            self.subscribe(resolved_event_type, handler, priority=priority)
            return handler

        if isinstance(event_type_or_handler, type):
            return decorator
        if callable(event_type_or_handler):
            handler_func = event_type_or_handler
            resolved_event_type = resolve_event_type_from_signature(handler_func)
            self.subscribe(resolved_event_type, handler_func, priority=priority)
            return handler_func
        return decorator

    def group(self) -> SubscriptionGroup:
        """Create a new subscription group."""
        return SubscriptionGroup(self)

    def bind(self, instance: Any) -> SubscriptionGroup:
        """Scan the instance for @listen decorated methods and subscribe them."""
        group = self.group()
        bound_names: set[str] = set()

        for class_in_mro in type(instance).__mro__:
            for name, value in class_in_mro.__dict__.items():
                if name in bound_names:
                    continue

                func = value
                if isinstance(func, (staticmethod, classmethod)):
                    func = func.__func__
                elif isinstance(func, property):
                    func = func.fget

                listeners = getattr(func, "_event_listeners", None)
                if listeners:
                    bound_names.add(name)
                    member = getattr(instance, name)
                    for event_type, priority in listeners:
                        group.subscribe(event_type, member, priority=priority)
        return group


def on(
    event_type_or_handler: type[AnyEvent] | Callable[[AnyEvent], Any] | None = None,
    *,
    priority: int = 0,
) -> Any:
    """Decorator to subscribe a handler to the global event bus."""
    return get_event_bus().on(event_type_or_handler, priority=priority)


def listen(
    event_type_or_handler: type[AnyEvent] | Callable[..., Any] | None = None,
    *,
    priority: int = 0,
) -> Any:
    """Decorator to mark a class method as an event listener."""

    def decorator(method: Callable[..., Any]) -> Callable[..., Any]:
        resolved_event_type = event_type_or_handler
        if resolved_event_type is None or not isinstance(resolved_event_type, type):
            resolved_event_type = resolve_event_type_from_signature(method, parameter_index=1)

        if not hasattr(method, "_event_listeners"):
            method._event_listeners = []
        method._event_listeners.append((resolved_event_type, priority))
        return method

    if isinstance(event_type_or_handler, type):
        return decorator
    if callable(event_type_or_handler):
        return decorator(event_type_or_handler)
    return decorator


def bind(instance: Any) -> SubscriptionGroup:
    """Scan the instance for @listen decorated methods and bind them to the global event bus."""
    return get_event_bus().bind(instance)


# Global event bus instance
_event_bus: EventBus | None = None
_event_bus_lock = threading.RLock()


def get_event_bus() -> EventBus:
    """Get the global event bus instance, creating it if necessary."""
    global _event_bus
    with _event_bus_lock:
        if _event_bus is None or _event_bus._shutdown:
            _event_bus = EventBus()
        return _event_bus


def set_event_bus(bus: EventBus) -> None:
    """Set the global event bus instance.

    Replacing a previously installed bus deterministically shuts down the
    previous one so its thread pool is not leaked for the process lifetime.
    Passing the same bus back is a no-op that does not shut it down.
    """
    global _event_bus
    with _event_bus_lock:
        previous_bus = _event_bus if (_event_bus is not None and _event_bus is not bus) else None
        _event_bus = bus
    if previous_bus is not None:
        with contextlib.suppress(Exception):
            previous_bus.shutdown(wait=False)


def shutdown_global_event_bus() -> None:
    """Deterministically shut down and clear the global event bus and backlog probe.

    Safe to call when no global bus is set. After this call, the next
    get_event_bus() creates a fresh bus instead of reusing a shut-down one
    (which would silently drop events).
    """
    global _event_bus
    with _event_bus_lock:
        previous_bus = _event_bus
        _event_bus = None
    if previous_bus is not None:
        with contextlib.suppress(Exception):
            previous_bus.shutdown(wait=False)
    from dendrophis.events.diagnostics import stop_loop_backlog_probe

    stop_loop_backlog_probe()


def publish(event: AnyEvent) -> None:
    """Publish an event to the active global event bus without resurrecting a shut-down one."""
    with _event_bus_lock:
        active_bus = _event_bus
    if active_bus is None or active_bus._shutdown:
        return
    active_bus.publish(event)


def subscribe(
    event_type: type[AnyEvent],
    handler: EventHandler | AsyncEventHandler,
    *,
    priority: int = 0,
) -> Subscription:
    """Subscribe to an event type on the global event bus."""
    return get_event_bus().subscribe(event_type, handler, priority=priority)


def unsubscribe(
    subscription_or_event_type: Subscription | type[AnyEvent],
    handler: EventHandler | AsyncEventHandler | None = None,
) -> None:
    """Unsubscribe from the global event bus."""
    get_event_bus().unsubscribe(subscription_or_event_type, handler)
