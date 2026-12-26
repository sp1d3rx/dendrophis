"""Ring-2 regression tests for Medium state machines (#35, #37, #39, #40, #41)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest

from dendrophis.caching.understanding import (
    _MAX_MESSAGE_TYPE_HISTORY,
    UnderstandingPhase,
    UnderstandingPhaseDetector,
    should_cache_understanding_block,
)
from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import (
    CompactionCompletedEvent,
    CompactionFailedEvent,
    CompactionStartedEvent,
    EventBus,
    TextDeltaEvent,
    WaitingForInputEvent,
)
from dendrophis.llm.compactor import TAIL_MSG_MAX_CHARS, compact
from dendrophis.session.chat_stats import SessionStats, StreamTimer
from dendrophis.subagents.executor import _MAX_TRACKED_TASK_STATUSES, SubagentExecutor, SubagentTaskStatus
from dendrophis.subagents.messages import SubagentRequest, SubagentResponse
from dendrophis.tools.builtins.todo_manager import TodoManager

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_caching,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_session,
    pytest.mark.subsystem_tools,
]


class _FakeClock:
    def __init__(self, start: float = 500.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


# --- #35: StreamTimer & SessionStats -------------------------------------------


def test_stream_timer_unstarted_and_session_stats_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _FakeClock(start=1000.0)
    monkeypatch.setattr("dendrophis.session.chat_stats.time.monotonic", clock)

    # Calling on_token() before start_turn() must yield TTFT 0.0, not monotonic uptime.
    timer = StreamTimer()
    arrival = timer.on_token(4)
    assert arrival.time_to_first_token == 0.0

    # SessionStats.start_turn() clears previous turn's TPS and TTFT.
    stats = SessionStats(tokens_per_sec=99.0, time_to_first_token=1.5)
    stats.start_turn()
    assert stats.tokens_per_sec == 0.0
    assert stats.time_to_first_token == 0.0

    # finish_turn() closes the open segment so later clock advance does not dilute TPS.
    stats.record_token("hello world " * 10)
    clock.advance(1.0)
    stats.finish_turn()
    finished_duration = stats.timer.active_duration
    clock.advance(10.0)
    assert stats.timer.active_duration == finished_duration


# --- #37: Multi-round compaction -----------------------------------------------


@pytest.mark.asyncio
async def test_compactor_does_not_mutate_tail_on_failed_summarize(monkeypatch: pytest.MonkeyPatch) -> None:
    event_bus = EventBus()
    published: list[object] = []
    event_bus.subscribe(CompactionStartedEvent, published.append)
    event_bus.subscribe(CompactionFailedEvent, published.append)
    event_bus.subscribe(CompactionCompletedEvent, published.append)
    monkeypatch.setattr("dendrophis.llm.compactor.get_event_bus", lambda: event_bus)

    config = DendrophisConfig(system_prompt="sys")
    context = ContextManager(config)
    long_tail = "x" * (TAIL_MSG_MAX_CHARS + 500)
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old 1"},
        {"role": "assistant", "content": "old reply 1"},
        {"role": "user", "content": "old 2"},
        {"role": "assistant", "content": "old reply 2"},
        {"role": "user", "content": long_tail},
        {"role": "assistant", "content": long_tail},
    ]

    class _FailingLLM:
        async def stream_chat(self, *_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
            raise RuntimeError("boom")
            yield  # pragma: no cover

    with pytest.raises(RuntimeError, match="boom"):
        await compact(context, _FailingLLM())

    assert len(context.messages[-1]["content"]) == len(long_tail)
    await asyncio.sleep(0.03)
    event_bus.shutdown(wait=True)
    assert [type(event) for event in published] == [CompactionStartedEvent, CompactionFailedEvent]


@pytest.mark.asyncio
async def test_compactor_round2_failure_keeps_round1_commit_and_emits_completed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_bus = EventBus()
    published: list[object] = []
    event_bus.subscribe(CompactionStartedEvent, published.append)
    event_bus.subscribe(CompactionFailedEvent, published.append)
    event_bus.subscribe(CompactionCompletedEvent, published.append)
    monkeypatch.setattr("dendrophis.llm.compactor.get_event_bus", lambda: event_bus)

    config = DendrophisConfig(system_prompt="sys")
    config.llm.context_limit = 200
    config.llm.compaction_threshold = 0.2
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        *[
            {"role": "user" if index % 2 == 0 else "assistant", "content": f"turn {index} " + "a" * 300}
            for index in range(10)
        ],
    ]
    context.recalculate_tokens()

    call_count = 0

    class _FailSecondRoundLLM:
        async def stream_chat(self, *_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                yield TextDeltaEvent(delta="Summary round 1")
                return
            raise RuntimeError("round 2 exploded")

    with pytest.raises(RuntimeError, match="round 2 exploded"):
        await compact(context, _FailSecondRoundLLM())
    await asyncio.sleep(0.03)
    event_bus.shutdown(wait=True)
    assert [type(event) for event in published] == [CompactionStartedEvent, CompactionCompletedEvent]


@pytest.mark.asyncio
async def test_compactor_cancel_emits_failed_event(monkeypatch: pytest.MonkeyPatch) -> None:
    event_bus = EventBus()
    published: list[object] = []
    event_bus.subscribe(CompactionStartedEvent, published.append)
    event_bus.subscribe(CompactionFailedEvent, published.append)
    monkeypatch.setattr("dendrophis.llm.compactor.get_event_bus", lambda: event_bus)

    config = DendrophisConfig(system_prompt="sys")
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "old 1"},
        {"role": "assistant", "content": "old reply 1"},
        {"role": "user", "content": "recent"},
        {"role": "assistant", "content": "recent reply"},
    ]

    class _CancelLLM:
        async def stream_chat(self, *_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
            raise asyncio.CancelledError
            yield  # pragma: no cover

    with pytest.raises(asyncio.CancelledError):
        await compact(context, _CancelLLM())

    await asyncio.sleep(0.03)
    event_bus.shutdown(wait=True)
    assert [type(event) for event in published] == [CompactionStartedEvent, CompactionFailedEvent]


# --- #39: TodoManager ----------------------------------------------------------


def test_todo_manager_toggle_resets_completed_turns_and_close_unsubscribes() -> None:
    event_bus = EventBus()
    manager = TodoManager(event_bus=event_bus)
    try:
        manager.add("ship feature")
        todo_id = manager.get_all()[0]["id"]

        manager.toggle(todo_id)  # done=True, completed_turns=0
        manager._handle_waiting_input(WaitingForInputEvent())  # completed_turns=1
        assert manager.get_all()[0]["completed_turns"] == 1

        manager.toggle(todo_id)  # done=False, completed_turns reset to 0
        assert manager.get_all()[0]["completed_turns"] == 0

        manager.toggle(todo_id)  # done=True, completed_turns=0
        manager._handle_waiting_input(WaitingForInputEvent())  # completed_turns=1 (must NOT delete yet)
        assert len(manager.get_all()) == 1
        manager._handle_waiting_input(WaitingForInputEvent())  # completed_turns=2 -> deleted
        assert manager.get_all() == []
    finally:
        manager.close()
        assert event_bus._sorted_handlers(WaitingForInputEvent) == []
        event_bus.shutdown(wait=False)


# --- #40: UnderstandingPhaseDetector ------------------------------------------


def test_understanding_detector_reset_respects_start_turn_and_bounds_history() -> None:
    detector = UnderstandingPhaseDetector(min_turns_before_established=5)
    assert detector.phase is UnderstandingPhase.EXPLORING

    for _ in range(30):
        detector.record_user_message("what is this?", turn=1)
    assert len(detector._last_user_message_types) == _MAX_MESSAGE_TYPE_HISTORY

    detector.reset(current_turn=10)
    detector.record_user_message("fix the bug", turn=11)
    assert detector.is_established() is False
    detector.record_user_message("fix the bug", turn=15)
    assert detector.is_established() is True
    assert detector.phase is UnderstandingPhase.ESTABLISHED
    assert detector.get_stats()["start_turn"] == 10

    # Unit-correct turn comparison when messages list or current_turn is provided.
    ten_messages = [{"role": "user" if index % 2 == 0 else "assistant", "content": "hi"} for index in range(10)]
    assert should_cache_understanding_block(ten_messages, checkpoint_turn=5, message_count=10) is False
    assert should_cache_understanding_block(ten_messages, checkpoint_turn=5, message_count=10, current_turn=8) is True


# --- #41: SubagentExecutor -----------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_executor_handles_emit_error_eviction_and_clarification() -> None:
    class _RegistryStub:
        def __init__(self, definitions: dict[str, Any]) -> None:
            self._definitions = definitions

        def get(self, name: str) -> Any | None:
            return self._definitions.get(name)

    async def clarify_handler(request: SubagentRequest) -> SubagentResponse:
        return SubagentResponse(agent=request.agent, task_id=request.task_id, status="needs_clarification", result={})

    executor = SubagentExecutor(event_bus=None)
    executor._event_bus = None
    executor.registry = _RegistryStub({"writer": SimpleNamespace(handler=clarify_handler)})

    # needs_clarification keeps its own distinct status.
    clarify_result = await executor.execute("writer", {"task": "edit"})
    assert clarify_result.success is True
    assert clarify_result.response is not None
    assert executor.get_status(clarify_result.response.task_id) == SubagentTaskStatus.NEEDS_CLARIFICATION

    # Failure inside _emit(SubagentTaskStartedEvent) cleans up _active_tasks.
    class _BoomBus:
        def publish(self, _event: Any) -> None:
            raise RuntimeError("bus down")

    executor._event_bus = _BoomBus()
    boom_result = await executor.execute("writer", {"task": "edit"})
    assert boom_result.success is False
    assert executor._active_tasks == {}

    # FIFO eviction must skip still-active tasks.
    executor._task_status.clear()
    executor._active_tasks["active-0"] = SimpleNamespace()  # type: ignore[assignment]
    executor._record_status("active-0", SubagentTaskStatus.RUNNING)
    for index in range(1, _MAX_TRACKED_TASK_STATUSES + 5):
        executor._record_status(f"done-{index}", SubagentTaskStatus.COMPLETE)
    assert executor.get_status("active-0") == SubagentTaskStatus.RUNNING
