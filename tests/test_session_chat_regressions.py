"""Regression tests for chat orchestration nudge cleanup and async memory recall thread safety."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import MagicMock

import pytest

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig, LLMConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import ErrorEvent, EventBus, MemoryAssociationEvent, MemoryRecallRequestEvent, TurnResult
from dendrophis.session.chat import ChatOrchestrator
from dendrophis.session.events import SessionEventHandler
from dendrophis.session.session import Session

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_session,
]


class _Recorder:
    def __init__(self) -> None:
        self.events: list[object] = []

    def publish(self, event: object) -> None:
        self.events.append(event)


class _NudgeThenTruncatedThenFinalLLM:
    """Turn 1 triggers continuation nudge; Turn 2 fails with incomplete_tool_call;
    Turn 3 returns the final answer after truncation recovery."""

    def __init__(self) -> None:
        self.calls = 0

    async def stream_chat(self, messages, tools=None, enable_cache_control=False):
        self.calls += 1
        if self.calls == 1:
            yield TurnResult(
                text="Let me read the configuration file first.",
                reasoning="",
                tool_calls=[],
                finish_reason="stop",
            )
            return
        if self.calls == 2:
            yield ErrorEvent(message="Model output contains an unrecoverable tool call. code=incomplete_tool_call")
            return
        yield TurnResult(
            text="Recovered final response.",
            reasoning="",
            tool_calls=[],
            finish_reason="stop",
        )


@pytest.mark.anyio
async def test_nudge_pending_reset_on_truncated_tool_call_error() -> None:
    """Popping a continuation nudge on truncated tool-call error must clear nudge_pending
    and transcript entry so the truncation-recovery message is not later merged as a nudge."""
    config = DendrophisConfig(
        llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="test-key", continuation_nudge=True)
    )
    config.caching.enabled = False
    context = ContextManager(config)
    recorder = _Recorder()
    llm = _NudgeThenTruncatedThenFinalLLM()

    orchestrator = ChatOrchestrator(
        context=context,
        llm=llm,
        stats=MagicMock(),
        config=config,
        event_bus=recorder,
        understanding_detector=MagicMock(),
        tool_registry=None,
        tool_executor_session=None,
        skill_manager=None,
        compactor=MagicMock(),
    )

    await orchestrator.send_message("check config")

    assert llm.calls == 3
    # The popped continuation nudge must not remain in messages or transcript.
    assert not any(
        "You described an action but did not call a tool" in str(msg.get("content", "")) for msg in context.messages
    )
    assert not any(
        "You described an action but did not call a tool" in str(msg.get("content", "")) for msg in context.transcript
    )
    # Because nudge_pending was cleared, the truncation-recovery exchange was NOT merged
    # into the pre-nudge assistant turn.
    assert any("cut off mid-stream" in str(msg.get("content", "")) for msg in context.messages)
    assert context.messages[-1]["content"] == "Recovered final response."


@pytest.mark.anyio
async def test_memory_recall_request_emits_on_event_loop_thread(tmp_path) -> None:
    """MemoryRecallRequestEvent must run association generation off-loop but publish
    MemoryAssociationEvent on the event loop thread so UI handlers stay thread-safe."""
    config_file = tmp_path / "dendrophis.yaml"
    config_file.write_text(
        "llm:\n  model: test-model\n  api_key: test-key\n  base_url: http://127.0.0.1:9/v1\n",
        encoding="utf-8",
    )
    load_result = ConfigLoader.load(str(config_file))
    bus = EventBus()
    bus.set_event_loop(asyncio.get_running_loop())

    main_thread_id = threading.get_ident()
    generator_thread_ids: list[int] = []
    emit_thread_ids: list[int] = []
    received_event = asyncio.Event()

    class _FakeAssociationGenerator:
        def _generate_association(self, trigger: str) -> MemoryAssociationEvent:
            generator_thread_ids.append(threading.get_ident())
            return MemoryAssociationEvent(
                trigger=trigger,
                memory_content="remembered fact",
                memory_summary="remembered summary",
                memory_id="mem1234567890abc",
                relevance_score=0.9,
                confidence="strong",
                when="earlier today",
                source="manual",
            )

    session = Session(config_loader=load_result.loader, event_bus=bus)
    session._chat.association_generator = _FakeAssociationGenerator()
    handler = SessionEventHandler(
        session=session,
        event_bus=bus,
        config_loader=load_result.loader,
        context=session.context,
        llm=session.llm,
        stats=session.stats,
        understanding_detector=session._understanding_detector,
        debug_logger=None,
        stream_lock=session._stream_lock,
        cancel_flag=session._cancel_flag,
        pending_confirmations=session._pending_confirmations,
        confirmation_results=session._confirmation_results,
    )
    session._event_handler = handler

    def _on_association(_event: MemoryAssociationEvent) -> None:
        emit_thread_ids.append(threading.get_ident())
        received_event.set()

    bus.subscribe(MemoryAssociationEvent, _on_association)
    try:
        bus.publish(MemoryRecallRequestEvent(trigger="thread safety"))
        await asyncio.wait_for(received_event.wait(), timeout=5.0)

        assert len(generator_thread_ids) == 1
        assert generator_thread_ids[0] != main_thread_id
        assert emit_thread_ids == [main_thread_id]
    finally:
        await session.aclose()
        bus.shutdown(wait=False)


@pytest.mark.anyio
async def test_slash_commands_and_closed_state_are_gated_by_turn_state() -> None:
    """/skill and /stop must be rejected while streaming, and send_message must reject after close()."""
    config = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
    config.caching.enabled = False
    context = ContextManager(config)
    recorder = _Recorder()
    skill_manager = MagicMock()
    skill_manager.active_skills = {"sample": object()}
    orchestrator = ChatOrchestrator(
        context=context,
        llm=MagicMock(),
        stats=MagicMock(),
        config=config,
        event_bus=recorder,
        understanding_detector=MagicMock(),
        tool_registry=None,
        tool_executor_session=None,
        skill_manager=skill_manager,
        compactor=MagicMock(),
    )

    orchestrator._streaming = True
    message_count_before = len(context.messages)
    await orchestrator.send_message("/stop")
    assert len(context.messages) == message_count_before
    assert "sample" in skill_manager.active_skills
    assert any(isinstance(event, ErrorEvent) and "Already streaming" in event.message for event in recorder.events)

    # Idle request_cancel must NOT leave cancel_flag armed.
    orchestrator._streaming = False
    orchestrator.request_cancel()
    assert not orchestrator.cancel_flag.is_set()

    # Terminal CLOSED rejects subsequent turns.
    orchestrator.close()
    await orchestrator.send_message("after close")
    assert any(isinstance(event, ErrorEvent) and "closed" in event.message.lower() for event in recorder.events)


@pytest.mark.anyio
async def test_append_user_failure_emits_waiting_for_input() -> None:
    """If context.append_user raises, send_message must still emit WaitingForInputEvent."""
    from dendrophis.events import WaitingForInputEvent

    config = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
    config.caching.enabled = False
    failing_context = MagicMock()
    failing_context.append_user.side_effect = RuntimeError("context boom")
    recorder = _Recorder()
    orchestrator = ChatOrchestrator(
        context=failing_context,
        llm=MagicMock(),
        stats=MagicMock(),
        config=config,
        event_bus=recorder,
        understanding_detector=MagicMock(),
        tool_registry=None,
        tool_executor_session=None,
        skill_manager=None,
        compactor=MagicMock(),
    )

    await orchestrator.send_message("hello")
    assert orchestrator.is_streaming() is False
    assert any(isinstance(event, ErrorEvent) and "context boom" in event.message for event in recorder.events)
    assert any(isinstance(event, WaitingForInputEvent) for event in recorder.events)


@pytest.mark.anyio
async def test_mid_nudge_cancel_rolls_back_nudge_and_skips_compaction() -> None:
    """Cancelling during a post-nudge stream pops the synthetic nudge, and auto-compaction
    does not fire while nudge_pending is True."""
    from dendrophis.events import TextDeltaEvent

    config = DendrophisConfig(
        llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k", continuation_nudge=True)
    )
    config.caching.enabled = False
    context = ContextManager(config)
    context.needs_compaction = lambda: True  # type: ignore[method-assign]
    recorder = _Recorder()
    compact_calls = 0

    async def fake_compactor(_ctx, _llm, enable_caching=False):
        nonlocal compact_calls
        compact_calls += 1
        return {"compacted": False}

    call_number = 0
    orchestrator_ref: dict[str, ChatOrchestrator] = {}

    class _NudgeThenCancelLLM:
        async def stream_chat(self, messages, tools=None, enable_cache_control=False):
            nonlocal call_number
            call_number += 1
            if call_number == 1:
                yield TurnResult(
                    text="Let me inspect that file first.",
                    reasoning="",
                    tool_calls=[],
                    finish_reason="stop",
                )
                return
            orchestrator_ref["instance"].request_cancel()
            yield TextDeltaEvent(delta="partial")

    orchestrator = ChatOrchestrator(
        context=context,
        llm=_NudgeThenCancelLLM(),
        stats=MagicMock(),
        config=config,
        event_bus=recorder,
        understanding_detector=MagicMock(),
        tool_registry=None,
        tool_executor_session=None,
        skill_manager=None,
        compactor=fake_compactor,
    )
    orchestrator_ref["instance"] = orchestrator

    await orchestrator.send_message("check file")
    assert call_number == 2
    assert compact_calls == 1  # fired before turn 1, skipped while nudge_pending on turn 2
    assert not any(
        "You described an action but did not call a tool" in str(message.get("content", ""))
        for message in context.messages
    )
    assert not orchestrator.cancel_flag.is_set()


@pytest.mark.anyio
async def test_cancelled_tool_execution_does_not_trip_failure_limit() -> None:
    """Backfilled cancelled tool results must not increment consecutive_failures or emit failure-limit error."""
    from dendrophis.events import ToolCall

    config = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
    config.caching.enabled = False
    config.tools.max_consecutive_failures = 0
    context = ContextManager(config)
    recorder = _Recorder()

    class _SingleToolLLM:
        async def stream_chat(self, messages, tools=None, enable_cache_control=False):
            yield TurnResult(
                text="",
                reasoning="",
                tool_calls=[ToolCall(index=0, id="call_1", name="read_file", arguments='{"path": "a.py"}')],
                finish_reason="tool_calls",
            )

    class _EarlyCancelExecutor:
        async def execute(self, tool_calls):
            return []  # simulates early cancel omitting tool result

    orchestrator = ChatOrchestrator(
        context=context,
        llm=_SingleToolLLM(),
        stats=MagicMock(),
        config=config,
        event_bus=recorder,
        understanding_detector=MagicMock(),
        tool_registry=None,
        tool_executor_session=_EarlyCancelExecutor(),
        skill_manager=None,
        compactor=MagicMock(),
    )

    await orchestrator.send_message("run tool")
    assert not any(
        isinstance(event, ErrorEvent) and "Exceeded maximum consecutive failures" in event.message
        for event in recorder.events
    )
    assert any(
        message.get("role") == "tool" and message.get("tool_call_id") == "call_1" for message in context.messages
    )


@pytest.mark.anyio
async def test_completion_loop_respects_global_iteration_cap() -> None:
    """A runaway tool loop stops cleanly at max_loop_iterations."""
    from dendrophis.events import ToolCall
    from dendrophis.tools.executor import ToolResult

    config = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
    config.caching.enabled = False
    config.tools.max_loop_iterations = 3  # type: ignore[attr-defined]
    context = ContextManager(config)
    recorder = _Recorder()
    stream_calls = 0

    class _InfiniteToolLLM:
        async def stream_chat(self, messages, tools=None, enable_cache_control=False):
            nonlocal stream_calls
            stream_calls += 1
            yield TurnResult(
                text="",
                reasoning="",
                tool_calls=[ToolCall(index=0, id=f"call_{stream_calls}", name="echo", arguments="{}")],
                finish_reason="tool_calls",
            )

    class _OkExecutor:
        async def execute(self, tool_calls):
            return [ToolResult(tool_call_id=tool_calls[0].id, name="echo", content="ok", success=True)]

    orchestrator = ChatOrchestrator(
        context=context,
        llm=_InfiniteToolLLM(),
        stats=MagicMock(),
        config=config,
        event_bus=recorder,
        understanding_detector=MagicMock(),
        tool_registry=None,
        tool_executor_session=_OkExecutor(),
        skill_manager=None,
        compactor=MagicMock(),
    )

    await orchestrator.send_message("loop forever")
    assert stream_calls == 3
    assert any(
        isinstance(event, ErrorEvent) and "Exceeded maximum tool-loop iterations" in event.message
        for event in recorder.events
    )
