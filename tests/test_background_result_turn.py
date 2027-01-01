"""Background subagent results must fire a completion turn when the session is idle."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from dendrophis.config.schema import DendrophisConfig, LLMConfig
from dendrophis.events import StreamingFinishedEvent, StreamingStartedEvent
from dendrophis.session.chat import ChatOrchestrator

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_session,
]


class _Recorder:
    def __init__(self) -> None:
        self.events: list = []

    def publish(self, event) -> None:
        self.events.append(event)


class _StubContext:
    def __init__(self) -> None:
        self.system_messages: list[str] = []
        self.messages: list[dict] = []

    def append_system(self, text) -> None:
        self.system_messages.append(text)
        self.messages.append({"role": "system", "content": text})

    def needs_compaction(self) -> bool:
        return False


def _orchestrator(recorder: _Recorder) -> ChatOrchestrator:
    config = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
    config.caching.enabled = False
    return ChatOrchestrator(
        context=_StubContext(),
        llm=MagicMock(),
        stats=MagicMock(),
        config=config,
        event_bus=recorder,
        understanding_detector=MagicMock(),
        tool_registry=MagicMock(),
        tool_executor_session=MagicMock(),
        skill_manager=None,
        compactor=MagicMock(),
    )


async def test_idle_session_fires_completion_turn() -> None:
    recorder = _Recorder()
    orchestrator = _orchestrator(recorder)
    loop_ran = asyncio.Event()

    async def instant_loop() -> None:
        loop_ran.set()

    orchestrator._run_completion_loop = instant_loop

    orchestrator.deliver_background_result("[Subagent abc (researcher) finished: done]")
    await asyncio.wait_for(loop_ran.wait(), timeout=2)
    # Wait for the completion turn to finalise before asserting the idle state.
    for _ in range(100):
        if not orchestrator.is_streaming():
            break
        await asyncio.sleep(0.02)

    assert orchestrator.context.system_messages == ["[Subagent abc (researcher) finished: done]"]
    assert orchestrator.is_streaming() is False
    assert any(isinstance(event, StreamingStartedEvent) for event in recorder.events)
    assert any(isinstance(event, StreamingFinishedEvent) for event in recorder.events)


async def test_streaming_session_only_injects_message() -> None:
    recorder = _Recorder()
    orchestrator = _orchestrator(recorder)
    loop_ran = asyncio.Event()

    async def instant_loop() -> None:
        loop_ran.set()

    orchestrator._run_completion_loop = instant_loop
    # Force the streaming state without going through send_message.
    orchestrator._streaming = True

    orchestrator.deliver_background_result("[Subagent def (researcher) finished: done]")
    await asyncio.sleep(0.05)

    # While streaming, the message is queued so it never lands ahead of the
    # in-flight assistant reply, and no competing completion turn may start.
    assert orchestrator.context.system_messages == []
    assert orchestrator._pending_background_results == ["[Subagent def (researcher) finished: done]"]
    assert not loop_ran.is_set(), "no completion turn may start while a turn is streaming"


async def test_result_delivered_midturn_fires_completion_at_turn_end() -> None:
    recorder = _Recorder()
    orchestrator = _orchestrator(recorder)
    loop_ran = asyncio.Event()

    async def instant_loop() -> None:
        loop_ran.set()

    orchestrator._run_completion_loop = instant_loop
    orchestrator._streaming = True

    orchestrator.deliver_background_result("[Subagent ghi (code-writer) finished: done]")
    await asyncio.sleep(0.05)
    assert not loop_ran.is_set()

    # Simulate the running turn finishing: the end-of-turn drain must fire the
    # completion turn instead of letting the result ride the next user message.
    orchestrator._streaming = False
    orchestrator._schedule_pending_background_completion()
    await asyncio.wait_for(loop_ran.wait(), timeout=2)

    assert orchestrator.context.system_messages == ["[Subagent ghi (code-writer) finished: done]"]


async def test_background_completion_does_not_reemit_last_user_message() -> None:
    """Background subagent turns must not re-echo the prior user message as MessageSentEvent."""
    from dendrophis.events import DoneEvent, MessageSentEvent

    recorder = _Recorder()
    orchestrator = _orchestrator(recorder)
    orchestrator.context.messages.append({"role": "user", "content": "Original user prompt"})
    orchestrator.context.get_messages_for_api = lambda: list(orchestrator.context.messages)  # type: ignore[attr-defined]
    orchestrator.context.token_pct = 0.0  # type: ignore[attr-defined]
    orchestrator.context.append_assistant = MagicMock()  # type: ignore[attr-defined]
    orchestrator.config.tools.max_consecutive_failures = 3
    orchestrator.config.tools.max_loop_iterations = 5

    async def instant_llm(*_args, **_kwargs):
        yield DoneEvent(finish_reason="stop")

    orchestrator.llm.stream_chat = instant_llm

    orchestrator.deliver_background_result("[Subagent bg1 (researcher) finished: done]")
    for _ in range(100):
        if any(isinstance(event, StreamingFinishedEvent) for event in recorder.events):
            break
        await asyncio.sleep(0.02)

    assert any(isinstance(event, StreamingFinishedEvent) for event in recorder.events)
    assert not any(isinstance(event, MessageSentEvent) for event in recorder.events)


async def test_normal_send_message_still_emits_message_sent_event() -> None:
    """Normal user turns must keep emitting MessageSentEvent for UI dedup and status."""
    from dendrophis.events import DoneEvent, MessageSentEvent

    recorder = _Recorder()
    orchestrator = _orchestrator(recorder)

    def append_user(text: str, images=None) -> None:
        orchestrator.context.messages.append({"role": "user", "content": text})

    orchestrator.context.append_user = append_user  # type: ignore[attr-defined]
    orchestrator.context.get_messages_for_api = lambda: list(orchestrator.context.messages)  # type: ignore[attr-defined]
    orchestrator.context.get_turn_count = lambda: 1  # type: ignore[attr-defined]
    orchestrator.context.token_pct = 0.0  # type: ignore[attr-defined]
    orchestrator.context.append_assistant = MagicMock()  # type: ignore[attr-defined]
    orchestrator.config.tools.max_consecutive_failures = 3
    orchestrator.config.tools.max_loop_iterations = 5

    async def instant_llm(*_args, **_kwargs):
        yield DoneEvent(finish_reason="stop")

    orchestrator.llm.stream_chat = instant_llm

    await orchestrator.send_message("Hello normal turn")

    sent_events = [event for event in recorder.events if isinstance(event, MessageSentEvent)]
    assert len(sent_events) == 1
    assert sent_events[0].message_text == "Hello normal turn"


async def test_mid_stream_background_result_lands_after_assistant_and_wakes_turn() -> None:
    """A subagent finishing during stream_chat must be appended AFTER the assistant reply and trigger wakeup."""
    from dendrophis.events.types import TurnResult

    recorder = _Recorder()
    orchestrator = _orchestrator(recorder)

    def append_user(text: str, images=None) -> None:
        orchestrator.context.messages.append({"role": "user", "content": text})

    def append_assistant(text: str, tool_calls=None, reasoning=None) -> None:
        orchestrator.context.messages.append({"role": "assistant", "content": text})

    orchestrator.context.append_user = append_user  # type: ignore[attr-defined]
    orchestrator.context.append_assistant = append_assistant  # type: ignore[attr-defined]
    orchestrator.context.get_messages_for_api = lambda: list(orchestrator.context.messages)  # type: ignore[attr-defined]
    orchestrator.context.get_turn_count = lambda: 1  # type: ignore[attr-defined]
    orchestrator.context.token_pct = 0.0  # type: ignore[attr-defined]
    orchestrator.config.tools.max_consecutive_failures = 3
    orchestrator.config.tools.max_loop_iterations = 5

    llm_calls = 0
    second_turn_done = asyncio.Event()

    async def two_phase_llm(messages, **_kwargs):
        nonlocal llm_calls
        llm_calls += 1
        if llm_calls == 1:
            # Simulate planner finishing WHILE the orchestrator is still streaming its reply.
            orchestrator.deliver_background_result('[Subagent p1 (planner) finished: {"files": []}]')
            yield TurnResult(text="Planner in flight.", reasoning="", tool_calls=[], finish_reason="stop")
            return
        # On the wakeup turn, the LAST message must be the planner's system result (after the assistant reply).
        assert messages[-1]["role"] == "system"
        assert "planner" in messages[-1]["content"]
        assert messages[-2]["role"] == "assistant"
        assert "Planner in flight." in messages[-2]["content"]
        second_turn_done.set()
        yield TurnResult(text="Dispatching writers.", reasoning="", tool_calls=[], finish_reason="stop")

    orchestrator.llm.stream_chat = two_phase_llm

    await orchestrator.send_message("Build ant farm")
    await asyncio.wait_for(second_turn_done.wait(), timeout=2.0)
    assert llm_calls == 2


async def test_queued_user_message_during_background_wakeup_is_not_dropped() -> None:
    """A user message sent while a turn + background result are in flight must execute next, never be dropped."""
    from dendrophis.events.types import TurnResult

    recorder = _Recorder()
    orchestrator = _orchestrator(recorder)

    def append_user(text: str, images=None) -> None:
        orchestrator.context.messages.append({"role": "user", "content": text})

    def append_assistant(text: str, tool_calls=None, reasoning=None) -> None:
        orchestrator.context.messages.append({"role": "assistant", "content": text})

    orchestrator.context.append_user = append_user  # type: ignore[attr-defined]
    orchestrator.context.append_assistant = append_assistant  # type: ignore[attr-defined]
    orchestrator.context.get_messages_for_api = lambda: list(orchestrator.context.messages)  # type: ignore[attr-defined]
    orchestrator.context.get_turn_count = lambda: 1  # type: ignore[attr-defined]
    orchestrator.context.token_pct = 0.0  # type: ignore[attr-defined]
    orchestrator.config.tools.max_consecutive_failures = 3
    orchestrator.config.tools.max_loop_iterations = 5

    llm_calls = 0
    second_turn_done = asyncio.Event()
    captured_second_turn_messages: list[dict] = []

    async def racing_llm(messages, **_kwargs):
        nonlocal llm_calls
        llm_calls += 1
        if llm_calls == 1:
            # Both a background subagent completion AND a queued user message arrive mid-turn.
            orchestrator.deliver_background_result('[Subagent s1 (researcher) finished: {"synthesis": "done"}]')
            await orchestrator.send_message("why are you trying to do this instead of having a subagent do it")
            yield TurnResult(text="First turn ended.", reasoning="", tool_calls=[], finish_reason="stop")
            return
        captured_second_turn_messages.extend(messages)
        second_turn_done.set()
        yield TurnResult(text="Good point, delegating now.", reasoning="", tool_calls=[], finish_reason="stop")

    orchestrator.llm.stream_chat = racing_llm

    await orchestrator.send_message("Initial request")
    await asyncio.wait_for(second_turn_done.wait(), timeout=2.0)

    assert llm_calls == 2
    assert not any("Already streaming" in getattr(ev, "message", "") for ev in recorder.events)
    assert captured_second_turn_messages[-1]["role"] == "user"
    assert "instead of having a subagent do it" in captured_second_turn_messages[-1]["content"]
    assert any(
        msg["role"] == "system" and "researcher" in msg["content"] for msg in captured_second_turn_messages
    )
