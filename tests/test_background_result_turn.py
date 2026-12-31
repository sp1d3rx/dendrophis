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

    assert orchestrator.context.system_messages == ["[Subagent def (researcher) finished: done]"]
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
