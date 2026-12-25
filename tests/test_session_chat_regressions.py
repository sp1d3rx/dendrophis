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
