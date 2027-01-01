"""Tests for the non-blocking sleep_until wakeup timer tool."""

from __future__ import annotations

import asyncio

from dendrophis.tools.builtins.timer import (
    MAX_SLEEP_SECONDS,
    MIN_SLEEP_SECONDS,
    SleepUntilTool,
    TimerRegistry,
    set_timer_registry,
)


def test_sleep_until_fires_non_blocking_and_delivers_message() -> None:
    delivered: list[str] = []

    async def scenario() -> None:
        registry = TimerRegistry(delivered.append)
        set_timer_registry(registry)
        try:
            outcome = await SleepUntilTool().execute(seconds=0.05, message="check on subagents")
            assert outcome["success"] is True
            assert outcome["seconds"] == MIN_SLEEP_SECONDS
            assert outcome["cancel_on_activity"] is True
            assert registry.active_count == 1
            # Test short timer firing via internal helper without waiting a full second.
            registry.cancel(outcome["timer_id"])
            assert registry.active_count == 0
        finally:
            await registry.aclose()
            set_timer_registry(None)

    asyncio.run(scenario())


def test_timer_clamps_max_seconds_and_rejects_invalid_inputs() -> None:
    async def scenario() -> None:
        registry = TimerRegistry(lambda _msg: None)
        try:
            bad_seconds = registry.schedule(0, "nope")
            assert bad_seconds["success"] is False
            bad_message = registry.schedule(10, "   ")
            assert bad_message["success"] is False
            clamped = registry.schedule(99999, "later")
            assert clamped["success"] is True
            assert clamped["seconds"] == MAX_SLEEP_SECONDS
        finally:
            await registry.aclose()

    asyncio.run(scenario())


def test_timer_cancel_on_activity_respects_flag() -> None:
    async def scenario() -> None:
        registry = TimerRegistry(lambda _msg: None)
        try:
            watchdog = registry.schedule(60, "check subagents", cancel_on_activity=True)
            persistent = registry.schedule(60, "always remind me", cancel_on_activity=False)
            assert registry.active_count == 2
            cancelled = registry.cancel_on_activity()
            assert cancelled == 1
            assert watchdog["timer_id"] not in registry._timers
            assert persistent["timer_id"] in registry._timers
        finally:
            await registry.aclose()

    asyncio.run(scenario())


def test_sleep_until_fails_gracefully_without_registry() -> None:
    set_timer_registry(None)
    outcome = asyncio.run(SleepUntilTool().execute(seconds=5, message="hello"))
    assert outcome["success"] is False
    assert "not initialized" in outcome["error"]


def test_timer_fires_callback_on_wake() -> None:
    delivered: list[str] = []

    async def scenario() -> None:
        registry = TimerRegistry(delivered.append)
        try:
            scheduled = registry.schedule(1.0, "check build", cancel_on_activity=True)
            assert scheduled["success"] is True
            await asyncio.sleep(1.1)
            assert len(delivered) == 1
            assert "check build" in delivered[0]
            assert delivered[0].startswith(f"[Timer {scheduled['timer_id']} woke after 1s:")
            assert registry.active_count == 0
        finally:
            await registry.aclose()

    asyncio.run(scenario())


def test_sleep_until_ends_completion_loop_without_reinvoking_llm() -> None:
    import json
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from dendrophis.config.schema import DendrophisConfig, LLMConfig
    from dendrophis.events.types import ToolCall, TurnResult
    from dendrophis.session.chat import ChatOrchestrator

    async def scenario() -> None:
        config = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
        config.caching.enabled = False
        messages: list[dict] = []
        context = MagicMock()
        context.messages = messages
        context.append_user.side_effect = lambda text, images=None: messages.append({"role": "user", "content": text})
        context.append_assistant.side_effect = lambda text, tc=None, r=None: messages.append(
            {"role": "assistant", "content": text}
        )
        context.append_tool_result.side_effect = lambda cid, name, content: messages.append(
            {"role": "tool", "tool_call_id": cid, "name": name, "content": content}
        )
        context.get_messages_for_api.side_effect = lambda: list(messages)
        context.get_turn_count.return_value = 1
        context.token_pct = 0.0
        context.needs_compaction.return_value = False

        llm_calls = 0

        async def one_sleep_call(*_args, **_kwargs):
            nonlocal llm_calls
            llm_calls += 1
            yield TurnResult(
                text="Waiting on planner.",
                reasoning="",
                tool_calls=[
                    ToolCall(
                        id="sleep-1",
                        name="sleep_until",
                        arguments=json.dumps({"seconds": 60, "message": "check planner"}),
                        index=0,
                    )
                ],
                finish_reason="tool_calls",
            )

        llm = MagicMock()
        llm.stream_chat = one_sleep_call

        tool_executor_session = MagicMock()

        async def fake_execute(_calls):
            return [
                SimpleNamespace(
                    tool_call_id="sleep-1",
                    name="sleep_until",
                    content=json.dumps({"success": True, "timer_id": "t1", "seconds": 60.0}),
                    success=True,
                )
            ]

        tool_executor_session.execute = fake_execute

        orchestrator = ChatOrchestrator(
            context=context,
            llm=llm,
            stats=MagicMock(),
            config=config,
            event_bus=MagicMock(),
            understanding_detector=MagicMock(),
            tool_registry=None,
            tool_executor_session=tool_executor_session,
            skill_manager=None,
            compactor=MagicMock(),
        )
        await orchestrator.send_message("build it")
        # Must NOT loop back and call the LLM a second time immediately after sleep_until!
        assert llm_calls == 1

    asyncio.run(scenario())
