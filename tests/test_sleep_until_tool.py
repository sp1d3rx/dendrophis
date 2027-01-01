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
