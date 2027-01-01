"""Non-blocking wakeup timer tool (``sleep_until``)."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dendrophis.tools.base import BaseTool

MIN_SLEEP_SECONDS = 1.0
MAX_SLEEP_SECONDS = 3600.0


@dataclass
class ScheduledTimer:
    """One active non-blocking wakeup timer."""

    timer_id: str
    seconds: float
    message: str
    cancel_on_activity: bool
    task: asyncio.Task[None]


class TimerRegistry:
    """Tracks scheduled wakeup timers and delivers them through the session callback."""

    def __init__(self, on_wake: Callable[[str], None]) -> None:
        self._on_wake = on_wake
        self._timers: dict[str, ScheduledTimer] = {}

    @property
    def active_count(self) -> int:
        return len(self._timers)

    def schedule(
        self,
        seconds: float,
        message: str,
        *,
        cancel_on_activity: bool = True,
    ) -> dict[str, Any]:
        """Schedule a non-blocking wakeup timer and return its metadata immediately."""
        stripped_message = str(message).strip()
        if not stripped_message:
            return {"success": False, "error": "Parameter 'message' must be non-empty."}
        try:
            requested_seconds = float(seconds)
        except (TypeError, ValueError):
            return {"success": False, "error": "Parameter 'seconds' must be a number."}
        if requested_seconds <= 0:
            return {"success": False, "error": "Parameter 'seconds' must be greater than 0."}

        clamped_seconds = max(MIN_SLEEP_SECONDS, min(MAX_SLEEP_SECONDS, requested_seconds))
        timer_id = uuid.uuid4().hex[:8]

        async def _wait_and_wake() -> None:
            try:
                await asyncio.sleep(clamped_seconds)
            except asyncio.CancelledError:
                return
            self._timers.pop(timer_id, None)
            self._on_wake(f"[Timer {timer_id} woke after {clamped_seconds:g}s: {stripped_message}]")

        task = asyncio.create_task(_wait_and_wake())
        self._timers[timer_id] = ScheduledTimer(
            timer_id=timer_id,
            seconds=clamped_seconds,
            message=stripped_message,
            cancel_on_activity=bool(cancel_on_activity),
            task=task,
        )
        return {
            "success": True,
            "timer_id": timer_id,
            "seconds": clamped_seconds,
            "message": stripped_message,
            "cancel_on_activity": bool(cancel_on_activity),
            "note": (
                "Timer scheduled in the background (0s elapsed; this turn is now pausing to wait). "
                + (
                    "It will auto-cancel if a subagent result or user message arrives first."
                    if cancel_on_activity
                    else "It will fire even if other activity arrives first."
                )
            ),
        }

    def cancel(self, timer_id: str) -> bool:
        """Cancel a single scheduled timer; returns False if unknown."""
        timer = self._timers.pop(timer_id, None)
        if timer is None:
            return False
        if not timer.task.done():
            timer.task.cancel()
        return True

    def cancel_on_activity(self) -> int:
        """Cancel all timers marked ``cancel_on_activity=True``."""
        to_cancel = [timer_id for timer_id, timer in self._timers.items() if timer.cancel_on_activity]
        for timer_id in to_cancel:
            self.cancel(timer_id)
        return len(to_cancel)

    def cancel_all(self) -> int:
        """Cancel every active timer synchronously."""
        timer_ids = list(self._timers.keys())
        for timer_id in timer_ids:
            self.cancel(timer_id)
        return len(timer_ids)

    async def aclose(self) -> None:
        """Cancel and await all pending timers."""
        pending_tasks = [timer.task for timer in self._timers.values()]
        self._timers.clear()
        for pending_task in pending_tasks:
            if not pending_task.done():
                pending_task.cancel()
        if pending_tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*pending_tasks, return_exceptions=True)


_current_timer_registry: TimerRegistry | None = None


def set_timer_registry(registry: TimerRegistry | None) -> None:
    """Register (or clear) the active session's timer registry."""
    global _current_timer_registry
    _current_timer_registry = registry


def get_timer_registry() -> TimerRegistry | None:
    """Return the active session's timer registry, or None if unavailable."""
    return _current_timer_registry


class SleepUntilTool(BaseTool):
    """Schedule a non-blocking wakeup message after N seconds."""

    _declared_name = "sleep_until"

    @property
    def name(self) -> str:
        return "sleep_until"

    @property
    def permission_controlled(self) -> bool:
        return False

    @property
    def description(self) -> str:
        return (
            "Schedule a non-blocking wakeup message after a given number of seconds (1-3600). "
            "Returns immediately with a timer_id and delivers 'message' later as a system message. "
            "Background subagents already wake you automatically when they finish — use this mainly "
            "for external builds/commands or as a stall-check watchdog, not tight polling loops."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "number",
                    "description": "How many seconds to wait before waking (1 to 3600).",
                },
                "message": {
                    "type": "string",
                    "description": "Prompt/reminder delivered when the timer wakes (e.g. 'check on subagents').",
                },
                "cancel_on_activity": {
                    "type": "boolean",
                    "description": (
                        "Auto-cancel the timer if a background subagent finishes or the user sends a message "
                        "first (default true, avoids duplicate wakeup turns)."
                    ),
                },
            },
            "required": ["seconds", "message"],
        }

    async def execute(
        self,
        seconds: float,
        message: str,
        cancel_on_activity: bool = True,
    ) -> dict[str, Any]:
        registry = get_timer_registry()
        if registry is None:
            return {"success": False, "error": "Timer registry is not initialized for this session."}
        return registry.schedule(seconds=seconds, message=message, cancel_on_activity=cancel_on_activity)
