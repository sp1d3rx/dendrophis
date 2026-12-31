"""Background subagent runs: spawn-and-forget with result injection.

When ``subagents.background`` is enabled in config, ``invoke_subagent`` returns
immediately with a run id and the finished result is delivered to the parent
session as a system message via the registered result handler.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BackgroundRun:
    """One spawned background subagent run."""

    run_id: str
    agent: str
    task: str
    started_at: float = field(default_factory=time.monotonic)
    finished: bool = False
    result: str = ""
    error: str | None = None


_SUMMARY_KEYS = ("synthesis", "summary", "result", "text", "message")
_MAX_RESULT_CHARS = 2048


def _summarize_result(raw_result: Any) -> str:
    """Pick the prose summary from a handler's schema'd result dict.

    Handlers return structured dicts (researcher: query/findings/synthesis/...);
    the injected message wants the human-readable field, not the whole dict.
    """
    if isinstance(raw_result, dict):
        for summary_key in _SUMMARY_KEYS:
            summary_value = raw_result.get(summary_key)
            if isinstance(summary_value, str) and summary_value.strip():
                return summary_value[:_MAX_RESULT_CHARS]
        return json.dumps(raw_result)[:_MAX_RESULT_CHARS]
    return str(raw_result)[:_MAX_RESULT_CHARS]


class BackgroundRegistry:
    """Tracks spawned runs and injects finished results into the parent."""

    def __init__(self, on_result: Callable[[str], None], max_concurrent: int = 1) -> None:
        self._on_result = on_result
        self._max_concurrent = max(1, max_concurrent)
        self._runs: dict[str, BackgroundRun] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled: set[str] = set()

    @property
    def can_spawn(self) -> bool:
        """True while fewer than max_concurrent runs are still in flight."""
        return len(self._tasks) < self._max_concurrent

    def spawn(
        self,
        agent: str,
        task: str,
        payload: dict[str, Any],
        context: dict[str, Any] | None,
        execute: Callable[..., Any],
    ) -> str:
        """Start a run in the background and return its id immediately."""
        run_id = uuid.uuid4().hex[:12]
        run = BackgroundRun(run_id=run_id, agent=agent, task=task)
        self._runs[run_id] = run

        async def _run() -> None:
            try:
                result = await execute(agent=agent, payload=payload, context=context or {})
                if result.success and result.response:
                    run.result = _summarize_result(result.response.result)
                else:
                    run.error = (
                        result.error
                        or f"Handler returned failure: {result.response.status if result.response else 'no response'}"
                    )
            except asyncio.CancelledError:
                run.error = "cancelled"
            except Exception as run_error:
                run.error = str(run_error)

        def _finish(_task: asyncio.Task[None]) -> None:
            # Runs for every exit path, including cancel-before-start where the
            # coroutine body never executes.
            self._tasks.pop(run_id, None)
            run.finished = True
            self._on_result(f"[Subagent {run_id} ({agent}) finished: {run.error or run.result}]")

        task = asyncio.create_task(_run())
        task.add_done_callback(_finish)
        self._tasks[run_id] = task
        return run_id

    def list_runs(self) -> list[dict[str, Any]]:
        """Snapshot of every run with id, agent, task, state, and elapsed time."""
        return [
            {
                "run_id": run.run_id,
                "agent": run.agent,
                "task": run.task,
                "state": "finished" if run.finished else "running",
                "elapsed_seconds": round(time.monotonic() - run.started_at, 1),
                "result": run.result if run.finished else None,
                "error": run.error,
            }
            for run in self._runs.values()
        ]

    def cancel(self, run_id: str) -> bool:
        """Cancel a running task; returns False when unknown or already cancelled."""
        task = self._tasks.get(run_id)
        if task is None or task.done() or run_id in self._cancelled:
            return False
        task.cancel()
        self._cancelled.add(run_id)
        run = self._runs.get(run_id)
        if run is not None and not run.finished:
            run.error = "cancelled"
        return True

    async def aclose(self) -> None:
        """Cancel every still-running task."""
        for task in list(self._tasks.values()):
            task.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        self._tasks.clear()


_registry: BackgroundRegistry | None = None


def set_background_registry(registry: BackgroundRegistry | None) -> None:
    """Set the module-level registry the background tools read."""
    global _registry
    _registry = registry


def get_background_registry() -> BackgroundRegistry | None:
    """Return the active background registry, or None when disabled."""
    return _registry
