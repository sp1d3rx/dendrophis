"""Background subagent runs: spawn-and-forget with result injection.

When ``subagents.background`` is enabled in config, ``invoke_subagent`` returns
immediately with a run id and the finished result is delivered to the parent
session as a system message via the registered result handler.
"""

from __future__ import annotations

import asyncio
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


class BackgroundRegistry:
    """Tracks spawned runs and injects finished results into the parent."""

    def __init__(self, on_result: Callable[[str], None]) -> None:
        self._on_result = on_result
        self._runs: dict[str, BackgroundRun] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled: set[str] = set()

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
                    run.result = str(result.response.result)
                else:
                    run.error = (
                        result.error
                        or f"Handler returned failure: {result.response.status if result.response else 'no response'}"
                    )
            except asyncio.CancelledError:
                run.error = "cancelled"
            except Exception as run_error:
                run.error = str(run_error)
            finally:
                run.finished = True
                self._tasks.pop(run_id, None)
                summary = run.error or run.result
                self._on_result(f"[Subagent {run_id} ({agent}) finished: {summary}]")

        self._tasks[run_id] = asyncio.create_task(_run())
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
