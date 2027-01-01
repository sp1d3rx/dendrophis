"""Subagent execution engine."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from dendrophis.events import (
    SubagentTaskFinishedEvent,
    SubagentTaskStartedEvent,
    get_event_bus,
)

from .messages import SubagentRequest, SubagentResponse
from .registry import get_registry

_MAX_TRACKED_TASK_STATUSES = 200


class SubagentTaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass
class ExecutionResult:
    """Result of executing a subagent task."""

    success: bool
    response: SubagentResponse | None = None
    error: str | None = None
    logs: list[str] = field(default_factory=list)


class SubagentExecutor:
    """Executes subagent requests and manages their lifecycle."""

    def __init__(self, event_bus: Any | None = None, timeout_seconds: float = 300.0) -> None:
        self.registry = get_registry()
        self._event_bus = event_bus or get_event_bus()
        self.timeout_seconds = timeout_seconds
        self._active_tasks: dict[str, SubagentRequest] = {}
        self._task_status: dict[str, str] = {}

    def _emit(self, event: Any) -> None:
        """Safely emit an event to the event bus if available."""
        if self._event_bus:
            self._event_bus.publish(event)

    def _record_status(self, task_id: str, status: SubagentTaskStatus | str) -> None:
        self._task_status[task_id] = str(status)
        while len(self._task_status) > _MAX_TRACKED_TASK_STATUSES:
            evict_key = next((key for key in self._task_status if key not in self._active_tasks), None)
            if evict_key is None:
                break
            self._task_status.pop(evict_key, None)

    async def execute(
        self,
        agent: str,
        payload: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        """Execute a subagent request."""
        definition = self.registry.get(agent)
        if not definition:
            error_message = f"Unknown agent: {agent}"
            return ExecutionResult(
                success=False,
                error=error_message,
            )

        task_id = str(uuid.uuid4())[:8]
        request = SubagentRequest(
            agent=agent,
            task_id=task_id,
            payload=payload,
            context=context or {},
        )
        self._active_tasks[task_id] = request
        self._record_status(task_id, SubagentTaskStatus.PENDING)

        try:
            self._emit(
                SubagentTaskStartedEvent(
                    task_id=task_id,
                    agent_name=agent,
                    payload=payload,
                )
            )
            self._record_status(task_id, SubagentTaskStatus.RUNNING)
            if definition.handler:
                response = await definition.handler(request)
            else:
                response = SubagentResponse(
                    agent=agent,
                    task_id=task_id,
                    status="failure",
                    result={"error": f"No handler registered for {agent}"},
                )

            if response.status == "needs_clarification":
                recorded_status = SubagentTaskStatus.NEEDS_CLARIFICATION
                is_successful = True
            elif response.status == "success":
                recorded_status = SubagentTaskStatus.COMPLETE
                is_successful = True
            else:
                recorded_status = SubagentTaskStatus.FAILED
                is_successful = False
            self._record_status(task_id, recorded_status)

            self._emit(
                SubagentTaskFinishedEvent(
                    task_id=task_id,
                    agent_name=agent,
                    success=is_successful,
                    result=response.result if isinstance(response.result, dict) else {"result": response.result},
                    error_message=None if is_successful else str(response.result),
                )
            )
            return ExecutionResult(success=is_successful, response=response)

        except asyncio.CancelledError:
            self._record_status(task_id, SubagentTaskStatus.FAILED)
            with contextlib.suppress(Exception):
                self._emit(
                    SubagentTaskFinishedEvent(
                        task_id=task_id,
                        agent_name=agent,
                        success=False,
                        result=None,
                        error_message="Cancelled",
                    )
                )
            raise
        except Exception as subagent_execution_error:
            error_message = str(subagent_execution_error)
            self._record_status(task_id, SubagentTaskStatus.FAILED)
            with contextlib.suppress(Exception):
                self._emit(
                    SubagentTaskFinishedEvent(
                        task_id=task_id,
                        agent_name=agent,
                        success=False,
                        result=None,
                        error_message=error_message,
                    )
                )
            return ExecutionResult(
                success=False,
                error=error_message,
            )
        finally:
            self._active_tasks.pop(task_id, None)

    def get_status(self, task_id: str) -> str:
        """Get status of a task."""
        return self._task_status.get(task_id, SubagentTaskStatus.UNKNOWN)
