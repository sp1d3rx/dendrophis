"""Subagent execution engine."""

from __future__ import annotations

import asyncio
import contextlib
import json
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from dendrophis.events import (
    SubagentTaskFinishedEvent,
    SubagentTaskStartedEvent,
    get_event_bus,
)

from .catalog import SUBAGENT_RESULT_CONTRACTS
from .messages import SubagentRequest, SubagentResponse
from .registry import get_registry

_MAX_TRACKED_TASK_STATUSES = 200


def validate_subagent_result(agent: str, result: Any) -> list[str]:
    """Validate that a successful subagent result matches its JSON contract.

    Returns a list of human-readable contract violations (empty when valid).
    """
    if not isinstance(result, dict):
        return [f"result must be a JSON object, got {type(result).__name__}"]
    violations: list[str] = []
    required_keys = SUBAGENT_RESULT_CONTRACTS.get(agent)
    if required_keys:
        missing_keys = [key for key in required_keys if key not in result]
        if missing_keys:
            violations.append(f"missing required keys: {', '.join(missing_keys)}")
    try:
        json.dumps(result, ensure_ascii=False)
    except (TypeError, ValueError) as serialize_error:
        violations.append(f"result is not JSON-serializable: {serialize_error}")
    return violations


def normalize_subagent_clarification(agent: str, result: Any, clarification: Any) -> tuple[dict[str, Any], list[str]]:
    """Ensure a needs_clarification response has a JSON dict and non-empty question list."""
    questions = [
        question.strip() for question in (clarification or []) if isinstance(question, str) and question.strip()
    ]
    normalized_result = dict(result) if isinstance(result, dict) else {"result": result}
    if not questions:
        for candidate_key in ("clarification", "questions"):
            candidate_value = normalized_result.get(candidate_key)
            if isinstance(candidate_value, list):
                questions = [item.strip() for item in candidate_value if isinstance(item, str) and item.strip()]
                if questions:
                    break
    if not questions:
        questions = [f"Subagent '{agent}' requested clarification without specifying a question."]
    try:
        json.dumps(normalized_result, ensure_ascii=False)
    except (TypeError, ValueError):
        normalized_result = {"raw_result": str(result)}
    return normalized_result, questions


def _json_safe_raw(value: Any) -> Any:
    """Return value if it is JSON-serializable, otherwise its string representation."""
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except (TypeError, ValueError):
        return str(value)


def normalize_subagent_failure(agent: str, result: Any) -> dict[str, Any]:
    """Ensure every failure result is a JSON object with a non-empty 'error' field."""
    if isinstance(result, dict):
        normalized = dict(result)
        error_value = normalized.get("error")
        if not isinstance(error_value, str) or not error_value.strip():
            summary_value = normalized.get("summary")
            if isinstance(summary_value, str) and summary_value.strip():
                normalized["error"] = summary_value.strip()
            else:
                normalized["error"] = f"Subagent '{agent}' failed without an error message"
        try:
            json.dumps(normalized, ensure_ascii=False)
            return normalized
        except (TypeError, ValueError):
            return {
                "error": str(normalized["error"]),
                "raw_result": str(result),
            }
    return {
        "error": str(result) if result else f"Subagent '{agent}' failed without an error message",
        "raw_result": result if isinstance(result, (list, str, int, float, bool)) or result is None else str(result),
    }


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

    def __init__(
        self,
        event_bus: Any | None = None,
        timeout_seconds: float = 300.0,
        orchestrator_mode: bool = False,
    ) -> None:
        self.registry = get_registry()
        self._event_bus = event_bus or get_event_bus()
        self.timeout_seconds = timeout_seconds
        self.orchestrator_mode = orchestrator_mode
        self._active_tasks: dict[str, SubagentRequest] = {}
        self._task_status: dict[str, str] = {}
        self.last_plan: dict[str, Any] | None = None
        self._warned_no_plan_calls: set[tuple[tuple[str, ...], str]] = set()
        self._warned_wide_scope_calls: set[tuple[tuple[str, ...], str]] = set()

    def clear_plan(self) -> None:
        """Clear stored planner output and no-plan warning memory."""
        self.last_plan = None
        self._warned_no_plan_calls.clear()
        self._warned_wide_scope_calls.clear()

    def check_plan_warning(
        self,
        agent: str,
        payload: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Warn once before running code-writer without a prior planner run.

        Repeating the same call bypasses the warning. Returns a structured
        warning response dict on the first un-planned call, or None to proceed.
        """
        if not self.orchestrator_mode or agent != "code-writer" or self.last_plan is not None:
            return None
        context_data = context or {}
        raw_files = context_data.get("files") or payload.get("files") or []
        file_list = tuple(sorted(str(path_item) for path_item in raw_files)) if isinstance(raw_files, list) else ()
        task_text = str(payload.get("task", "")).strip()
        call_key = (file_list, task_text)
        if call_key in self._warned_no_plan_calls:
            return None
        self._warned_no_plan_calls.add(call_key)
        return {
            "success": False,
            "agent": agent,
            "status": "plan_recommended",
            "warning": (
                "No planner run exists yet in this session. Even if a SPEC.md or design doc exists, "
                "call planner first to lock down files, shapes, and shared interfaces so parallel "
                "code-writers stay aligned. Repeat this exact code-writer call to bypass."
            ),
        }

    def check_scope_warning(
        self,
        agent: str,
        payload: dict[str, Any],
        context: dict[str, Any] | None = None,
        *,
        max_concurrent: int = 1,
    ) -> dict[str, Any] | None:
        """Warn once when a single code-writer targets 3+ files while parallelism is available.

        Repeating the exact call bypasses the warning for truly atomic multi-file edits.
        """
        if not self.orchestrator_mode or agent != "code-writer" or max_concurrent < 2:
            return None
        context_data = context or {}
        raw_files = context_data.get("files") or payload.get("files") or []
        if not isinstance(raw_files, list) or len(raw_files) < 3:
            return None
        file_list = tuple(sorted(str(path_item) for path_item in raw_files))
        task_text = str(payload.get("task", "")).strip()
        call_key = (file_list, task_text)
        if call_key in self._warned_wide_scope_calls:
            return None
        self._warned_wide_scope_calls.add(call_key)
        return {
            "success": False,
            "agent": agent,
            "status": "split_recommended",
            "warning": (
                f"You passed {len(file_list)} files to one code-writer, and up to {max_concurrent} "
                "subagents can run concurrently. Split into one file per code-writer (passing the "
                f"shared interfaces to each) and launch up to {max_concurrent} invoke_subagent calls "
                "in the same turn. Repeat this exact call to bypass if these files must change atomically."
            ),
        }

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

    def enrich_context_with_plan(
        self,
        agent: str,
        payload: dict[str, Any],
        context: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Auto-inject locked planner interfaces and matching file shapes into code-writer and code-reviewer."""
        enriched = dict(context or {})
        if agent not in ("code-writer", "code-reviewer") or not isinstance(self.last_plan, dict):
            return enriched
        plan_interfaces = self.last_plan.get("interfaces")
        if plan_interfaces and "plan_interfaces" not in enriched:
            enriched["plan_interfaces"] = plan_interfaces
        plan_files = self.last_plan.get("files")
        if isinstance(plan_files, list) and plan_files and "plan_files" not in enriched:
            raw_targets = enriched.get("files") or payload.get("files") or []
            target_set = {str(item).strip() for item in raw_targets} if isinstance(raw_targets, list) else set()
            if target_set:
                matched_entries = [
                    entry
                    for entry in plan_files
                    if isinstance(entry, dict)
                    and any(
                        str(entry.get("path", "")).endswith(target) or target.endswith(str(entry.get("path", "")))
                        for target in target_set
                        if target and entry.get("path")
                    )
                ]
                enriched["plan_files"] = matched_entries or plan_files
            else:
                enriched["plan_files"] = plan_files
        return enriched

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

        effective_context = self.enrich_context_with_plan(agent, payload, context)
        task_id = str(uuid.uuid4())[:8]
        request = SubagentRequest(
            agent=agent,
            task_id=task_id,
            payload=payload,
            context=effective_context,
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

            error_message: str | None = None
            if response.status == "needs_clarification":
                normalized_result, normalized_questions = normalize_subagent_clarification(
                    agent, response.result, response.clarification
                )
                response = SubagentResponse(
                    agent=response.agent,
                    task_id=response.task_id,
                    status="needs_clarification",
                    result=normalized_result,
                    logs=response.logs,
                    clarification=normalized_questions,
                )
                recorded_status = SubagentTaskStatus.NEEDS_CLARIFICATION
                is_successful = True
            elif response.status == "success":
                contract_violations = validate_subagent_result(agent, response.result)
                if contract_violations:
                    error_message = f"Subagent '{agent}' violated result contract: {'; '.join(contract_violations)}"
                    response = SubagentResponse(
                        agent=response.agent,
                        task_id=response.task_id,
                        status="failure",
                        result={
                            "error": error_message,
                            "contract_violations": contract_violations,
                            "required_keys": list(SUBAGENT_RESULT_CONTRACTS.get(agent, ())),
                            "raw_result": _json_safe_raw(response.result),
                        },
                        logs=response.logs,
                        clarification=response.clarification,
                    )
                    recorded_status = SubagentTaskStatus.FAILED
                    is_successful = False
                else:
                    recorded_status = SubagentTaskStatus.COMPLETE
                    is_successful = True
                    if agent == "planner" and isinstance(response.result, dict):
                        self.last_plan = response.result
                        self._warned_no_plan_calls.clear()
            else:
                normalized_failure = normalize_subagent_failure(agent, response.result)
                if normalized_failure is not response.result:
                    response = SubagentResponse(
                        agent=response.agent,
                        task_id=response.task_id,
                        status="failure",
                        result=normalized_failure,
                        logs=response.logs,
                        clarification=response.clarification,
                    )
                error_message = str(normalized_failure["error"])
                recorded_status = SubagentTaskStatus.FAILED
                is_successful = False
            self._record_status(task_id, recorded_status)

            self._emit(
                SubagentTaskFinishedEvent(
                    task_id=task_id,
                    agent_name=agent,
                    success=is_successful,
                    result=response.result if isinstance(response.result, dict) else {"result": response.result},
                    error_message=error_message
                    if error_message is not None
                    else (None if is_successful else str(response.result)),
                )
            )
            return ExecutionResult(success=is_successful, response=response, error=error_message)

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
