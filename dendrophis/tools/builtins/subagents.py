"""Tool for invoking subagents from the orchestrator."""

from __future__ import annotations

from typing import Any

from dendrophis.subagents import get_session_executor
from dendrophis.subagents.background import get_background_registry
from dendrophis.subagents.catalog import render_invoke_tool_description
from dendrophis.tools.base import BaseTool


class InvokeSubagentTool(BaseTool):
    """Invoke a subagent to perform a task."""

    SUBAGENT_TIMEOUT_SECONDS = 300.0
    blanket_invalidates_files = True
    _declared_name = "invoke_subagent"

    def execution_timeout(self, arguments: dict[str, Any]) -> float | None:
        executor = self._get_executor()
        configured_timeout = getattr(executor, "timeout_seconds", self.SUBAGENT_TIMEOUT_SECONDS)
        if configured_timeout is None or configured_timeout <= 0:
            return None
        return float(configured_timeout)

    def _get_executor(self):
        """Get the session's subagent executor."""
        return get_session_executor()

    @property
    def name(self) -> str:
        return "invoke_subagent"

    @property
    def description(self) -> str:
        executor = self._get_executor()
        orchestrator_mode = bool(getattr(executor, "orchestrator_mode", False))
        background = get_background_registry()
        max_concurrent = background.max_concurrent if background is not None else None
        return render_invoke_tool_description(
            orchestrator_mode=orchestrator_mode,
            max_concurrent=max_concurrent,
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "enum": [
                        "researcher",
                        "planner",
                        "code-writer",
                        "code-reviewer",
                        "test-runner",
                        "debugger",
                        "system-admin",
                    ],
                    "description": "Which subagent to invoke",
                },
                "task": {
                    "type": "string",
                    "description": (
                        "Self-contained goal, constraints, and acceptance criteria (no chat history is shared)"
                    ),
                },
                "context": {
                    "type": "object",
                    "description": (
                        "Structured inputs per agent: "
                        "files (write target paths for code-writer or read paths for other agents), "
                        "readonly_references (code-writer read-only paths or wildcards like '*.md'/'js/world.js' — "
                        "never write-locked; *.md/*.markdown/*.rst/*.txt are read-only by default unless edited), "
                        "patterns (list of regexes), path (dir scope), include (glob), "
                        "constraints (dict/str for planner or code-writer), "
                        "sources (researcher: ['files', 'memory', 'codebase']; add 'web' for isolated web lookup), "
                        "depth ('quick' | 'thorough'), "
                        "error (dict for debugger), artifacts (list for debugger), "
                        "target/command/options (test-runner), diff/focus (code-reviewer), "
                        "mode ('inspect'|'apply')/target/allow_sudo (system-admin)."
                    ),
                },
            },
            "required": ["agent", "task"],
        }

    async def execute(self, agent: str, task: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute subagent and return result."""
        executor = self._get_executor()
        if executor is None:
            return {
                "success": False,
                "agent": agent,
                "error": "Subagent executor not initialized",
            }

        payload = self._build_payload(agent, task, context or {})

        plan_checker = getattr(executor, "check_plan_warning", None)
        if callable(plan_checker):
            plan_warning = plan_checker(agent, payload, context)
            if plan_warning is not None:
                return plan_warning

        background = get_background_registry()
        scope_checker = getattr(executor, "check_scope_warning", None)
        if background is not None and callable(scope_checker):
            scope_warning = scope_checker(agent, payload, context, max_concurrent=background.max_concurrent)
            if scope_warning is not None:
                return scope_warning

        if background is not None:
            file_conflicts = background.find_file_conflicts(agent, payload, context)
            if file_conflicts:
                conflict_summary = ", ".join(f"{entry['file']} (run {entry['run_id']})" for entry in file_conflicts)
                return {
                    "success": False,
                    "agent": agent,
                    "status": "file_locked",
                    "error": (
                        f"File ownership conflict: {conflict_summary} already locked by an active code-writer. "
                        "If this writer only needs to read the file, pass it in context.readonly_references "
                        "(exact path or wildcard like '*.md') and retry immediately; otherwise wait for that run "
                        "to finish before editing the same file."
                    ),
                    "conflicts": file_conflicts,
                }
            if not background.can_spawn:
                return {
                    "success": False,
                    "agent": agent,
                    "status": "concurrency_limit",
                    "error": (
                        f"Background subagent limit reached "
                        f"({background.active_count}/{background.max_concurrent} running). "
                        "Wait for a running subagent to finish (or cancel one with kill_subagent) "
                        "before invoking another."
                    ),
                    "active_runs": background.active_run_ids,
                }
            run_id = background.spawn(agent, task, payload, context, executor.execute)
            return {
                "success": True,
                "agent": agent,
                "run_id": run_id,
                "status": "spawned",
                "note": "Result will arrive as a system message when the subagent finishes.",
            }

        result = await executor.execute(
            agent=agent,
            payload=payload,
            context=context,
        )

        if result.success and result.response:
            return {
                "success": True,
                "agent": agent,
                "result": result.response.result,
                "status": result.response.status,
                "clarification": result.response.clarification,
            }

        response_error = None
        if result.response and isinstance(result.response.result, dict):
            response_error = result.response.result.get("error")
        error_msg = (
            result.error
            or response_error
            or (f"Handler returned failure: {result.response.status}" if result.response else "No response")
        )
        failure_payload: dict[str, Any] = {
            "success": False,
            "agent": agent,
            "status": "failure",
            "error": error_msg,
        }
        if result.response and isinstance(result.response.result, dict):
            failure_payload["result"] = result.response.result
        return failure_payload

    def _build_payload(self, agent: str, task: str, context: dict[str, Any]) -> dict[str, Any]:
        """Build agent-specific payload."""
        if agent == "researcher":
            return {
                "query": task,
                "sources": context.get("sources", ["files", "memory", "codebase"]),
                "depth": context.get("depth", "quick"),
                "context": context,
            }
        if agent == "code-reviewer":
            return {
                "task": task,
                "diff": context.get("diff", ""),
                "files": context.get("files") or context.get("file_paths", []),
                "changes": context.get("changes", []),
                "focus": context.get("focus", ["correctness", "robustness", "maintainability", "pythonic_style"]),
                "context": context,
            }
        return {"task": task, **context}


class ListSubagentsTool(BaseTool):
    """List background subagent runs and their state."""

    _declared_name = "subagents"

    @property
    def name(self) -> str:
        return "subagents"

    @property
    def description(self) -> str:
        return "List background subagent runs with id, agent, task, state, and elapsed time."

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self) -> dict[str, Any]:
        """Return a snapshot of every background run."""
        registry = get_background_registry()
        if registry is None:
            return {"success": False, "error": "Background subagents are disabled (subagents.background)."}
        return {"success": True, "runs": registry.list_runs()}


class KillSubagentTool(BaseTool):
    """Cancel a running background subagent."""

    _declared_name = "kill_subagent"

    @property
    def name(self) -> str:
        return "kill_subagent"

    @property
    def description(self) -> str:
        return "Cancel a running background subagent by run id."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Run id from invoke_subagent"},
            },
            "required": ["run_id"],
        }

    async def execute(self, run_id: str) -> dict[str, Any]:
        """Cancel the run; reports failure when unknown or already finished."""
        registry = get_background_registry()
        if registry is None:
            return {"success": False, "error": "Background subagents are disabled (subagents.background)."}
        cancelled = registry.cancel(run_id)
        return {"success": cancelled, "run_id": run_id, "cancelled": cancelled}


class ClarifyTool(BaseTool):
    """Tool for the code-writer to ask the orchestrator for clarification."""

    excluded_from_main_session = True
    _declared_name = "clarify"

    @property
    def name(self) -> str:
        return "clarify"

    @property
    def description(self) -> str:
        return (
            "Ask the orchestrator for clarification. Use when you need information "
            "that is not available in the codebase. Provide specific numbered questions. "
            "When invoked, the code-writer pauses and returns the questions to the "
            "orchestrator for answers."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Numbered list of specific questions asking for clarification",
                },
            },
            "required": ["questions"],
        }

    async def execute(self, questions: list[str]) -> dict[str, Any]:
        """Signal that the code-writer needs answers before proceeding."""
        return {
            "success": True,
            "tool": "clarify",
            "questions": questions,
            "message": "Clarification requested — awaiting answers from orchestrator.",
        }
