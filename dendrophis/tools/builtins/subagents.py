"""Tool for invoking subagents from the orchestrator."""

from __future__ import annotations

from typing import Any

from dendrophis.subagents import get_session_executor
from dendrophis.subagents.background import get_background_registry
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
        return (
            "Invoke a specialized subagent (researcher, planner, code-writer, code-reviewer, test-runner, debugger). "
            "Supported context keys: 'diff' (unified diff string for code-reviewer), 'files' (file paths list), "
            "'patterns' (search regexes list), 'path' (scoping directory), 'include' (file glob filter), "
            "'sources' (['files', 'memory', 'codebase']), and 'depth' ('quick' | 'thorough')."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "enum": ["researcher", "planner", "code-writer", "code-reviewer", "test-runner", "debugger"],
                    "description": "Which subagent to invoke",
                },
                "task": {
                    "type": "string",
                    "description": "Description of what the subagent should do",
                },
                "context": {
                    "type": "object",
                    "description": (
                        "Additional context parameters: 'diff' (unified diff for review), 'files' (file list), "
                        "'patterns' (regex list), 'path' (directory scope), 'include' (glob pattern), "
                        "and 'depth' ('quick' | 'thorough')."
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

        background = get_background_registry()
        if background is not None and background.can_spawn:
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
        return {
            "success": False,
            "agent": agent,
            "error": error_msg,
        }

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
