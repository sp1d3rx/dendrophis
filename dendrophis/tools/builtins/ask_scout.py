"""Tool for the orchestrator to ask the scout which files a task needs."""

from __future__ import annotations

from typing import Any

from dendrophis.memory.project import _project_id, detect_project_root, load_primer
from dendrophis.subagents import get_session_executor
from dendrophis.tools.base import BaseTool

# One scout query is a single bounded LLM call against the stored manifest.
ASK_SCOUT_TIMEOUT_SECONDS = 120.0
# Cap on the manifest text sent to the scout query prompt (chars). Mirrors
# _MANIFEST_BUDGET_CHARS in session/primer.py: the stored primer is capped at
# 16k tokens (~64k chars worst case), so the query manifest must be able to
# carry all of it — the scout answers from the manifest alone.
_QUERY_MANIFEST_BUDGET_CHARS = 60000


class AskScoutTool(BaseTool):
    """Ask the scout subagent which tracked files a task needs."""

    _declared_name = "ask_scout"

    def execution_timeout(self, arguments: dict[str, Any]) -> float | None:
        return ASK_SCOUT_TIMEOUT_SECONDS

    @property
    def name(self) -> str:
        return "ask_scout"

    @property
    def description(self) -> str:
        return (
            "Ask the scout subagent which project files a task needs. The scout keeps a "
            "per-file index of the project (per-file summaries covering purpose, key "
            "symbols, dependencies, and notable behavior); give it "
            "a task description and it returns the relevant file paths with one-line "
            "reasons. Read the returned files with the read tool before editing them."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Task description, e.g. 'fix the TPS inflation bug at segment close'",
                },
            },
            "required": ["query"],
        }

    async def execute(self, query: str) -> dict[str, Any]:
        """Query the scout for the files the task needs."""
        executor = get_session_executor()
        if executor is None:
            return {"success": False, "error": "Subagent executor not initialized"}

        root = detect_project_root()
        if root is None:
            return {"success": False, "error": "No project root found"}

        primer = load_primer(_project_id(root))
        if primer is None or not primer.key_files:
            return {"success": False, "error": "No project primer available — save the primer first"}

        invocation = await executor.execute(
            agent="scout",
            payload={
                "query": query,
                "project_name": primer.project_name,
                "understanding": primer.understanding,
                "manifest": self._build_manifest_text(primer),
            },
            context={"path": str(root), "depth": "quick"},
        )
        if not invocation.success or invocation.response is None:
            return {"success": False, "error": invocation.error or "scout invocation failed"}

        scout_result = invocation.response.result or {}
        files = [
            {"path": str(item.get("path", "")), "reason": str(item.get("reason", ""))}
            for item in scout_result.get("files", [])
            if isinstance(item, dict) and item.get("path")
        ]
        return {"success": True, "query": query, "files": files}

    @staticmethod
    def _build_manifest_text(primer: Any) -> str:
        """Render the stored summaries as the query prompt's manifest, budget-capped."""
        manifest_lines: list[str] = []
        if primer.understanding:
            manifest_lines.append(f"Understanding: {primer.understanding}")
        manifest_lines.append("Tracked files:")
        budget_remaining = _QUERY_MANIFEST_BUDGET_CHARS
        for file_entry in primer.key_files:
            entry_text = f"- {file_entry.path}: {file_entry.summary or '(no summary yet)'}"
            if len(entry_text) > budget_remaining:
                manifest_lines.append(f"({len(primer.key_files)} tracked files total; manifest truncated)")
                break
            budget_remaining -= len(entry_text)
            manifest_lines.append(entry_text)
        return "\n".join(manifest_lines)
