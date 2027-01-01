"""Background subagent runs: spawn-and-forget with result injection.

When ``subagents.background`` is enabled in config, ``invoke_subagent`` returns
immediately with a run id and the finished result is delivered to the parent
session as a system message via the registered result handler.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_DEFAULT_READONLY_PATTERNS: tuple[str, ...] = ("*.md", "*.markdown", "*.rst", "*.txt")


def _extract_readonly_patterns(payload: dict[str, Any] | None, context: dict[str, Any] | None) -> list[str]:
    """Collect explicit readonly_references (and legacy reference_files) patterns."""
    patterns: list[str] = []
    for source in (context, payload):
        if not isinstance(source, dict):
            continue
        for key in ("readonly_references", "reference_files"):
            raw_list = source.get(key)
            if isinstance(raw_list, list):
                patterns.extend(item.strip() for item in raw_list if isinstance(item, str) and item.strip())
    return patterns


def _matches_any_pattern(canonical_path: str, patterns: list[str] | tuple[str, ...]) -> bool:
    """Match a normalized path or its basename against exact paths or glob wildcards."""
    basename = Path(canonical_path).name
    lowered_path = canonical_path.lower()
    lowered_base = basename.lower()
    for raw_pattern in patterns:
        cleaned = (
            raw_pattern.strip()
            if any(ch in raw_pattern for ch in "*?[")
            else Path(raw_pattern.strip()).as_posix().lstrip("./")
        )
        lowered_pat = cleaned.lower()
        if (
            fnmatch.fnmatch(lowered_path, lowered_pat)
            or fnmatch.fnmatch(lowered_base, lowered_pat)
            or lowered_path == lowered_pat
            or lowered_base == lowered_pat
        ):
            return True
    return False


def _is_explicitly_edited_in_task(path_str: str, task_text: str) -> bool:
    """True when task text explicitly asks to write/edit/update/create/modify this file."""
    basename = Path(path_str).name.lower()
    lowered_task = task_text.lower()
    edit_verbs = ("write ", "edit ", "update ", "create ", "modify ")
    return any(
        f"{verb}{basename}" in lowered_task or f"{verb}{path_str.lower()}" in lowered_task for verb in edit_verbs
    )


def _normalize_target_files(
    payload: dict[str, Any] | None,
    context: dict[str, Any] | None,
    *,
    for_write_lock: bool = False,
) -> tuple[str, ...]:
    """Extract normalized unique target file paths from payload/context.

    When ``for_write_lock`` is True, exclude any file matched by
    ``readonly_references`` (exact path or glob wildcard like ``"*.md"``), plus
    default doc patterns unless explicitly targeted for editing in ``task``.
    """
    raw_files: list[Any] = []
    for source in (context, payload):
        if isinstance(source, dict):
            candidate = source.get("files")
            if isinstance(candidate, list):
                raw_files.extend(candidate)
    normalized: list[str] = []
    seen: set[str] = set()
    for item in raw_files:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        canonical = Path(cleaned).as_posix().lstrip("./") or cleaned
        if canonical not in seen:
            seen.add(canonical)
            normalized.append(canonical)
    if for_write_lock and normalized:
        explicit_readonly = _extract_readonly_patterns(payload, context)
        task_text = str((payload or {}).get("task", ""))
        writable: list[str] = []
        for path_str in normalized:
            if explicit_readonly and _matches_any_pattern(path_str, explicit_readonly):
                continue
            if _matches_any_pattern(path_str, _DEFAULT_READONLY_PATTERNS) and not _is_explicitly_edited_in_task(
                path_str, task_text
            ):
                continue
            writable.append(path_str)
        return tuple(writable)
    return tuple(normalized)


@dataclass
class BackgroundRun:
    """One spawned background subagent run."""

    run_id: str
    agent: str
    task: str
    files: tuple[str, ...] = ()
    started_at: float = field(default_factory=time.monotonic)
    finished: bool = False
    result: str = ""
    error: str | None = None


_MAX_RESULT_CHARS = 12000


def _summarize_response(response: Any) -> str:
    """Serialize a handler's SubagentResponse as a valid JSON contract string.

    Preserves ``status`` and ``clarification`` when a subagent returns
    ``needs_clarification`` so the orchestrator receives the questions even
    in background mode.
    """
    status = getattr(response, "status", "success")
    raw_result = getattr(response, "result", None)
    clarification = list(getattr(response, "clarification", None) or [])
    if status == "needs_clarification":
        envelope = {
            "status": "needs_clarification",
            "clarification": clarification,
            "result": raw_result if isinstance(raw_result, dict) else {"result": raw_result},
        }
        return _summarize_result(envelope)
    return _summarize_result(raw_result)


def _summarize_result(raw_result: Any) -> str:
    """Serialize a handler's result dict as a valid JSON contract string.

    Background delivery previously stripped dicts down to prose summary fields
    or sliced JSON mid-string at 2048 chars. Keep the full JSON contract intact
    and trim oversized raw fields (or emit a valid truncated wrapper) only when
    the serialized payload exceeds ``_MAX_RESULT_CHARS``.
    """
    if isinstance(raw_result, dict):
        serialized = json.dumps(raw_result, ensure_ascii=False)
        if len(serialized) <= _MAX_RESULT_CHARS:
            return serialized
        trimmed = dict(raw_result)
        raw_output = trimmed.get("raw_output")
        if isinstance(raw_output, str) and len(raw_output) > 2000:
            trimmed["raw_output"] = raw_output[-2000:]
            trimmed["raw_output_truncated"] = True
            serialized = json.dumps(trimmed, ensure_ascii=False)
            if len(serialized) <= _MAX_RESULT_CHARS:
                return serialized
        return json.dumps(
            {
                "truncated": True,
                "keys": list(raw_result.keys()),
                "preview": serialized[: _MAX_RESULT_CHARS - 200],
            },
            ensure_ascii=False,
        )
    return json.dumps({"result": str(raw_result)[: _MAX_RESULT_CHARS - 64]}, ensure_ascii=False)


class BackgroundRegistry:
    """Tracks spawned runs and injects finished results into the parent."""

    def __init__(self, on_result: Callable[[str], None], max_concurrent: int = 1) -> None:
        self._on_result = on_result
        self._max_concurrent = max(1, max_concurrent)
        self._runs: dict[str, BackgroundRun] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancelled: set[str] = set()

    @property
    def max_concurrent(self) -> int:
        """Maximum simultaneous background runs allowed."""
        return self._max_concurrent

    @property
    def active_count(self) -> int:
        """Number of currently running background tasks."""
        return len(self._tasks)

    @property
    def active_run_ids(self) -> list[str]:
        """IDs of currently running background tasks."""
        return list(self._tasks.keys())

    @property
    def can_spawn(self) -> bool:
        """True while fewer than max_concurrent runs are still in flight."""
        return len(self._tasks) < self._max_concurrent

    def find_file_conflicts(
        self,
        agent: str,
        payload: dict[str, Any] | None,
        context: dict[str, Any] | None,
    ) -> list[dict[str, str]]:
        """Return active code-writer file-ownership conflicts for the requested files."""
        if agent != "code-writer":
            return []
        requested_files = _normalize_target_files(payload, context, for_write_lock=True)
        if not requested_files:
            return []
        requested_set = set(requested_files)
        conflicts: list[dict[str, str]] = []
        for active_run_id in self._tasks:
            active_run = self._runs.get(active_run_id)
            if active_run is None or active_run.agent != "code-writer":
                continue
            conflicts.extend(
                {"file": owned_file, "run_id": active_run_id}
                for owned_file in active_run.files
                if owned_file in requested_set
            )
        return conflicts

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
        owned_files = _normalize_target_files(payload, context, for_write_lock=(agent == "code-writer"))
        run = BackgroundRun(run_id=run_id, agent=agent, task=task, files=owned_files)
        self._runs[run_id] = run

        async def _run() -> None:
            try:
                result = await execute(agent=agent, payload=payload, context=context or {})
                if result.success and result.response:
                    run.result = _summarize_response(result.response)
                else:
                    run.error = (
                        result.error
                        or f"Handler returned failure: {result.response.status if result.response else 'no response'}"
                    )
                    if result.response and isinstance(result.response.result, dict):
                        failure_envelope = {"status": "failure", **result.response.result}
                        failure_envelope.setdefault("error", run.error)
                        run.result = _summarize_result(failure_envelope)
                    else:
                        run.result = _summarize_result({"status": "failure", "error": run.error})
            except asyncio.CancelledError:
                run.error = "cancelled"
            except Exception as run_error:
                run.error = str(run_error)

        def _finish(_task: asyncio.Task[None]) -> None:
            # Runs for every exit path, including cancel-before-start where the
            # coroutine body never executes.
            self._tasks.pop(run_id, None)
            run.finished = True
            self._on_result(
                f"[Subagent {run_id} ({agent}) finished: {run.result or run.error}]\n"
                f"Subagent {run_id} ({agent}) is COMPLETE — act on the result above now."
            )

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
                "files": list(run.files),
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
