"""PrimerManager — project context priming for sessions.

Responsibilities:
- Save project primers (file snapshots + scout-generated summaries)
- Load project primers
- Inject the primer manifest (summaries, not full file contents) into context
- Track/untrack files for primer
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import logging
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dendrophis.context.tokenizer import count_tokens
from dendrophis.events.protocol import IEventBus
from dendrophis.events.types import ToolExecutionFinishedEvent
from dendrophis.memory.project import (
    FileEntry,
    ProjectPrimer,
    _hash_file,
    _project_id,
    detect_project_root,
    is_excluded_from_primer,
    load_primer,
    save_primer,
)

if TYPE_CHECKING:
    from dendrophis.caching.understanding import UnderstandingPhaseDetector
    from dendrophis.context.manager import ContextManager
    from dendrophis.subagents import SubagentExecutor

logger = logging.getLogger(__name__)


def _tool_arguments_as_dict(raw_arguments: str | None) -> dict[str, Any]:
    """Parse tool call arguments JSON, tolerating malformed payloads."""
    try:
        parsed_arguments = json.loads(raw_arguments) if raw_arguments else {}
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed_arguments if isinstance(parsed_arguments, dict) else {}


def _extract_declared_paths(arguments: dict[str, Any], param_specs: tuple[str, ...]) -> list[str]:
    """Collect file paths from tool arguments using the tool's declared param specs.

    A spec is a top-level key ("file_path") or a list-item spec ("edits[].file_path")
    meaning each item of the "edits" list has a "file_path" field.
    """
    collected: list[str] = []
    for spec in param_specs:
        if "[]." in spec:
            list_field, _, item_field = spec.partition("[].")
            field_items = arguments.get(list_field) or []
            if not isinstance(field_items, list):
                continue
            collected.extend(
                item[item_field]
                for item in field_items
                if isinstance(item, dict) and isinstance(item.get(item_field), str) and item[item_field].strip()
            )
        else:
            value = arguments.get(spec)
            if isinstance(value, str) and value.strip():
                collected.append(value)
    return collected


def mutation_paths_from_tool_call(tool: Any, raw_arguments: str | None) -> list[str] | None:
    """Extract mutated file paths from a finished mutating tool call.

    Driven entirely by the tool's self-declared metadata: ``file_path_params``
    says where the mutated paths live in the arguments (top-level keys or
    ``list[].key`` item specs). Returns None for non-mutating tools or when
    no paths were declared. Never raises.
    """
    if not getattr(tool, "mutates_files", False):
        return None
    arguments = _tool_arguments_as_dict(raw_arguments)
    param_specs = getattr(tool, "file_path_params", ("file_path",))
    candidate_paths = _extract_declared_paths(arguments, tuple(param_specs))
    return candidate_paths or None


# Marker prefix for the injected primer manifest (used to find/replace it).
_MANIFEST_PREFIX = "[Primer: project manifest"


# Per-file content cap when feeding evidence to the scout subagent.
_SCOUT_CONTENT_CAP = 12000
# Structure evidence cap (analyze_functions-style YAML per file).
_SCOUT_STRUCTURE_CAP = 4000
# Hard cap on a single stored scout summary (chars). The manifest is injected
# into every session, so a verbose model must not be able to bloat it.
_SUMMARY_CAP = 300
# Total character budget for the manifest body (summaries + fallback
# structure blocks). Large projects (e.g. a Django install with hundreds of
# tracked files) exceed this easily; entries beyond the budget are listed by
# path only, and the overflow count is reported so the UI/scout can react.
_MANIFEST_BUDGET_CHARS = 24000
# Scout refresh chunking: stale files are sent to the scout in bounded batches
# so a session that touched dozens of files never produces one giant prompt /
# one long LLM call. Each chunk is persisted independently, so partial
# progress survives cancellation or mid-loop failure.
_SCOUT_CHUNK_MAX_FILES = 10
_SCOUT_CHUNK_MAX_EVIDENCE_CHARS = 48000


def _structure_evidence_for_file(path: str, source_text: str) -> str:
    """Derive cached structural evidence for a file (Python only, LLM-free)."""
    if not path.endswith(".py"):
        return ""
    try:
        return _python_structure_evidence(source_text)[:_SCOUT_STRUCTURE_CAP]
    except Exception as structure_error:
        logger.debug("Structure evidence failed for %s: %s", path, structure_error)
        return ""


def _python_structure_evidence(source_text: str) -> str:
    """Build compact structural evidence for a Python file via AST.

    Returns a YAML-free plain-text listing of classes, functions, signatures,
    and module docstring — free (no LLM) grounding for the scout summaries.
    """
    try:
        parsed_tree = ast.parse(source_text)
    except SyntaxError:
        return ""

    structure_lines: list[str] = []
    module_docstring = ast.get_docstring(parsed_tree)
    if module_docstring:
        first_doc_line = module_docstring.strip().splitlines()[0]
        structure_lines.append(f"module docstring: {first_doc_line}")

    for tree_node in ast.walk(parsed_tree):
        if isinstance(tree_node, ast.ClassDef):
            base_names = [base.id if isinstance(base, ast.Name) else ast.unparse(base) for base in tree_node.bases]
            base_suffix = f"({', '.join(base_names)})" if base_names else ""
            class_doc = ast.get_docstring(tree_node)
            doc_suffix = f" — {class_doc.strip().splitlines()[0]}" if class_doc else ""
            structure_lines.append(f"class {tree_node.name}{base_suffix}: L{tree_node.lineno}{doc_suffix}")
            for method_node in tree_node.body:
                if isinstance(method_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    signature = _format_signature(method_node)
                    method_doc = ast.get_docstring(method_node)
                    method_doc_suffix = f" — {method_doc.strip().splitlines()[0]}" if method_doc else ""
                    structure_lines.append(
                        f"  {signature}: L{method_node.lineno}-{method_node.end_lineno}{method_doc_suffix}"
                    )
        elif isinstance(tree_node, (ast.FunctionDef, ast.AsyncFunctionDef)) and tree_node.col_offset == 0:
            signature = _format_signature(tree_node)
            function_doc = ast.get_docstring(tree_node)
            doc_suffix = f" — {function_doc.strip().splitlines()[0]}" if function_doc else ""
            structure_lines.append(f"{signature}: L{tree_node.lineno}-{tree_node.end_lineno}{doc_suffix}")

    return "\n".join(structure_lines)[:_SCOUT_STRUCTURE_CAP]


def _render_argument(argument_node: ast.arg) -> str:
    """Render one function argument with its annotation, if present."""
    rendered = argument_node.arg
    if argument_node.annotation is not None:
        rendered += f": {ast.unparse(argument_node.annotation)}"
    return rendered


def _format_signature(function_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Render a function signature (name, args, returns) without the 'def' keyword."""
    try:
        arguments_node = function_node.args
        argument_parts: list[str] = [
            _render_argument(argument_node) for argument_node in [*arguments_node.posonlyargs, *arguments_node.args]
        ]
        if arguments_node.vararg:
            argument_parts.append(f"*{_render_argument(arguments_node.vararg)}")
        if arguments_node.kwonlyargs:
            argument_parts.append("*")
            argument_parts.extend(_render_argument(argument_node) for argument_node in arguments_node.kwonlyargs)
        if arguments_node.kwarg:
            argument_parts.append(f"**{_render_argument(arguments_node.kwarg)}")
        return_annotation = ""
        if function_node.returns is not None:
            return_annotation = f" -> {ast.unparse(function_node.returns)}"
        async_prefix = "async " if isinstance(function_node, ast.AsyncFunctionDef) else ""
        return f"{async_prefix}def {function_node.name}({', '.join(argument_parts)}){return_annotation}"
    except Exception:
        return f"def {function_node.name}(...)"


class PrimerManager:
    """Manages project primer creation, loading, and manifest injection for sessions.

    Project primers capture the state of a project's files at a point in time.
    Instead of injecting whole file contents into the context, the primer stores
    per-file summaries (generated by the scout subagent in the background) and
    injects a compact manifest; the model reads full files on demand.
    """

    def __init__(
        self,
        context: ContextManager,
        understanding_detector: UnderstandingPhaseDetector,
        debug_logger: Callable[[str], None] | None = None,
        subagent_executor: SubagentExecutor | None = None,
        scout_refresh_done_callback: Callable[[], None] | None = None,
        event_bus: IEventBus | None = None,
        saver: Callable[[list[str] | None], str | None] | None = None,
        tool_registry: Any | None = None,
        exclude_patterns: Sequence[str] | None = None,
    ) -> None:
        self._context = context
        self._understanding_detector = understanding_detector
        self._debug_logger = debug_logger
        self._subagent_executor = subagent_executor
        # Configured fnmatch filters (caching.primer_exclude_patterns) layered
        # on the built-in noise patterns; injected by SessionFactory so every
        # capture path and load-primer prune honors them.
        self._exclude_patterns: tuple[str, ...] = tuple(exclude_patterns or ())
        # Invoked after a background scout refresh completes (success or
        # failure) so the UI can refresh primer state. Set by the factory.
        self._scout_refresh_done_callback = scout_refresh_done_callback
        # Background scout refresh task handle (cancelled on session shutdown).
        self._scout_refresh_task: asyncio.Task | None = None
        # Auto-save wiring: when an event bus is provided, the manager
        # subscribes to ToolExecutionFinishedEvent and auto-saves the primer
        # on the first successful file mutation (driven by the tool's
        # self-declared mutates_files/file_path_params metadata — no central
        # list of mutating tool names). The saver callback and tool registry
        # are injected by SessionFactory; without a bus the manager stays
        # inert (tests, bus-less sessions).
        self._event_bus = event_bus
        self._saver = saver
        self._tool_registry = tool_registry
        self._primer_captured = False
        self._auto_save_subscription: Any | None = None
        if event_bus is not None:
            self._auto_save_subscription = event_bus.subscribe(
                ToolExecutionFinishedEvent, self._on_tool_execution_finished
            )

    def _on_tool_execution_finished(self, event: ToolExecutionFinishedEvent) -> None:
        """Auto-save the primer on the first successful file mutation.

        Called on the bus thread for every finished tool execution. Cheap
        no-op once the primer has been captured or for non-mutating tools.
        Never raises: a failed save must not break tool execution.
        """
        if self._primer_captured or not event.mutates_files or not event.success:
            return
        self._primer_captured = True
        tool_instance = self._tool_registry.get(event.tool_name) if self._tool_registry else None
        candidate_paths = (
            mutation_paths_from_tool_call(tool_instance, event.arguments) if tool_instance is not None else None
        )
        try:
            if self._saver is not None:
                self._saver(candidate_paths)
        except Exception as save_error:
            self._log(f"Auto save_primer on mutation failed: {save_error}")

    def reset_capture_flag(self) -> None:
        """Allow automatic primer capture again for a newly cleared or loaded session."""
        self._primer_captured = False

    def close(self) -> None:
        """Unsubscribe from the event bus. Safe to call multiple times."""
        if self._auto_save_subscription is not None:
            self._auto_save_subscription.unsubscribe()
            self._auto_save_subscription = None

    async def cancel_scout_refresh(self) -> None:
        """Cancel any in-flight background scout refresh. Safe to call anytime."""
        scout_task = self._scout_refresh_task
        self._scout_refresh_task = None
        if scout_task is not None and not scout_task.done():
            scout_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await scout_task

    def _log(self, message: str) -> None:
        """Log a debug message if logger is configured."""
        if self._debug_logger:
            self._debug_logger(message)

    def save_project_primer(self, extra_files: list[str] | None = None) -> str | None:
        """Capture current project understanding as a primer file.

        Scans the conversation context for file references and creates a primer
        that can be reloaded in future sessions. Existing tracked files and
        scout summaries are preserved (merged by path) so re-saves never lose
        previously captured understanding.

        Args:
            extra_files: Optional explicit file paths (relative to the project
                root or absolute) to track, e.g. passed by the save_primer tool
                when the model kicks off a primer save.

        Returns:
            The project ID if successful, None otherwise.
        """
        try:
            root = detect_project_root()
            if root is None:
                return None

            project_id = _project_id(root)
            now_iso = datetime.now().isoformat()
            existing_primer = load_primer(project_id, self._exclude_patterns)
            if existing_primer is not None:
                primer = existing_primer
                primer.project_root = str(root)
                primer.project_name = root.name
                primer.updated_at = now_iso
                primer.turn_count = self._context.get_turn_count()
            else:
                primer = ProjectPrimer(
                    project_id=project_id,
                    project_root=str(root),
                    project_name=root.name,
                    created_at=now_iso,
                    updated_at=now_iso,
                    turn_count=self._context.get_turn_count(),
                )

            # Scan top-level dirs (dedupe: re-saves must not accumulate duplicates)
            for entry in sorted(root.iterdir(), key=lambda entry_path: (not entry_path.is_dir(), entry_path.name)):
                if entry.is_dir() and not entry.name.startswith(".") and entry.name not in primer.key_directories:
                    primer.key_directories.append(entry.name)

            resolved_root = root.resolve()

            # Helper: resolve a path to relative-to-root, or None if outside root
            def _resolve_path(file_path_str: str) -> str | None:
                try:
                    candidate_path = Path(file_path_str)
                    if not candidate_path.exists() or not candidate_path.is_file():
                        return None
                    resolved_candidate = candidate_path.resolve()
                    return str(resolved_candidate.relative_to(resolved_root))
                except (ValueError, OSError):
                    return None

            seen_paths: set[str] = set()
            existing_by_path = {entry.path: entry for entry in primer.key_files}

            # Helper: capture a file into the primer with cached structure evidence.
            def _capture_file(relative_path: str) -> None:
                if relative_path in seen_paths:
                    return
                seen_paths.add(relative_path)
                if is_excluded_from_primer(relative_path, self._exclude_patterns):
                    self._log(f"Skipped excluded file during primer save: {relative_path}")
                    return
                full_file_path = resolved_root / relative_path
                try:
                    stat_info = full_file_path.stat()
                    existing_entry = existing_by_path.get(relative_path)
                    if (
                        existing_entry is not None
                        and existing_entry.mtime_ns > 0
                        and existing_entry.mtime_ns == stat_info.st_mtime_ns
                        and existing_entry.size_bytes == stat_info.st_size
                        and (not relative_path.endswith(".py") or existing_entry.structure)
                    ):
                        return
                    text = full_file_path.read_text(encoding="utf-8", errors="replace")
                    if (
                        existing_entry is not None
                        and existing_entry.content_hash == _hash_file(full_file_path)
                        and (not relative_path.endswith(".py") or existing_entry.structure)
                    ):
                        existing_entry.mtime_ns = stat_info.st_mtime_ns
                        existing_entry.size_bytes = stat_info.st_size
                        return
                    primer.add_file(
                        relative_path,
                        text,
                        structure=_structure_evidence_for_file(relative_path, text),
                        mtime_ns=stat_info.st_mtime_ns,
                    )
                except OSError as read_error:
                    self._log(f"Skipping unreadable primer file {relative_path}: {read_error}")

            # Path 1: [File: ...] markers in user/assistant messages (from @file autocomplete)
            # Scan full-fidelity transcript when available so pruned/compacted reads are retained.
            scan_messages = getattr(self._context, "transcript", None) or self._context.messages
            for message in scan_messages:
                content = message.get("content", "")
                role = message.get("role", "")

                if isinstance(content, str):
                    for line in content.splitlines():
                        # Note: user messages carry a "[timestamp] " prefix (make_user_message),
                        # so the marker is not necessarily at line start.
                        marker_index = line.find("[File: ")
                        closing_index = line.find("]", marker_index) if marker_index != -1 else -1
                        if marker_index != -1 and closing_index != -1:
                            file_path_str = line[marker_index + 7 : closing_index]
                            relative_path = _resolve_path(file_path_str)
                            if relative_path:
                                _capture_file(relative_path)

                # Path 2: Tool result messages from the `read` tool
                if role == "tool" and message.get("name") == "read":
                    try:
                        result_data = json.loads(content) if isinstance(content, str) else content
                        if isinstance(result_data, dict):
                            file_path_str = result_data.get("path", "")
                            if file_path_str:
                                relative_path = _resolve_path(file_path_str)
                                if relative_path:
                                    _capture_file(relative_path)
                    except (json.JSONDecodeError, TypeError):
                        pass

            # Path 3: Explicit files passed by the caller (e.g. the save_primer tool).
            # Resolve relative paths against the project root first, then CWD, always
            # enforcing containment inside resolved_root and canonical relative paths.
            for extra_file in extra_files or []:
                candidate_path = Path(extra_file)
                relative_path: str | None = None
                if candidate_path.is_absolute():
                    relative_path = _resolve_path(str(candidate_path))
                else:
                    relative_path = _resolve_path(str(resolved_root / candidate_path))
                    if relative_path is None:
                        relative_path = _resolve_path(str(candidate_path))
                if relative_path:
                    _capture_file(relative_path)

            if self._understanding_detector.is_established():
                primer.understanding = (
                    f"Project understanding established at turn "
                    f"{self._understanding_detector.get_understanding_checkpoint_turn()}"
                )

            save_primer(primer)
            self._log(f"Project primer saved: {primer.project_id}")
            self._schedule_scout_refresh(project_id)
            return primer.project_id

        except Exception as exc:
            self._log(f"Failed to save project primer: {exc}")
            return None

    # ── Scout refresh (background summaries) ────────────────────────────────

    def _schedule_scout_refresh(self, project_id: str) -> None:
        """Fire-and-forget a background scout refresh if a running loop exists.

        No-op when called outside an event loop (e.g. sync tests) or when no
        subagent executor is wired.
        """
        if self._subagent_executor is None:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._log("Scout refresh skipped: no running event loop")
            return
        # Cancel a previous in-flight refresh before starting a new one.
        if self._scout_refresh_task is not None and not self._scout_refresh_task.done():
            self._scout_refresh_task.cancel()
        task = running_loop.create_task(self.refresh_primer_summaries(project_id))
        self._scout_refresh_task = task
        task.add_done_callback(self._on_scout_refresh_done)

    def _on_scout_refresh_done(self, task: asyncio.Task) -> None:
        """Observe the scout refresh outcome so failures are logged, not swallowed."""
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            self._log(f"Scout refresh failed: {exception}")
        if self._scout_refresh_done_callback is not None:
            self._scout_refresh_done_callback()

    @staticmethod
    def _chunk_stale_entries(stale_entries: list[FileEntry]) -> list[list[FileEntry]]:
        """Split stale entries into bounded batches for the scout.

        Bounded by both file count and estimated evidence characters so a
        batch of very large files cannot blow the per-call prompt size.
        Per-entry evidence size is estimated from the stored size (capped at
        the content cap) plus the cached structure length.
        """
        chunks: list[list[FileEntry]] = []
        current_chunk: list[FileEntry] = []
        current_chars = 0
        for file_entry in stale_entries:
            entry_chars = min(file_entry.size_bytes, _SCOUT_CONTENT_CAP) + len(file_entry.structure)
            if current_chunk and (
                len(current_chunk) >= _SCOUT_CHUNK_MAX_FILES
                or current_chars + entry_chars > _SCOUT_CHUNK_MAX_EVIDENCE_CHARS
            ):
                chunks.append(current_chunk)
                current_chunk = []
                current_chars = 0
            current_chunk.append(file_entry)
            current_chars += entry_chars
        if current_chunk:
            chunks.append(current_chunk)
        return chunks

    async def refresh_primer_summaries(self, project_id: str) -> dict[str, Any]:
        """Run the scout subagent over stale/un-summarized primer files.

        Hash-gated: only files whose content changed since the last save (or
        that lack a summary) are sent to the scout. Stale files are processed
        in bounded chunks (see _chunk_stale_entries); each chunk is merged and
        persisted independently, so partial progress survives cancellation or
        a mid-loop failure. Only files that actually received a summary are
        marked fresh — silently skipped files stay stale for a later cycle.

        Returns:
            Dict with 'scouted' (count), 'skipped' (count), 'chunks' (invocation
            count), and 'error' if any chunk failed.
        """
        result: dict[str, Any] = {"scouted": 0, "skipped": 0, "chunks": 0}
        try:
            root = detect_project_root()
            if root is None:
                result["error"] = "no project root"
                return result

            primer = load_primer(project_id, self._exclude_patterns)
            if primer is None:
                result["error"] = "primer not found"
                return result

            # Re-hash against disk to find files that changed since last save.
            # verify_files mutates content_hash in place across all tracked files,
            # so snapshot both old and new hashes, then restore old hashes for all
            # stale entries up front. Each entry's hash only advances once its
            # chunk actually produces a new summary — so saving after chunk 1
            # never marks chunk 2's not-yet-scouted or failed files as fresh.
            old_hashes_by_path = {file_entry.path: file_entry.content_hash for file_entry in primer.key_files}
            changed_paths = set(primer.verify_files(root))
            new_hashes_by_path = {file_entry.path: file_entry.content_hash for file_entry in primer.key_files}

            stale_entries: list[FileEntry] = [
                file_entry
                for file_entry in primer.key_files
                if not file_entry.summary or file_entry.path in changed_paths
            ]
            for file_entry in stale_entries:
                if file_entry.path in old_hashes_by_path:
                    file_entry.content_hash = old_hashes_by_path[file_entry.path]

            result["skipped"] = len(primer.key_files) - len(stale_entries)
            if not stale_entries:
                primer.mark_all_fresh()
                return result

            for chunk in self._chunk_stale_entries(stale_entries):
                result["chunks"] += 1
                file_evidence = self._gather_scout_evidence(root, chunk)

                invocation = await self._subagent_executor.execute(
                    agent="scout",
                    payload={
                        "project_name": primer.project_name,
                        "project_root": str(root),
                        # Cumulative: each chunk sees the narrative updated by
                        # earlier chunks ("update if stale" per the prompt).
                        "prior_understanding": primer.understanding,
                        "files": file_evidence,
                    },
                    context={"path": str(root), "depth": "quick"},
                )
                if not invocation.success or invocation.response is None:
                    # Keep going: one bad chunk (e.g. a transient endpoint
                    # error) should not discard summaries the other chunks
                    # produced. The last error is reported in the result.
                    result["error"] = invocation.error or "scout invocation failed"
                    self._log(f"Scout chunk {result['chunks']} failed: {result['error']}")
                    continue

                scout_result = invocation.response.result or {}
                summary_by_path = {
                    str(file_item.get("path", "")): str(file_item.get("summary", ""))
                    for file_item in scout_result.get("files", [])
                    if isinstance(file_item, dict)
                }

                chunk_scouted = 0
                for file_entry in chunk:
                    new_summary = summary_by_path.get(file_entry.path, "").strip()
                    if new_summary:
                        file_entry.summary = new_summary[:_SUMMARY_CAP]
                        if file_entry.path in new_hashes_by_path:
                            file_entry.content_hash = new_hashes_by_path[file_entry.path]
                        primer.mark_fresh(file_entry.path)
                        chunk_scouted += 1
                result["scouted"] += chunk_scouted

                understanding_text = str(scout_result.get("understanding", "")).strip()
                if understanding_text:
                    primer.understanding = understanding_text

                # Persist after every chunk so cancellation (a new save
                # supersedes this refresh) or a later chunk failure keeps the
                # summaries already produced.
                primer.updated_at = datetime.now().isoformat()
                save_primer(primer)
                self._log(f"Scout chunk {result['chunks']}: summarized {chunk_scouted} of {len(chunk)} file(s)")

            if result["scouted"] == 0 and "error" not in result:
                # The scout answered but summarized nothing: nothing was
                # marked fresh, so the files stay stale for the next cycle.
                result["error"] = "scout returned no usable summaries"
            return result

        except Exception as exc:
            result["error"] = str(exc)
            self._log(f"Scout refresh failed: {exc}")
            return result

    def _gather_scout_evidence(self, root: Path, stale_entries: list[FileEntry]) -> list[dict[str, Any]]:
        """Build per-file evidence (content + structure) for the scout prompt."""
        file_evidence: list[dict[str, Any]] = []
        for file_entry in stale_entries:
            full_path = root / file_entry.path
            evidence: dict[str, Any] = {"path": file_entry.path, "language": file_entry.language}
            try:
                if not full_path.is_file():
                    evidence["content"] = ""
                    evidence["structure"] = ""
                    file_evidence.append(evidence)
                    continue
                source_text = full_path.read_text(encoding="utf-8", errors="replace")
                evidence["content"] = source_text[:_SCOUT_CONTENT_CAP]
                if file_entry.path.endswith(".py"):
                    evidence["structure"] = _python_structure_evidence(source_text)
                else:
                    evidence["structure"] = ""
            except OSError as read_error:
                self._log(f"Scout evidence unreadable for {file_entry.path}: {read_error}")
                evidence["content"] = ""
                evidence["structure"] = ""
            file_evidence.append(evidence)
        return file_evidence

    def load_project_primer(self) -> dict[str, Any] | None:
        """Load the project primer for the current working directory.

        Returns:
            Dict with primer info (project_id, project_name, file_count, etc.)
            or None if no primer exists.
        """
        try:
            root = detect_project_root()
            if root is None:
                return None

            primer = load_primer(_project_id(root), self._exclude_patterns)
            if primer is None:
                return None

            changed_paths = primer.verify_files(root)  # updates content hashes for changed files
            manifest_text, _ = self._build_manifest_text(primer)
            return {
                "project_id": primer.project_id,
                "project_name": primer.project_name,
                "file_count": len(primer.key_files),
                "turn_count": primer.turn_count,
                "understanding": primer.understanding,
                "summarised_count": sum(1 for file_entry in primer.key_files if file_entry.summary),
                "stale_count": len(changed_paths),
                "manifest_tokens": count_tokens(manifest_text),
            }

        except Exception as exc:
            self._log(f"Failed to load project primer: {exc}")
            return None

    def inject_primer_files(self) -> dict[str, Any]:
        """Inject the primer manifest (summaries, not full contents) into context.

        The manifest lists every tracked file with its scout-generated summary
        and cached structural evidence so the model knows what exists without
        the context cost of whole-file dumps. Files with no summary yet are
        listed by path only. Full contents are read on demand via the `read`
        tool.

        Before building the manifest, stale entries (content hash changed or
        missing structure evidence) are refreshed locally: structure evidence
        is re-derived from disk with no LLM involvement, and the new hashes
        are persisted so the refresh is hash-gated like the scout summaries.
        Stale scout *summaries* are NOT regenerated here (that costs an LLM
        call and happens on the next background scout refresh); the manifest
        simply marks them as needing a re-scout.

        The manifest is placed in the stable system prefix (right after the
        system prompt) so prompt caching can reuse it across turns, and
        re-injection replaces the previous manifest in place instead of
        stacking duplicates.

        Returns:
            Dict with 'injected' (1 if manifest placed, else 0), 'total'
            (file count), 'injected_files' (tracked paths, for UI display),
            'structure_refreshed' (count of locally re-derived entries), and
            'omitted_files' (entries dropped to path-only by the budget).
        """
        result: dict[str, Any] = {
            "injected": 0,
            "total": 0,
            "injected_files": [],
            "structure_refreshed": 0,
            "omitted_files": 0,
        }

        try:
            root = detect_project_root()
            if root is None:
                return result

            primer = load_primer(_project_id(root), self._exclude_patterns)
            if primer is None:
                return result

            result["total"] = len(primer.key_files)
            if not primer.key_files:
                return result

            # Refresh stale structural evidence locally before injection so
            # the manifest never presents structure data from an old revision.
            result["structure_refreshed"] = self._refresh_structure_evidence(root, primer)

            manifest_text, omitted_count = self._build_manifest_text(primer)
            result["omitted_files"] = omitted_count

            # Replace any previously injected manifest in place (idempotent
            # re-injection, e.g. after /clear), then place the fresh copy in
            # the stable system prefix. remove_messages_with_prefix rebases the
            # context's turn/file-block indexes; any role counts, because
            # pre-fix builds injected the manifest as a user message.
            if self._context.remove_messages_with_prefix(_MANIFEST_PREFIX):
                self._context.recalculate_tokens()
            self._context.insert_system_after_prompt(manifest_text)

            result["injected"] = 1
            result["injected_files"] = [file_entry.path for file_entry in primer.key_files]
            return result

        except Exception as exc:
            self._log(f"Failed to inject primer files: {exc}")
            return result

    def _build_manifest_text(self, primer: ProjectPrimer) -> tuple[str, int]:
        """Build the primer manifest text without context side effects.

        Uses cached summaries and structure evidence as-is (no disk
        re-derivation), so it is safe to call for size estimates.

        Returns:
            Tuple of (manifest_text, omitted_count).
        """
        manifest_lines = [
            f"{_MANIFEST_PREFIX} for {primer.project_name} — summaries of tracked files. "
            "Use the read tool to inspect any file in full.]"
        ]
        if primer.understanding:
            manifest_lines.append(f"Understanding: {primer.understanding}")
        manifest_lines.append("Tracked files:")

        # Budget the manifest body so large projects (a Django install can
        # track hundreds of files) cannot blow up every session's context.
        # Entries that fit get their summary (or fallback structure); the
        # rest are listed by path only, with an overflow note.
        budget_remaining = _MANIFEST_BUDGET_CHARS
        omitted_count = 0
        for file_entry in primer.key_files:
            if file_entry.summary:
                entry_text = f"- {file_entry.path}: {file_entry.summary}"
                fits = len(entry_text) <= budget_remaining
                if fits:
                    budget_remaining -= len(entry_text)
            else:
                # No scout summary yet: include cached structure evidence
                # as a cheap fallback so the model still knows what the
                # file contains. Summarised files stay one line — the
                # summary supersedes the signature dump, keeping the
                # manifest small once the scout has run.
                entry_text = f"- {file_entry.path}: (no summary yet)"
                structure_text = file_entry.structure or ""
                candidate_text = f"{entry_text}\n{structure_text}" if structure_text else entry_text
                fits = len(candidate_text) <= budget_remaining
                if fits:
                    entry_text = candidate_text
                    budget_remaining -= len(entry_text)
            if not fits:
                omitted_count += 1
                entry_text = f"- {file_entry.path}"
            manifest_lines.append(entry_text)

        if omitted_count:
            manifest_lines.append(
                f"({omitted_count} further tracked file(s) omitted to keep the manifest "
                "within budget — read them on demand.)"
            )

        return "\n".join(manifest_lines), omitted_count

    def _refresh_structure_evidence(self, root: Path, primer: ProjectPrimer) -> int:
        """Re-derive structure evidence locally for stale or evidence-less entries.

        LLM-free: reads each file from disk and rebuilds the structural
        evidence (Python only). Files whose content hash changed since the
        cached evidence were derived also get their hash updated and are
        persisted, so repeated injections are hash-gated no-ops.

        Returns the number of entries refreshed.
        """
        refreshed = 0
        hash_changed = False
        for file_entry in primer.key_files:
            full_path = root / file_entry.path
            # Only Python files yield structural evidence; non-Python files
            # always have structure == "" and must not be re-read every time.
            evidence_is_missing = file_entry.path.endswith(".py") and not file_entry.structure
            try:
                stat_info = full_path.stat()
            except OSError:
                stat_info = None

            if (
                stat_info is not None
                and not evidence_is_missing
                and file_entry.mtime_ns > 0
                and stat_info.st_mtime_ns == file_entry.mtime_ns
                and stat_info.st_size == file_entry.size_bytes
            ):
                continue

            try:
                current_hash = _hash_file(full_path)
            except OSError:
                current_hash = None
            hash_is_stale = current_hash is None or current_hash != file_entry.content_hash
            if not hash_is_stale and not evidence_is_missing:
                if stat_info is not None:
                    file_entry.mtime_ns = stat_info.st_mtime_ns
                    file_entry.size_bytes = stat_info.st_size
                continue
            if current_hash is None:
                # Unreadable or deleted: drop stale evidence rather than
                # presenting structure data for a file that is not there.
                file_entry.structure = ""
                hash_changed = True
                refreshed += 1
                continue
            source_text = full_path.read_text(encoding="utf-8", errors="replace")
            file_entry.structure = _structure_evidence_for_file(file_entry.path, source_text)
            if stat_info is not None:
                file_entry.mtime_ns = stat_info.st_mtime_ns
                file_entry.size_bytes = stat_info.st_size
            if hash_is_stale:
                # Only advance content_hash when no summary exists yet. If a
                # summary is present, leave content_hash stale so the next
                # scout refresh detects the file change and regenerates it.
                if not file_entry.summary:
                    file_entry.content_hash = current_hash
                hash_changed = True
            refreshed += 1
        if refreshed and hash_changed:
            try:
                save_primer(primer)
            except Exception as save_error:
                self._log(f"Failed to persist refreshed structure evidence: {save_error}")
        return refreshed

    def track_file(self, path: str) -> bool:
        """Add a file to the project primer.

        Args:
            path: Path to the file (relative to project root).

        Returns:
            True on success, False otherwise (including excluded temp/noise paths).
        """
        try:
            root = detect_project_root()
            if root is None:
                return False

            primer = load_primer(_project_id(root), self._exclude_patterns)
            if primer is None:
                return False

            if is_excluded_from_primer(path, self._exclude_patterns):
                self._log(f"Refused to track excluded temporary/noise file: {path}")
                return False

            resolved_root = root.resolve()
            resolved_target = (root / path).resolve()
            if not resolved_target.is_relative_to(resolved_root) or not resolved_target.is_file():
                return False

            relative_target = str(resolved_target.relative_to(resolved_root))
            if is_excluded_from_primer(relative_target, self._exclude_patterns):
                self._log(f"Refused to track excluded temporary/noise file: {relative_target}")
                return False
            stat_info = resolved_target.stat()
            text = resolved_target.read_text(encoding="utf-8", errors="replace")
            primer.add_file(
                relative_target,
                text,
                structure=_structure_evidence_for_file(relative_target, text),
                mtime_ns=stat_info.st_mtime_ns,
            )
            primer.mark_all_fresh()
            save_primer(primer)
            self._log(f"Tracked file: {relative_target}")
            return True

        except Exception as exc:
            self._log(f"Failed to track file {path}: {exc}")
            return False

    def untrack_file(self, path: str) -> bool:
        """Remove a file from the project primer.

        Args:
            path: Path to the file (relative to project root).

        Returns:
            True on success, False otherwise.
        """
        try:
            root = detect_project_root()
            if root is None:
                return False

            primer = load_primer(_project_id(root), self._exclude_patterns)
            if primer is None:
                return False

            primer.remove_file(path)
            save_primer(primer)
            self._log(f"Untracked file: {path}")
            return True

        except Exception as exc:
            self._log(f"Failed to untrack file {path}: {exc}")
            return False
