"""Scout subagent handler — structured project understanding for primer snapshots."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import ErrorEvent, TextDeltaEvent
from dendrophis.llm.client import LLMClient

from ..messages import SubagentRequest, SubagentResponse
from .json_extract import extract_json_dict

logger = logging.getLogger(__name__)

SCOUT_SYSTEM_PROMPT = """You are the Scout subagent for Dendrophis.

Your job is to produce structured project understanding from the files provided:
a short narrative of the project and a summary for each file.

Rules:
1. The "understanding" field is 3-6 sentences covering what the project is, its
   architecture, and the key flows between major components. Not a file catalogue.
2. Every input file MUST appear in the "files" list with its exact path.
3. Each summary is 2-5 sentences, at most 1000 characters, and must cover:
   (a) the file's purpose; (b) the key symbols it defines or exports —
   functions, classes, constants, routes, by name, without bodies; (c) the
   dependencies or modules it mainly interacts with; (d) any notable behavior,
   invariant, or side effect. Dense and specific — no filler, no restating the
   path. The scout answers file-selection questions from these summaries alone,
   so completeness matters more than prose.
4. Ground summaries in the provided content and structural evidence. Never
   invent APIs, functions, or behaviors that are not visible in the evidence.
5. If a file's evidence is empty or unreadable, say so in its summary.

CRITICAL: You must respond with ONLY valid JSON. No markdown, no explanations,
no code blocks. Just raw JSON.

Output format:
{
  "understanding": "3-6 sentence project narrative",
  "files": [
    {"path": "relative/path.py", "summary": "purpose; key symbols; dependencies; notable behavior"}
  ]
}
"""

SCOUT_QUERY_SYSTEM_PROMPT = """You are the Scout subagent for Dendrophis.

You are given a project manifest (per-file summaries covering purpose, key
symbols, dependencies, and notable behavior) and a task description. Identify
the files the task actually needs.

Rules:
1. Return only files that matter for the task — typically 1 to 8. Order by
   relevance. Never pad the list.
2. Each "reason" is ONE sentence, at most 120 characters: why this file is
   needed for the task.
3. Ground every choice in the manifest or semantic search evidence. Never invent
   paths that are not listed.
4. If no listed file is relevant, return an empty "files" list.

CRITICAL: You must respond with ONLY valid JSON. No markdown, no explanations,
no code blocks. Just raw JSON.

Output format:
{
  "files": [
    {"path": "relative/path.py", "reason": "why the task needs it"}
  ]
}
"""

# Per-file content cap for the scout prompt — summaries don't need full files.
MAX_FILE_CONTENT_CHARS = 12000
MAX_STRUCTURE_CHARS = 4000

# Optional colgrep semantic pre-filter constants (auto-detected via PATH).
COLGREP_TOP_K = 20
COLGREP_EVIDENCE_LIMIT = 12
COLGREP_TIMEOUT_SECONDS = 10.0
COLGREP_SNIPPET_MAX_CHARS = 120
COLGREP_NARROW_MIN_MANIFEST_FILES = 20


class ScoutHandler:
    """Handler for the scout subagent (primer understanding snapshots)."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        config: DendrophisConfig | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._owned_llm_clients: set[LLMClient] = set()
        self._config = config
        self._colgrep_checked: bool = False
        self._colgrep_binary: str | None = None
        self._colgrep_init_tasks: dict[str, asyncio.Task[None]] = {}
        self._colgrep_init_procs: dict[str, asyncio.subprocess.Process] = {}

    async def __call__(self, request: SubagentRequest) -> SubagentResponse:
        return await self.execute(request)

    @property
    def llm(self) -> LLMClient | None:
        """Lazily obtain or create LLM client (cached; closed by aclose)."""
        if self._llm_client is not None:
            return self._llm_client

        if self._config is not None:
            self._llm_client = LLMClient(self._config.llm)
            self._owned_llm_clients.add(self._llm_client)
            return self._llm_client

        try:
            config_loader = ConfigLoader.load()
            self._llm_client = LLMClient(config_loader.config.llm)
            self._owned_llm_clients.add(self._llm_client)
            return self._llm_client
        except Exception as exc:
            logger.debug("Could not create LLM client from default config: %s", exc)
            return None

    async def aclose(self) -> None:
        """Terminate background colgrep tasks and close owned LLM clients."""
        init_procs = list(self._colgrep_init_procs.values())
        self._colgrep_init_procs.clear()
        for init_proc in init_procs:
            with contextlib.suppress(ProcessLookupError, OSError):
                if init_proc.returncode is None:
                    init_proc.terminate()

        init_tasks = list(self._colgrep_init_tasks.values())
        self._colgrep_init_tasks.clear()
        for init_task in init_tasks:
            init_task.cancel()
        for init_task in init_tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await init_task

        clients_to_close = list(self._owned_llm_clients)
        self._owned_llm_clients.clear()
        if self._llm_client in clients_to_close:
            self._llm_client = None
        for client in clients_to_close:
            with contextlib.suppress(Exception):
                await client.aclose()

    async def execute(self, request: SubagentRequest) -> SubagentResponse:
        """Execute a scout snapshot task, or a query task when the payload carries 'query'."""
        payload = request.payload or {}
        if payload.get("query"):
            return await self._execute_query(request, payload)

        client = self.llm
        if client is None:
            return self._failure(request, "LLM client not available for scout subagent")

        file_entries = payload.get("files") or []
        if not file_entries:
            return self._failure(request, "No files provided to scout")

        user_prompt = self._build_user_prompt(payload, file_entries)
        messages = [
            {"role": "system", "content": SCOUT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        response_text, error_messages = await self._stream_to_text(client, messages)
        if error_messages:
            return self._failure(request, "; ".join(error_messages))
        if not response_text.strip():
            return self._failure(request, "No response from LLM")

        parsed = extract_json_dict(response_text)
        if parsed is None:
            return self._failure(request, "Scout response was not valid JSON")

        return SubagentResponse(
            agent=request.agent,
            task_id=request.task_id,
            status="success",
            result=parsed,
        )

    def _resolve_colgrep_binary(self) -> str | None:
        """Locate colgrep once per handler instance and cache the result."""
        if not self._colgrep_checked:
            self._colgrep_binary = shutil.which("colgrep")
            self._colgrep_checked = True
        return self._colgrep_binary

    @staticmethod
    def _extract_project_root(request: SubagentRequest, payload: dict[str, Any]) -> Path | None:
        """Return an existing project root directory from request context or payload."""
        raw_path = (request.context or {}).get("path") or payload.get("project_root")
        if not raw_path:
            return None
        candidate_root = Path(str(raw_path))
        if not candidate_root.is_dir():
            return None
        return candidate_root

    def _spawn_colgrep_init(self, colgrep_binary: str, project_root: Path) -> None:
        """Kick off a single-flight background `colgrep init` for a cold index."""
        root_key = str(project_root.resolve())
        existing_task = self._colgrep_init_tasks.get(root_key)
        if existing_task is not None and not existing_task.done():
            return

        async def _run_init() -> None:
            init_proc: asyncio.subprocess.Process | None = None
            try:
                init_proc = await asyncio.create_subprocess_exec(
                    colgrep_binary,
                    "init",
                    cwd=str(project_root),
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                self._colgrep_init_procs[root_key] = init_proc
                await init_proc.wait()
            except asyncio.CancelledError:
                if init_proc is not None and init_proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        init_proc.kill()
                    with contextlib.suppress(ProcessLookupError, OSError):
                        await init_proc.wait()
                raise
            except Exception as init_error:
                logger.debug("colgrep init failed for %s: %s", project_root, init_error)
            finally:
                self._colgrep_init_procs.pop(root_key, None)
                current_task = asyncio.current_task()
                if self._colgrep_init_tasks.get(root_key) is current_task:
                    self._colgrep_init_tasks.pop(root_key, None)

        self._colgrep_init_tasks[root_key] = asyncio.create_task(_run_init())

    @staticmethod
    def _parse_colgrep_json(raw_output: str) -> list[dict[str, Any]] | None:
        """Parse colgrep JSON output, tolerating leading spinner lines if present."""
        stripped_output = raw_output.strip()
        if not stripped_output:
            return None
        try:
            parsed_value = json.loads(stripped_output)
        except json.JSONDecodeError:
            parsed_value = None
            decoder = json.JSONDecoder()
            search_start = 0
            while True:
                bracket_index = stripped_output.find("[", search_start)
                if bracket_index == -1:
                    return None
                try:
                    candidate_value, _end_index = decoder.raw_decode(stripped_output, bracket_index)
                except json.JSONDecodeError:
                    search_start = bracket_index + 1
                    continue
                if isinstance(candidate_value, list):
                    parsed_value = candidate_value
                    break
                search_start = bracket_index + 1
        if not isinstance(parsed_value, list):
            return None
        hit_items = [entry for entry in parsed_value if isinstance(entry, dict)]
        return hit_items or None

    async def _colgrep_search(self, query: str, project_root: Path) -> list[dict[str, Any]] | None:
        """Run colgrep semantic search in project_root; return None on any fallback condition."""
        colgrep_binary = self._resolve_colgrep_binary()
        if not colgrep_binary:
            return None

        search_proc: asyncio.subprocess.Process | None = None
        try:
            search_proc = await asyncio.create_subprocess_exec(
                colgrep_binary,
                "--json",
                "-k",
                str(COLGREP_TOP_K),
                "--",
                query,
                cwd=str(project_root),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as spawn_error:
            logger.debug("colgrep failed to start: %s", spawn_error)
            return None

        try:
            stdout_bytes, _stderr_bytes = await asyncio.wait_for(
                search_proc.communicate(),
                timeout=COLGREP_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError, OSError):
                search_proc.kill()
            with contextlib.suppress(ProcessLookupError, OSError):
                await search_proc.wait()
            logger.debug("colgrep search timed out after %.1fs; spawning background init", COLGREP_TIMEOUT_SECONDS)
            self._spawn_colgrep_init(colgrep_binary, project_root)
            return None
        except asyncio.CancelledError:
            with contextlib.suppress(ProcessLookupError, OSError):
                search_proc.kill()
            with contextlib.suppress(ProcessLookupError, OSError):
                await search_proc.wait()
            raise

        if search_proc.returncode != 0:
            logger.debug("colgrep search exited with code %s", search_proc.returncode)
            return None

        decoded_stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
        return self._parse_colgrep_json(decoded_stdout)

    @staticmethod
    def _normalize_colgrep_hits(hits: list[dict[str, Any]], project_root: Path) -> tuple[list[str], list[str]]:
        """Extract unique ranked repo-relative paths and one-line evidence snippets."""
        resolved_root = project_root.resolve()
        ranked_paths: list[str] = []
        seen_paths: set[str] = set()
        evidence_lines: list[str] = []

        for hit_entry in hits:
            unit = hit_entry.get("unit") if isinstance(hit_entry.get("unit"), dict) else {}
            raw_file = str(unit.get("file") or "").strip()
            if not raw_file:
                continue
            file_path = Path(raw_file)
            if file_path.is_absolute():
                try:
                    normalized_path = file_path.resolve().relative_to(resolved_root).as_posix()
                except ValueError:
                    normalized_path = file_path.as_posix()
            else:
                normalized_path = file_path.as_posix().lstrip("./")

            if normalized_path not in seen_paths:
                seen_paths.add(normalized_path)
                ranked_paths.append(normalized_path)

            if len(evidence_lines) < COLGREP_EVIDENCE_LIMIT:
                matches_list = hit_entry.get("matches") if isinstance(hit_entry.get("matches"), list) else []
                first_match = matches_list[0] if matches_list and isinstance(matches_list[0], dict) else {}
                line_number = first_match.get("line") or unit.get("line") or ""
                qualified_name = str(unit.get("qualified_name") or "")
                symbol_name = str(unit.get("name") or "") or (
                    qualified_name.split("::")[-1] if "::" in qualified_name else qualified_name
                )
                raw_snippet = str(unit.get("signature") or "")
                if not raw_snippet:
                    code_text = str(unit.get("code") or "")
                    for code_line in code_text.splitlines():
                        if code_line.strip():
                            raw_snippet = code_line
                            break
                collapsed_snippet = " ".join(raw_snippet.split())
                if len(collapsed_snippet) > COLGREP_SNIPPET_MAX_CHARS:
                    collapsed_snippet = collapsed_snippet[: COLGREP_SNIPPET_MAX_CHARS - 1] + "…"
                location_text = f"{normalized_path}:{line_number}" if line_number else normalized_path
                label_text = f"{location_text} {symbol_name}".strip()
                evidence_lines.append(f"{label_text} — {collapsed_snippet}" if collapsed_snippet else label_text)

        return ranked_paths, evidence_lines

    @staticmethod
    def _narrow_manifest_text(manifest: str, ranked_paths: list[str]) -> tuple[str, int, int]:
        """Filter a large manifest down to ranked colgrep matches, preserving headers."""
        header_lines: list[str] = []
        entries_by_path: dict[str, str] = {}
        for line_text in manifest.splitlines():
            if line_text.startswith("- ") and ":" in line_text:
                entry_path = line_text[2:].split(":", 1)[0].strip()
                if entry_path:
                    entries_by_path[entry_path] = line_text
                    continue
            if line_text.startswith("(") and "tracked files total" in line_text:
                continue
            header_lines.append(line_text)

        total_files = len(entries_by_path)
        if total_files <= COLGREP_NARROW_MIN_MANIFEST_FILES:
            return manifest, total_files, total_files

        matched_lines = [entries_by_path[rel_path] for rel_path in ranked_paths if rel_path in entries_by_path]
        if not matched_lines:
            return manifest, total_files, total_files

        narrowed_lines = list(header_lines)
        narrowed_lines.extend(matched_lines)
        narrowed_lines.append(f"({len(matched_lines)} of {total_files} tracked files selected via colgrep)")
        return "\n".join(narrowed_lines), total_files, len(matched_lines)

    async def _execute_query(self, request: SubagentRequest, payload: dict[str, Any]) -> SubagentResponse:
        """Answer 'which files does this task need?' against the stored manifest."""
        client = self.llm
        if client is None:
            return self._failure(request, "LLM client not available for scout subagent")

        query_text = str(payload.get("query") or "")
        original_manifest = str(payload.get("manifest") or "")
        colgrep_evidence: list[str] | None = None
        manifest_override: str | None = None

        project_root = self._extract_project_root(request, payload)
        if project_root is not None and query_text:
            started_at = time.perf_counter()
            hits = await self._colgrep_search(query_text, project_root)
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            if hits:
                ranked_paths, evidence_lines = self._normalize_colgrep_hits(hits, project_root)
                narrowed_manifest, total_files, kept_files = self._narrow_manifest_text(original_manifest, ranked_paths)
                colgrep_evidence = evidence_lines or None
                if narrowed_manifest != original_manifest:
                    manifest_override = narrowed_manifest
                logger.debug(
                    "colgrep narrowed scout manifest: hits=%d elapsed_ms=%.1f files=%d->%d chars=%d->%d",
                    len(hits),
                    elapsed_ms,
                    total_files,
                    kept_files,
                    len(original_manifest),
                    len(narrowed_manifest),
                )

        messages = [
            {"role": "system", "content": SCOUT_QUERY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": self._build_query_prompt(
                    payload,
                    colgrep_evidence=colgrep_evidence,
                    manifest_override=manifest_override,
                ),
            },
        ]
        response_text, error_messages = await self._stream_to_text(client, messages)
        if error_messages:
            return self._failure(request, "; ".join(error_messages))
        if not response_text.strip():
            return self._failure(request, "No response from LLM")

        parsed = extract_json_dict(response_text)
        if parsed is None:
            return self._failure(request, "Scout response was not valid JSON")

        return SubagentResponse(
            agent=request.agent,
            task_id=request.task_id,
            status="success",
            result=parsed,
        )

    @staticmethod
    def _failure(request: SubagentRequest, error: str) -> SubagentResponse:
        return SubagentResponse(
            agent=request.agent,
            task_id=request.task_id,
            status="failure",
            result={"error": error},
        )

    async def _stream_to_text(self, client: LLMClient, messages: list[dict[str, str]]) -> tuple[str, list[str]]:
        """Stream the LLM to completion, collecting text deltas and error messages."""
        response_text = ""
        error_messages: list[str] = []
        try:
            async for event in client.stream_chat(messages):
                if isinstance(event, TextDeltaEvent):
                    response_text += event.delta
                elif isinstance(event, ErrorEvent):
                    error_messages.append(event.message)
        except Exception as execution_error:
            error_messages.append(f"LLM endpoint unreachable: {execution_error}")
        return response_text, error_messages

    def _build_user_prompt(self, payload: dict[str, Any], file_entries: list[dict[str, Any]]) -> str:
        """Build the scout user prompt from file evidence."""
        project_name = payload.get("project_name", "")
        prior_understanding = payload.get("prior_understanding", "")

        evidence_blocks: list[str] = []
        for file_entry in file_entries:
            relative_path = file_entry.get("path", "?")
            language = file_entry.get("language", "")
            content = str(file_entry.get("content") or "")
            structure = str(file_entry.get("structure") or "")

            if len(content) > MAX_FILE_CONTENT_CHARS:
                content = content[:MAX_FILE_CONTENT_CHARS] + "\n... [truncated]"
            if len(structure) > MAX_STRUCTURE_CHARS:
                structure = structure[:MAX_STRUCTURE_CHARS] + "\n... [truncated]"

            block_lines = [f"### {relative_path}"]
            if language:
                block_lines.append(f"Language: {language}")
            if structure:
                block_lines.append(f"Structure:\n{structure}")
            if content:
                block_lines.append(f"Content:\n{content}")
            if not content and not structure:
                block_lines.append("(no evidence available)")
            evidence_blocks.append("\n".join(block_lines))

        prompt_parts = [
            f"Project: {project_name}" if project_name else "Project: (unnamed)",
        ]
        if prior_understanding:
            prompt_parts.append(f"Prior understanding (update if stale): {prior_understanding}")
        prompt_parts.append(f"Files to scout ({len(file_entries)}):\n\n" + "\n\n".join(evidence_blocks))
        prompt_parts.append("Produce the JSON object with 'understanding' and a summary for every file listed above.")
        return "\n\n".join(prompt_parts)

    def _build_query_prompt(
        self,
        payload: dict[str, Any],
        *,
        colgrep_evidence: list[str] | None = None,
        manifest_override: str | None = None,
    ) -> str:
        """Build the scout query prompt from the stored manifest and a task description."""
        project_name = payload.get("project_name", "")
        understanding = str(payload.get("understanding") or "")
        manifest = manifest_override if manifest_override is not None else str(payload.get("manifest") or "")
        query = str(payload.get("query") or "")

        prompt_parts = [
            f"Project: {project_name}" if project_name else "Project: (unnamed)",
        ]
        if understanding:
            prompt_parts.append(f"Project understanding: {understanding}")
        if colgrep_evidence:
            prompt_parts.append("Semantic search evidence (colgrep, ranked):\n" + "\n".join(colgrep_evidence))
        prompt_parts.append(f"Project manifest:\n{manifest}")
        prompt_parts.append(f"Task: {query}")
        prompt_parts.append("Return the JSON object listing the files this task needs, each with a reason.")
        return "\n\n".join(prompt_parts)


async def execute(request: SubagentRequest) -> SubagentResponse:
    """Execute a scout task using a default handler instance."""
    handler = ScoutHandler()
    try:
        return await handler.execute(request)
    finally:
        await handler.aclose()
