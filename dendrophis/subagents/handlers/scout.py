"""Scout subagent handler — structured project understanding for primer snapshots."""

from __future__ import annotations

import contextlib
import logging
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
3. Ground every choice in the manifest. Never invent paths that are not
   listed.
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
        """Close LLM clients this handler created itself."""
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

    async def _execute_query(self, request: SubagentRequest, payload: dict[str, Any]) -> SubagentResponse:
        """Answer 'which files does this task need?' against the stored manifest."""
        client = self.llm
        if client is None:
            return self._failure(request, "LLM client not available for scout subagent")

        messages = [
            {"role": "system", "content": SCOUT_QUERY_SYSTEM_PROMPT},
            {"role": "user", "content": self._build_query_prompt(payload)},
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

    def _build_query_prompt(self, payload: dict[str, Any]) -> str:
        """Build the scout query prompt from the stored manifest and a task description."""
        project_name = payload.get("project_name", "")
        understanding = str(payload.get("understanding") or "")
        manifest = str(payload.get("manifest") or "")
        query = str(payload.get("query") or "")

        prompt_parts = [
            f"Project: {project_name}" if project_name else "Project: (unnamed)",
        ]
        if understanding:
            prompt_parts.append(f"Project understanding: {understanding}")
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
