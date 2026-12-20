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
from .planner import _extract_json

logger = logging.getLogger(__name__)

SCOUT_SYSTEM_PROMPT = """You are the Scout subagent for Dendrophis.

Your job is to produce structured project understanding from the files provided:
a short narrative of the project and a summary for each file.

Rules:
1. The "understanding" field is 3-6 sentences covering what the project is, its
   architecture, and the key flows between major components. Not a file catalogue.
2. Every input file MUST appear in the "files" list with its exact path.
3. Each summary is ONE sentence, at most 200 characters: what the file does
   and why it matters. Dense and specific — no filler, no restating the path.
   The manifest is injected into every session's context, so brevity is a
   hard requirement, not a suggestion.
4. Ground summaries in the provided content and structural evidence. Never
   invent APIs, functions, or behaviors that are not visible in the evidence.
5. If a file's evidence is empty or unreadable, say so in its summary.

CRITICAL: You must respond with ONLY valid JSON. No markdown, no explanations,
no code blocks. Just raw JSON.

Output format:
{
  "understanding": "3-6 sentence project narrative",
  "files": [
    {"path": "relative/path.py", "summary": "what it does and why it matters"}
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
        for client in self._owned_llm_clients:
            with contextlib.suppress(Exception):
                await client.aclose()
        if self._llm_client in self._owned_llm_clients:
            self._llm_client = None
        self._owned_llm_clients.clear()

    async def execute(self, request: SubagentRequest) -> SubagentResponse:
        """Execute a scout snapshot task."""
        client = self.llm
        if client is None:
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "LLM client not available for scout subagent"},
            )

        payload = request.payload or {}
        file_entries = payload.get("files") or []
        if not file_entries:
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "No files provided to scout"},
            )

        user_prompt = self._build_user_prompt(payload, file_entries)
        messages = [
            {"role": "system", "content": SCOUT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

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

        if error_messages:
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "; ".join(error_messages)},
            )

        if not response_text.strip():
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "No response from LLM"},
            )

        parsed = _extract_json(response_text)
        if parsed is None:
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "Scout response was not valid JSON"},
            )

        return SubagentResponse(
            agent=request.agent,
            task_id=request.task_id,
            status="success",
            result=parsed,
        )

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


async def execute(request: SubagentRequest) -> SubagentResponse:
    """Execute a scout task using a default handler instance."""
    handler = ScoutHandler()
    try:
        return await handler.execute(request)
    finally:
        await handler.aclose()
