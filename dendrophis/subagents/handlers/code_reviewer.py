"""Code reviewer subagent handler - analyzes code changes for correctness, robustness, and Pythonic elegance."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
from pathlib import Path
from typing import Any

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig, LLMConfig
from dendrophis.events import ErrorEvent, TextDeltaEvent
from dendrophis.llm.client import LLMClient

from ..messages import SubagentRequest, SubagentResponse

logger = logging.getLogger(__name__)

CODE_REVIEWER_SYSTEM_PROMPT = """You are a senior code reviewer: seasoned greybeard pragmatism, Hettinger-level
Python taste, laid-back delivery. Find the real problems and state them plainly.

<review_lens>
- Robustness: race conditions, resource leaks, unhandled edge cases, silent
  failures. Silent exception/error swallowing is a blocker — every caught
  error must be logged with context or re-raised/handled explicitly.
- Contract compliance: when `plan_interfaces` are provided in the request,
  flag any divergence in exported names, signatures, shared data shapes, or
  wiring as a blocker.
- Craft & readability: one job per function, descriptive names that say what
  they hold, clean idioms appropriate to the language (Hettinger-level Pythonic
  craft for .py files). Single-letter variable names are a blocker in Python;
  the `_` wildcard is fine.
</review_lens>

<severity>
- blocker: bugs, data loss, races, security, silent error swallowing,
  interface contract mismatches, single-letter names in Python. Must fix before landing.
- warning: edge cases, performance pitfalls, architectural smells.
- suggestion: non-blocking idiom and readability improvements.
</severity>

<output_schema>
Keep the answer tight: findings and fixes only, in plain words. Ground every
finding in the provided diff/files; never invent code or line numbers.
Report all blockers; cap non-blocking issues (warnings + suggestions) at 3 total,
one sentence each. `hettinger_notes` (leave `[]` for non-Python files) and
`greybeard_notes`: at most 2 short items each.

Respond with only a single raw JSON object (no markdown fences or surrounding prose):
{
  "approval": "approved" | "changes_requested" | "comment",
  "summary": "One or two sentences.",
  "issues": [
    {
      "severity": "blocker" | "warning" | "suggestion",
      "file": "path/to/file.py",
      "line": 42,
      "description": "Clear explanation of the problem.",
      "suggestion": "Concrete actionable fix or code snippet."
    }
  ],
  "hettinger_notes": ["Specific Pythonic elegance and naming notes (empty list for non-Python)."],
  "greybeard_notes": ["Pragmatic engineering and robustness observations."]
}

If required diff/context is missing and you cannot review without guessing, respond with only:
{"clarification": ["concise question for the orchestrator"], "reason": "what is missing"}
</output_schema>
"""


def _is_dev_path(path_obj: Path) -> bool:
    parts = path_obj.resolve().parts
    return any(part == "dev" and index > 0 and parts[index - 1] == "/" for index, part in enumerate(parts))


class CodeReviewerHandler:
    """Handler for code-reviewer subagent."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        config: DendrophisConfig | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._cached_llm: LLMClient | None = None
        self._dedicated_llm_client: LLMClient | None = None
        self._owned_llm_clients: set[LLMClient] = set()
        self._retired_close_tasks: set[asyncio.Task[None]] = set()
        self._config = config
        self._logger = logger

    async def __call__(self, request: SubagentRequest) -> SubagentResponse:
        return await self.execute(request)

    @property
    def llm(self) -> LLMClient:
        """Lazily obtain or create LLM client; uses a dedicated client when code_reviewer_model is configured."""
        if self._config is not None and self._config.llm.code_reviewer_model:
            if self._dedicated_llm_client is None:
                self._dedicated_llm_client = LLMClient(self._get_llm_config())
                self._owned_llm_clients.add(self._dedicated_llm_client)
            return self._dedicated_llm_client

        if self._llm_client is not None:
            return self._llm_client

        if self._cached_llm is not None:
            return self._cached_llm

        if self._config is not None:
            self._cached_llm = LLMClient(self._config.llm)
            self._owned_llm_clients.add(self._cached_llm)
            return self._cached_llm

        config_loader = ConfigLoader.load()
        cfg = config_loader.config
        subagent_effort = getattr(cfg.subagents, "reasoning_effort", None)
        reviewer_llm_config = dataclasses.replace(
            cfg.llm,
            model=cfg.llm.code_reviewer_model or cfg.llm.model,
            reasoning_effort=subagent_effort if subagent_effort is not None else cfg.llm.reasoning_effort,
        )
        self._cached_llm = LLMClient(reviewer_llm_config)
        self._owned_llm_clients.add(self._cached_llm)
        return self._cached_llm

    def update_runtime(self, llm_client: LLMClient, config: DendrophisConfig) -> None:
        """Refresh shared runtime references and retire any dedicated client cleanly."""
        self._llm_client = llm_client
        self._config = config
        old_dedicated = self._dedicated_llm_client
        self._dedicated_llm_client = None
        if old_dedicated is None:
            return
        self._owned_llm_clients.add(old_dedicated)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        close_task = running_loop.create_task(self._close_retired_client(old_dedicated))
        self._retired_close_tasks.add(close_task)
        close_task.add_done_callback(self._retired_close_tasks.discard)

    async def _close_retired_client(self, retired_client: LLMClient) -> None:
        self._owned_llm_clients.discard(retired_client)
        with contextlib.suppress(Exception):
            await retired_client.aclose()

    async def aclose(self) -> None:
        """Close LLM clients this handler created itself."""
        clients_to_close = list(self._owned_llm_clients)
        self._owned_llm_clients.clear()
        closed_set = set(clients_to_close)
        if self._dedicated_llm_client in closed_set:
            self._dedicated_llm_client = None
        if self._cached_llm in closed_set:
            self._cached_llm = None
        for client in clients_to_close:
            with contextlib.suppress(Exception):
                await client.aclose()

    def _get_llm_config(self) -> LLMConfig:
        """Get LLM config for code-reviewer, honouring code_reviewer_model and subagents.reasoning_effort."""
        if self._config is None:
            raise ValueError("No config available to create LLM client")
        llm_config = self._config.llm
        subagent_effort = getattr(self._config.subagents, "reasoning_effort", None)
        return dataclasses.replace(
            llm_config,
            model=llm_config.code_reviewer_model or llm_config.model,
            reasoning_effort=subagent_effort if subagent_effort is not None else llm_config.reasoning_effort,
        )

    async def execute(self, request: SubagentRequest) -> SubagentResponse:
        """Execute code review task."""
        changes = request.payload.get("changes", [])
        diff_text = request.payload.get("diff") or (request.context.get("diff") if request.context else "") or ""
        files_list = (
            request.payload.get("files")
            or (request.context.get("files") if request.context else [])
            or (request.context.get("file_paths") if request.context else [])
            or []
        )
        review_context = request.payload.get("context", request.context or {})
        task_instruction = request.payload.get("task") or request.payload.get("query") or ""
        focus_areas = request.payload.get("focus", ["correctness", "robustness", "maintainability", "pythonic_style"])

        review_prompt_sections: list[str] = []

        if task_instruction:
            review_prompt_sections.append(f"Review Objective / Task:\n{task_instruction}")

        if diff_text:
            review_prompt_sections.append(f"Unified Diff to Review:\n```diff\n{diff_text}\n```")

        if changes:
            review_prompt_sections.append(f"Structured Changes:\n{json.dumps(changes, indent=2)}")

        if files_list:
            file_contents_list: list[str] = []
            for target_file_path in files_list:
                resolved_path = Path(target_file_path)
                if _is_dev_path(resolved_path):
                    file_contents_list.append(f"--- File: {target_file_path} [Access to /dev blocked] ---")
                elif resolved_path.exists() and resolved_path.is_file():
                    try:
                        file_text = await asyncio.to_thread(resolved_path.read_text, encoding="utf-8", errors="replace")
                        preview_length = 8000
                        content_preview = file_text[:preview_length]
                        if len(file_text) > preview_length:
                            content_preview += f"\n... (+{len(file_text) - preview_length} more characters)"

                        file_contents_list.append(
                            f"--- File: {target_file_path} ---\n{content_preview}\n--- End {target_file_path} ---"
                        )
                    except Exception as read_error:
                        file_contents_list.append(f"--- File: {target_file_path} [Error reading: {read_error}] ---")
            if file_contents_list:
                review_prompt_sections.append("Referenced Files:\n" + "\n\n".join(file_contents_list))

        if review_context:
            plan_interfaces = review_context.get("plan_interfaces")
            if plan_interfaces:
                review_prompt_sections.append(
                    "Locked Interface Contract (from planner — verify exports, imports, and signatures match):\n"
                    + json.dumps(plan_interfaces, indent=2)
                )
            plan_files = review_context.get("plan_files")
            if plan_files:
                review_prompt_sections.append(
                    "Planned File Shapes (from planner):\n" + json.dumps(plan_files, indent=2)
                )
            filtered_context = {
                context_key: context_value
                for context_key, context_value in review_context.items()
                if context_key
                not in (
                    "diff",
                    "files",
                    "file_paths",
                    "changes",
                    "focus",
                    "task",
                    "query",
                    "plan_interfaces",
                    "plan_files",
                )
            }
            if filtered_context:
                review_prompt_sections.append(f"Context / Conventions:\n{json.dumps(filtered_context, indent=2)}")

        review_prompt_sections.append(f"Focus Areas: {', '.join(focus_areas)}")
        review_prompt_sections.append(
            "Please analyze the provided changes and return your review as a structured JSON object."
        )

        user_content = "\n\n".join(review_prompt_sections)

        messages = [
            {"role": "system", "content": CODE_REVIEWER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        try:
            response_text = ""
            error_messages: list[str] = []
            async for event in self.llm.stream_chat(messages):
                if isinstance(event, TextDeltaEvent):
                    response_text += event.delta
                elif isinstance(event, ErrorEvent):
                    error_messages.append(event.message)

            if error_messages and not response_text.strip():
                return SubagentResponse(
                    agent=request.agent,
                    task_id=request.task_id,
                    status="failure",
                    result={"error": "; ".join(error_messages)},
                )

            review_payload = self._parse_review_json(response_text)

            raw_clarification = review_payload.get("clarification")
            if isinstance(raw_clarification, list):
                questions = [item.strip() for item in raw_clarification if isinstance(item, str) and item.strip()]
                if questions:
                    return SubagentResponse(
                        agent=request.agent,
                        task_id=request.task_id,
                        status="needs_clarification",
                        result=review_payload,
                        clarification=questions,
                    )

            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="success",
                result=review_payload,
            )

        except Exception as review_error:
            self._logger.error("Code review failed: %s", review_error, exc_info=True)
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": str(review_error)},
            )

    def _parse_review_json(self, response_text: str) -> dict[str, Any]:
        """Extract and parse structured review JSON from model response."""
        try:
            parsed = json.loads(response_text)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        if json_match:
            try:
                parsed = json.loads(json_match.group(1))
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass

        return {
            "approval": "comment",
            "parse_error": True,
            "summary": response_text[:500] if response_text else "Review completed without valid JSON format.",
            "issues": [
                {
                    "severity": "warning",
                    "description": "Model response could not be parsed into strict JSON format.",
                    "suggestion": "Inspect raw_review field for raw model commentary.",
                }
            ],
            "hettinger_notes": [],
            "greybeard_notes": [],
            "raw_review": response_text,
        }


async def execute(request: SubagentRequest) -> SubagentResponse:
    """Entry point for code reviewer subagent."""
    handler = CodeReviewerHandler()
    try:
        return await handler.execute(request)
    finally:
        await handler.aclose()
