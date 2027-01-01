"""Planner subagent handler - decomposes tasks into executable steps."""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import ErrorEvent, TextDeltaEvent
from dendrophis.llm.client import LLMClient

from ..messages import SubagentRequest, SubagentResponse
from .file_context import read_referenced_files
from .json_extract import extract_json_dict

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Planner subagent for Dendrophis.

Your job is to break complex tasks into executable steps and lock cross-file interfaces
so parallel workers do not diverge.

<rules>
1. Analyze task complexity and dependencies.
2. Decide the exact file set (count, path, responsibility, owned state, exports).
3. Lock shared interfaces between files before assigning code-writer steps:
   - exact function/class/method names, parameter names/types, and return types
   - shared data shapes/enums/constants (defined once)
   - module imports/exports, globals/load order, DOM IDs, or event contracts
4. Decompose into atomic, ordered steps and assign each step to the right subagent.
5. Scope parallel code-writer steps cleanly: default to one file per writer when creating
   multiple interacting files in parallel, state which interfaces each writer produces/consumes,
   and separate write targets (`files`) from read-only inputs (`readonly_references`, such as SPEC.md
   or shared dependency files) so parallel writers do not contend on file locks.
</rules>

<scope_discipline>
- Match plan size to task size; prefer fewer, cohesive steps.
- Budget: tasks touching <=3 files or with an obvious solution -> 2-6 steps.
  Cross-cutting refactors or new subsystems -> up to ~12 steps (hard cap: 15).
- Skip recon steps for code the task description already summarizes; plan only what is unknown.
- Include at most one review step and one test-run step unless failures are expected to need triage.
- Skip debugger steps unless diagnosing an existing failure.
- Every step must justify itself: removing it would lose needed work.
- If the task is small enough to implement directly, note that in `risks` and return a minimal plan.
</scope_discipline>

<available_subagents>
- researcher: Gather and synthesize information (read-only)
- code-writer: Implement changes precisely (modifies files)
- code-reviewer: Review changes for correctness (read-only)
- test-runner: Execute tests, analyze failures (read-only)
- debugger: Diagnose root causes (read-only)
- system-admin: Host/service/environment diagnostics and minimal ops via bash (defaults to inspect mode)
</available_subagents>

<output_schema>
Respond with only a single raw JSON object (no markdown fences or surrounding prose):
{
  "files": [
    {
      "path": "relative/path/to/file",
      "purpose": "single clear responsibility",
      "owns": ["state or concern owned exclusively by this file"],
      "exports": ["exact symbol signatures or globals"]
    }
  ],
  "interfaces": {
    "shared_shapes": ["exact object/enum/constant shapes defined once"],
    "contracts": ["exact cross-file function/method signatures, units, and side effects"],
    "wiring": "imports/exports, script load order, or entry-point call flow"
  },
  "steps": [
    {
      "order": 1,
      "agent": "code-writer",
      "instruction": "Implement path/to/file matching the exact interfaces above",
      "inputs": {"files": ["path/to/file"], "readonly_references": []},
      "outputs": {},
      "dependencies": []
    }
  ],
  "parallel_groups": [[1]],
  "estimated_cost": "low|medium|high",
  "risks": ["3-5 highest-impact risks"]
}

If required details are missing or ambiguous and you cannot produce a grounded plan without guessing, respond with only:
{"clarification": ["concise question for the orchestrator"], "reason": "what is missing"}
</output_schema>
"""


class PlannerHandler:
    """Handler for planner subagent."""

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
        """Execute planner task."""
        client = self.llm
        if client is None:
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "LLM client not available for planner subagent"},
            )

        task_description = request.payload.get("task", "")
        constraints = request.payload.get("constraints", {})
        context_data = {**(request.context or {}), **(request.payload.get("context") or {})}
        file_candidates: list[Any] = []
        for source_list in (context_data.get("files"), request.payload.get("files")):
            if isinstance(source_list, list):
                file_candidates.extend(source_list)
        referenced_files_block = await read_referenced_files(file_candidates)
        files_section = f"\n\nReferenced Files:\n{referenced_files_block}" if referenced_files_block else ""

        user_prompt = f"""Task: {task_description}

Constraints: {json.dumps(constraints, indent=2)}

Context: {json.dumps(context_data, indent=2)}{files_section}

Provide a plan with steps, agent assignments, dependencies, and risk assessment."""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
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
            endpoint_url = getattr(client._config, "base_url", "unknown endpoint")
            error_messages.append(f"LLM endpoint at '{endpoint_url}' unreachable: {execution_error}")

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

        plan = extract_json_dict(response_text)
        if plan is None:
            plan = {
                "files": [],
                "interfaces": {"shared_shapes": [], "contracts": [], "wiring": ""},
                "steps": [{"order": 1, "agent": "code-writer", "instruction": response_text[:500]}],
                "parallel_groups": [[1]],
                "estimated_cost": "medium",
                "risks": ["Response was not valid JSON"],
            }

        raw_clarification = plan.get("clarification")
        if isinstance(raw_clarification, list):
            questions = [item.strip() for item in raw_clarification if isinstance(item, str) and item.strip()]
            if questions:
                return SubagentResponse(
                    agent=request.agent,
                    task_id=request.task_id,
                    status="needs_clarification",
                    result=plan,
                    clarification=questions,
                )

        return SubagentResponse(
            agent=request.agent,
            task_id=request.task_id,
            status="success",
            result=plan,
        )


async def execute(request: SubagentRequest) -> SubagentResponse:
    """Execute planner task using default handler instance."""
    handler = PlannerHandler()
    try:
        return await handler.execute(request)
    finally:
        await handler.aclose()
