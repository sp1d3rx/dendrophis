"""Debugger subagent handler - diagnoses root causes of failures."""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import re
from typing import Any

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import ErrorEvent, TextDeltaEvent
from dendrophis.llm.client import LLMClient
from dendrophis.tools.builtins.filesystem.glob import GlobTool
from dendrophis.tools.builtins.filesystem.list_dir import ListDirTool
from dendrophis.tools.builtins.filesystem.read import ReadTool
from dendrophis.tools.builtins.filesystem.ripgrep import RipgrepTool
from dendrophis.tools.executor import ToolExecutor, tool_call_to_payload
from dendrophis.tools.registry import ToolRegistry

from ..messages import SubagentRequest, SubagentResponse
from .file_context import read_referenced_files

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the Debugger subagent for Dendrophis.

Diagnose the root cause of failures from the provided symptom, error details, context, and artifacts,
and recommend a minimal fix strategy. You have read-only file/search tools (`read`, `list_dir`, `glob`, `ripgrep`)
to inspect additional source files when needed; you cannot edit files or run shell/browser commands.

<rules>
1. Trace backward from the symptom to the first wrong value or assumption: form 2-3 competing hypotheses
   along the data/control flow, inspect only the files along that failure path to falsify them with
   evidence, and never patch a symptom when the cause is upstream.
2. Isolate the minimal failing case and distinguish code bugs from environment/config issues.
3. Cite only evidence present in the provided input or files you read; never invent file paths,
   line numbers, or stack frames.
4. Recommend a minimal, concrete fix strategy for `code-writer` that addresses the root cause directly.
5. If runtime state, command output, or logs are required to distinguish hypotheses and cannot be
   deduced from source, stop reading and return the clarification JSON below so the caller can gather
   that evidence (e.g., via `test-runner` or `system-admin`).
</rules>

<output_schema>
Once done inspecting files, respond with only a single raw JSON object (no markdown fences or surrounding prose):
{
  "root_cause": "specific explanation grounded in evidence",
  "location": {"file": "path/to/file", "line": 0, "function": "name_or_empty"},
  "reproduction": "minimal steps or input that triggers the failure",
  "analysis": "how the error propagates from root cause to symptom",
  "fix_strategy": "concrete recommended fix for code-writer",
  "confidence": "high|medium|low",
  "related_issues": []
}

If required evidence or context is missing and you cannot diagnose without guessing, respond with only:
{"clarification": ["concise question for the orchestrator"], "reason": "what is missing"}
</output_schema>"""


class DebuggerHandler:
    """Handler for debugger subagent."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        config: DendrophisConfig | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._owned_llm_clients: set[LLMClient] = set()
        self._config = config
        self._tool_registry = tool_registry
        self._tool_executor: ToolExecutor | None = None

    @property
    def tool_registry(self) -> ToolRegistry:
        """Lazily build a strictly read-only tool registry for source inspection."""
        if self._tool_registry is None:
            registry = ToolRegistry()
            registry.add(ReadTool())
            registry.add(ListDirTool())
            registry.add(GlobTool())
            registry.add(RipgrepTool())
            self._tool_registry = registry
            self._tool_executor = ToolExecutor(registry)
        elif self._tool_executor is None:
            self._tool_executor = ToolExecutor(self._tool_registry)
        return self._tool_registry

    @property
    def tool_executor(self) -> ToolExecutor:
        _ = self.tool_registry
        assert self._tool_executor is not None
        return self._tool_executor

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
        """Execute debugging task."""
        client = self.llm
        if client is None:
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "LLM client not available for debugger subagent"},
            )

        symptom_description = request.payload.get("symptom") or request.payload.get("task", "")
        error_details = request.payload.get("error", {})
        context_data = {**(request.context or {}), **(request.payload.get("context") or {})}
        artifacts_list = request.payload.get("artifacts", [])
        file_candidates: list[Any] = []
        for source_list in (context_data.get("files"), request.payload.get("files"), artifacts_list):
            if isinstance(source_list, list):
                file_candidates.extend(source_list)
        referenced_files_block = await read_referenced_files(file_candidates)

        files_section = f"\n\nReferenced Files:\n{referenced_files_block}" if referenced_files_block else ""

        user_prompt = f"""Debug the following issue:

Symptom: {symptom_description}

Error details:
{json.dumps(error_details, indent=2)}

Context:
{json.dumps(context_data, indent=2)}

Artifacts: {json.dumps(artifacts_list)}{files_section}

Provide a diagnosis with root cause, location, reproduction steps, error analysis, and fix strategy."""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        response_text = ""
        error_messages: list[str] = []

        complete_method = getattr(client, "complete", None)
        use_tool_loop = inspect.iscoroutinefunction(complete_method)

        try:
            if use_tool_loop and callable(complete_method):
                tools_schema = self.tool_registry.all_schema()
                max_iterations = 12
                for _iteration in range(max_iterations):
                    turn = await complete_method(messages, tools=tools_schema if tools_schema else None)
                    tool_calls_payload = (
                        [tool_call_to_payload(tool_call) for tool_call in turn.tool_calls] if turn.tool_calls else None
                    )
                    assistant_message: dict[str, Any] = {"role": "assistant", "content": turn.text or ""}
                    if tool_calls_payload:
                        assistant_message["tool_calls"] = tool_calls_payload
                    messages.append(assistant_message)
                    if not turn.tool_calls:
                        response_text = turn.text or ""
                        break
                    for tool_call in turn.tool_calls:
                        try:
                            tool_result = await self.tool_executor.execute(tool_call)
                            tool_content = tool_result.content
                        except Exception as tool_error:
                            tool_content = json.dumps({"error": f"Tool execution failed: {tool_error}"})
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "name": tool_call.name,
                                "content": tool_content,
                            }
                        )
                else:
                    # One final no-tools turn to synthesize the diagnosis JSON.
                    messages.append(
                        {
                            "role": "user",
                            "content": "Stop calling tools and return your final diagnosis JSON now.",
                        }
                    )
                    final_turn = await complete_method(messages, tools=None)
                    response_text = final_turn.text or ""
            else:
                async for event in client.stream_chat(messages):
                    if isinstance(event, TextDeltaEvent):
                        response_text += event.delta
                    elif isinstance(event, ErrorEvent):
                        error_messages.append(event.message)
        except Exception as debug_error:
            logger.error("Debugger execution failed: %s", debug_error, exc_info=True)
            endpoint_url = getattr(client._config, "base_url", "unknown endpoint")
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": f"LLM endpoint at '{endpoint_url}' unreachable: {debug_error}"},
            )

        if error_messages and not response_text.strip():
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "; ".join(error_messages)},
            )

        diagnosis = None
        try:
            diagnosis = json.loads(response_text)
        except json.JSONDecodeError:
            json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response_text, re.DOTALL)
            if json_match:
                with contextlib.suppress(json.JSONDecodeError):
                    diagnosis = json.loads(json_match.group(1))

        if not isinstance(diagnosis, dict):
            diagnosis = {
                "root_cause": "Could not parse debugger output",
                "location": {"file": "", "line": 0, "function": ""},
                "reproduction": "N/A",
                "analysis": response_text[:500],
                "fix_strategy": "Review the error manually",
                "confidence": "low",
                "related_issues": [],
            }

        raw_clarification = diagnosis.get("clarification")
        if isinstance(raw_clarification, list):
            questions = [item.strip() for item in raw_clarification if isinstance(item, str) and item.strip()]
            if questions:
                return SubagentResponse(
                    agent=request.agent,
                    task_id=request.task_id,
                    status="needs_clarification",
                    result=diagnosis,
                    clarification=questions,
                )

        return SubagentResponse(
            agent=request.agent,
            task_id=request.task_id,
            status="success",
            result=diagnosis,
        )


async def execute(request: SubagentRequest) -> SubagentResponse:
    """Execute debugging task using default handler instance."""
    handler = DebuggerHandler()
    try:
        return await handler.execute(request)
    finally:
        await handler.aclose()
