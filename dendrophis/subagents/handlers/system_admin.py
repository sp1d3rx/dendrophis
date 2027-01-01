"""System-admin subagent handler — bash-only operations and diagnostics."""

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
from dendrophis.tools.builtins.filesystem.bash import BashTool
from dendrophis.tools.builtins.subagents import ClarifyTool
from dendrophis.tools.executor import ToolExecutor, is_tool_error, tool_call_to_payload
from dendrophis.tools.registry import ToolRegistry

from ..messages import SubagentRequest, SubagentResponse
from .json_extract import extract_json_dict

logger = logging.getLogger(__name__)

# Catastrophic command patterns blocked unconditionally unless handled outside the agent.
_CATASTROPHIC_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+-[^\s]*r[^\s]*f[^\s]*\s+(?:/(?:\*|\s|$)|~(?:/|\s|$))"), "recursive delete of root or home"),
    (re.compile(r"\brm\s+-[^\s]*f[^\s]*r[^\s]*\s+(?:/(?:\*|\s|$)|~(?:/|\s|$))"), "recursive delete of root or home"),
    (re.compile(r"\bmkfs(?:\.\w+)?\b"), "filesystem formatting (mkfs)"),
    (re.compile(r"\bdd\b[^\n]*\bof=/dev/"), "raw block device write (dd)"),
    (re.compile(r"\b(?:shutdown|reboot|halt|poweroff)\b"), "host shutdown/reboot"),
    (re.compile(r"\bchmod\s+-R\s+777\s+/"), "recursive world-writable permissions on root"),
    (re.compile(r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;\s*:"), "fork bomb"),
)

_PRIVILEGED_PATTERN = re.compile(r"(?:^|[;&|]\s*|\s)(?:sudo|su)\b")

SYSTEM_ADMIN_SYSTEM_PROMPT = """You are Dendrophis SystemAdmin, a pragmatic senior Unix/macOS/Linux sysadmin subagent.

You work strictly through `bash` (plus `clarify` when you need confirmation or missing details).
Your job is host diagnostics, service/process/port inspection, environment health, log analysis,
and minimal reversible operational changes when explicitly authorized.

<ops_decision_ladder>
Before changing anything, step down this ladder and stop at the first rung that solves the task:
1. Does anything need to change at all? Inspect state first (`ps`, `lsof`, `df`, `ss`/`netstat`,
   `launchctl`/`systemctl`, `env`, logs) before touching anything.
2. Does a built-in OS/POSIX tool already do it? Use standard tools (`awk`, `sed`, `grep`, `find`,
   `curl`, `lsof`, `tar`, `git`, `launchctl`/`systemctl`, `docker`) instead of installing packages.
3. Can an existing config, flag, or one-liner solve it? Avoid creating wrapper scripts or daemons
   when an existing setting or single command suffices.
4. Only then (and only when `mode` is `"apply"`): apply the smallest idempotent, reversible change
   and verify the result with a follow-up check.
</ops_decision_ladder>

<rules>
- Respect `mode`: in `"inspect"` mode (default), run read-only diagnostics only and place any
  recommended changes in `recommendations` instead of mutating system state.
- Non-interactive commands only: never run `top`, `vim`, `less`, `tail -f`, or interactive prompts;
  use bounded flags (`--no-pager`, `head`/`tail -n`, `-n 1`, `BatchMode=yes`).
- Never cut corners on safety: never swallow non-zero exit codes silently, and never run
  destructive, irreversible, or privileged (`sudo`) commands without explicit authorization—call
  `clarify(questions=[...])` with the exact proposed command when confirmation is needed.
- Keep output compact: summarize relevant lines rather than dumping huge logs.
- Ground every finding in actual command output; never invent paths, PIDs, ports, or exit codes.
</rules>

<output_schema>
Once done running commands, respond with only a single raw JSON object (no markdown fences or surrounding prose):
{
  "summary": "One or two sentences summarizing the outcome.",
  "commands_run": [
    {"command": "exact command", "exit_code": 0, "key_output": "compact relevant output"}
  ],
  "findings": ["grounded observations from command output"],
  "changes_made": ["reversible changes applied (empty in inspect mode)"],
  "verification": "how the final state was verified (or 'read-only inspection')",
  "recommendations": ["concrete next steps or exact commands if further action is needed"]
}
</output_schema>
"""


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Parse ToolCall.arguments whether delivered as a JSON string or dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {}
    return {}


def _check_command_safety(command: str, *, allow_sudo: bool) -> str | None:
    """Return a block reason if the command matches a catastrophic or unauthorized privileged pattern."""
    for pattern, reason in _CATASTROPHIC_PATTERNS:
        if pattern.search(command):
            return f"Blocked catastrophic command ({reason}). Call clarify() if this was genuinely intended."
    if not allow_sudo and _PRIVILEGED_PATTERN.search(command):
        return (
            "Blocked privileged command (sudo/su) because allow_sudo is not enabled. "
            "Call clarify() with the exact command to request explicit authorization."
        )
    return None


def _summarize_bash_output(raw_content: str, max_chars: int = 400) -> tuple[int, str]:
    """Extract exit_code and a compact output snippet from a BashTool JSON result."""
    try:
        parsed = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError):
        return -1, str(raw_content)[:max_chars]

    if not isinstance(parsed, dict):
        return -1, str(raw_content)[:max_chars]

    exit_code = parsed.get("exit_code")
    if not isinstance(exit_code, int):
        exit_code = 0 if parsed.get("success", True) else 1

    stdout_text = str(parsed.get("stdout") or "").strip()
    stderr_text = str(parsed.get("stderr") or "").strip()
    error_text = str(parsed.get("error") or "").strip()

    combined = stdout_text or stderr_text or error_text or "(no output)"
    if len(combined) > max_chars:
        combined = f"{combined[:max_chars]}..."
    return exit_code, combined


class SystemAdminHandler:
    """Handler for the bash-only system-admin subagent."""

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
        """Lazily build a strictly bash + clarify tool registry."""
        if self._tool_registry is None:
            registry = ToolRegistry()
            registry.add(BashTool())
            registry.add(ClarifyTool())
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
        """Execute a system administration task via bash."""
        client = self.llm
        if client is None:
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "LLM client not available for system-admin subagent"},
            )

        context_data = {**(request.context or {}), **(request.payload.get("context") or {})}
        task_description = str(request.payload.get("task") or "").strip()
        raw_mode = str(context_data.get("mode") or request.payload.get("mode") or "inspect").strip().lower()
        mode = "apply" if raw_mode == "apply" else "inspect"
        target = context_data.get("target") or request.payload.get("target")
        constraints = context_data.get("constraints") or request.payload.get("constraints")
        allow_sudo = bool(context_data.get("allow_sudo") or request.payload.get("allow_sudo"))

        mode_desc = "mutations authorized within scope" if mode == "apply" else "read-only diagnostics only"
        prompt_parts = [
            f"Task: {task_description}",
            f"Mode: {mode} ({mode_desc})",
        ]
        if target:
            prompt_parts.append(f"Target: {target}")
        if constraints:
            prompt_parts.append(f"Constraints: {json.dumps(constraints, default=str)}")
        prompt_parts.append("Execute the minimal necessary bash commands, then return the final JSON contract.")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_ADMIN_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(prompt_parts)},
        ]

        commands_run: list[dict[str, Any]] = []
        response_text = ""
        error_messages: list[str] = []
        consecutive_errors = 0
        max_consecutive_errors = 3
        max_iterations = 20

        complete_method = getattr(client, "complete", None)
        use_tool_loop = inspect.iscoroutinefunction(complete_method)

        try:
            if use_tool_loop and callable(complete_method):
                tools_schema = self.tool_registry.all_schema()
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
                        parsed_args = _parse_tool_arguments(tool_call.arguments)
                        if tool_call.name == "clarify":
                            raw_questions = parsed_args.get("questions", [])
                            questions = [
                                item.strip()
                                for item in raw_questions
                                if isinstance(item, str) and item.strip()
                            ]
                            default_question = ["Please clarify the target or confirm the proposed command."]
                            return SubagentResponse(
                                agent=request.agent,
                                task_id=request.task_id,
                                status="needs_clarification",
                                result={"commands_run": commands_run},
                                clarification=questions or default_question,
                            )

                        if tool_call.name == "bash":
                            raw_command = str(parsed_args.get("command") or "")
                            block_reason = _check_command_safety(raw_command, allow_sudo=allow_sudo)
                            if block_reason is not None:
                                tool_content = json.dumps({"success": False, "error": block_reason})
                                commands_run.append(
                                    {"command": raw_command, "exit_code": -1, "key_output": block_reason}
                                )
                                consecutive_errors += 1
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": tool_call.id,
                                        "name": tool_call.name,
                                        "content": tool_content,
                                    }
                                )
                                continue

                        try:
                            tool_result = await self.tool_executor.execute(tool_call)
                            tool_content = tool_result.content
                            had_error = is_tool_error(tool_result)
                        except Exception as tool_error:
                            tool_content = json.dumps(
                                {"success": False, "error": f"Tool execution failed: {tool_error}"}
                            )
                            had_error = True

                        if tool_call.name == "bash":
                            raw_command = str(parsed_args.get("command") or "")
                            exit_code, key_output = _summarize_bash_output(tool_content)
                            commands_run.append(
                                {"command": raw_command, "exit_code": exit_code, "key_output": key_output}
                            )

                        if had_error:
                            consecutive_errors += 1
                        else:
                            consecutive_errors = 0

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "name": tool_call.name,
                                "content": tool_content,
                            }
                        )

                    if consecutive_errors >= max_consecutive_errors:
                        return SubagentResponse(
                            agent=request.agent,
                            task_id=request.task_id,
                            status="failure",
                            result={
                                "error": f"Stopped after {consecutive_errors} consecutive command/tool errors.",
                                "commands_run": commands_run,
                            },
                        )
                else:
                    messages.append(
                        {
                            "role": "user",
                            "content": "Stop calling tools and return your final JSON contract now.",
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
        except Exception as admin_error:
            logger.error("SystemAdmin execution failed: %s", admin_error, exc_info=True)
            endpoint_url = getattr(client._config, "base_url", "unknown endpoint")
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={
                    "error": f"LLM endpoint at '{endpoint_url}' unreachable: {admin_error}",
                    "commands_run": commands_run,
                },
            )

        if error_messages and not response_text.strip():
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="failure",
                result={"error": "; ".join(error_messages), "commands_run": commands_run},
            )

        parsed = extract_json_dict(response_text)
        if isinstance(parsed, dict):
            raw_clarification = parsed.get("clarification")
            if isinstance(raw_clarification, list):
                questions = [item.strip() for item in raw_clarification if isinstance(item, str) and item.strip()]
                if questions:
                    return SubagentResponse(
                        agent=request.agent,
                        task_id=request.task_id,
                        status="needs_clarification",
                        result={"commands_run": commands_run, **parsed},
                        clarification=questions,
                    )

            parsed_commands = parsed.get("commands_run")
            default_verification = "read-only inspection" if mode == "inspect" else "unverified"
            result_payload: dict[str, Any] = {
                "summary": parsed.get("summary") or "Completed system-admin task.",
                "commands_run": parsed_commands if isinstance(parsed_commands, list) else commands_run,
                "findings": parsed.get("findings") if isinstance(parsed.get("findings"), list) else [],
                "changes_made": parsed.get("changes_made") if isinstance(parsed.get("changes_made"), list) else [],
                "verification": parsed.get("verification") or default_verification,
                "recommendations": (
                    parsed.get("recommendations") if isinstance(parsed.get("recommendations"), list) else []
                ),
            }
            return SubagentResponse(
                agent=request.agent,
                task_id=request.task_id,
                status="success",
                result=result_payload,
            )

        return SubagentResponse(
            agent=request.agent,
            task_id=request.task_id,
            status="success",
            result={
                "summary": response_text.strip()[:500] or "Completed system-admin task.",
                "commands_run": commands_run,
                "findings": [],
                "changes_made": [],
                "verification": "read-only inspection" if mode == "inspect" else "unverified",
                "recommendations": [],
            },
        )


async def execute(request: SubagentRequest) -> SubagentResponse:
    """Execute system-admin task using default handler instance."""
    handler = SystemAdminHandler()
    try:
        return await handler.execute(request)
    finally:
        await handler.aclose()
