"""Tests for the bash-only system-admin subagent and code-writer decision ladder."""

from __future__ import annotations

import json
from typing import Any

import pytest

from dendrophis.llm.client import ToolCall, TurnResult
from dendrophis.subagents.catalog import SUBAGENT_RESULT_CONTRACTS, render_invoke_tool_description
from dendrophis.subagents.executor import validate_subagent_result
from dendrophis.subagents.handlers.code_writer import CODE_WRITER_SYSTEM_PROMPT
from dendrophis.subagents.handlers.system_admin import (
    SYSTEM_ADMIN_SYSTEM_PROMPT,
    SystemAdminHandler,
    _check_command_safety,
)
from dendrophis.subagents.messages import SubagentRequest
from dendrophis.subagents.registry import SubagentRegistry
from dendrophis.tools.builtins.subagents import InvokeSubagentTool


class _FakeLLMClient:
    """Minimal scripted LLM client implementing complete() for tool-loop tests."""

    def __init__(self, turns: list[TurnResult]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> TurnResult:
        self.calls.append({"messages": list(messages), "tools": tools})
        if not self._turns:
            return TurnResult(text="", reasoning="", tool_calls=[], finish_reason="stop")
        return self._turns.pop(0)

    async def aclose(self) -> None:
        return None


def test_system_admin_registered_in_catalog_registry_and_tool_schema() -> None:
    registry = SubagentRegistry()
    agent_def = registry.get("system-admin")
    assert agent_def is not None
    assert agent_def.spec_path.exists()
    assert "system-admin" in SUBAGENT_RESULT_CONTRACTS

    tool = InvokeSubagentTool()
    agent_enum = tool.parameters["properties"]["agent"]["enum"]
    assert "system-admin" in agent_enum

    description = render_invoke_tool_description(orchestrator_mode=True, max_concurrent=3)
    assert "system-admin" in description


def test_code_writer_and_system_admin_include_decision_ladders() -> None:
    assert "<decision_ladder>" in CODE_WRITER_SYSTEM_PROMPT
    assert "Does this need to exist at all?" in CODE_WRITER_SYSTEM_PROMPT
    assert "<ops_decision_ladder>" in SYSTEM_ADMIN_SYSTEM_PROMPT
    assert "Does anything need to change at all?" in SYSTEM_ADMIN_SYSTEM_PROMPT


def test_system_admin_tool_registry_is_strictly_bash_and_clarify() -> None:
    handler = SystemAdminHandler()
    tool_names = {schema["function"]["name"] for schema in handler.tool_registry.all_schema()}
    assert tool_names == {"bash", "clarify"}


def test_command_safety_blocks_catastrophic_and_unapproved_sudo() -> None:
    assert _check_command_safety("rm -rf /", allow_sudo=True) is not None
    assert _check_command_safety("mkfs.ext4 /dev/sda1", allow_sudo=True) is not None
    assert _check_command_safety("reboot", allow_sudo=True) is not None
    assert _check_command_safety("sudo launchctl list", allow_sudo=False) is not None
    assert _check_command_safety("sudo launchctl list", allow_sudo=True) is None
    assert _check_command_safety("lsof -nP -iTCP:8000 -sTCP:LISTEN", allow_sudo=False) is None


@pytest.mark.asyncio
async def test_system_admin_runs_bash_and_returns_valid_contract() -> None:
    fake_llm = _FakeLLMClient(
        [
            TurnResult(
                text="",
                reasoning="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="bash",
                        arguments=json.dumps({"command": "echo healthy-8000", "description": "Check echo output"}),
                        index=0,
                    )
                ],
                finish_reason="tool_calls",
            ),
            TurnResult(
                text=json.dumps(
                    {
                        "summary": "Verified echo output succeeded.",
                        "commands_run": [
                            {"command": "echo healthy-8000", "exit_code": 0, "key_output": "healthy-8000"}
                        ],
                        "findings": ["Command printed healthy-8000"],
                        "changes_made": [],
                        "verification": "read-only inspection",
                        "recommendations": [],
                    }
                ),
                reasoning="",
                tool_calls=[],
                finish_reason="stop",
            ),
        ]
    )
    handler = SystemAdminHandler(llm_client=fake_llm)  # type: ignore[arg-type]
    response = await handler.execute(
        SubagentRequest(
            agent="system-admin",
            task_id="sys-1",
            payload={"task": "Check local health"},
            context={"mode": "inspect"},
        )
    )
    assert response.status == "success"
    assert validate_subagent_result("system-admin", response.result) == []
    assert response.result["commands_run"][0]["exit_code"] == 0
    assert "healthy-8000" in response.result["commands_run"][0]["key_output"]


@pytest.mark.asyncio
async def test_system_admin_blocks_sudo_and_supports_clarify() -> None:
    fake_llm = _FakeLLMClient(
        [
            TurnResult(
                text="",
                reasoning="",
                tool_calls=[
                    ToolCall(
                        id="call_sudo",
                        name="bash",
                        arguments=json.dumps(
                            {"command": "sudo systemctl restart nginx", "description": "Restart nginx"}
                        ),
                        index=0,
                    )
                ],
                finish_reason="tool_calls",
            ),
            TurnResult(
                text="",
                reasoning="",
                tool_calls=[
                    ToolCall(
                        id="call_clarify",
                        name="clarify",
                        arguments=json.dumps({"questions": ["Approve running `sudo systemctl restart nginx`?"]}),
                        index=0,
                    )
                ],
                finish_reason="tool_calls",
            ),
        ]
    )
    handler = SystemAdminHandler(llm_client=fake_llm)  # type: ignore[arg-type]
    response = await handler.execute(
        SubagentRequest(
            agent="system-admin",
            task_id="sys-2",
            payload={"task": "Restart nginx"},
            context={"mode": "apply"},
        )
    )
    assert response.status == "needs_clarification"
    assert response.clarification == ["Approve running `sudo systemctl restart nginx`?"]
    assert response.result["commands_run"][0]["exit_code"] == -1
    assert "allow_sudo" in response.result["commands_run"][0]["key_output"]
