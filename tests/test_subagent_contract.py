"""Tests for subagent JSON result contract enforcement in SubagentExecutor."""

from __future__ import annotations

import asyncio

from dendrophis.subagents.executor import (
    SUBAGENT_RESULT_CONTRACTS,
    SubagentExecutor,
    validate_subagent_result,
)
from dendrophis.subagents.messages import SubagentRequest, SubagentResponse
from dendrophis.subagents.registry import AgentDefinition


def test_validate_subagent_result_accepts_complete_planner_contract() -> None:
    valid_plan = {
        "files": [{"path": "CONTRACT.md", "purpose": "API contract", "owns": ["shapes"], "exports": []}],
        "interfaces": {"shared_shapes": [], "contracts": [], "wiring": ""},
        "steps": [{"order": 1, "agent": "code-writer", "instruction": "Write CONTRACT.md"}],
        "parallel_groups": [[1]],
        "estimated_cost": "low",
        "risks": [],
    }
    assert validate_subagent_result("planner", valid_plan) == []


def test_validate_subagent_result_rejects_missing_keys_and_non_dicts() -> None:
    violations = validate_subagent_result("planner", {"steps": []})
    assert len(violations) == 1
    assert "missing required keys" in violations[0]
    assert "files" in violations[0]
    assert "interfaces" in violations[0]
    assert "parallel_groups" in violations[0]
    assert "estimated_cost" in violations[0]
    assert "risks" in violations[0]

    non_dict_violations = validate_subagent_result("planner", "just a string")
    assert non_dict_violations == ["result must be a JSON object, got str"]


def test_validate_subagent_result_rejects_non_serializable_values() -> None:
    bad_payload = {
        "files": [],
        "interfaces": {"shared_shapes": [], "contracts": [], "wiring": ""},
        "steps": [],
        "parallel_groups": [],
        "estimated_cost": "low",
        "risks": [object()],
    }
    violations = validate_subagent_result("planner", bad_payload)
    assert len(violations) == 1
    assert "not JSON-serializable" in violations[0]


def test_executor_fails_cleanly_on_contract_violation() -> None:
    executor = SubagentExecutor(event_bus=None)
    original_definition = executor.registry.get("planner")
    assert original_definition is not None

    async def broken_planner(request: SubagentRequest) -> SubagentResponse:
        return SubagentResponse(
            agent="planner",
            task_id=request.task_id,
            status="success",
            result={"steps": []},
        )

    executor.registry._agents["planner"] = AgentDefinition(
        name=original_definition.name,
        description=original_definition.description,
        modifies_files=original_definition.modifies_files,
        spec_path=original_definition.spec_path,
        handler=broken_planner,
    )
    try:
        result = asyncio.run(executor.execute("planner", {"task": "plan it"}))
    finally:
        executor.registry._agents["planner"] = original_definition

    assert result.success is False
    assert result.error is not None
    assert "violated result contract" in result.error
    assert result.response is not None
    assert result.response.status == "failure"
    assert result.response.result["required_keys"] == list(SUBAGENT_RESULT_CONTRACTS["planner"])
    assert result.response.result["raw_result"] == {"steps": []}


def test_executor_normalizes_failure_without_error_field() -> None:
    executor = SubagentExecutor(event_bus=None)
    original_definition = executor.registry.get("planner")
    assert original_definition is not None

    async def incomplete_failure(request: SubagentRequest) -> SubagentResponse:
        return SubagentResponse(
            agent="planner",
            task_id=request.task_id,
            status="failure",
            result={"summary": "Could not decompose missing spec"},
        )

    executor.registry._agents["planner"] = AgentDefinition(
        name=original_definition.name,
        description=original_definition.description,
        modifies_files=original_definition.modifies_files,
        spec_path=original_definition.spec_path,
        handler=incomplete_failure,
    )
    try:
        result = asyncio.run(executor.execute("planner", {"task": "plan it"}))
    finally:
        executor.registry._agents["planner"] = original_definition

    assert result.success is False
    assert result.error == "Could not decompose missing spec"
    assert result.response is not None
    assert result.response.result["error"] == "Could not decompose missing spec"


def test_executor_normalizes_needs_clarification_questions() -> None:
    executor = SubagentExecutor(event_bus=None)
    original_definition = executor.registry.get("planner")
    assert original_definition is not None

    async def clarifying_planner(request: SubagentRequest) -> SubagentResponse:
        return SubagentResponse(
            agent="planner",
            task_id=request.task_id,
            status="needs_clarification",
            result={"questions": ["Should this use ES modules or script tags?"], "reason": "SPEC omits format"},
            clarification=[],
        )

    executor.registry._agents["planner"] = AgentDefinition(
        name=original_definition.name,
        description=original_definition.description,
        modifies_files=original_definition.modifies_files,
        spec_path=original_definition.spec_path,
        handler=clarifying_planner,
    )
    try:
        result = asyncio.run(executor.execute("planner", {"task": "plan it"}))
    finally:
        executor.registry._agents["planner"] = original_definition

    assert result.success is True
    assert result.response is not None
    assert result.response.status == "needs_clarification"
    assert result.response.clarification == ["Should this use ES modules or script tags?"]


def test_executor_failure_payload_is_json_serializable_on_bad_value() -> None:
    import json

    executor = SubagentExecutor(event_bus=None)
    original_definition = executor.registry.get("planner")
    assert original_definition is not None

    async def unserializable_planner(request: SubagentRequest) -> SubagentResponse:
        return SubagentResponse(
            agent="planner",
            task_id=request.task_id,
            status="success",
            result={
                "files": [],
                "interfaces": {"shared_shapes": [], "contracts": [], "wiring": ""},
                "steps": [],
                "parallel_groups": [],
                "estimated_cost": "low",
                "risks": [object()],
            },
        )

    executor.registry._agents["planner"] = AgentDefinition(
        name=original_definition.name,
        description=original_definition.description,
        modifies_files=original_definition.modifies_files,
        spec_path=original_definition.spec_path,
        handler=unserializable_planner,
    )
    try:
        result = asyncio.run(executor.execute("planner", {"task": "plan it"}))
    finally:
        executor.registry._agents["planner"] = original_definition

    assert result.success is False
    assert result.response is not None
    serialized = json.dumps(result.response.result, ensure_ascii=False)
    assert "not JSON-serializable" in serialized


def test_plan_warning_fires_once_then_bypasses_and_clears_after_planner() -> None:
    # Interactive mode (default orchestrator_mode=False) never blocks code-writer with plan warnings.
    interactive_executor = SubagentExecutor(event_bus=None)
    assert interactive_executor.orchestrator_mode is False
    assert (
        interactive_executor.check_plan_warning(
            "code-writer", {"task": "Write js/world.js"}, {"files": ["projects/ant-farm/js/world.js"]}
        )
        is None
    )

    executor = SubagentExecutor(event_bus=None, orchestrator_mode=True)
    payload = {"task": "Write js/world.js"}
    context = {"files": ["projects/ant-farm/js/world.js"]}

    first_warning = executor.check_plan_warning("code-writer", payload, context)
    assert first_warning is not None
    assert first_warning["success"] is False
    assert first_warning["status"] == "plan_recommended"
    assert "planner" in first_warning["warning"]

    # Repeating the exact same call bypasses the warning.
    assert executor.check_plan_warning("code-writer", payload, context) is None

    # A different code-writer call still gets its one-time warning until planner runs.
    other_warning = executor.check_plan_warning(
        "code-writer", {"task": "Write js/ant.js"}, {"files": ["projects/ant-farm/js/ant.js"]}
    )
    assert other_warning is not None
    assert other_warning["status"] == "plan_recommended"

    # Once planner succeeds, code-writer proceeds without warning.
    original_definition = executor.registry.get("planner")
    assert original_definition is not None

    async def valid_planner(request: SubagentRequest) -> SubagentResponse:
        return SubagentResponse(
            agent="planner",
            task_id=request.task_id,
            status="success",
            result={
                "files": [{"path": "js/ant.js", "purpose": "ant agent", "owns": [], "exports": []}],
                "interfaces": {"shared_shapes": [], "contracts": [], "wiring": ""},
                "steps": [{"order": 1, "agent": "code-writer", "instruction": "Write js/ant.js"}],
                "parallel_groups": [[1]],
                "estimated_cost": "low",
                "risks": [],
            },
        )

    executor.registry._agents["planner"] = AgentDefinition(
        name=original_definition.name,
        description=original_definition.description,
        modifies_files=original_definition.modifies_files,
        spec_path=original_definition.spec_path,
        handler=valid_planner,
    )
    try:
        plan_result = asyncio.run(executor.execute("planner", {"task": "plan ant farm"}))
    finally:
        executor.registry._agents["planner"] = original_definition

    assert plan_result.success is True
    assert (
        executor.check_plan_warning(
            "code-writer", {"task": "Write js/render.js"}, {"files": ["projects/ant-farm/js/render.js"]}
        )
        is None
    )

    executor.clear_plan()
    assert (
        executor.check_plan_warning(
            "code-writer", {"task": "Write js/render.js"}, {"files": ["projects/ant-farm/js/render.js"]}
        )
        is not None
    )


def test_scope_warning_nudges_splitting_3_plus_files_when_parallel() -> None:
    # Interactive mode skips split warnings.
    interactive_executor = SubagentExecutor(event_bus=None)
    payload = {"task": "Implement ant farm"}
    context = {"files": ["index.html", "js/world.js", "js/ant.js", "js/render.js"]}
    assert interactive_executor.check_scope_warning("code-writer", payload, context, max_concurrent=3) is None

    executor = SubagentExecutor(event_bus=None, orchestrator_mode=True)

    # No warning when running synchronously (max_concurrent=1).
    assert executor.check_scope_warning("code-writer", payload, context, max_concurrent=1) is None

    # One-time warning when parallelism is available.
    warning = executor.check_scope_warning("code-writer", payload, context, max_concurrent=3)
    assert warning is not None
    assert warning["success"] is False
    assert warning["status"] == "split_recommended"
    assert "4 files" in warning["warning"]
    assert "up to 3" in warning["warning"]

    # Repeating the exact call bypasses the warning.
    assert executor.check_scope_warning("code-writer", payload, context, max_concurrent=3) is None


def test_executor_auto_injects_planner_interfaces_into_code_writer() -> None:
    executor = SubagentExecutor(event_bus=None, orchestrator_mode=True)
    executor.last_plan = {
        "files": [
            {"path": "js/world.js", "purpose": "grid state", "owns": ["tiles"], "exports": ["createWorld()"]},
            {"path": "js/ant.js", "purpose": "ant AI", "owns": ["ants"], "exports": ["stepAnt(ant, world)"]},
        ],
        "interfaces": {
            "shared_shapes": ["Tile = {AIR: 0, SOIL: 1}"],
            "contracts": ["createWorld(width, height) -> World"],
            "wiring": "main.js loads world.js before ant.js",
        },
        "steps": [],
        "parallel_groups": [],
        "estimated_cost": "low",
        "risks": [],
    }
    enriched = executor.enrich_context_with_plan(
        "code-writer",
        {"task": "Implement world.js"},
        {"files": ["projects/ant-farm/js/world.js"]},
    )
    assert enriched["plan_interfaces"] == executor.last_plan["interfaces"]
    assert len(enriched["plan_files"]) == 1
    assert enriched["plan_files"][0]["path"] == "js/world.js"

    reviewer_enriched = executor.enrich_context_with_plan(
        "code-reviewer",
        {"task": "Review world.js"},
        {"files": ["projects/ant-farm/js/world.js"]},
    )
    assert reviewer_enriched["plan_interfaces"] == executor.last_plan["interfaces"]
    assert len(reviewer_enriched["plan_files"]) == 1


def test_code_writer_blocks_out_of_scope_writes_and_runs_syntax_gate(tmp_path, monkeypatch) -> None:
    import json
    from unittest.mock import MagicMock

    from dendrophis.events.types import ToolCall, TurnResult
    from dendrophis.subagents.handlers.code_writer import CodeWriterHandler

    monkeypatch.chdir(tmp_path)
    (tmp_path / "allowed.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "forbidden.py").write_text("KEEP = True\n", encoding="utf-8")

    turn_index = 0

    class _ScriptedWriterLLM:
        _config = MagicMock(base_url="http://127.0.0.1:9/v1")

        async def complete(self, messages, tools=None):
            nonlocal turn_index
            turn_index += 1
            if turn_index == 1:
                # Attempt out-of-scope write (must be blocked) AND broken syntax write to allowed.py.
                return TurnResult(
                    text="",
                    reasoning="",
                    tool_calls=[
                        ToolCall(
                            id="call-blocked",
                            name="write",
                            arguments=json.dumps({"file_path": "forbidden.py", "content": "HACKED = 1\n"}),
                            index=0,
                        ),
                        ToolCall(
                            id="call-bad-syntax",
                            name="write",
                            arguments=json.dumps({"file_path": "allowed.py", "content": "def broken(:\n    pass\n"}),
                            index=1,
                        ),
                    ],
                    finish_reason="tool_calls",
                )
            if turn_index == 2:
                # Confirm blocked tool error was fed back, then try to finish (triggers syntax gate!).
                assert any(
                    "Write blocked" in str(msg.get("content", "")) for msg in messages if msg.get("role") == "tool"
                )
                return TurnResult(text="Done", reasoning="", tool_calls=[], finish_reason="stop")
            if turn_index == 3:
                # Syntax gate must have fed the SyntaxError back as a user message; fix it now.
                assert any("Syntax verification failed" in str(msg.get("content", "")) for msg in messages)
                return TurnResult(
                    text="",
                    reasoning="",
                    tool_calls=[
                        ToolCall(
                            id="call-fix-syntax",
                            name="write",
                            arguments=json.dumps(
                                {"file_path": "allowed.py", "content": "def fixed():\n    return 42\n"}
                            ),
                            index=0,
                        )
                    ],
                    finish_reason="tool_calls",
                )
            return TurnResult(text="Fixed and verified.", reasoning="", tool_calls=[], finish_reason="stop")

    handler = CodeWriterHandler(llm_client=_ScriptedWriterLLM())  # type: ignore[arg-type]
    response = asyncio.run(
        handler.execute(
            SubagentRequest(
                agent="code-writer",
                task_id="cw-scope",
                payload={"task": "Update allowed.py", "files": ["allowed.py"]},
                context={"files": ["allowed.py"]},
            )
        )
    )
    assert response.status == "success"
    assert (tmp_path / "forbidden.py").read_text(encoding="utf-8") == "KEEP = True\n"
    assert "return 42" in (tmp_path / "allowed.py").read_text(encoding="utf-8")
    assert response.result["verification"]["syntax_ok"] is True
    assert response.result["verification"]["syntax_errors"] == []
    assert turn_index == 4
