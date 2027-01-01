"""Tests for background subagent spawning and result injection."""

from __future__ import annotations

import asyncio

from dendrophis.config.schema import DendrophisConfig, SubagentsConfig
from dendrophis.subagents import set_session_executor
from dendrophis.subagents.background import BackgroundRegistry, set_background_registry
from dendrophis.subagents.executor import ExecutionResult
from dendrophis.subagents.messages import SubagentResponse
from dendrophis.tools.builtins.subagents import InvokeSubagentTool, ListSubagentsTool


def _success_result(text: str) -> ExecutionResult:
    return ExecutionResult(
        success=True,
        response=SubagentResponse(agent="sub", task_id="t1", status="success", result={"text": text}),
    )


def test_registry_injects_result_via_handler() -> None:
    delivered: list[str] = []

    async def scenario() -> str:
        registry = BackgroundRegistry(delivered.append)

        async def fake_execute(**_kwargs) -> ExecutionResult:
            return _success_result("all good")

        run_id = registry.spawn("researcher", "look things up", {"query": "x"}, None, fake_execute)
        await asyncio.sleep(0.05)
        assert registry.list_runs()[0]["state"] == "finished"
        return run_id

    run_id = asyncio.run(scenario())
    assert delivered[0].startswith(f'[Subagent {run_id} (researcher) finished: {{"text": "all good"}}]')
    assert "COMPLETE" in delivered[0]


def test_registry_preserves_full_json_contract() -> None:
    import json

    delivered: list[str] = []
    expected_payload = {
        "query": "q",
        "findings": [],
        "synthesis": "The module does X.",
        "search_meta": {"capped": False},
    }

    async def scenario() -> str:
        registry = BackgroundRegistry(delivered.append)

        async def schema_execute(**_kwargs) -> ExecutionResult:
            return ExecutionResult(
                success=True,
                response=SubagentResponse(
                    agent="researcher",
                    task_id="t",
                    status="success",
                    result=expected_payload,
                ),
            )

        run_id = registry.spawn("researcher", "research", {}, None, schema_execute)
        await asyncio.sleep(0.05)
        return run_id

    run_id = asyncio.run(scenario())
    prefix = f"[Subagent {run_id} (researcher) finished: "
    first_line = delivered[0].splitlines()[0]
    assert first_line.startswith(prefix)
    assert first_line.endswith("]")
    parsed = json.loads(first_line[len(prefix) : -1])
    assert parsed == expected_payload


def test_registry_truncates_oversized_result_as_valid_json() -> None:
    import json

    delivered: list[str] = []

    async def scenario() -> str:
        registry = BackgroundRegistry(delivered.append)

        async def huge_execute(**_kwargs) -> ExecutionResult:
            return ExecutionResult(
                success=True,
                response=SubagentResponse(
                    agent="planner",
                    task_id="t",
                    status="success",
                    result={"steps": [{"order": 1, "instruction": "x" * 15000}], "risks": []},
                ),
            )

        run_id = registry.spawn("planner", "big plan", {}, None, huge_execute)
        await asyncio.sleep(0.05)
        return run_id

    run_id = asyncio.run(scenario())
    prefix = f"[Subagent {run_id} (planner) finished: "
    first_line = delivered[0].splitlines()[0]
    parsed = json.loads(first_line[len(prefix) : -1])
    assert parsed["truncated"] is True
    assert parsed["keys"] == ["steps", "risks"]


def test_registry_preserves_needs_clarification_envelope() -> None:
    import json

    delivered: list[str] = []

    async def scenario() -> str:
        registry = BackgroundRegistry(delivered.append)

        async def clarify_execute(**_kwargs) -> ExecutionResult:
            return ExecutionResult(
                success=True,
                response=SubagentResponse(
                    agent="code-writer",
                    task_id="t",
                    status="needs_clarification",
                    result={"changes": [], "reason": "Target file ambiguous"},
                    clarification=["Should I edit app.py or main.py?"],
                ),
            )

        run_id = registry.spawn("code-writer", "update entry point", {}, None, clarify_execute)
        await asyncio.sleep(0.05)
        return run_id

    run_id = asyncio.run(scenario())
    prefix = f"[Subagent {run_id} (code-writer) finished: "
    first_line = delivered[0].splitlines()[0]
    parsed = json.loads(first_line[len(prefix) : -1])
    assert parsed["status"] == "needs_clarification"
    assert parsed["clarification"] == ["Should I edit app.py or main.py?"]
    assert parsed["result"] == {"changes": [], "reason": "Target file ambiguous"}


def test_registry_reports_errors() -> None:
    delivered: list[str] = []

    async def scenario() -> None:
        registry = BackgroundRegistry(delivered.append)

        async def failing_execute(**_kwargs) -> ExecutionResult:
            return ExecutionResult(success=False, error="boom")

        registry.spawn("debugger", "fix it", {}, None, failing_execute)
        await asyncio.sleep(0.05)

    asyncio.run(scenario())
    assert delivered
    assert "boom" in delivered[0]


def test_registry_preserves_structured_failure_contract() -> None:
    import json

    delivered: list[str] = []

    async def scenario() -> str:
        registry = BackgroundRegistry(delivered.append)

        async def contract_fail_execute(**_kwargs) -> ExecutionResult:
            return ExecutionResult(
                success=False,
                error="Subagent 'planner' violated result contract: missing required keys: risks",
                response=SubagentResponse(
                    agent="planner",
                    task_id="t",
                    status="failure",
                    result={
                        "error": "Subagent 'planner' violated result contract: missing required keys: risks",
                        "contract_violations": ["missing required keys: risks"],
                        "required_keys": ["steps", "parallel_groups", "estimated_cost", "risks"],
                    },
                ),
            )

        run_id = registry.spawn("planner", "plan", {}, None, contract_fail_execute)
        await asyncio.sleep(0.05)
        return run_id

    run_id = asyncio.run(scenario())
    prefix = f"[Subagent {run_id} (planner) finished: "
    first_line = delivered[0].splitlines()[0]
    parsed = json.loads(first_line[len(prefix) : -1])
    assert parsed["status"] == "failure"
    assert parsed["contract_violations"] == ["missing required keys: risks"]
    assert "required_keys" in parsed


def test_registry_cancel() -> None:
    async def scenario() -> None:
        registry = BackgroundRegistry(lambda _message: None)

        async def slow_execute(**_kwargs) -> ExecutionResult:
            await asyncio.sleep(5)
            return _success_result("late")

        run_id = registry.spawn("planner", "plan", {}, None, slow_execute)
        assert registry.cancel(run_id) is True
        assert registry.cancel(run_id) is False

    asyncio.run(scenario())


def test_tool_returns_spawned_when_background_enabled() -> None:
    delivered: list[str] = []
    registry = BackgroundRegistry(delivered.append)
    set_background_registry(registry)
    set_session_executor(type("FakeExecutor", (), {"execute": staticmethod(lambda **_kw: _success_result("done"))})())
    try:
        tool = InvokeSubagentTool()
        outcome = asyncio.run(tool.execute(agent="researcher", task="find it"))
        assert outcome["status"] == "spawned"
        assert outcome["run_id"]
    finally:
        set_background_registry(None)
        set_session_executor(None)


def test_list_tool_disabled_by_default() -> None:
    config = DendrophisConfig()
    assert config.subagents.background == 0
    assert SubagentsConfig(background=3).background == 3
    outcome = asyncio.run(ListSubagentsTool().execute())
    assert outcome["success"] is False


def test_registry_enforces_concurrency_limit() -> None:
    async def scenario() -> None:
        registry = BackgroundRegistry(lambda _message: None, max_concurrent=2)

        async def slow_execute(**_kwargs) -> ExecutionResult:
            await asyncio.sleep(5)
            return _success_result("late")

        first = registry.spawn("planner", "one", {}, None, slow_execute)
        second = registry.spawn("planner", "two", {}, None, slow_execute)
        assert registry.can_spawn is False
        registry.cancel(first)
        await asyncio.sleep(0.05)
        assert registry.can_spawn is True
        third = registry.spawn("planner", "three", {}, None, slow_execute)
        assert third != first
        assert third != second

    asyncio.run(scenario())


def test_tool_rejects_when_background_concurrency_limit_reached() -> None:
    async def scenario() -> None:
        sync_called = False

        async def slow_execute(**_kwargs) -> ExecutionResult:
            await asyncio.sleep(5)
            return _success_result("late")

        async def fake_executor_execute(**_kwargs) -> ExecutionResult:
            nonlocal sync_called
            sync_called = True
            return _success_result("overflow")

        registry = BackgroundRegistry(lambda _message: None, max_concurrent=2)
        first = registry.spawn("code-writer", "one", {}, None, slow_execute)
        second = registry.spawn("code-writer", "two", {}, None, slow_execute)
        set_background_registry(registry)
        set_session_executor(type("FakeExecutor", (), {"execute": staticmethod(fake_executor_execute)})())
        try:
            outcome = await InvokeSubagentTool().execute(agent="code-writer", task="three")
            assert outcome["success"] is False
            assert outcome["status"] == "concurrency_limit"
            assert set(outcome["active_runs"]) == {first, second}
            assert sync_called is False
        finally:
            await registry.aclose()
            set_background_registry(None)
            set_session_executor(None)

    asyncio.run(scenario())


def test_invoke_subagent_description_advertises_concurrency_limit() -> None:
    tool = InvokeSubagentTool()
    set_background_registry(None)
    assert "one subagent at a time" in tool.description

    registry = BackgroundRegistry(lambda _message: None, max_concurrent=3)
    set_background_registry(registry)
    try:
        assert "up to 3 subagents at once" in tool.description
    finally:
        set_background_registry(None)


def test_background_file_ownership_lock_and_list_runs_files() -> None:
    async def scenario() -> None:
        async def slow_execute(**_kwargs) -> ExecutionResult:
            await asyncio.sleep(5)
            return _success_result("late")

        registry = BackgroundRegistry(lambda _message: None, max_concurrent=6)
        first_run = registry.spawn(
            "code-writer",
            "Write world.js",
            {"task": "Write world.js"},
            {"files": ["./projects/ant-farm/js/world.js"]},
            slow_execute,
        )
        set_background_registry(registry)
        set_session_executor(type("FakeExecutor", (), {"execute": staticmethod(slow_execute)})())
        try:
            runs = registry.list_runs()
            assert runs[0]["files"] == ["projects/ant-farm/js/world.js"]

            # Second code-writer targeting the same file is rejected with file_locked.
            conflict_outcome = await InvokeSubagentTool().execute(
                agent="code-writer",
                task="Edit world.js",
                context={"files": ["projects/ant-farm/js/world.js"]},
            )
            assert conflict_outcome["success"] is False
            assert conflict_outcome["status"] == "file_locked"
            assert conflict_outcome["conflicts"] == [{"file": "projects/ant-farm/js/world.js", "run_id": first_run}]

            # Different file proceeds cleanly even when both writers share a read-only SPEC.md.
            ok_outcome = await InvokeSubagentTool().execute(
                agent="code-writer",
                task="Write ant.js",
                context={"files": ["projects/ant-farm/SPEC.md", "projects/ant-farm/js/ant.js"]},
            )
            assert ok_outcome["success"] is True
            assert ok_outcome["status"] == "spawned"

            # A third writer sharing SPEC.md with a distinct JS file also does NOT conflict on SPEC.md.
            third_outcome = await InvokeSubagentTool().execute(
                agent="code-writer",
                task="Write colony.js",
                context={"files": ["projects/ant-farm/SPEC.md", "projects/ant-farm/js/colony.js"]},
            )
            assert third_outcome["success"] is True
            assert third_outcome["status"] == "spawned"
            # Even if orchestrator passes ONLY SPEC.md in files (naming the new JS file in task),
            # SPEC.md is never write-locked across parallel code-writers.
            spec_only_a = await InvokeSubagentTool().execute(
                agent="code-writer",
                task="Create projects/ant-farm/js/render.js",
                context={"files": ["projects/ant-farm/SPEC.md"]},
            )
            assert spec_only_a["success"] is True
            assert spec_only_a["status"] == "spawned"

            spec_only_b = await InvokeSubagentTool().execute(
                agent="code-writer",
                task="Create projects/ant-farm/js/input.js",
                context={"files": ["projects/ant-farm/SPEC.md"]},
            )
            assert spec_only_b["success"] is True
            assert spec_only_b["status"] == "spawned"

            # Explicit readonly_references (exact path or wildcard) exempts ANY file from write locks,
            # even a .js file currently locked by another writer.
            readonly_js = await InvokeSubagentTool().execute(
                agent="code-writer",
                task="Create projects/ant-farm/js/main.js referencing world.js",
                context={
                    "files": ["projects/ant-farm/js/world.js", "projects/ant-farm/js/main.js"],
                    "readonly_references": ["projects/ant-farm/js/world.js", "*.md"],
                },
            )
            assert readonly_js["success"] is True
            assert readonly_js["status"] == "spawned"
        finally:
            await registry.aclose()
            set_background_registry(None)
            set_session_executor(None)

    asyncio.run(scenario())
