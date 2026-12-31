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
    assert delivered == [f"[Subagent {run_id} (researcher) finished: all good]"]


def test_registry_extracts_synthesis_from_schema_result() -> None:
    delivered: list[str] = []

    async def scenario() -> str:
        registry = BackgroundRegistry(delivered.append)

        async def schema_execute(**_kwargs) -> ExecutionResult:
            return ExecutionResult(
                success=True,
                response=SubagentResponse(
                    agent="researcher",
                    task_id="t",
                    status="success",
                    result={"query": "q", "findings": [], "synthesis": "The module does X."},
                ),
            )

        run_id = registry.spawn("researcher", "research", {}, None, schema_execute)
        await asyncio.sleep(0.05)
        return run_id

    run_id = asyncio.run(scenario())
    assert delivered == [f"[Subagent {run_id} (researcher) finished: The module does X.]"]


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
