"""Regression tests for tools, interactive wrappers, and subagent stability fixes."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dendrophis.events import EventBus, SubagentTaskFinishedEvent, WriteApprovalEvent, WriteProposalEvent
from dendrophis.subagents.executor import SubagentExecutor
from dendrophis.subagents.handlers import (
    CodeReviewerHandler,
    DebuggerHandler,
    PlannerHandler,
    ScoutHandler,
    TestRunnerHandler,
    code_reviewer_execute,
    debugger_execute,
    planner_execute,
    scout_execute,
)
from dendrophis.subagents.messages import SubagentRequest, SubagentResponse
from dendrophis.tools.base import BaseTool
from dendrophis.tools.builtins.filesystem.bash import BashTool
from dendrophis.tools.builtins.filesystem.edit_function import EditFunctionTool
from dendrophis.tools.builtins.filesystem.glob import GlobTool
from dendrophis.tools.builtins.filesystem.utils import backup_existing_file
from dendrophis.tools.builtins.filesystem.write import WriteTool
from dendrophis.tools.executor import ToolExecutor
from dendrophis.tools.interactive.python_exec import InteractivePythonExecTool
from dendrophis.tools.interactive.write import InteractiveWriteTool
from dendrophis.tools.registry import ToolRegistry

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_subagents,
]


@pytest.mark.anyio
async def test_glob_tool_matches_dotfiles_and_dotdirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".gitignore").write_text("*.pyc\n", encoding="utf-8")
    (tmp_path / ".env.local").write_text("KEY=val\n", encoding="utf-8")
    workflows_dir = tmp_path / ".github" / "workflows"
    workflows_dir.mkdir(parents=True)
    (workflows_dir / "ci.yml").write_text("name: CI\n", encoding="utf-8")

    glob_tool = GlobTool()

    gitignore_res = await glob_tool.execute(pattern=".gitignore")
    assert ".gitignore" in gitignore_res["files"]

    dot_slash_res = await glob_tool.execute(pattern="./.gitignore")
    assert ".gitignore" in dot_slash_res["files"]

    env_res = await glob_tool.execute(pattern=".env*")
    assert ".env.local" in env_res["files"]

    github_res = await glob_tool.execute(pattern=".github/**/*.yml")
    assert ".github/workflows/ci.yml" in github_res["files"]


@pytest.mark.anyio
async def test_bash_tool_handles_non_utf8_output_without_crashing() -> None:
    bash_tool = BashTool()
    result = await bash_tool.execute(
        command="python3 -c 'import sys; sys.stdout.buffer.write(b\"ok:\\xff\\xfe\\n\")'",
        description="Emit invalid UTF-8 bytes",
    )
    assert "error" not in result
    assert result["success"] is True
    assert "ok:" in result["stdout"]
    assert "\ufffd" in result["stdout"]


@pytest.mark.anyio
async def test_edit_function_accepts_indented_method_and_rejects_empty_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    module_path = tmp_path / "sample.py"
    module_path.write_text(
        "class Worker:\n    def run(self):\n        return 1\n",
        encoding="utf-8",
    )

    edit_fn_tool = EditFunctionTool()

    empty_result = await edit_fn_tool.execute(
        file_path="sample.py",
        function_name="run",
        new_source="   \n",
    )
    assert "error" in empty_result
    assert "def run" in module_path.read_text(encoding="utf-8")

    indented_replacement = "    def run(self):\n        return 42\n"
    edit_result = await edit_fn_tool.execute(
        file_path="sample.py",
        function_name="run",
        new_source=indented_replacement,
    )
    assert edit_result.get("success") is True
    updated_text = module_path.read_text(encoding="utf-8")
    assert "return 42" in updated_text
    assert "class Worker:" in updated_text


@pytest.mark.anyio
async def test_backup_existing_file_preserves_preexisting_user_bak_and_ignores_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target_file = tmp_path / "notes.txt"
    target_file.write_text("original", encoding="utf-8")
    user_backup = tmp_path / "notes.txt.bak"
    user_backup.write_text("precious user backup", encoding="utf-8")

    subdir = tmp_path / "folder"
    subdir.mkdir()
    assert backup_existing_file(subdir) is None

    write_tool = WriteTool()
    result = await write_tool.execute(file_path="notes.txt", content="updated")
    assert result.get("success") is True
    assert target_file.read_text(encoding="utf-8") == "updated"
    assert user_backup.exists()
    assert user_backup.read_text(encoding="utf-8") == "precious user backup"


@pytest.mark.anyio
async def test_interactive_base_delegates_metadata_timeout_and_cross_thread_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())

    interactive_python = InteractivePythonExecTool(event_bus=event_bus)
    assert interactive_python.blanket_invalidates_files is True
    assert interactive_python.execution_timeout({}) == 300.0
    interactive_python.silent = True
    assert interactive_python.execution_timeout({}) is None

    interactive_write = InteractiveWriteTool(event_bus=event_bus)
    interactive_write.silent = False
    assert interactive_write.execution_timeout({}) == 300.0

    proposal_seen = threading.Event()
    captured_request_id: list[str] = []

    def _on_proposal(event: WriteProposalEvent) -> None:
        captured_request_id.append(event.request_id)
        proposal_seen.set()

    event_bus.subscribe(WriteProposalEvent, _on_proposal)

    def _approve_from_other_thread() -> None:
        assert proposal_seen.wait(timeout=3.0)
        interactive_write._handle_approval_event(WriteApprovalEvent(request_id=captured_request_id[0], approved=True))

    approver_thread = threading.Thread(target=_approve_from_other_thread)
    approver_thread.start()
    try:
        write_result = await asyncio.wait_for(
            interactive_write.execute(file_path="cross_thread.txt", content="hello"),
            timeout=5.0,
        )
    finally:
        approver_thread.join(timeout=3.0)
        event_bus.shutdown()

    assert write_result.get("success") is True
    assert (tmp_path / "cross_thread.txt").read_text(encoding="utf-8") == "hello"


@pytest.mark.anyio
async def test_tool_executor_rejects_non_object_json_arguments() -> None:
    class _EchoTool(BaseTool):
        @property
        def name(self) -> str:
            return "echo_stub"

        @property
        def description(self) -> str:
            return "Stub tool"

        @property
        def parameters(self) -> dict:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs) -> dict:
            return {"ok": True}

    registry = ToolRegistry()
    registry.add(_EchoTool())
    executor = ToolExecutor(registry)

    for bad_args in ("[1, 2, 3]", "null", "42", '"plain string"'):
        call = SimpleNamespace(id="call_bad", name="echo_stub", arguments=bad_args)
        tool_result = await executor.execute(call)
        assert tool_result.success is False
        payload = json.loads(tool_result.content)
        assert "expected a JSON object" in payload["error"]


@pytest.mark.anyio
async def test_subagent_executor_emits_finished_event_and_marks_failed_on_cancellation() -> None:
    published_events: list[object] = []

    class _RecordingBus:
        def publish(self, event: object) -> None:
            published_events.append(event)

    executor = SubagentExecutor(event_bus=_RecordingBus())
    started_event = asyncio.Event()
    original_handler = executor.registry.get("planner").handler

    async def _hanging_handler(request: SubagentRequest) -> SubagentResponse:
        started_event.set()
        await asyncio.Event().wait()
        return SubagentResponse(agent=request.agent, task_id=request.task_id, status="success", result={})

    executor.registry.register_handler("planner", _hanging_handler)
    try:
        subagent_task = asyncio.create_task(executor.execute(agent="planner", payload={"task": "cancel me"}))
        await started_event.wait()
        active_task_ids = list(executor._active_tasks.keys())
        assert len(active_task_ids) == 1
        cancelled_task_id = active_task_ids[0]

        subagent_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await subagent_task

        assert executor.get_status(cancelled_task_id) == "failed"
        assert cancelled_task_id not in executor._active_tasks
        finished_events = [event for event in published_events if isinstance(event, SubagentTaskFinishedEvent)]
        assert len(finished_events) == 1
        assert finished_events[0].task_id == cancelled_task_id
        assert finished_events[0].success is False
        assert finished_events[0].error_message == "Cancelled"
    finally:
        if original_handler is not None:
            executor.registry.register_handler("planner", original_handler)


@pytest.mark.anyio
async def test_test_runner_surfaces_bash_error_and_parses_class_parametrized_failures() -> None:
    mock_bash_tool = MagicMock()
    mock_bash_tool.execute = AsyncMock(return_value={"error": "Command timed out after 300000ms"})
    handler = TestRunnerHandler(bash_tool=mock_bash_tool, llm_client=MagicMock())

    timeout_request = SubagentRequest(
        agent="test-runner",
        task_id="task_timeout",
        payload={"command": "pytest", "target": "tests/"},
    )
    timeout_response = await handler.execute(timeout_request)
    assert timeout_response.status == "failure"
    assert "Command timed out" in timeout_response.result.get("error", "")

    sample_output = (
        "FAILED tests/sub-dir/test_mod.py::TestSuite::test_case[param-1] - AssertionError: boom\n"
        "FAILED tests/test_other.py::test_simple - ValueError: bad\n"
        "ERROR tests/test_broken.py::test_setup[x] - RuntimeError: fixture error\n"
        "2 failed, 1 error in 0.2s\n"
    )
    parsed = handler._parse_pytest_output(sample_output, returncode=1)
    failed_tests = [entry["test"] for entry in parsed["failures"]]
    assert "tests/sub-dir/test_mod.py::TestSuite::test_case[param-1]" in failed_tests
    assert "tests/test_other.py::test_simple" in failed_tests
    assert "tests/test_broken.py::test_setup[x]" in failed_tests


@pytest.mark.anyio
async def test_subagent_module_execute_functions_close_owned_handlers() -> None:
    request = SubagentRequest(agent="planner", task_id="t1", payload={"task": "plan"})
    fake_response = SubagentResponse(agent="planner", task_id="t1", status="success", result={})

    for handler_cls, execute_fn in (
        (CodeReviewerHandler, code_reviewer_execute),
        (DebuggerHandler, debugger_execute),
        (PlannerHandler, planner_execute),
        (ScoutHandler, scout_execute),
    ):
        close_mock = AsyncMock()
        with (
            patch.object(handler_cls, "execute", AsyncMock(return_value=fake_response)),
            patch.object(handler_cls, "aclose", close_mock),
        ):
            response = await execute_fn(request)
        assert response is fake_response
        close_mock.assert_awaited_once()
