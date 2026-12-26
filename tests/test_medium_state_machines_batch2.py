"""Ring-2 regression tests for Medium state machines (#42, #43, #44, #48, #49)."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from dendrophis import cli as cli_module
from dendrophis.events import (
    EventBus,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    ToolCall,
    ToolConfirmationCancelledEvent,
)
from dendrophis.llm.client import TurnResult
from dendrophis.memory.embedder import OpenAIEmbedder
from dendrophis.skills.manager import SkillManager
from dendrophis.subagents.handlers.code_writer import CodeWriterHandler
from dendrophis.subagents.messages import SubagentRequest
from dendrophis.tools.builtins.interaction import AskMultipleChoiceTool

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_cli,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_memory,
    pytest.mark.subsystem_skills,
    pytest.mark.subsystem_subagents,
    pytest.mark.subsystem_tools,
]


# --- #42: CodeWriterHandler ----------------------------------------------------


@pytest.mark.asyncio
async def test_code_writer_preserves_same_turn_edits_on_clarify() -> None:
    mock_llm = MagicMock()
    turn = TurnResult(
        text="",
        reasoning="",
        tool_calls=[
            ToolCall(index=0, id="c-write", name="write", arguments="{}"),
            ToolCall(index=1, id="c-clarify", name="clarify", arguments="{}"),
        ],
        finish_reason="tool_calls",
    )
    mock_llm.complete = AsyncMock(return_value=turn)

    handler = CodeWriterHandler(llm_client=mock_llm)
    handler._execute_tool_calls = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            SimpleNamespace(
                tool_call_id="c-write",
                name="write",
                content=json.dumps({"success": True, "file": "demo.py", "created": True}),
                success=True,
            ),
            SimpleNamespace(
                tool_call_id="c-clarify",
                name="clarify",
                content=json.dumps({"questions": ["Which mode?"]}),
                success=True,
            ),
        ]
    )

    response = await handler.execute(
        SubagentRequest(agent="code-writer", task_id="t1", payload={"task": "edit"}, context={})
    )
    assert response.status == "needs_clarification"
    assert response.clarification == ["Which mode?"]
    assert len(response.result["changes"]) == 1
    assert response.result["changes"][0]["file"] == "demo.py"


@pytest.mark.asyncio
async def test_code_writer_circuit_breaker_stops_after_consecutive_errors() -> None:
    mock_llm = MagicMock()
    error_turn = TurnResult(
        text="",
        reasoning="",
        tool_calls=[ToolCall(index=0, id="c-err", name="write", arguments="{}")],
        finish_reason="tool_calls",
    )
    mock_llm.complete = AsyncMock(return_value=error_turn)

    handler = CodeWriterHandler(llm_client=mock_llm)
    handler._execute_tool_calls = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            SimpleNamespace(
                tool_call_id="c-err",
                name="write",
                content=json.dumps({"error": "permission denied"}),
                success=False,
            )
        ]
    )

    response = await handler.execute(
        SubagentRequest(agent="code-writer", task_id="t2", payload={"task": "edit"}, context={})
    )
    assert response.status == "failure"
    assert "consecutive tool errors" in response.result["error"]
    assert mock_llm.complete.await_count == 5


# --- #43: AskMultipleChoiceTool ------------------------------------------------


@pytest.mark.asyncio
async def test_ask_multiple_choice_timeout_returns_error_dict_and_ignores_duplicates() -> None:
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    cancellations: list[ToolConfirmationCancelledEvent] = []
    event_bus.subscribe(ToolConfirmationCancelledEvent, cancellations.append)

    tool = AskMultipleChoiceTool(event_bus)
    tool.USER_RESPONSE_TIMEOUT_SECONDS = 0.05

    try:
        timeout_result = await tool.execute(question="Choose", options=["a", "b"])
        await asyncio.sleep(0.02)
        assert "error" in timeout_result
        assert "Timed out" in timeout_result["error"]
        assert len(cancellations) == 1
        assert cancellations[0].reason == "timeout"

        # Duplicate cross-thread responses must not raise InvalidStateError.
        tool.USER_RESPONSE_TIMEOUT_SECONDS = 2.0

        def respond_twice(request_event: MultipleChoiceRequestEvent) -> None:
            def publish_pair() -> None:
                event_bus.publish(MultipleChoiceResponseEvent(request_id=request_event.request_id, selected_option="b"))
                event_bus.publish(MultipleChoiceResponseEvent(request_id=request_event.request_id, selected_option="a"))

            threading.Thread(target=publish_pair).start()

        event_bus.subscribe(MultipleChoiceRequestEvent, respond_twice)
        selected = await tool.execute(question="Choose", options=["a", "b"])
        assert selected in ({"selected_option": "b"}, {"selected_option": "a"})
    finally:
        event_bus.shutdown(wait=False)


# --- #44: OpenAIEmbedder -------------------------------------------------------


def test_openai_embedder_close_and_httpx_backoff() -> None:
    embedder = OpenAIEmbedder(
        model="text-embedding-3-small",
        base_url="http://127.0.0.1:9/v1",
        api_key="dummy",
    )
    fake_http = MagicMock()
    fake_http.is_closed = False
    fake_http.post.side_effect = RuntimeError("connection refused")
    embedder._http_client = fake_http

    assert embedder.embed("first") is None
    assert fake_http.post.call_count == 1

    # Immediate retry during backoff must return None without hitting HTTP again.
    assert embedder.embed("second") is None
    assert fake_http.post.call_count == 1

    # Closing is terminal and closes the underlying client.
    embedder.close()
    fake_http.close.assert_called_once()
    embedder._backoff_until = 0.0
    assert embedder.embed("after close") is None
    assert fake_http.post.call_count == 1


# --- #48: SkillManager ---------------------------------------------------------


def test_skill_manager_reload_syncs_active_and_renders_args(tmp_path: Path) -> None:
    keep_path = tmp_path / "keep.md"
    drop_path = tmp_path / "drop.md"
    keep_path.write_text("---\nname: keep\ndescription: v1\n---\n\nVersion 1 body.\n", encoding="utf-8")
    drop_path.write_text("---\nname: drop\ndescription: d\n---\n\nDrop body.\n", encoding="utf-8")

    manager = SkillManager(tmp_path)
    assert manager.is_loaded is False
    manager.load_skills()
    assert manager.is_loaded is True

    assert manager.activate("keep", args=["--strict"]) is True
    assert manager.activate("drop") is True
    instructions = manager.get_instructions()
    assert "Version 1 body." in instructions
    assert "Arguments: --strict" in instructions
    assert "Drop body." in instructions

    # Reload after editing keep and deleting drop must refresh keep and prune drop.
    keep_path.write_text("---\nname: keep\ndescription: v2\n---\n\nVersion 2 body.\n", encoding="utf-8")
    drop_path.unlink()
    manager.load_skills()

    refreshed = manager.get_instructions()
    assert "Version 2 body." in refreshed
    assert "Version 1 body." not in refreshed
    assert "Arguments: --strict" in refreshed
    assert "drop" not in manager.active_skills


# --- #49: CLI parser & teardown ------------------------------------------------


def test_cli_mutually_exclusive_flags_idempotent_log_and_finally_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parser = cli_module.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--session", "a", "--fork", "b"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--list-sessions", "--list-forks"])

    # --force without --calibrate must fail loudly.
    monkeypatch.setattr(cli_module, "_setup_exception_log", lambda: None)
    monkeypatch.setattr(sys, "argv", ["dendrophis", "--force"])
    with pytest.raises(SystemExit) as force_exit:
        cli_module.main()
    assert force_exit.value.code == 2

    # main() still calls save_session() in finally if app.run() crashes.
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "llm:\n  model: test-model\n  api_key: test\n  base_url: http://127.0.0.1:9/v1\n",
        encoding="utf-8",
    )
    saved_calls: list[bool] = []

    class _CrashingAnsiApp:
        def __init__(self, **_kwargs):
            self._session = SimpleNamespace(
                session_id="deadbeef1234",
                save_session=lambda: saved_calls.append(True) or "saved.json",
            )

        def run(self):
            raise RuntimeError("boom inside run")

    from dendrophis.ui import ansi as ansi_module

    monkeypatch.setattr(ansi_module, "AnsiApp", _CrashingAnsiApp)
    monkeypatch.setattr(sys, "argv", ["dendrophis", "--ansi", "-c", str(config_file)])
    with pytest.raises(RuntimeError, match="boom inside run"):
        cli_module.main()
    assert saved_calls == [True]


def test_setup_exception_log_does_not_duplicate_handlers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli_module.Path, "home", classmethod(lambda cls: tmp_path))
    target_log = str((tmp_path / ".config" / "dendrophis" / "exceptions.log").resolve())
    initial_handlers = list(logging.root.handlers)
    try:
        cli_module._setup_exception_log()
        cli_module._setup_exception_log()
        matching = [
            handler
            for handler in logging.root.handlers
            if isinstance(handler, logging.FileHandler) and getattr(handler, "baseFilename", None) == target_log
        ]
        assert len(matching) == 1
    finally:
        for handler in list(logging.root.handlers):
            if handler not in initial_handlers:
                logging.root.removeHandler(handler)
                handler.close()
