"""Tests for scout-backed project context: scout-directive injection, repo scan, ask_scout tool."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

import dendrophis.memory.project as project_module
import dendrophis.session.primer as primer_module
from dendrophis.memory.project import load_primer
from dendrophis.session.primer import PrimerManager, _iter_repo_scan_files
from dendrophis.subagents import set_session_executor
from dendrophis.subagents.executor import ExecutionResult, SubagentExecutor
from dendrophis.subagents.handlers.scout import ScoutHandler
from dendrophis.subagents.messages import SubagentRequest, SubagentResponse
from dendrophis.tools.builtins.ask_scout import AskScoutTool

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_memory,
    pytest.mark.subsystem_primer,
    pytest.mark.subsystem_subagents,
    pytest.mark.subsystem_tools,
]


@pytest.fixture
def primer_dir(tmp_path, monkeypatch):
    """Redirect the primer storage directory into tmp_path."""
    monkeypatch.setattr(project_module, "_PRIMER_DIR", tmp_path / "primers")
    return project_module._PRIMER_DIR


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    """Create a fake project root with a git marker and chdir into it."""
    root = tmp_path / "project"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "alpha.py").write_text("def alpha() -> int:\n    'Alpha helper.'\n    return 1\n")
    (root / "beta.py").write_text(
        "class Beta:\n    'Beta class.'\n\n    def method(self, x: int) -> str:\n        return str(x)\n"
    )
    monkeypatch.chdir(root)
    return root


class FakeUnderstandingDetector:
    """Minimal understanding detector stub."""

    def is_established(self) -> bool:
        return False

    def get_understanding_checkpoint_turn(self) -> int:
        return 0


class FakeContext:
    """Minimal context stub capturing inserted system messages."""

    def __init__(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": "You are a coding assistant."}]

    def get_turn_count(self) -> int:
        return 3

    def insert_system_after_prompt(self, text: str) -> None:
        self.messages.insert(1, {"role": "system", "content": text})

    def remove_messages_with_prefix(self, prefix: str) -> int:
        removed_indices = [
            index
            for index, message in enumerate(self.messages)
            if isinstance(message.get("content"), str) and message["content"].startswith(prefix)
        ]
        if not removed_indices:
            return 0
        removal_set = set(removed_indices)
        self.messages = [m for index, m in enumerate(self.messages) if index not in removal_set]
        return len(removed_indices)

    def recalculate_tokens(self) -> None:
        pass


class RecordingStreamClient:
    """LLM client stub yielding a canned response and recording the messages."""

    def __init__(self, response_text: str):
        self._response_text = response_text
        self.messages: list[dict] | None = None

    async def stream_chat(self, messages, tools=None):
        from dendrophis.events import TextDeltaEvent

        self.messages = messages
        yield TextDeltaEvent(delta=self._response_text)


def make_manager(project_root: Path, **kwargs) -> tuple[PrimerManager, FakeContext]:
    context = FakeContext()
    manager = PrimerManager(context=context, understanding_detector=FakeUnderstandingDetector(), **kwargs)
    return manager, context


@pytest.fixture
def session_executor():
    """Install a mock session executor and restore the global afterwards."""
    executor = MagicMock(spec=SubagentExecutor)
    set_session_executor(executor)
    yield executor
    set_session_executor(None)


# ── Scout-first directive injection ─────────────────────────────────────────


def test_injection_places_only_the_scout_directive(primer_dir, project_root):
    manager, _ = make_manager(project_root)
    manager.save_project_primer()

    directive_manager, context = make_manager(project_root)
    result = directive_manager.inject_primer_files()

    assert result["injected"] == 1
    injected_text = context.messages[1]["content"]
    assert injected_text.startswith("[Scout directive")
    assert "ask_scout" in injected_text
    # The main agent carries no primer data: no manifest lines, no counts.
    assert "- alpha.py:" not in injected_text
    assert "tracked file(s)" not in injected_text


def test_directive_replaces_legacy_manifest_in_place(primer_dir, project_root):
    """An old manifest/pointer message is swept out when the directive lands."""
    manager, _ = make_manager(project_root)
    manager.save_project_primer()

    context = FakeContext()
    context.insert_system_after_prompt("[Primer: project manifest for old — 1 tracked file(s), 0 summarised. x]")
    directive_manager = PrimerManager(context=context, understanding_detector=FakeUnderstandingDetector())
    directive_manager.inject_primer_files()

    primer_messages = [
        m
        for m in context.messages
        if isinstance(m.get("content"), str) and m["content"].startswith(("[Primer:", "[Scout directive"))
    ]
    assert len(primer_messages) == 1
    assert primer_messages[0]["content"].startswith("[Scout directive")


def test_directive_reinjection_is_idempotent(primer_dir, project_root):
    manager, _ = make_manager(project_root)
    manager.save_project_primer()

    directive_manager, context = make_manager(project_root)
    directive_manager.inject_primer_files()
    directive_manager.inject_primer_files()

    directive_messages = [
        m for m in context.messages if isinstance(m.get("content"), str) and m["content"].startswith("[Scout directive")
    ]
    assert len(directive_messages) == 1


# ── Bounded full-repo scan ───────────────────────────────────────────────────


def test_repo_scan_captures_untouched_files(primer_dir, project_root):
    (project_root / "pkg").mkdir()
    (project_root / "pkg" / "gamma.py").write_text("def gamma() -> None:\n    pass\n")
    (project_root / "__pycache__").mkdir()
    (project_root / "__pycache__" / "noise.py").write_text("x = 1\n")
    (project_root / ".hidden").mkdir()
    (project_root / ".hidden" / "secret.py").write_text("y = 2\n")
    (project_root / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    manager, _ = make_manager(project_root)
    manager.save_project_primer()

    primer = load_primer(primer_module._project_id(project_root))
    tracked_paths = {file_entry.path for file_entry in primer.key_files}
    assert {"alpha.py", "beta.py", "pkg/gamma.py"} <= tracked_paths
    assert "__pycache__/noise.py" not in tracked_paths
    assert ".hidden/secret.py" not in tracked_paths
    assert "image.png" not in tracked_paths


def test_repo_scan_respects_file_cap(primer_dir, project_root, monkeypatch):
    for index in range(5):
        (project_root / f"mod{index}.py").write_text(f"def mod{index}() -> None:\n    pass\n")
    monkeypatch.setattr(primer_module, "_REPO_SCAN_MAX_FILES", 2)

    manager, _ = make_manager(project_root)
    manager.save_project_primer()

    primer = load_primer(primer_module._project_id(project_root))
    assert len(primer.key_files) == 2


def test_iter_repo_scan_files_skips_heavy_dirs_and_huge_files(project_root, monkeypatch):
    (project_root / "dist").mkdir()
    (project_root / "dist" / "bundle.js").write_text("console.log(1)\n")
    huge_path = project_root / "huge.py"
    huge_path.write_text("x = 1\n" * 30)
    monkeypatch.setattr(primer_module, "_REPO_SCAN_MAX_FILE_BYTES", 60)

    candidates = _iter_repo_scan_files(project_root)
    assert "alpha.py" in candidates
    assert "dist/bundle.js" not in candidates
    assert "huge.py" not in candidates


# ── ask_scout tool ───────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ask_scout_tool_returns_files_with_reasons(primer_dir, project_root, session_executor):
    manager, _ = make_manager(project_root)
    manager.save_project_primer()

    captured_payloads: list[dict] = []

    async def fake_execute(agent, payload, context=None):
        captured_payloads.append(payload)
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={"files": [{"path": "alpha.py", "reason": "Defines alpha helper."}]},
            ),
        )

    session_executor.execute.side_effect = fake_execute

    tool = AskScoutTool()
    result = await tool.execute(query="fix the alpha helper")

    assert result["success"] is True
    assert result["files"] == [{"path": "alpha.py", "reason": "Defines alpha helper."}]
    payload = captured_payloads[0]
    assert payload["query"] == "fix the alpha helper"
    assert "alpha.py" in payload["manifest"]


@pytest.mark.asyncio
async def test_ask_scout_tool_without_primer_fails(primer_dir, project_root, session_executor):
    tool = AskScoutTool()
    result = await tool.execute(query="anything")
    assert result["success"] is False
    assert "primer" in result["error"].lower()


@pytest.mark.asyncio
async def test_ask_scout_tool_without_executor_fails(primer_dir, project_root):
    tool = AskScoutTool()
    result = await tool.execute(query="anything")
    assert result["success"] is False
    assert "executor" in result["error"].lower()


# ── Scout handler query mode ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_scout_handler_query_mode_returns_files():
    client = RecordingStreamClient('{"files": [{"path": "a.py", "reason": "Core logic."}]}')
    handler = ScoutHandler(llm_client=client)
    request = SubagentRequest(
        agent="scout",
        task_id="t1",
        payload={
            "query": "fix the parser",
            "project_name": "proj",
            "understanding": "A parser project.",
            "manifest": "- a.py: Parser entry point.\n- b.py: Tests.",
        },
    )
    response = await handler.execute(request)

    assert response.status == "success"
    assert response.result["files"][0]["path"] == "a.py"
    # Query mode uses the query system prompt and embeds manifest + task.
    assert client.messages is not None
    assert "task description" in client.messages[0]["content"]
    assert "Task: fix the parser" in client.messages[1]["content"]
    assert "- a.py: Parser entry point." in client.messages[1]["content"]


@pytest.mark.asyncio
async def test_scout_handler_snapshot_mode_unchanged():
    client = RecordingStreamClient('{"understanding": "Narrative.", "files": [{"path": "a.py", "summary": "Sum."}]}')
    handler = ScoutHandler(llm_client=client)
    request = SubagentRequest(
        agent="scout",
        task_id="t1",
        payload={"project_name": "p", "files": [{"path": "a.py", "language": "python", "content": "x=1"}]},
    )
    response = await handler.execute(request)

    assert response.status == "success"
    assert response.result["understanding"] == "Narrative."
    assert "task description" not in client.messages[0]["content"]
