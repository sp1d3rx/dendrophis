"""Ring-1 tests for optional colgrep-backed manifest narrowing in ScoutHandler."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from dendrophis.events import TextDeltaEvent
from dendrophis.subagents.handlers import scout as scout_module
from dendrophis.subagents.handlers.scout import ScoutHandler
from dendrophis.subagents.messages import SubagentRequest

pytestmark = [
        pytest.mark.subsystem_subagents,
]


class _RecordingStreamClient:
    """Minimal fake LLMClient that records messages sent to stream_chat."""

    def __init__(self, response_text: str) -> None:
        self._response_text = response_text
        self.recorded_messages: list[list[dict[str, str]]] = []

    async def stream_chat(self, messages: list[dict[str, str]]):
        self.recorded_messages.append(messages)
        yield TextDeltaEvent(delta=self._response_text)


class _FakeProcess:
    """Fake asyncio.subprocess.Process for colgrep tests."""

    def __init__(
        self,
        *,
        stdout_bytes: bytes = b"",
        stderr_bytes: bytes = b"",
        returncode: int = 0,
        hang: bool = False,
    ) -> None:
        self._stdout_bytes = stdout_bytes
        self._stderr_bytes = stderr_bytes
        self._hang = hang
        self.returncode: int | None = None if hang else returncode
        self.killed = False
        self.terminated = False
        self.waited = False
        self._done_event = asyncio.Event()
        if not hang:
            self._done_event.set()

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._hang:
            await self._done_event.wait()
        return self._stdout_bytes, self._stderr_bytes

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self._done_event.set()

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = -15
        self._done_event.set()

    async def wait(self) -> int:
        self.waited = True
        await self._done_event.wait()
        return self.returncode if self.returncode is not None else 0


def _build_large_manifest(file_count: int = 30) -> str:
    lines = ["Understanding: Sample multi-module repo.", "Tracked files:"]
    lines.extend(f"- src/mod_{file_index:02d}.py: Module {file_index} summary." for file_index in range(file_count))
    return "\n".join(lines)


def _make_query_request(manifest: str, project_root: Path, query: str = "fix parser bug") -> SubagentRequest:
    return SubagentRequest(
        agent="scout",
        task_id="query-1",
        payload={
            "query": query,
            "project_name": "sample",
            "understanding": "Sample project.",
            "manifest": manifest,
        },
        context={"path": str(project_root), "depth": "quick"},
    )


@pytest.mark.asyncio
@pytest.mark.tier1
async def test_colgrep_absent_keeps_prompt_byte_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    which_calls: list[str] = []

    def fake_which(command_name: str) -> str | None:
        which_calls.append(command_name)
        return None

    monkeypatch.setattr(scout_module.shutil, "which", fake_which)
    client = _RecordingStreamClient('{"files": [{"path": "src/mod_01.py", "reason": "Relevant."}]}')
    handler = ScoutHandler(llm_client=client)
    manifest = _build_large_manifest(30)

    await handler.execute(_make_query_request(manifest, tmp_path))
    await handler.execute(_make_query_request(manifest, tmp_path))

    assert which_calls == ["colgrep"]
    user_prompt = client.recorded_messages[0][1]["content"]
    assert "Semantic search evidence" not in user_prompt
    assert f"Project manifest:\n{manifest}" in user_prompt


@pytest.mark.asyncio
@pytest.mark.tier1
async def test_colgrep_narrows_large_manifest_and_injects_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits_payload = [
        {
            "unit": {
                "file": str(tmp_path / "src" / "mod_07.py"),
                "line": 42,
                "name": "parse_packet",
                "qualified_name": "src/mod_07.py::parse_packet",
                "signature": "def parse_packet(\n    raw_bytes: bytes,\n) -> dict:",
                "code": "def parse_packet(raw_bytes: bytes) -> dict:\n    return {}",
            },
            "score": 1.8,
            "matches": [{"line": 45, "name": "parse_packet"}],
        },
        {
            "unit": {
                "file": str(tmp_path / "src" / "mod_02.py"),
                "line": 10,
                "name": "validate_header",
                "qualified_name": "src/mod_02.py::validate_header",
                "signature": "def validate_header(header: str) -> bool:",
            },
            "score": 1.4,
            "matches": [],
        },
    ]
    recorded_commands: list[tuple[Any, ...]] = []

    async def fake_subprocess_exec(*command_args: Any, **kwargs: Any) -> _FakeProcess:
        recorded_commands.append(command_args)
        spinner_prefix = "⠁ [░░░] 0/1\r"
        return _FakeProcess(stdout_bytes=(spinner_prefix + json.dumps(hits_payload)).encode("utf-8"))

    monkeypatch.setattr(scout_module.shutil, "which", lambda _name: "/opt/homebrew/bin/colgrep")
    monkeypatch.setattr(scout_module.asyncio, "create_subprocess_exec", fake_subprocess_exec)

    client = _RecordingStreamClient('{"files": [{"path": "src/mod_07.py", "reason": "Parses packets."}]}')
    handler = ScoutHandler(llm_client=client)
    manifest = _build_large_manifest(30)

    response = await handler.execute(_make_query_request(manifest, tmp_path))
    assert response.status == "success"
    assert recorded_commands[0][:5] == ("/opt/homebrew/bin/colgrep", "--json", "-k", "20", "--")

    user_prompt = client.recorded_messages[0][1]["content"]
    evidence_pos = user_prompt.index("Semantic search evidence (colgrep, ranked):")
    manifest_pos = user_prompt.index("Project manifest:")
    assert evidence_pos < manifest_pos
    assert "src/mod_07.py:45 parse_packet — def parse_packet( raw_bytes: bytes, ) -> dict:" in user_prompt
    assert "src/mod_02.py:10 validate_header — def validate_header(header: str) -> bool:" in user_prompt

    manifest_section = user_prompt[manifest_pos:]
    assert manifest_section.index("src/mod_07.py") < manifest_section.index("src/mod_02.py")
    assert "src/mod_00.py" not in manifest_section
    assert "(2 of 30 tracked files selected via colgrep)" in manifest_section


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_colgrep_keeps_full_manifest_when_small_or_zero_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits_payload = [
        {
            "unit": {
                "file": str(tmp_path / "other" / "untracked.py"),
                "line": 5,
                "name": "helper",
                "signature": "def helper():",
            }
        }
    ]

    async def fake_subprocess_exec(*_command_args: Any, **_kwargs: Any) -> _FakeProcess:
        return _FakeProcess(stdout_bytes=json.dumps(hits_payload).encode("utf-8"))

    monkeypatch.setattr(scout_module.shutil, "which", lambda _name: "/opt/homebrew/bin/colgrep")
    monkeypatch.setattr(scout_module.asyncio, "create_subprocess_exec", fake_subprocess_exec)

    client = _RecordingStreamClient('{"files": []}')
    handler = ScoutHandler(llm_client=client)

    small_manifest = _build_large_manifest(10)
    await handler.execute(_make_query_request(small_manifest, tmp_path))
    assert f"Project manifest:\n{small_manifest}" in client.recorded_messages[0][1]["content"]
    assert "Semantic search evidence" in client.recorded_messages[0][1]["content"]

    large_manifest = _build_large_manifest(30)
    await handler.execute(_make_query_request(large_manifest, tmp_path))
    assert f"Project manifest:\n{large_manifest}" in client.recorded_messages[1][1]["content"]


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_colgrep_timeout_kills_process_falls_back_and_spawns_single_flight_init(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    search_procs: list[_FakeProcess] = []
    init_procs: list[_FakeProcess] = []

    async def fake_subprocess_exec(*command_args: Any, **_kwargs: Any) -> _FakeProcess:
        if "init" in command_args:
            proc = _FakeProcess(hang=True)
            init_procs.append(proc)
            return proc
        proc = _FakeProcess(hang=True)
        search_procs.append(proc)
        return proc

    monkeypatch.setattr(scout_module, "COLGREP_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(scout_module.shutil, "which", lambda _name: "/opt/homebrew/bin/colgrep")
    monkeypatch.setattr(scout_module.asyncio, "create_subprocess_exec", fake_subprocess_exec)

    client = _RecordingStreamClient('{"files": []}')
    handler = ScoutHandler(llm_client=client)
    manifest = _build_large_manifest(25)

    await handler.execute(_make_query_request(manifest, tmp_path))
    await asyncio.sleep(0.01)
    await handler.execute(_make_query_request(manifest, tmp_path))
    await asyncio.sleep(0.01)

    assert len(search_procs) == 2
    assert all(proc.killed and proc.waited for proc in search_procs)
    assert len(init_procs) == 1
    assert f"Project manifest:\n{manifest}" in client.recorded_messages[0][1]["content"]
    assert "Semantic search evidence" not in client.recorded_messages[0][1]["content"]

    await handler.aclose()
    assert init_procs[0].terminated or init_procs[0].killed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fake_mode",
    ["nonzero_exit", "malformed_json", "empty_list", "os_error"],
)
@pytest.mark.tier2
async def test_colgrep_failures_fall_back_silently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_mode: str
) -> None:
    async def fake_subprocess_exec(*_command_args: Any, **_kwargs: Any) -> _FakeProcess:
        if fake_mode == "os_error":
            raise OSError("exec failed")
        if fake_mode == "nonzero_exit":
            return _FakeProcess(returncode=2, stderr_bytes=b"boom")
        if fake_mode == "malformed_json":
            return _FakeProcess(stdout_bytes=b"not json at all")
        return _FakeProcess(stdout_bytes=b"[]")

    monkeypatch.setattr(scout_module.shutil, "which", lambda _name: "/opt/homebrew/bin/colgrep")
    monkeypatch.setattr(scout_module.asyncio, "create_subprocess_exec", fake_subprocess_exec)

    client = _RecordingStreamClient('{"files": []}')
    handler = ScoutHandler(llm_client=client)
    manifest = _build_large_manifest(25)

    response = await handler.execute(_make_query_request(manifest, tmp_path))
    assert response.status == "success"
    user_prompt = client.recorded_messages[0][1]["content"]
    assert "Semantic search evidence" not in user_prompt
    assert f"Project manifest:\n{manifest}" in user_prompt


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_colgrep_query_starting_with_dash_uses_double_dash_separator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_args: list[tuple[Any, ...]] = []

    async def fake_subprocess_exec(*command_args: Any, **_kwargs: Any) -> _FakeProcess:
        captured_args.append(command_args)
        return _FakeProcess(stdout_bytes=b"[]")

    monkeypatch.setattr(scout_module.shutil, "which", lambda _name: "/opt/homebrew/bin/colgrep")
    monkeypatch.setattr(scout_module.asyncio, "create_subprocess_exec", fake_subprocess_exec)

    client = _RecordingStreamClient('{"files": []}')
    handler = ScoutHandler(llm_client=client)
    await handler.execute(_make_query_request(_build_large_manifest(25), tmp_path, query="-p flag handling"))

    assert captured_args[0][-2:] == ("--", "-p flag handling")
