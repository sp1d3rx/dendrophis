"""Tests for the scout-driven primer: background summary refresh + manifest injection."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import dendrophis.memory.project as project_module
import dendrophis.session.primer as primer_module
from dendrophis.memory.project import FileEntry, ProjectPrimer, save_primer
from dendrophis.session.primer import PrimerManager, _python_structure_evidence, _rust_structure_evidence
from dendrophis.subagents.executor import ExecutionResult, SubagentExecutor
from dendrophis.subagents.handlers.scout import ScoutHandler
from dendrophis.subagents.messages import SubagentRequest, SubagentResponse

pytestmark = [
        pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_memory,
    pytest.mark.subsystem_primer,
    pytest.mark.subsystem_subagents,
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
    """Minimal context stub capturing appended manifest text."""

    def __init__(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": "You are a coding assistant."}]
        self.appended_user: list[str] = []

    def get_turn_count(self) -> int:
        return 3

    def append_user(self, text: str, images=None) -> None:
        self.appended_user.append(text)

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


def make_manager(project_root: Path, executor=None) -> tuple[PrimerManager, FakeContext]:
    context = FakeContext()
    manager = PrimerManager(
        context=context,
        understanding_detector=FakeUnderstandingDetector(),
        subagent_executor=executor,
    )
    return manager, context


# ── Structure evidence ──────────────────────────────────────────────────────


@pytest.mark.tier2
def test_python_structure_evidence_captures_classes_and_signatures():
    source = (
        "'''Module doc.'''\n"
        "def top(a: int, *, flag: bool = False) -> str:\n"
        "    'Top doc.'\n"
        "    return ''\n"
        "class Widget(Base):\n"
        "    'Widget doc.'\n"
        "    async def run(self, x):\n"
        "        'Run doc.'\n"
        "        return x\n"
    )
    evidence = _python_structure_evidence(source)
    assert "module docstring: Module doc." in evidence
    assert "def top(a: int, *, flag: bool) -> str" in evidence
    assert "class Widget(Base)" in evidence
    assert "async def run(self, x)" in evidence
    assert "Top doc." in evidence


@pytest.mark.tier2
def test_python_structure_evidence_handles_syntax_error():
    assert _python_structure_evidence("def broken(:") == ""


@pytest.mark.tier2
def test_rust_structure_evidence_captures_items():
    source = (
        "//! Module doc.\n"
        "use std::collections::HashMap;\n"
        "pub use crate::prelude::*;\n"
        "pub mod config;\n"
        "mod helpers {\n"
        "    fn helper() -> u32 {\n"
        "        1\n"
        "    }\n"
        "}\n"
        "#[derive(Debug)]\n"
        "/// The widget doc.\n"
        "pub struct Widget<T: Clone> {\n"
        "    /// The name field.\n"
        "    pub name: String,\n"
        "    tags: Vec<T>,\n"
        "}\n"
        "struct Point(i32, i32);\n"
        "enum Color {\n"
        "    Red,\n"
        "    Rgb(u8, u8, u8),\n"
        "}\n"
        "pub trait Shape<'a> {\n"
        "    /// Area doc.\n"
        "    fn area(&self) -> f64;\n"
        "}\n"
        "impl<T: Clone> Widget<T> {\n"
        "    pub async fn new(name: String) -> Self {\n"
        "        Self { name, tags: Vec::new() }\n"
        "    }\n"
        "}\n"
        "impl Default for Color {\n"
        "    fn default() -> Self {\n"
        "        Color::Red\n"
        "    }\n"
        "}\n"
        "macro_rules! log_it {\n"
        '    ($e:expr) => { println!("{}", $e) };\n'
        "}\n"
        "fn main() {\n"
        '    println!("// not a comment");\n'
        "}\n"
    )
    evidence = _rust_structure_evidence(source)
    assert "module docstring: Module doc." in evidence
    assert "use std::collections::HashMap: L2" in evidence
    assert "use crate::prelude::*: L3" in evidence
    assert "mod config: L4" in evidence
    assert "mod helpers: L5-9" in evidence
    assert "  fn helper() -> u32: L6-8" in evidence
    assert "struct Widget<T: Clone>: L12-16 — The widget doc." in evidence
    assert "  name: String: L14 — The name field." in evidence
    assert "  tags: Vec<T>: L15" in evidence
    assert "struct Point: L17" in evidence
    assert "enum Color: L18-21" in evidence
    assert "  Red: L19" in evidence
    assert "  Rgb: L20" in evidence
    assert "trait Shape<'a>: L22-25" in evidence
    assert "  fn area(&self) -> f64: L24 — Area doc." in evidence
    assert "impl Widget<T>: L26-30" in evidence
    assert "  async fn new(name: String) -> Self: L27-29" in evidence
    assert "impl Default for Color: L31-35" in evidence
    assert "  fn default() -> Self: L32-34" in evidence
    assert "macro log_it: L36" in evidence
    assert "fn main(): L39-41" in evidence


@pytest.mark.tier2
def test_rust_structure_evidence_handles_multiline_signatures_and_comments():
    source = (
        "fn wrapped(\n"
        "    first: i32,\n"
        "    second: String,\n"
        ") -> Result<(), Error> {\n"
        "    /* block\n"
        "       comment */\n"
        "    Ok(())\n"
        "}\n"
        "use std::io::{\n"
        "    Read,\n"
        "    Write,\n"
        "};\n"
    )
    evidence = _rust_structure_evidence(source)
    assert "fn wrapped(first: i32, second: String) -> Result<(), Error>: L1-8" in evidence
    assert "use std::io::{Read, Write}: L9" in evidence


@pytest.mark.tier2
def test_rust_structure_evidence_never_raises_on_broken_input():
    assert isinstance(_rust_structure_evidence("fn broken( {{{"), str)
    assert isinstance(_rust_structure_evidence("struct"), str)
    assert isinstance(_rust_structure_evidence(""), str)


@pytest.mark.tier2
def test_structure_evidence_dispatches_by_extension():
    from dendrophis.session.primer import _structure_evidence_for_file

    rust_source = "pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
    assert "fn add(a: i32, b: i32) -> i32" in _structure_evidence_for_file("src/lib.rs", rust_source)
    assert "def top" in _structure_evidence_for_file("mod.py", "def top():\n    pass\n")
    assert _structure_evidence_for_file("notes.md", rust_source) == ""
    assert _structure_evidence_for_file("script.js", "function f() {}") == ""


@pytest.mark.tier2
def test_rust_file_gets_structure_evidence_in_primer(primer_dir, project_root):
    """A tracked .rs file carries structure evidence through save/reload."""
    from dendrophis.memory.project import load_primer

    (project_root / "lib.rs").write_text("//! Rust lib.\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n")
    manager, _ = make_manager(project_root)
    project_id = manager.save_project_primer(extra_files=["lib.rs"])
    assert project_id is not None
    reloaded = load_primer(project_id)
    rust_entry = next(entry for entry in reloaded.key_files if entry.path == "lib.rs")
    assert rust_entry.language == "rust"
    assert "module docstring: Rust lib." in rust_entry.structure
    assert "fn add(a: i32, b: i32) -> i32" in rust_entry.structure


# ── Save + background scout refresh ─────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.tier1
async def test_save_schedules_scout_refresh_and_merges_summaries(primer_dir, project_root):
    """save_project_primer fires a background scout task; results merge by path."""

    async def fake_execute(agent, payload, context=None):
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={
                    "understanding": "A two-module project.",
                    "files": [
                        {"path": "alpha.py", "summary": "Returns one."},
                        {"path": "beta.py", "summary": "Class with a method."},
                    ],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute

    manager, _ = make_manager(project_root, executor)
    # Simulate conversation references so files get tracked
    manager._context.messages = [
        {"role": "user", "content": f"[File: {project_root / 'alpha.py'}]"},
        {"role": "user", "content": f"[File: {project_root / 'beta.py'}]"},
    ]

    project_id = manager.save_project_primer()
    assert project_id is not None

    # Let the background task run
    await asyncio.sleep(0.05)

    from dendrophis.memory.project import load_primer

    primer = load_primer(project_id)
    assert primer is not None
    summaries = {entry.path: entry.summary for entry in primer.key_files}
    assert summaries == {"alpha.py": "Returns one.", "beta.py": "Class with a method."}
    assert primer.understanding == "A two-module project."


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_save_without_executor_is_safe(primer_dir, project_root):
    """No executor wired → save still succeeds, no scout task scheduled."""
    manager, _ = make_manager(project_root, executor=None)
    manager._context.messages = [{"role": "user", "content": f"[File: {project_root / 'alpha.py'}]"}]
    project_id = manager.save_project_primer()
    assert project_id is not None
    await asyncio.sleep(0)  # no tasks pending


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_is_hash_gated(primer_dir, project_root):
    """Only files without summaries or with changed hashes are re-scouted."""
    from dendrophis.memory.project import _project_id, load_primer

    root = project_root
    project_id = _project_id(root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(root), project_name=root.name)
    primer.add_file("alpha.py", (root / "alpha.py").read_text(), summary="Already summarized.")
    primer.add_file("beta.py", (root / "beta.py").read_text(), summary="")
    save_primer(primer)

    executor = MagicMock(spec=SubagentExecutor)
    captured_payloads: list[dict] = []

    async def fake_execute(agent, payload, context=None):
        captured_payloads.append(payload)
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={"understanding": "", "files": [{"path": "beta.py", "summary": "Fresh summary."}]},
            ),
        )

    executor.execute = fake_execute
    manager, _ = make_manager(root, executor)
    result = await manager.refresh_primer_summaries(project_id)

    assert result["scouted"] == 1
    assert result["skipped"] == 1
    # Only beta.py (no summary) was sent to the scout
    assert [evidence["path"] for evidence in captured_payloads[0]["files"]] == ["beta.py"]

    refreshed = load_primer(project_id)
    assert refreshed.key_files[0].summary == "Already summarized."
    assert refreshed.key_files[1].summary == "Fresh summary."


@pytest.mark.tier2
def test_resave_does_not_duplicate_key_directories(primer_dir, project_root):
    """Re-saving must not accumulate duplicate top-level directory entries."""
    from dendrophis.memory.project import _project_id, load_primer

    (project_root / "subdir").mkdir()
    manager, _ = make_manager(project_root)

    project_id = manager.save_project_primer()
    manager.save_project_primer()
    reloaded = load_primer(project_id)
    assert len(reloaded.key_directories) == len(set(reloaded.key_directories))
    assert "subdir" in reloaded.key_directories


@pytest.mark.tier2
def test_save_project_primer_tracks_extra_files(primer_dir, project_root):
    """extra_files (root-relative) are tracked even with an empty conversation."""
    from dendrophis.memory.project import _project_id, load_primer

    manager, _ = make_manager(project_root)
    project_id = manager.save_project_primer(extra_files=["alpha.py", "beta.py", "missing.py"])
    reloaded = load_primer(project_id)
    assert sorted(entry.path for entry in reloaded.key_files) == ["alpha.py", "beta.py"]


@pytest.mark.tier2
def test_file_marker_with_timestamp_prefix_is_tracked(primer_dir, project_root):
    """make_user_message prefixes '[timestamp] ' — the [File: ...] marker must still be found."""
    from dendrophis.memory.project import _project_id, load_primer

    manager, _ = make_manager(project_root)
    manager._context.messages = [
        {"role": "user", "content": f"[2026-12-09 18:17] [File: {project_root / 'alpha.py'}]"},
    ]

    project_id = manager.save_project_primer()
    reloaded = load_primer(project_id)
    # The repo scan also tracks beta.py; the marker's contract is that alpha.py
    # is captured from the [File: ...] marker itself.
    assert "alpha.py" in [entry.path for entry in reloaded.key_files]


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_resave_unchanged_files_preserves_summaries(primer_dir, project_root):
    """Re-saving unchanged files must not wipe scout summaries — hash gate stays green."""
    from dendrophis.memory.project import _project_id, load_primer

    scout_calls: list[list[str]] = []

    async def fake_execute(agent, payload, context=None):
        scouted_paths = [item["path"] for item in payload["files"]]
        scout_calls.append(scouted_paths)
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={
                    "understanding": "A two-module project.",
                    "files": [{"path": path, "summary": f"Summary of {path}"} for path in scouted_paths],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)
    manager._context.messages = [
        {"role": "user", "content": f"[File: {project_root / 'alpha.py'}]"},
        {"role": "user", "content": f"[File: {project_root / 'beta.py'}]"},
    ]

    project_id = manager.save_project_primer()
    assert project_id is not None
    await manager._scout_refresh_task
    assert scout_calls == [["alpha.py", "beta.py"]]

    # Re-save with unchanged content: summaries survive, scout is not re-invoked.
    calls_before_resave = len(scout_calls)
    manager.save_project_primer()
    await manager._scout_refresh_task
    assert len(scout_calls) == calls_before_resave, "unchanged files must not be re-scouted"

    reloaded = load_primer(project_id)
    summaries_by_path = {entry.path: entry.summary for entry in reloaded.key_files}
    assert summaries_by_path == {"alpha.py": "Summary of alpha.py", "beta.py": "Summary of beta.py"}


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_resave_changed_file_rescouts_only_that_file(primer_dir, project_root):
    """A changed file loses its summary and is re-scouted; unchanged siblings are skipped."""
    from dendrophis.memory.project import _project_id, load_primer

    scout_calls: list[list[str]] = []

    async def fake_execute(agent, payload, context=None):
        scouted_paths = [item["path"] for item in payload["files"]]
        scout_calls.append(scouted_paths)
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={
                    "understanding": "A two-module project.",
                    "files": [
                        {"path": path, "summary": f"Summary v{len(scout_calls)} of {path}"} for path in scouted_paths
                    ],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)
    manager._context.messages = [
        {"role": "user", "content": f"[File: {project_root / 'alpha.py'}]"},
        {"role": "user", "content": f"[File: {project_root / 'beta.py'}]"},
    ]

    project_id = manager.save_project_primer()
    await manager._scout_refresh_task

    # Modify alpha.py only, then re-save.
    (project_root / "alpha.py").write_text("def alpha() -> int:\n    'Alpha v2.'\n    return 2\n")
    manager.save_project_primer()
    await manager._scout_refresh_task

    assert scout_calls[-1] == ["alpha.py"]
    reloaded = load_primer(project_id)
    summaries_by_path = {entry.path: entry.summary for entry in reloaded.key_files}
    assert summaries_by_path["alpha.py"] == "Summary v2 of alpha.py"
    assert summaries_by_path["beta.py"] == "Summary v1 of beta.py"


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_handles_scout_failure(primer_dir, project_root):
    """Scout invocation failure returns an error result without corrupting the primer."""
    from dendrophis.memory.project import _project_id

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="p")
    primer.add_file("alpha.py", "x = 1", summary="")
    save_primer(primer)

    async def fake_execute(agent, payload, context=None):
        return ExecutionResult(success=False, error="LLM endpoint unreachable")

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)
    result = await manager.refresh_primer_summaries(project_id)
    assert result["error"] == "LLM endpoint unreachable"


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_chunks_large_stale_sets(primer_dir, project_root, monkeypatch):
    """Stale files are sent in bounded batches; each chunk is a separate scout call."""
    from dendrophis.memory.project import _project_id, load_primer

    monkeypatch.setattr(primer_module, "_SCOUT_CHUNK_MAX_FILES", 5)

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="p")
    for file_index in range(13):
        # Real files on disk: verify_files untracks entries that no longer
        # exist, so synthetic-only paths would be dropped before scouting.
        module_path = f"mod_{file_index:02d}.py"
        (project_root / module_path).write_text("x = 1\n")
        primer.add_file(module_path, "x = 1", summary="")
    save_primer(primer)

    scout_calls: list[list[str]] = []

    async def fake_execute(agent, payload, context=None):
        scouted_paths = [item["path"] for item in payload["files"]]
        scout_calls.append(scouted_paths)
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={
                    "understanding": "",
                    "files": [{"path": path, "summary": f"Sum of {path}"} for path in scouted_paths],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)
    result = await manager.refresh_primer_summaries(project_id)

    assert result["scouted"] == 13
    assert result["chunks"] == 3  # 5 + 5 + 3
    assert [len(call) for call in scout_calls] == [5, 5, 3]

    reloaded = load_primer(project_id)
    summaries = {entry.path: entry.summary for entry in reloaded.key_files}
    assert all(summary for summary in summaries.values())


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_publishes_progress_per_file(primer_dir, project_root):
    """ScoutProgressEvent fires after every file, advancing the UI counter live."""
    from dendrophis.events import ScoutProgressEvent
    from dendrophis.memory.project import _project_id

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="p")
    for file_index in range(3):
        module_path = f"mod_{file_index:02d}.py"
        (project_root / module_path).write_text("x = 1\n")
        primer.add_file(module_path, "x = 1", summary="")
    save_primer(primer)

    async def fake_execute(agent, payload, context=None):
        scouted_paths = [item["path"] for item in payload["files"]]
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={
                    "understanding": "",
                    "files": [{"path": path, "summary": f"Sum of {path}"} for path in scouted_paths],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)

    published: list = []

    class RecordingBus:
        def publish(self, event):
            published.append(event)

        def subscribe(self, event_type, handler):
            return MagicMock()

    manager._event_bus = RecordingBus()
    result = await manager.refresh_primer_summaries(project_id)

    assert result["scouted"] == 3
    progress_events = [event for event in published if isinstance(event, ScoutProgressEvent)]
    # One event per summarised file, counter advancing 1 -> 2 -> 3.
    assert [event.summarised_count for event in progress_events] == [1, 2, 3]
    assert all(event.file_count == 3 for event in progress_events)
    # stale_count drains as each changed file gets its summary.
    assert [event.stale_count for event in progress_events] == [2, 1, 0]


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_skipped_files_stay_stale_and_are_retried(primer_dir, project_root):
    """Files the scout silently omits keep their old hash/summary and get retried."""
    from dendrophis.memory.project import _project_id, load_primer

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="p")
    primer.add_file("alpha.py", "x = 1", summary="Old summary.")
    save_primer(primer)
    # Change alpha.py on disk so it becomes stale.
    (project_root / "alpha.py").write_text("x = 2\n")

    call_count = 0

    async def fake_execute(agent, payload, context=None):
        nonlocal call_count
        call_count += 1
        scouted_paths = [item["path"] for item in payload["files"]]
        if call_count == 1:
            # Scout omits alpha.py entirely this cycle.
            return ExecutionResult(
                success=True,
                response=SubagentResponse(agent="scout", task_id="t1", status="success", result={"files": []}),
            )
        # Second cycle: summarize it properly.
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={"files": [{"path": path, "summary": "New summary."} for path in scouted_paths]},
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)

    first = await manager.refresh_primer_summaries(project_id)
    assert first["scouted"] == 0
    assert "error" in first

    stale_after_first = load_primer(project_id)
    assert stale_after_first is not None
    assert stale_after_first.verify_files(project_root) == ["alpha.py"], "un-summarized changed file must stay stale"

    second = await manager.refresh_primer_summaries(project_id)
    assert second["scouted"] == 1

    final = load_primer(project_id)
    assert final is not None
    assert final.key_files[0].summary == "New summary."


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_chunk_failure_keeps_other_chunk_progress(primer_dir, project_root, monkeypatch):
    """A failed chunk does not discard summaries produced by other chunks."""
    from dendrophis.memory.project import _project_id, load_primer

    monkeypatch.setattr(primer_module, "_SCOUT_CHUNK_MAX_FILES", 2)

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="p")
    for file_index in range(4):
        # Real files on disk: verify_files untracks entries that no longer
        # exist, so synthetic-only paths would be dropped before scouting.
        module_path = f"mod_{file_index:02d}.py"
        (project_root / module_path).write_text("x = 1\n")
        primer.add_file(module_path, "x = 1", summary="")
    save_primer(primer)

    call_index = 0

    async def fake_execute(agent, payload, context=None):
        nonlocal call_index
        call_index += 1
        scouted_paths = [item["path"] for item in payload["files"]]
        if call_index == 2:
            return ExecutionResult(success=False, error="transient failure")
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={
                    "understanding": "",
                    "files": [{"path": path, "summary": f"Sum of {path}"} for path in scouted_paths],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)
    result = await manager.refresh_primer_summaries(project_id)

    assert result["chunks"] == 2
    assert result["scouted"] == 2  # chunk 1 survived the chunk 2 failure
    assert result["error"] == "transient failure"

    reloaded = load_primer(project_id)
    assert reloaded is not None
    summaries = {entry.path: entry.summary for entry in reloaded.key_files}
    assert summaries["mod_00.py"] == "Sum of mod_00.py"
    assert summaries["mod_01.py"] == "Sum of mod_01.py"
    assert summaries["mod_02.py"] == ""  # failed chunk not persisted


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_cancel_scout_refresh(primer_dir, project_root):
    """cancel_scout_refresh cancels an in-flight task and is safe when idle."""
    manager, _ = make_manager(project_root, executor=None)
    await manager.cancel_scout_refresh()  # no task → no-op

    async def slow_task():
        await asyncio.sleep(10)

    manager._scout_refresh_task = asyncio.create_task(slow_task())
    await manager.cancel_scout_refresh()
    assert manager._scout_refresh_task is None


# ── Scout-directive injection ───────────────────────────────────────────────


@pytest.mark.tier1
def test_inject_primer_files_emits_directive_not_manifest(primer_dir, project_root):
    from dendrophis.memory.project import _project_id

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="proj")
    primer.add_file("alpha.py", "content", summary="Alpha summary.")
    primer.add_file("beta.py", "content", summary="")
    save_primer(primer)

    manager, context = make_manager(project_root)
    result = manager.inject_primer_files()

    assert result["injected"] == 1
    assert result["total"] == 2
    # The directive lands in the stable system prefix, right after the system prompt
    assert context.messages[1]["role"] == "system"
    injected = context.messages[1]["content"]
    assert injected.startswith("[Scout directive")
    assert "ask_scout" in injected
    # No primer data in the main agent's context: no summaries, no structure
    # evidence, no file contents.
    assert "Alpha summary." not in injected
    assert "(no summary yet)" not in injected
    assert "- alpha.py:" not in injected
    assert "return 1" not in injected
    assert "class Beta" not in injected
    # Stale structure evidence is still refreshed locally for the scout.
    assert result["structure_refreshed"] == 2


@pytest.mark.tier2
def test_inject_primer_files_replaces_existing_manifest(primer_dir, project_root):
    """Re-injection (e.g. after /clear) replaces the directive instead of stacking."""
    from dendrophis.memory.project import _project_id

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="proj")
    primer.add_file("alpha.py", "content", summary="Alpha summary.")
    save_primer(primer)

    manager, context = make_manager(project_root)
    manager.inject_primer_files()
    # Simulate a stale legacy manifest and a stale directive already in context
    context.messages.insert(1, {"role": "system", "content": "[Primer: project manifest for proj — old]"})
    context.messages.insert(2, {"role": "system", "content": "[Scout directive: stale copy]"})
    result = manager.inject_primer_files()

    assert result["injected"] == 1
    primer_messages = [
        message
        for message in context.messages
        if isinstance(message.get("content"), str) and message["content"].startswith(("[Primer:", "[Scout directive"))
    ]
    assert len(primer_messages) == 1
    assert primer_messages[0]["role"] == "system"
    assert primer_messages[0]["content"].startswith("[Scout directive")


@pytest.mark.tier2
def test_manifest_text_budget_omits_overflow(primer_dir, project_root, monkeypatch):
    """Large primers stay within the manifest budget; overflow is path-only.

    The manifest text is no longer injected into the agent's context, but it
    still backs the primer's token estimate, so its budget behavior is pinned
    here directly.
    """
    from dendrophis.memory.project import _project_id
    from dendrophis.session.primer import _MANIFEST_BUDGET_CHARS

    monkeypatch.setattr(primer_module, "_MANIFEST_BUDGET_CHARS", 500)

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="proj")
    for file_index in range(20):
        primer.add_file(f"mod_{file_index:02d}.py", "content", summary=f"Summary {file_index}. " + "x" * 80)
    save_primer(primer)

    manager, _ = make_manager(project_root)
    manifest_text, omitted_count = manager._build_manifest_text(primer)

    assert omitted_count > 0
    assert "omitted to keep the manifest" in manifest_text
    # Every file is still listed by path; only detail is dropped
    for file_index in range(20):
        assert f"mod_{file_index:02d}.py" in manifest_text
    manifest_body = manifest_text.split("Tracked files:")[-1]
    assert len(manifest_body) < _MANIFEST_BUDGET_CHARS + 2000  # generous slack for path lines + note


# ── Summary size cap + stored-primer token budget ──────────────────────────


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_truncates_oversized_summaries_to_cap(primer_dir, project_root):
    """A verbose scout summary is stored capped at _SUMMARY_CAP, not verbatim."""
    from dendrophis.memory.project import _project_id, load_primer
    from dendrophis.session.primer import _SUMMARY_CAP

    root = project_root
    project_id = _project_id(root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(root), project_name=root.name)
    primer.add_file("alpha.py", (root / "alpha.py").read_text(), summary="")
    save_primer(primer)

    verbose_summary = "Purpose. " + ("detail " * 600)  # far beyond the cap
    executor = MagicMock(spec=SubagentExecutor)

    async def fake_execute(agent, payload, context=None):
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={"understanding": "", "files": [{"path": "alpha.py", "summary": verbose_summary}]},
            ),
        )

    executor.execute = fake_execute
    manager, _ = make_manager(root, executor)
    result = await manager.refresh_primer_summaries(project_id)

    assert result["scouted"] == 1
    refreshed = load_primer(project_id)
    stored_summary = refreshed.key_files[0].summary
    assert len(stored_summary) == _SUMMARY_CAP
    assert verbose_summary.startswith(stored_summary)


@pytest.mark.tier1
def test_enforce_primer_token_budget_shrinks_oversized_primer(primer_dir, project_root):
    """Oversized summaries are proportionally trimmed; superseded structure goes first."""
    from dendrophis.session.primer import (
        _PRIMER_TOKEN_BUDGET,
        _SUMMARY_FLOOR_CHARS,
        _enforce_primer_token_budget,
        _primer_stored_token_count,
    )

    primer = ProjectPrimer(project_id="proj", project_root=str(project_root), project_name="proj")
    primer.understanding = "A large project narrative. " * 4
    summary_text = ("Defines a handler and registers it with the router. " * 40)[:1200]
    for file_index in range(100):
        primer.add_file(
            f"mod_{file_index:03d}.py",
            "x = 1",
            summary=summary_text,
            structure=f"def func_{file_index:03d}(): L1-10 — " + ("detail " * 60),
        )

    assert _primer_stored_token_count(primer) > _PRIMER_TOKEN_BUDGET
    stats = _enforce_primer_token_budget(primer)

    assert _primer_stored_token_count(primer) < _PRIMER_TOKEN_BUDGET
    assert stats["trimmed"] > 0
    assert len(primer.key_files) == 100  # every file keeps its place in the index
    for file_entry in primer.key_files:
        assert file_entry.structure == ""  # summary supersedes structure evidence
        assert len(file_entry.summary) >= _SUMMARY_FLOOR_CHARS


@pytest.mark.tier2
def test_enforce_primer_token_budget_drops_least_informative_entries(primer_dir, project_root):
    """When even floor-sized summaries overflow, empty entries are dropped first."""
    from dendrophis.session.primer import (
        _PRIMER_TOKEN_BUDGET,
        _enforce_primer_token_budget,
        _primer_stored_token_count,
    )

    primer = ProjectPrimer(project_id="proj", project_root=str(project_root), project_name="proj")
    floor_summary = ("word " * 30).strip()  # ~145 chars, at the shrink floor
    for file_index in range(800):
        primer.add_file(f"mod_{file_index:04d}.py", "x = 1", summary=floor_summary)
    for file_index in range(10):
        primer.add_file(f"empty_{file_index:02d}.py", "x = 1", summary="")

    assert _primer_stored_token_count(primer) > _PRIMER_TOKEN_BUDGET
    stats = _enforce_primer_token_budget(primer)

    assert _primer_stored_token_count(primer) < _PRIMER_TOKEN_BUDGET
    remaining_paths = {file_entry.path for file_entry in primer.key_files}
    for file_index in range(10):
        assert f"empty_{file_index:02d}.py" not in remaining_paths  # empties dropped first
    assert stats["dropped"] >= 10
    assert all(file_entry.summary for file_entry in primer.key_files)


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_persists_primer_within_token_budget(primer_dir, project_root):
    """Scout refresh of a large stale set persists a primer under the token budget."""
    from dendrophis.memory.project import _project_id, load_primer
    from dendrophis.session.primer import _PRIMER_TOKEN_BUDGET, _primer_stored_token_count

    root = project_root
    file_count = 80
    for file_index in range(file_count):
        (root / f"mod_{file_index:03d}.py").write_text("x = 1\n")

    project_id = _project_id(root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(root), project_name=root.name)
    for file_index in range(file_count):
        primer.add_file(f"mod_{file_index:03d}.py", "x = 1\n")
    save_primer(primer)

    long_summary = ("Handles request parsing and dispatch. " * 30)[:1200]
    executor = MagicMock(spec=SubagentExecutor)

    async def fake_execute(agent, payload, context=None):
        files = [{"path": evidence["path"], "summary": long_summary} for evidence in payload.get("files", [])]
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={"understanding": "A modular project.", "files": files},
            ),
        )

    executor.execute = fake_execute
    manager, _ = make_manager(root, executor)
    result = await manager.refresh_primer_summaries(project_id)

    assert result["scouted"] == file_count
    refreshed = load_primer(project_id)
    assert _primer_stored_token_count(refreshed) < _PRIMER_TOKEN_BUDGET
    assert len(refreshed.key_files) == file_count  # proportional shrink keeps every file


@pytest.mark.tier2
def test_inject_primer_files_no_primer(primer_dir, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    manager, context = make_manager(tmp_path)
    result = manager.inject_primer_files()
    assert result == {
        "injected": 0,
        "total": 0,
        "injected_files": [],
        "structure_refreshed": 0,
        "omitted_files": 0,
    }
    assert len(context.messages) == 1  # only the system prompt


# ── Scout handler ───────────────────────────────────────────────────────────


class FakeStreamClient:
    """LLM client stub yielding a canned JSON response."""

    def __init__(self, response_text: str):
        self._response_text = response_text

    async def stream_chat(self, messages, tools=None):
        from dendrophis.events import TextDeltaEvent

        yield TextDeltaEvent(delta=self._response_text)


@pytest.mark.asyncio
@pytest.mark.tier1
async def test_scout_handler_parses_json_result():
    handler = ScoutHandler(
        llm_client=FakeStreamClient('{"understanding": "Narrative.", "files": [{"path": "a.py", "summary": "Sum."}]}')
    )
    request = SubagentRequest(
        agent="scout",
        task_id="t1",
        payload={"project_name": "p", "files": [{"path": "a.py", "language": "python", "content": "x=1"}]},
    )
    response = await handler.execute(request)
    assert response.status == "success"
    assert response.result["understanding"] == "Narrative."
    assert response.result["files"][0]["summary"] == "Sum."


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_scout_handler_rejects_missing_files():
    handler = ScoutHandler(llm_client=FakeStreamClient("{}"))
    request = SubagentRequest(agent="scout", task_id="t1", payload={"files": []})
    response = await handler.execute(request)
    assert response.status == "failure"
    assert "No files" in response.result["error"]


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_scout_handler_invalid_json_is_failure():
    handler = ScoutHandler(llm_client=FakeStreamClient("not json at all"))
    request = SubagentRequest(
        agent="scout",
        task_id="t1",
        payload={"files": [{"path": "a.py", "content": "x=1"}]},
    )
    response = await handler.execute(request)
    assert response.status == "failure"
    assert "JSON" in response.result["error"]


@pytest.mark.tier2
def test_scout_registered_in_registry():
    from dendrophis.subagents.registry import get_registry

    registry = get_registry()
    definition = registry.get("scout")
    assert definition is not None
    assert definition.name == "scout"
    assert definition.modifies_files is False


@pytest.mark.tier2
def test_system_prompt_has_no_primer_tool_instruction():
    """Primer saving is code-enforced; no save_primer tool instruction in the system prompt."""
    from dendrophis.config.schema import DendrophisConfig
    from dendrophis.context.manager import ContextManager

    config = DendrophisConfig()
    config.system_prompt = "Custom persona prompt."
    context = ContextManager(config)
    system_content = context.messages[0]["content"]
    assert system_content == "Custom persona prompt."
    assert "save_primer" not in system_content


@pytest.mark.tier2
def test_temp_files_never_enter_primer(primer_dir, project_root):
    """Temp-named files are excluded at track/save time and never linger.

    Supersedes the old delete-then-verify-untrack regression: exclusion is
    now enforced earlier (track/save + load prune), so a tmp_* file can no
    longer be tracked at all, deleted or not.
    """
    from dendrophis.memory.project import load_primer

    temp_file = project_root / "tmp_repro.py"
    temp_file.write_text("x = 1\n")
    manager, _ = make_manager(project_root)
    project_id = manager.save_project_primer(extra_files=["alpha.py", "tmp_repro.py"])

    reloaded = load_primer(project_id)
    tracked = [entry.path for entry in reloaded.key_files]
    assert "tmp_repro.py" not in tracked
    assert "alpha.py" in tracked

    # Deleted temp file: still absent, and verify is a no-op for it.
    temp_file.unlink()
    changed_paths = reloaded.verify_files(project_root)
    assert "tmp_repro.py" not in changed_paths
    tracked = [entry.path for entry in reloaded.key_files]
    assert "tmp_repro.py" not in tracked
    assert "alpha.py" in tracked


@pytest.mark.tier2
def test_is_excluded_from_primer_patterns():
    """Exclusion matches temp names, editor/OS noise, and cache directories."""
    from dendrophis.memory.project import is_excluded_from_primer

    assert is_excluded_from_primer("tmp_repro.py")
    assert is_excluded_from_primer("temp_notes.md")
    assert is_excluded_from_primer("scratch/session.txt~")
    assert is_excluded_from_primer("notes.swp")
    assert is_excluded_from_primer(".DS_Store")
    assert is_excluded_from_primer("dendrophis/__pycache__/client.cpython-313.pyc")
    assert is_excluded_from_primer("node_modules/pkg/index.js")
    assert is_excluded_from_primer("12-12-panels-review-findings.md")

    # Real source files are never excluded (built-in list carries no test patterns;
    # those come from caching.primer_exclude_patterns, tested below).
    assert not is_excluded_from_primer("dendrophis/session/primer.py")
    assert not is_excluded_from_primer("tests/test_primer_scout.py")
    assert not is_excluded_from_primer("tmp.py.bak")  # pattern is name-prefix on basename; .bak suffix stays real


@pytest.mark.tier2
def test_is_excluded_from_primer_extra_patterns():
    """Config-driven fnmatch filters layer on top of the built-in noise list."""
    from dendrophis.config.schema import DEFAULT_PRIMER_EXCLUDE_PATTERNS
    from dendrophis.memory.project import is_excluded_from_primer

    defaults = DEFAULT_PRIMER_EXCLUDE_PATTERNS

    # Test subtrees and test files are excluded with the default config list.
    assert is_excluded_from_primer("tests/test_memory.py", defaults)
    assert is_excluded_from_primer("src/tests/helpers.py", defaults)
    assert is_excluded_from_primer("conftest.py", defaults)
    assert is_excluded_from_primer("pkg/conftest.py", defaults)
    # test_*.py matches by basename at any depth.
    assert is_excluded_from_primer("dendrophis/test_helpers.py", defaults)

    # Real source and lookalike names are not caught.
    assert not is_excluded_from_primer("dendrophis/session/primer.py", defaults)

    # A leading "*/" matches at any depth INCLUDING the project root: plain
    # fnmatch would miss a root-level ".fingerprint/x" (no leading segment).
    assert is_excluded_from_primer(".fingerprint/abc123.json", ["*/.fingerprint/*"])
    assert is_excluded_from_primer("pkg/.fingerprint/abc123.json", ["*/.fingerprint/*"])
    assert is_excluded_from_primer("a/b/.fingerprint/x", ["*/.fingerprint/*"])
    # The pattern still requires the ".fingerprint" segment: unrelated paths pass.
    assert not is_excluded_from_primer(".fingerprints/abc.json", ["*/.fingerprint/*"])
    assert not is_excluded_from_primer("dendrophis/session/primer.py", ["*/.fingerprint/*"])
    assert not is_excluded_from_primer("tests_utils/helper.py", defaults)
    assert not is_excluded_from_primer("dendrophis/testing.py", defaults)

    # Without extra patterns the built-in behavior is unchanged.
    assert not is_excluded_from_primer("tests/test_memory.py")


@pytest.mark.tier2
def test_load_primer_prunes_with_extra_exclude_patterns(tmp_path, monkeypatch):
    """Configured exclusion patterns prune test entries from primers on load."""
    import dendrophis.memory.project as project_module

    primer_dir = tmp_path / "primers"
    primer_dir.mkdir()
    monkeypatch.setattr(project_module, "_PRIMER_DIR", primer_dir)

    project_root = tmp_path / "proj"
    project_root.mkdir()
    (project_root / "alpha.py").write_text("x = 1\n")
    (project_root / "tests").mkdir()
    (project_root / "tests" / "test_alpha.py").write_text("def test_alpha(): pass\n")

    primer = project_module.ProjectPrimer(
        project_id="proj-extra",
        project_root=str(project_root),
        project_name="proj",
        key_files=[
            project_module.FileEntry(path="alpha.py", content_hash="h1", language="python", summary="alpha"),
            project_module.FileEntry(path="tests/test_alpha.py", content_hash="h2", language="python", summary="test"),
        ],
    )
    project_module.save_primer(primer)

    # Without the config patterns nothing is pruned.
    unfiltered = project_module.load_primer("proj-extra")
    assert sorted(entry.path for entry in unfiltered.key_files) == ["alpha.py", "tests/test_alpha.py"]

    # With the default config patterns the test entry is pruned and persisted away.
    from dendrophis.config.schema import DEFAULT_PRIMER_EXCLUDE_PATTERNS

    reloaded = project_module.load_primer("proj-extra", DEFAULT_PRIMER_EXCLUDE_PATTERNS)
    assert [entry.path for entry in reloaded.key_files] == ["alpha.py"]
    raw_data = json.loads((primer_dir / "proj-extra.primer.json").read_text())
    assert [entry["path"] for entry in raw_data["key_files"]] == ["alpha.py"]


@pytest.mark.tier2
def test_load_primer_prunes_excluded_entries(tmp_path, monkeypatch):
    """A primer on disk containing excluded entries is cleaned on load."""

    import dendrophis.memory.project as project_module

    primer_dir = tmp_path / "primers"
    primer_dir.mkdir()
    monkeypatch.setattr(project_module, "_PRIMER_DIR", primer_dir)

    project_root = tmp_path / "proj"
    project_root.mkdir()
    (project_root / "alpha.py").write_text("x = 1\n")
    (project_root / "tmp_junk.py").write_text("y = 2\n")

    primer = project_module.ProjectPrimer(
        project_id="proj-test",
        project_root=str(project_root),
        project_name="proj",
        key_files=[
            project_module.FileEntry(path="alpha.py", content_hash="h1", language="python", summary="alpha"),
            project_module.FileEntry(path="tmp_junk.py", content_hash="h2", language="python", summary="junk"),
        ],
    )
    project_module.save_primer(primer)

    reloaded = project_module.load_primer("proj-test")
    assert [entry.path for entry in reloaded.key_files] == ["alpha.py"]

    # Prune persisted: raw JSON no longer lists the junk file.
    raw_data = json.loads((primer_dir / "proj-test.primer.json").read_text())
    assert [entry["path"] for entry in raw_data["key_files"]] == ["alpha.py"]


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_load_primer_reschedules_refresh_for_unsummarised_files(primer_dir, project_root):
    """Loading a primer with un-summarised files re-schedules the background refresh.

    The refresh is only scheduled on save, so a session that exits before it
    completes would otherwise leave the files un-summarised forever: later
    loads see a non-empty primer and never re-trigger the scout.
    """
    from dendrophis.memory.project import _project_id, load_primer

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="project")
    primer.add_file("alpha.py", "def alpha() -> int:\n    'Alpha helper.'\n    return 1\n", summary="")
    save_primer(primer)

    scout_calls: list[list[str]] = []

    async def fake_execute(agent, payload, context=None):
        scouted_paths = [item["path"] for item in payload["files"]]
        scout_calls.append(scouted_paths)
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="t1",
                status="success",
                result={
                    "understanding": "",
                    "files": [{"path": path, "summary": f"Summary of {path}"} for path in scouted_paths],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _ = make_manager(project_root, executor)

    manager.load_project_primer()
    assert manager._scout_refresh_task is not None, "load must re-schedule the scout refresh"
    await manager._scout_refresh_task
    assert scout_calls == [["alpha.py"]]

    reloaded = load_primer(project_id)
    assert reloaded.key_files[0].summary == "Summary of alpha.py"


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_load_primer_does_not_reschedule_when_all_summarised(primer_dir, project_root):
    """A fully summarised, unchanged primer loads without scheduling a refresh."""
    from dendrophis.memory.project import _project_id

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="project")
    primer.add_file("alpha.py", "def alpha() -> int:\n    'Alpha helper.'\n    return 1\n", summary="Alpha helper.")
    save_primer(primer)

    executor = MagicMock(spec=SubagentExecutor)
    manager, _ = make_manager(project_root, executor)

    manager.load_project_primer()
    assert manager._scout_refresh_task is None, "no refresh needed when every file is summarised"


@pytest.mark.tier2
def test_unreadable_present_file_stays_stale_not_untracked(tmp_path):
    """A tracked file that exists but cannot be read must stay stale.

    Only genuinely missing files are untracked; a transient read error (e.g.
    permissions) must not silently drop real tracked files from the primer.
    """
    from dendrophis.memory.project import ProjectPrimer

    tracked_file = tmp_path / "real.py"
    tracked_file.write_text("print('hi')\n")
    primer = ProjectPrimer(
        project_id="p1",
        project_root=str(tmp_path),
        project_name="tmp",
        created_at="2026-12-12T00:00:00",
        updated_at="2026-12-12T00:00:00",
    )
    primer.add_file("real.py", "print('hi')\n")

    changed_paths = primer.verify_files(tmp_path)
    assert changed_paths == []
    assert [entry.path for entry in primer.key_files] == ["real.py"]

    # Simulate an unreadable-but-present file by pointing the hash at a
    # directory (read_text raises IsADirectoryError -> hash None, exists True).
    directory_path = tmp_path / "a_directory"
    directory_path.mkdir()
    primer.add_file("a_directory", "ignored")
    changed_paths = primer.verify_files(tmp_path)
    assert "a_directory" in changed_paths
    assert any(entry.path == "a_directory" for entry in primer.key_files)


@pytest.mark.tier2
def test_build_manifest_budget_counts_unsummarized_structure_entries(primer_dir, project_root, monkeypatch):
    """Unsummarized entries with structure blocks must decrement _MANIFEST_BUDGET_CHARS."""
    from dendrophis.memory.project import _project_id

    monkeypatch.setattr(primer_module, "_MANIFEST_BUDGET_CHARS", 250)

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="proj")
    for file_index in range(10):
        primer.add_file(
            f"mod_{file_index:02d}.py",
            "content",
            summary="",
            structure=f"def func_{file_index:02d}(): L1-10 — " + ("detail " * 15),
        )

    manager, _context = make_manager(project_root)
    manifest_text, omitted_count = manager._build_manifest_text(primer)

    assert omitted_count > 0
    assert "omitted to keep the manifest" in manifest_text


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_refresh_chunk_failure_keeps_changed_summarized_files_stale(primer_dir, project_root, monkeypatch):
    """When chunk 1 succeeds and chunk 2 fails on previously summarized changed files,
    chunk 2's files must retain their old hashes on disk so they get re-scouted."""
    from dendrophis.memory.project import _project_id, load_primer

    monkeypatch.setattr(primer_module, "_SCOUT_CHUNK_MAX_FILES", 2)

    project_id = _project_id(project_root)
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="proj")
    for file_index in range(4):
        module_path = f"mod_{file_index:02d}.py"
        (project_root / module_path).write_text("version = 1\n")
        primer.add_file(module_path, "version = 1\n", summary=f"Old summary {file_index}")
    save_primer(primer)

    # Modify all 4 files on disk so every entry becomes stale with an existing summary.
    for file_index in range(4):
        (project_root / f"mod_{file_index:02d}.py").write_text("version = 2\n")

    call_index = 0

    async def fake_execute(agent, payload, context=None):
        nonlocal call_index
        call_index += 1
        scouted_paths = [item["path"] for item in payload["files"]]
        if call_index == 2:
            return ExecutionResult(success=False, error="transient chunk 2 failure")
        return ExecutionResult(
            success=True,
            response=SubagentResponse(
                agent="scout",
                task_id="task-1",
                status="success",
                result={
                    "understanding": "",
                    "files": [{"path": path, "summary": f"New summary for {path}"} for path in scouted_paths],
                },
            ),
        )

    executor = MagicMock(spec=SubagentExecutor)
    executor.execute = fake_execute
    manager, _context = make_manager(project_root, executor)

    first_result = await manager.refresh_primer_summaries(project_id)
    assert first_result["scouted"] == 2
    assert first_result["error"] == "transient chunk 2 failure"

    # Reload from disk: chunk 2's files must STILL be detected as stale!
    after_first = load_primer(project_id)
    assert after_first is not None
    still_stale = after_first.verify_files(project_root)
    assert sorted(still_stale) == ["mod_02.py", "mod_03.py"]


@pytest.mark.tier2
def test_save_project_primer_extra_files_rejects_traversal_and_normalizes(primer_dir, project_root):
    """extra_files must reject paths escaping the project root and normalize './' prefixes."""
    from dendrophis.memory.project import load_primer

    outside_file = project_root.parent / "outside_secret.py"
    outside_file.write_text("secret = True\n")

    manager, _context = make_manager(project_root)
    project_id = manager.save_project_primer(extra_files=["../outside_secret.py", "./alpha.py", "alpha.py"])
    assert project_id is not None

    reloaded = load_primer(project_id)
    assert reloaded is not None
    tracked_paths = [entry.path for entry in reloaded.key_files]
    # Traversal rejected, './alpha.py' normalized; the repo scan also tracks
    # beta.py, so the contract is membership, not an exact list.
    assert "alpha.py" in tracked_paths
    assert "outside_secret.py" not in tracked_paths


@pytest.mark.tier2
def test_refresh_structure_evidence_keeps_mtime_zero_on_stale_summarized_file(primer_dir, project_root):
    """_refresh_structure_evidence must keep mtime_ns == 0 on changed summarized files."""
    from dendrophis.memory.project import _project_id, load_primer

    project_id = _project_id(project_root)
    alpha_path = project_root / "alpha.py"
    alpha_path.write_text("def alpha():\n    return 1\n")
    primer = ProjectPrimer(project_id=project_id, project_root=str(project_root), project_name="proj")
    primer.add_file("alpha.py", "def alpha():\n    return 1\n", summary="Existing summary")
    save_primer(primer)

    alpha_path.write_text("def alpha():\n    return 2\n")
    reloaded = load_primer(project_id)
    assert reloaded is not None
    manager_two, _context = make_manager(project_root)
    refreshed = manager_two._refresh_structure_evidence(project_root, reloaded)
    assert refreshed == 1
    assert reloaded.key_files[0].mtime_ns == 0
    assert reloaded.verify_files(project_root) == ["alpha.py"]
