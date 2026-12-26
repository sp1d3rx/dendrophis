"""Ring-2 regression tests for Batch 12 Medium TUI & ANSI state machines (#50-#55)."""

from __future__ import annotations

import asyncio
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from textual.app import App, Screen
from textual.coordinate import Coordinate
from textual.widgets import Button, DataTable, Input, Label, Static

import dendrophis.memory.project as project_module
from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import CompactionCompletedEvent, CompactionFailedEvent, CompactionStartedEvent
from dendrophis.memory.models import MemoryEntry
from dendrophis.ui.ansi.input_reader import AnsiInputReader
from dendrophis.ui.ansi.stream_filter import _StreamTagFilter
from dendrophis.ui.screens.main import MainScreen
from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen, _DetailMode
from dendrophis.ui.screens.primer_screen import PrimerScreen
from dendrophis.ui.widgets.chat.message_widgets import ThoughtBubble
from dendrophis.ui.widgets.input_bar import FileAutocomplete

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]


class _BubbleHostApp(App[None]):
    def __init__(self, bubble: ThoughtBubble) -> None:
        super().__init__()
        self._bubble = bubble

    def on_mount(self) -> None:
        self.mount(self._bubble)


class _BareApp(App[None]):
    pass


class _PrimerFakeSession:
    def __init__(self, fail_paths: set[str] | None = None) -> None:
        self.config = DendrophisConfig()
        self.config_loader = ConfigLoader(Path("config.yaml"), {}, self.config)
        self.fail_paths = fail_paths or set()
        self.untracked_paths: list[str] = []
        self.reload_called = False

    def track_file(self, path: str) -> bool:
        del path
        return True

    def untrack_file(self, path: str) -> bool:
        if path in self.fail_paths:
            return False
        self.untracked_paths.append(path)
        root = project_module.detect_project_root()
        if root is None:
            return False
        primer = project_module.load_primer(project_module._project_id(root))
        if primer is None:
            return False
        primer.remove_file(path)
        project_module.save_primer(primer)
        return True

    def reload_config(self) -> None:
        self.reload_called = True


@pytest.mark.asyncio
async def test_thought_bubble_cancels_timer_and_keeps_header_after_stop() -> None:
    """#50: collapse()/on_click() cancel the flush timer and never revert to Thinking..."""
    bubble = ThoughtBubble()
    app = _BubbleHostApp(bubble)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()

        bubble.append_text("step one\nstep two\n")
        assert bubble._flush_timer is not None
        bubble.on_click()
        assert bubble._flush_timer is None
        assert bubble._streaming is False

        await asyncio.sleep(0.15)
        await pilot.pause()
        header_text = str(bubble.query_one("#thought-header", Static).render())
        assert "Thinking..." not in header_text
        assert "Thought" in header_text

        bubble.append_text("more reasoning\n")
        assert bubble._flush_timer is not None
        bubble.collapse()
        assert bubble._flush_timer is None
        await asyncio.sleep(0.15)
        await pilot.pause()
        collapsed_header = str(bubble.query_one("#thought-header", Static).render())
        assert "Thinking..." not in collapsed_header
        assert "expand" in collapsed_header

        # Calling _flush_thought directly while expanded and non-streaming preserves Thought header.
        bubble._collapsed = False
        bubble._streaming = False
        bubble._flush_thought()
        expanded_header = str(bubble.query_one("#thought-header", Static).render())
        assert "Thinking..." not in expanded_header
        assert "collapse" in expanded_header


@pytest.mark.asyncio
async def test_primer_screen_autocomplete_suppression_focus_and_partial_untrack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#51: accepted suggestion suppresses async Input.Changed; focus guard and failed untrack mark retention."""
    project_root = tmp_path / "proj"
    (project_root / "src").mkdir(parents=True)
    app_file = project_root / "src" / "app.py"
    helper_file = project_root / "src" / "helper.py"
    app_file.write_text("print('app')\n", encoding="utf-8")
    helper_file.write_text("print('helper')\n", encoding="utf-8")
    monkeypatch.chdir(project_root)
    monkeypatch.setattr(
        "dendrophis.ui.screens.primer_screen.detect_project_root", lambda *_args, **_kwargs: project_root.resolve()
    )
    monkeypatch.setattr(project_module, "detect_project_root", lambda *_args, **_kwargs: project_root.resolve())
    primer_dir = tmp_path / "primers"
    primer_dir.mkdir()
    monkeypatch.setattr(project_module, "_PRIMER_DIR", primer_dir)

    project_module.save_primer(
        project_module.ProjectPrimer(
            project_id=project_module._project_id(project_root.resolve()),
            project_root=str(project_root),
            project_name="proj",
            key_files=[
                project_module.FileEntry(
                    path="src/app.py",
                    content_hash=project_module._hash_file(app_file),
                    language="python",
                    summary="app",
                ),
                project_module.FileEntry(
                    path="src/helper.py",
                    content_hash=project_module._hash_file(helper_file),
                    language="python",
                    summary="helper",
                ),
            ],
        )
    )

    session = _PrimerFakeSession(fail_paths={"src/helper.py"})
    app = _BareApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(session)
        await app.push_screen(screen)
        await pilot.pause()

        add_input = screen.query_one("#add-input", Input)
        add_input.focus()
        add_input.value = "src"
        add_input.post_message(Input.Changed(add_input, "src"))
        for _step in range(10):
            await pilot.pause()

        dropdown = screen.query_one(FileAutocomplete)
        assert dropdown.option_count == 2
        selected_value = dropdown.selected
        assert selected_value is not None

        await pilot.press("enter")
        for _step in range(10):
            await pilot.pause()
        assert add_input.value == selected_value
        assert screen._completing is False
        assert screen._suppressed_autocomplete_value is None

        # Unfocused input must not open the dropdown.
        screen.query_one("#exclude-input", Input).focus()
        await pilot.pause()
        screen._autocomplete_job("src")
        for _step in range(5):
            await pilot.pause()
        assert screen._completing is False

        # Partial untrack failure keeps failed row marked and displays error status.
        table = screen.query_one("#file-table", DataTable)
        table.post_message(DataTable.RowSelected(table, 0, table.ordered_rows[0].key))
        table.post_message(DataTable.RowSelected(table, 1, table.ordered_rows[1].key))
        await pilot.pause()
        screen._untrack_selected()
        await pilot.pause()

        assert session.untracked_paths == ["src/app.py"]
        assert screen._mark_for_removal == {"src/helper.py"}
        assert screen._file_paths == ["src/helper.py"]
        assert table.get_cell_at(Coordinate(0, 0)) == "✗ src/helper.py"
        status_text = str(screen.query_one("#status-label", Label).render())
        assert "Could not untrack: src/helper.py" in status_text


@pytest.mark.asyncio
async def test_memory_viewer_detail_mode_timers_and_stale_save_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """#52: explicit _detail_mode, delete disarm on edit, unmount timer cleanup, and stale async save guard."""
    memory_one = MemoryEntry(id="mem-111", content="first", created_at="")
    memory_two = MemoryEntry(id="mem-222", content="second", created_at="")
    stored = {memory_one.id: memory_one, memory_two.id: memory_two}

    save_started = asyncio.Event()
    release_save = asyncio.Event()
    original_to_thread = asyncio.to_thread

    session_mock = MagicMock()
    session_mock.memory_store.list_memories.return_value = [memory_one, memory_two]
    session_mock.memory_store.get_memory.side_effect = lambda memory_id: stored.get(memory_id)
    session_mock.memory_store.update_memory.side_effect = lambda memory_id, content, tags: stored.__setitem__(
        memory_id, MemoryEntry(id=memory_id, content=content, tags=tags, created_at="")
    )
    session_mock.event_bus = None

    async def _gated_to_thread(func, *args, **kwargs):
        if func is session_mock.memory_store.update_memory:
            save_started.set()
            await release_save.wait()
        return await original_to_thread(func, *args, **kwargs)

    app = _BareApp()
    async with app.run_test() as pilot:
        app.push_screen(Screen())
        await pilot.pause()
        screen = MemoryViewerScreen(session_mock)
        await app.push_screen(screen)
        await pilot.pause()

        assert screen._detail_mode == _DetailMode.NONE
        screen._show_detail(memory_one)
        await pilot.pause()
        assert screen._detail_mode == _DetailMode.VIEWING

        # Arm delete then enter edit mode: edit must disarm delete.
        await screen._delete_memory()
        assert screen._delete_armed is True
        screen._start_edit()
        assert screen._detail_mode == _DetailMode.EDITING
        assert screen._delete_armed is False
        assert screen._delete_armed_timer is None

        # Start slow save, then switch to memory_two before save finishes.
        monkeypatch.setattr(asyncio, "to_thread", _gated_to_thread)
        save_task = asyncio.create_task(screen._save_edit())
        await save_started.wait()
        assert screen._detail_mode == _DetailMode.SAVING

        # Second save / cancel edit ignored while saving.
        await screen._save_edit()
        screen._cancel_edit()
        assert screen._detail_mode == _DetailMode.SAVING

        screen._show_detail(memory_two)
        release_save.set()
        await save_task
        await pilot.pause()

        # Stale save must not overwrite newly selected memory_two.
        assert screen._selected_memory_id == memory_two.id
        assert screen._detail_mode == _DetailMode.VIEWING

        # Unmount must stop pending search and delete-arm timers.
        await screen._delete_memory()
        assert screen._delete_armed_timer is not None
        search_timer = MagicMock()
        screen._search_timer = search_timer
        arm_timer = screen._delete_armed_timer
        arm_timer_stop = MagicMock(wraps=arm_timer.stop)
        monkeypatch.setattr(arm_timer, "stop", arm_timer_stop)
        screen.on_unmount()
        search_timer.stop.assert_called_once()
        arm_timer_stop.assert_called_once()
        assert screen._search_timer is None
        assert screen._delete_armed_timer is None
        assert screen._delete_armed is False


def test_main_screen_compaction_guards_and_fifo_call_ids() -> None:
    """#53: compaction tracks _is_compacting from events, refuses while streaming, and pairs IDs FIFO."""
    fake_screen = MainScreen.__new__(MainScreen)
    fake_screen._streaming = False
    fake_screen._is_compacting = False
    fake_screen._compaction_call_id = None
    fake_screen._compaction_call_ids = deque()
    fake_screen._session = SimpleNamespace(context=SimpleNamespace(token_count=100, messages=[]))
    fake_screen._debug_widget = MagicMock()
    fake_screen.run_worker = MagicMock()

    chat_view = MagicMock()
    fake_screen.query_one = lambda _widget_type: chat_view

    # Manual /compact refused while streaming.
    fake_screen._streaming = True
    fake_screen._compact_context()
    fake_screen.run_worker.assert_not_called()
    assert "streaming" in chat_view.add_system_message.call_args[0][0].lower()

    # Event-driven compaction sets _is_compacting and queues FIFO call IDs.
    fake_screen._streaming = False
    fake_screen._on_compaction_started(CompactionStartedEvent(original_token_count=1000, threshold=800))
    first_id = fake_screen._compaction_call_id
    assert fake_screen._is_compacting is True
    fake_screen._on_compaction_started(CompactionStartedEvent(original_token_count=1200, threshold=800))
    second_id = fake_screen._compaction_call_id
    assert first_id != second_id

    # Manual /compact blocked while event-driven compaction is active.
    fake_screen._compact_context()
    fake_screen.run_worker.assert_not_called()

    fake_screen._on_compaction_completed(
        CompactionCompletedEvent(
            summary="first done",
            previous_token_count=1000,
            new_token_count=500,
            tokens_reclaimed=500,
        )
    )
    assert chat_view.add_tool_result.call_args_list[0].kwargs["tool_call_id"] == first_id
    assert fake_screen._is_compacting is True
    assert fake_screen._compaction_call_id == second_id

    fake_screen._on_compaction_failed(CompactionFailedEvent(reason="second failed"))
    assert chat_view.add_tool_result.call_args_list[1].kwargs["tool_call_id"] == second_id
    assert fake_screen._is_compacting is False
    assert fake_screen._compaction_call_id is None


def test_stream_tag_filter_exact_close_tag_gemma4_and_unclosed_prose_tool_call() -> None:
    """#54: matched think close tag, Gemma 4 <|channel|>thought, and non-stalling prose <tool_call>."""
    # Cross-tag close must NOT exit <think>.
    cross_filter = _StreamTagFilter()
    chunks = cross_filter.feed("<think>keep </thought> and <channel|> inside</think>after")
    chunks.extend(cross_filter.flush())
    reasoning = "".join(text for kind, text in chunks if kind == "reasoning")
    visible = "".join(text for kind, text in chunks if kind == "text")
    assert reasoning == "keep </thought> and <channel|> inside"
    assert visible == "after"

    # Gemma 4 <|channel|>thought ... <|channel|> splits cleanly.
    gemma_filter = _StreamTagFilter()
    gemma_chunks = gemma_filter.feed("<|channel|>thought\nplan step<|channel|>Answer")
    gemma_chunks.extend(gemma_filter.flush())
    assert "".join(text for kind, text in gemma_chunks if kind == "reasoning") == "plan step"
    assert "".join(text for kind, text in gemma_chunks if kind == "text") == "Answer"

    # Unclosed <tool_call> followed by plain prose emits immediately during feed().
    prose_filter = _StreamTagFilter()
    immediate_chunks = prose_filter.feed("Example <tool_call> in prose keeps streaming")
    assert "".join(text for kind, text in immediate_chunks if kind == "text") == (
        "Example <tool_call> in prose keeps streaming"
    )
    assert prose_filter.pending == ""

    # Unclosed JSON <tool_call> still buffers and is suppressed on flush().
    json_filter = _StreamTagFilter()
    before_flush = json_filter.feed('Wait <tool_call>{"name":"read"')
    assert "".join(text for kind, text in before_flush if kind == "text") == "Wait "
    assert json_filter.flush() == []


@pytest.mark.asyncio
async def test_ansi_input_reader_multiline_cancel_and_single_history_entry(tmp_path: Path) -> None:
    """#55: Ctrl+C/EOF mid-multiline returns '' instead of exiting; LineEditor history records full prompts only."""
    responses = iter(['"""start line', KeyboardInterrupt(), "first\\", EOFError()])

    def _fake_input(_prompt: str) -> str:
        item = next(responses)
        if isinstance(item, BaseException):
            raise item
        return item

    reader = AnsiInputReader(input_fn=_fake_input, history_path=tmp_path / "history")
    assert await reader.read_prompt("> ") == ""
    assert await reader.read_prompt("> ") == ""

    history_entries: list[str] = []
    fake_editor = SimpleNamespace(
        add_history=lambda entry: history_entries.append(entry),
        read_line=MagicMock(side_effect=["line one\\", "line two", "y"]),
    )
    tty_reader = AnsiInputReader(input_fn=lambda _prompt: "", history_path=tmp_path / "history2")
    tty_reader._line_editor = fake_editor  # type: ignore[assignment]
    tty_reader._read_one_line = fake_editor.read_line  # type: ignore[method-assign]

    prompt_result = await tty_reader.read_prompt("> ")
    assert prompt_result == "line one\nline two"
    confirm_result = await tty_reader.read_line("Allow? ")
    assert confirm_result == "y"
    assert history_entries == ["line one\nline two"]
