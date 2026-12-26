"""Flattened history: old messages become full-content read-only statics.

Messages beyond ChatView's keep-window are replaced by a single FlattenedMessage
holding their COMPLETE content (rendered once). Unlike the old collapse-to-
summary + hydrate-on-scroll machinery there is no re-layout on scroll, and
scroll-back shows the actual messages rather than one-line summaries.
"""

from __future__ import annotations

import pytest
from rich.console import Group
from rich.markdown import Markdown as RichMarkdown
from rich.text import Text
from textual.app import App
from textual.pilot import Pilot

from dendrophis.ui.widgets.chat.flattened_history import (
    KEEP_WINDOW,
    FlattenedMessage,
    flatten_message,
    flatten_widget,
)
from dendrophis.ui.widgets.chat.message_widgets import UserMessage
from dendrophis.ui.widgets.chat.system_widgets import SystemMessage
from dendrophis.ui.widgets.chat.tool_result_widgets import ToolResultMessage
from dendrophis.ui.widgets.chat_view import ChatView

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]


class _ChatApp(App):
    def __init__(self, chat_view: ChatView) -> None:
        super().__init__()
        self._chat_view = chat_view

    def on_mount(self) -> None:
        self.mount(self._chat_view)


def _renderable_text(renderable) -> str:
    if isinstance(renderable, Text):
        return renderable.plain
    if isinstance(renderable, RichMarkdown):
        return renderable.markup
    if isinstance(renderable, Group):
        return "\n".join(_renderable_text(child) for child in renderable.renderables)
    return ""


def _flattened_text(flat: FlattenedMessage) -> str:
    """Concatenate the plain text of every renderable in a flattened message."""
    content = flat.content
    renderables = content.renderables if isinstance(content, Group) else [content]
    return "\n".join(_renderable_text(renderable) for renderable in renderables)


async def _add_user_messages(pilot: Pilot, chat_view: ChatView, count: int, start: int = 0) -> None:
    for index in range(start, start + count):
        chat_view.add_user_message(f"message {index}")
        await pilot.pause()


# ── flatten_message (dict path, session replay) ────────────────────────────


def test_flatten_message_user() -> None:
    flat = flatten_message({"role": "user", "content": "hello there"})
    assert flat is not None
    assert "hello there" in _flattened_text(flat)
    assert "👤 You" in _flattened_text(flat)


def test_flatten_message_system() -> None:
    flat = flatten_message({"role": "system", "content": "model switched"})
    assert flat is not None
    assert "model switched" in _flattened_text(flat)
    assert flatten_message({"role": "system", "content": ""}) is None


def test_flatten_message_assistant_full_content() -> None:
    flat = flatten_message(
        {
            "role": "assistant",
            "content": "body text here",
            "reasoning_content": "thinking it through",
            "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}],
        }
    )
    assert flat is not None
    text = _flattened_text(flat)
    assert "thinking it through" in text
    assert "body text here" in text
    assert "bash" in text


def test_flatten_message_assistant_empty_returns_none() -> None:
    assert flatten_message({"role": "assistant", "content": ""}) is None


def test_flatten_message_unknown_role_returns_none() -> None:
    assert flatten_message({"role": "mystery", "content": "x"}) is None


def test_flatten_message_tool_result_bash_json() -> None:
    flat = flatten_message(
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "bash",
            "content": '{"returncode": 0, "stdout": "line one\\nline two", "stderr": ""}',
        },
        tool_arguments='{"cmd": "ls"}',
    )
    assert flat is not None
    text = _flattened_text(flat)
    assert "line one" in text
    assert "line two" in text
    assert "exit: 0" in text
    assert "ls" in text  # matched call arguments in the header


def test_flatten_message_tool_result_error_returncode() -> None:
    flat = flatten_message(
        {
            "role": "tool",
            "tool_call_id": "c1",
            "name": "bash",
            "content": '{"returncode": 1, "stdout": "", "stderr": "boom"}',
        }
    )
    assert flat is not None
    text = _flattened_text(flat)
    assert "boom" in text
    assert "exit: 1" in text


def test_flatten_message_list_content_parts() -> None:
    flat = flatten_message({"role": "user", "content": [{"text": "part one"}, {"text": "part two"}]})
    assert flat is not None
    assert "part one part two" in _flattened_text(flat)


# ── flatten_widget (live age-out path) ────────────────────────────────────


def test_flatten_widget_user_message() -> None:
    flat = flatten_widget(UserMessage("full user text"))
    assert "full user text" in _flattened_text(flat)


def test_flatten_widget_tool_result_keeps_full_output() -> None:
    long_output = "\n".join(f"output line {index}" for index in range(50))
    widget = ToolResultMessage("bash", long_output, arguments='{"cmd": "seq 50"}')
    flat = flatten_widget(widget)
    text = _flattened_text(flat)
    # The live widget truncates to 10 lines behind a click-to-expand hint;
    # the flattened static keeps every line.
    assert "output line 49" in text
    assert "output line 0" in text


def test_flatten_widget_system_message_round_trips_content() -> None:
    """Flatten reads the widget's durable text, not str(render()).

    render() returns a Content whose str() drops markup tags (and control
    characters), so flattening through it would not round-trip the message
    content. The flattened static must hold the exact source text.
    """
    original = "switched to [bold]gpt-5[/bold] model"
    flat = flatten_widget(SystemMessage(original))
    assert _flattened_text(flat) == f"⚙ {original}"


def test_flatten_widget_unsupported_type_raises() -> None:
    with pytest.raises(TypeError):
        flatten_widget(object())


# ── ChatView behavior (app tests) ─────────────────────────────────────────


@pytest.mark.asyncio
async def test_messages_beyond_keep_window_flatten_to_full_content() -> None:
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _add_user_messages(pilot, chat_view, KEEP_WINDOW + 4)
        await pilot.pause()

        flattened = [w for w in chat_view._message_widgets if isinstance(w, FlattenedMessage)]
        live = [w for w in chat_view._message_widgets if isinstance(w, UserMessage)]
        assert len(flattened) == 4
        assert len(live) == KEEP_WINDOW
        # Full content, not one-line summaries.
        assert "message 0" in _flattened_text(flattened[0])
        assert "message 3" in _flattened_text(flattened[3])


@pytest.mark.asyncio
async def test_scrolling_up_does_not_change_widget_tree() -> None:
    """No hydration: scrolling through flattened history mounts nothing."""
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _add_user_messages(pilot, chat_view, KEEP_WINDOW + 10)
        await pilot.pause()

        widgets_before = list(chat_view._message_widgets)
        count_before = len(list(chat_view.query("*")))

        chat_view.scroll_to(y=0, animate=False, immediate=True)
        await pilot.pause()
        await pilot.pause()
        chat_view.scroll_to(y=100, animate=False, immediate=True)
        await pilot.pause()

        assert list(chat_view._message_widgets) == widgets_before
        assert len(list(chat_view.query("*"))) == count_before


@pytest.mark.asyncio
async def test_scrolling_flattened_history_never_raises_banner() -> None:
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _add_user_messages(pilot, chat_view, KEEP_WINDOW + 10)
        await pilot.pause()

        # Scroll away from the bottom, then scroll around the history.
        chat_view.scroll_to(y=0, animate=False, immediate=True)
        await pilot.pause()
        chat_view._user_scrolled_away = True
        chat_view._is_following = False
        for y in (0, 50, 120, 30):
            chat_view.scroll_to(y=y, animate=False, immediate=True)
            await pilot.pause()

        assert chat_view._new_output_while_away is False
        assert chat_view._follow_prompt is None


@pytest.mark.asyncio
async def test_eviction_beyond_scrollback() -> None:
    chat_view = ChatView(max_scrollback=10)
    app = _ChatApp(chat_view)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _add_user_messages(pilot, chat_view, 15)
        await pilot.pause()

        assert len(chat_view._message_widgets) == 10
        texts = [_flattened_text(w) if isinstance(w, FlattenedMessage) else w._text for w in chat_view._message_widgets]
        assert not any("message 0" in text or "message 4" in text for text in texts)
        assert any("message 14" in text for text in texts)


@pytest.mark.asyncio
async def test_assistant_flatten_preserves_reasoning_body_and_tools() -> None:
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        chat_view.start_assistant_message(model_id="test-model", loading=False)
        chat_view.append_reasoning_delta("reasoning trace text")
        chat_view.append_text_delta("assistant body text")
        chat_view.add_tool_status("bash", arguments='{"cmd": "ls"}', index=0, tool_call_id="c1")
        chat_view.add_tool_result("bash", "tool output text", arguments='{"cmd": "ls"}', tool_call_id="c1")
        chat_view.finish_assistant_message()
        # Let the markdown workers flush segment sources.
        for _ in range(20):
            await pilot.pause()

        # Age the bubble out of the keep-window.
        await _add_user_messages(pilot, chat_view, KEEP_WINDOW + 1)
        await pilot.pause()

        flattened = [w for w in chat_view._message_widgets if isinstance(w, FlattenedMessage)]
        # The bubble plus the oldest user message aged out of the keep-window.
        assert len(flattened) == 2
        text = _flattened_text(flattened[0])
        assert "reasoning trace text" in text
        assert "assistant body text" in text
        assert "bash" in text
        assert "tool output text" in text


def test_flatten_widget_hides_collapsed_json_tool_output() -> None:
    """Collapsed non-bash tool results must not dump raw JSON into flattened history."""
    raw_json = '{"path": "foo.py", "content": "secret raw json body"}'
    collapsed_widget = ToolResultMessage("read", raw_json, arguments='{"path": "foo.py"}')
    collapsed_flat = flatten_widget(collapsed_widget)
    collapsed_text = _flattened_text(collapsed_flat)
    assert "read" in collapsed_text
    assert "foo.py" in collapsed_text
    assert "secret raw json body" not in collapsed_text

    expanded_widget = ToolResultMessage("read", raw_json, arguments='{"path": "foo.py"}')
    expanded_widget._expanded = True
    expanded_flat = flatten_widget(expanded_widget)
    assert "secret raw json body" in _flattened_text(expanded_flat)


@pytest.mark.asyncio
async def test_flatten_on_new_prompt_stays_pinned_to_bottom() -> None:
    """Flattening an older assistant turn with tool output must keep ChatView at the bottom."""
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        chat_view.start_assistant_message(model_id="test-model", loading=False)
        chat_view.append_reasoning_delta("\n".join(f"thought line {line_index}" for line_index in range(25)))
        chat_view.append_text_delta("Done reading.")
        large_json = '{"path": "big.py", "content": "' + ("x" * 2000) + '"}'
        chat_view.add_tool_status("read", arguments='{"path": "big.py"}', index=0, tool_call_id="call_big")
        chat_view.add_tool_result("read", large_json, arguments='{"path": "big.py"}', tool_call_id="call_big")
        chat_view.finish_assistant_message()
        for _pause_step in range(10):
            await pilot.pause()

        await _add_user_messages(pilot, chat_view, KEEP_WINDOW - 1)
        chat_view.add_user_message("next prompt")
        await pilot.pause()
        await pilot.pause()

        assert chat_view._at_bottom()
        assert chat_view.scroll_offset.y == chat_view.max_scroll_y
        flattened_messages = [widget for widget in chat_view._message_widgets if isinstance(widget, FlattenedMessage)]
        assert len(flattened_messages) == 1
        assert "xxxxxxxxxx" not in _flattened_text(flattened_messages[0])


@pytest.mark.asyncio
async def test_frozen_history_consolidates_retired_messages_into_single_dom_widget() -> None:
    """Retired messages must share one FrozenHistory DOM widget instead of N per-message widgets."""
    from dendrophis.ui.widgets.chat.flattened_history import FrozenHistory

    chat_view = ChatView(max_scrollback=100)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _add_user_messages(pilot, chat_view, KEEP_WINDOW + 22)
        await pilot.pause()

        frozen_widgets = list(chat_view.query(FrozenHistory))
        assert len(frozen_widgets) == 1
        # ChatView direct children stay bounded to 1 FrozenHistory + KEEP_WINDOW live widgets.
        assert len(chat_view.children) == 1 + KEEP_WINDOW

        frozen_slab = frozen_widgets[0]
        total_lines = frozen_slab.get_content_height(chat_view.size, chat_view.size, 76)
        assert total_lines > 22
        rendered_preview = "\n".join(
            frozen_slab.render_line(row_index).text for row_index in range(min(15, total_lines))
        )
        assert "message 0" in rendered_preview

        chat_view.clear()
        await pilot.pause()
        assert list(chat_view.query(FrozenHistory)) == []


@pytest.mark.asyncio
async def test_flattened_markdown_prebake_left_aligns_headings_and_rewraps() -> None:
    """Pre-baked Markdown entries keep H1 left-aligned, clamp rules, and re-wrap across cold widths."""
    from dendrophis.ui.widgets.chat.flattened_history import FrozenHistory

    chat_view = ChatView(max_scrollback=100)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        entry = flatten_message(
            {
                "role": "assistant",
                "content": "# Heading One\n\nBody paragraph with **bold** text.\n\n---\n\n```python\nval = 1\n```",
            }
        )
        assert entry is not None
        chat_view.add_flattened_message(entry)
        await pilot.pause()

        frozen_slab = chat_view.query_one(FrozenHistory)
        height_wide = frozen_slab.get_content_height(chat_view.size, chat_view.size, 80)
        rendered_wide = "\n".join(frozen_slab.render_line(row_index).text for row_index in range(height_wide))
        assert entry._baked_content is not None
        heading_line = next(line for line in rendered_wide.splitlines() if "Heading One" in line)
        assert not heading_line.startswith("          ")
        assert "val = 1" in rendered_wide

        height_narrow = frozen_slab.get_content_height(chat_view.size, chat_view.size, 40)
        rendered_narrow = "\n".join(frozen_slab.render_line(row_index).text for row_index in range(height_narrow))
        assert "Heading One" in rendered_narrow
        assert all(len(line) <= 40 for line in rendered_narrow.splitlines())


@pytest.mark.asyncio
async def test_flattening_old_message_does_not_cancel_unrelated_stream_worker() -> None:
    """Flattening past KEEP_WINDOW must cancel only the retiring widget's workers, not app-wide workers."""
    import asyncio

    chat_view = ChatView(max_scrollback=100)
    app = _ChatApp(chat_view)
    worker_cancelled = False
    worker_completed = asyncio.Event()
    proceed_signal = asyncio.Event()

    async def simulated_stream_worker() -> None:
        nonlocal worker_cancelled
        try:
            await proceed_signal.wait()
            worker_completed.set()
        except asyncio.CancelledError:
            worker_cancelled = True
            raise

    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        await _add_user_messages(pilot, chat_view, KEEP_WINDOW)
        await pilot.pause()

        stream_worker = app.run_worker(simulated_stream_worker(), exclusive=True)
        await pilot.pause()

        # Starting a new assistant bubble pushes the oldest message past KEEP_WINDOW -> triggers flatten.
        chat_view.add_user_message("new prompt after loading session")
        chat_view.start_assistant_message(model_id="test-model", loading=True)
        await pilot.pause()

        assert not stream_worker.is_cancelled
        assert not worker_cancelled

        proceed_signal.set()
        await asyncio.wait_for(worker_completed.wait(), timeout=2.0)
        assert not worker_cancelled
