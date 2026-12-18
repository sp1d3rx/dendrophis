"""Old chat messages collapse to a one-line summary instead of staying fully mounted.

Long conversations accumulate hundreds of child widgets (each with its own
Textual MessagePump task), which slows every layout pass and makes the UI
sluggish. Collapsing history beyond a keep-window to a single dim Static per
message bounds the mounted widget count regardless of session length.
"""

from __future__ import annotations

import pytest
from textual.app import App
from textual.pilot import Pilot

from dendrophis.ui.widgets.chat.collapsed_history import KEEP_WINDOW, CollapsedHistoryLine
from dendrophis.ui.widgets.chat.message_widgets import UserMessage
from dendrophis.ui.widgets.chat_view import ChatView


class _ChatApp(App):
    def __init__(self, chat_view: ChatView) -> None:
        super().__init__()
        self._chat_view = chat_view

    def on_mount(self) -> None:
        self.mount(self._chat_view)


async def _add_messages(pilot: Pilot, chat_view: ChatView, count: int) -> None:
    for index in range(count):
        chat_view.add_user_message(f"message {index}")
        await pilot.pause()


@pytest.mark.asyncio
async def test_messages_beyond_keep_window_collapse_to_one_line() -> None:
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        collapsed_lines = list(chat_view.query(CollapsedHistoryLine))
        full_user_messages = [widget for widget in chat_view._message_widgets if isinstance(widget, UserMessage)]

        assert len(collapsed_lines) >= 1, "expected collapsed history lines"
        assert len(full_user_messages) <= KEEP_WINDOW, "too many full messages kept mounted"
        # Total child widgets must be far below the uncollapsed count (~12 * 3).
        total_children = sum(1 for _ in chat_view.walk_children())
        assert total_children < 12 * 3, f"widget count still too high: {total_children}"


@pytest.mark.asyncio
async def test_collapse_keeps_recent_window_fully_rendered() -> None:
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        full_user_messages = [widget for widget in chat_view._message_widgets if isinstance(widget, UserMessage)]
        # The KEEP_WINDOW most recent messages must remain full widgets.
        assert len(full_user_messages) == KEEP_WINDOW, (
            f"expected {KEEP_WINDOW} full recent messages, got {len(full_user_messages)}"
        )


def test_collapsed_line_renders_summary_text() -> None:
    line = CollapsedHistoryLine("👤 You: hello there")
    assert "hello there" in str(line.render())


def test_assistant_summary_uses_clean_parts() -> None:
    """Assistant collapse must read the real accumulated text, not a phantom attribute."""
    from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
    from dendrophis.ui.widgets.chat.collapsed_history import _summarize

    bubble = AssistantMessage(model_id="anthropic/claude-test")
    bubble._clean_parts.append("I fixed the scroll latch by ")
    bubble._clean_parts.append("resetting the follow flag.")

    summary = _summarize(bubble)
    assert "I fixed the scroll latch" in summary, f"summary dropped real text: {summary}"
