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
    """Streaming (non-finalized) bubble: fall back to the transient _clean_parts buffer."""
    from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
    from dendrophis.ui.widgets.chat.collapsed_history import _summarize

    bubble = AssistantMessage(model_id="anthropic/claude-test")
    bubble._clean_parts.append("I fixed the scroll latch by ")
    bubble._clean_parts.append("resetting the follow flag.")

    summary = _summarize(bubble)
    assert "I fixed the scroll latch" in summary, f"summary dropped real text: {summary}"


def test_tool_summary_includes_argument_snippet() -> None:
    """Collapsed tool rows should show args, not a bare tool name."""
    from dendrophis.ui.widgets.chat.collapsed_history import _summarize
    from dendrophis.ui.widgets.chat.tool_result_widgets import ToolResultMessage

    tool_widget = ToolResultMessage(tool_name="read", arguments='{"file_path": "README.md"}', content="ok")

    summary = _summarize(tool_widget)
    assert summary.startswith("🔧 read")
    assert "README.md" in summary, f"tool summary dropped its argument snippet: {summary}"


def test_tool_summary_strips_rich_markup() -> None:
    """_format_tool_args returns Rich markup; the plain-text collapsed line must not leak tags."""
    from dendrophis.ui.widgets.chat.collapsed_history import _summarize
    from dendrophis.ui.widgets.chat.tool_result_widgets import ToolResultMessage

    tool_widget = ToolResultMessage(tool_name="bash", arguments='{"command": "rg -n foo"}', content="ok")

    summary = _summarize(tool_widget)
    assert "[cyan]" not in summary, f"markup leaked: {summary!r}"
    assert "[/cyan]" not in summary, f"markup leaked: {summary!r}"
    assert "rg -n foo" in summary


def test_assistant_summary_uses_clean_text_for_finalized_bubble() -> None:
    """Regression: finalized bubbles keep text in _clean_text, not _clean_parts.

    _clean_parts is cleared on every markdown flush, so a loaded/finalized
    message would collapse to '(message)' if the summary read only _clean_parts.
    """
    from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
    from dendrophis.ui.widgets.chat.collapsed_history import _summarize

    bubble = AssistantMessage(model_id="anthropic/claude-test")
    # Simulate the post-finalize state: durable text in _clean_text, parts cleared.
    bubble._clean_text = "I fixed the scroll latch by resetting the follow flag."
    bubble._clean_parts.clear()

    summary = _summarize(bubble)
    assert "I fixed the scroll latch" in summary, f"finalized bubble lost its text: {summary}"
    assert "(message)" not in summary


@pytest.mark.asyncio
async def test_collapsed_line_retains_source_widget() -> None:
    """Collapsed summary lines keep a detached reference to the message they replaced.

    Retaining the source (never mounted while collapsed) is what lets scrolling
    up re-expand the full message later, at zero layout cost in the meantime.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test() as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        collapsed_lines = list(chat_view.query(CollapsedHistoryLine))
        assert collapsed_lines, "expected at least one collapsed line"
        for line in collapsed_lines:
            assert line.source is not None, "collapsed line lost its source widget"
            # The source must be detached while collapsed (that's the whole
            # point). Textual leaves is_mounted stale-True after remove(), so
            # parent-is-None is the reliable detachment signal.
            assert line.source.parent is None, "collapsed source should stay detached"


@pytest.mark.asyncio
async def test_scrolling_up_expands_collapsed_message() -> None:
    """Scrolling up past a collapsed line re-mounts its full source widget in place."""
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        collapsed_before = len(list(chat_view.query(CollapsedHistoryLine)))
        assert collapsed_before >= 1

        # Simulate the user scrolling away from the bottom, then up to the top.
        chat_view._user_scrolled_away = True
        chat_view._is_following = False
        chat_view.scroll_to(y=0, animate=False)
        await pilot.pause()
        await pilot.pause()

        collapsed_after = len(list(chat_view.query(CollapsedHistoryLine)))
        full_messages_after = sum(1 for widget in chat_view._message_widgets if isinstance(widget, UserMessage))
        assert collapsed_after < collapsed_before, "scrolling up did not expand any collapsed line"
        assert full_messages_after > KEEP_WINDOW, "expanded message was not re-mounted"


@pytest.mark.asyncio
async def test_expansion_does_not_fire_while_following_bottom() -> None:
    """While pinned to the bottom (streaming), scroll events must not expand history."""
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        collapsed_before = len(list(chat_view.query(CollapsedHistoryLine)))
        # Still following the bottom: a scroll-up watcher call must be a no-op.
        chat_view.scroll_to(y=0, animate=False)
        await pilot.pause()
        await pilot.pause()

        collapsed_after = len(list(chat_view.query(CollapsedHistoryLine)))
        assert collapsed_after == collapsed_before, "expanded history while following the bottom"


def test_collapse_message_retains_source() -> None:
    """collapse_message builds a summary line that keeps the source widget."""
    from dendrophis.ui.widgets.chat.collapsed_history import collapse_message

    message = UserMessage("hello world")
    line = collapse_message(message)
    assert isinstance(line, CollapsedHistoryLine)
    assert line.source is message
    assert line.is_expanded is False


@pytest.mark.asyncio
async def test_scrollbar_tracks_scroll_position() -> None:
    """Regression: ChatView.watch_scroll_y must delegate to the base watcher.

    Widget.watch_scroll_y moves the vertical scrollbar and refreshes scroll
    rendering; overriding it without super() freezes the scrollbar while the
    content scrolls underneath.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 20)
        await pilot.pause()

        # Scroll to a middle position and let layout settle.
        chat_view.scroll_to(y=10, animate=False)
        await pilot.pause()
        await pilot.pause()

        scrollbar = chat_view.vertical_scrollbar
        assert scrollbar is not None, "no vertical scrollbar on ChatView"
        assert round(scrollbar.position) == round(chat_view.scroll_offset.y), (
            f"scrollbar at {scrollbar.position} but viewport at {chat_view.scroll_offset.y}"
        )


@pytest.mark.asyncio
async def test_scrolling_back_to_bottom_recollapses_expanded_history() -> None:
    """Expanding is temporary: scrolling back to the bottom re-collapses the
    messages revealed earlier, bounding the mounted-widget count."""
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        collapsed_before = len(list(chat_view.query(CollapsedHistoryLine)))
        assert collapsed_before >= 1

        # Scroll up: expansion reveals full messages.
        chat_view._user_scrolled_away = True
        chat_view._is_following = False
        chat_view.scroll_to(y=0, animate=False)
        await pilot.pause()
        await pilot.pause()
        expanded_now = sum(1 for widget in chat_view._message_widgets if isinstance(widget, UserMessage))
        assert expanded_now > KEEP_WINDOW, "scroll-up did not expand anything"

        # Scroll back to the bottom: re-collapse should reclaim the expansions.
        chat_view.scroll_to(y=chat_view.max_scroll_y, animate=False)
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()

        collapsed_after = len(list(chat_view.query(CollapsedHistoryLine)))
        full_now = sum(1 for widget in chat_view._message_widgets if isinstance(widget, UserMessage))
        assert collapsed_after >= collapsed_before, "history was not re-collapsed at the bottom"
        assert full_now <= KEEP_WINDOW, f"{full_now} full messages left mounted at the bottom"


@pytest.mark.asyncio
async def test_recollapse_does_not_fire_mid_history() -> None:
    """Scrolling down while still away from the bottom must not collapse
    messages the user is reading (that would shrink content underfoot)."""
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        chat_view._user_scrolled_away = True
        chat_view._is_following = False
        chat_view.scroll_to(y=0, animate=False)
        await pilot.pause()
        await pilot.pause()

        # Scroll down only partway — nowhere near the bottom.
        chat_view.scroll_to(y=2, animate=False)
        await pilot.pause()
        await pilot.pause()

        full_mid_history = sum(1 for widget in chat_view._message_widgets if isinstance(widget, UserMessage))
        assert full_mid_history > KEEP_WINDOW, "mid-history scroll-down wrongly re-collapsed"


@pytest.mark.asyncio
async def test_recollapse_pins_to_bottom_in_single_pass() -> None:
    """Regression: the re-collapse pass must pin the view synchronously.

    Collapsing shrinks content above the viewport and clamps the scroll
    position; if the pass only re-arms follow without scrolling, the view
    parks at the clamped position until a later follow event corrects it —
    a visible jump-up-then-down. After one settle the viewport must already
    sit at max_scroll_y.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        chat_view._user_scrolled_away = True
        chat_view._is_following = False
        chat_view.scroll_to(y=0, animate=False)
        await pilot.pause()
        await pilot.pause()

        chat_view.scroll_to(y=chat_view.max_scroll_y, animate=False)
        # A single settle: the pass (collapse + re-pin) must complete here.
        await pilot.pause()

        assert chat_view.scroll_offset.y == chat_view.max_scroll_y, (
            f"view parked at {chat_view.scroll_offset.y} after re-collapse "
            f"(max_scroll_y={chat_view.max_scroll_y}): two-stage jump"
        )


@pytest.mark.asyncio
async def test_hydration_anchors_viewport() -> None:
    """Hydration compensates only for growth ABOVE the reader.

    Expanding swaps 1-row summaries for multi-row messages. Growth above the
    viewport top pushes the content being read downward, so the scroll offset
    must follow it; growth at or below the top (the line being hydrated) must
    NOT move the viewport — otherwise the reader gets shoved down into the
    middle of the hydrated block instead of staying near its bottom edge.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()

        chat_view._user_scrolled_away = True
        chat_view._is_following = False

        height_before = chat_view.virtual_size.height
        target_y = 6
        chat_view.scroll_to(y=target_y, animate=False)
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()

        growth = chat_view.virtual_size.height - height_before
        assert growth > 0, "test setup: expected hydration to grow content"
        # Only above-viewport growth is compensated, so the viewport moves at
        # most partway down by the total growth — never the whole delta, which
        # would dump the reader into the middle of the hydrated region.
        assert chat_view.scroll_offset.y < target_y + growth, (
            "hydration compensated the full growth: reader shoved into the hydrated block"
        )
        # And it must not stay frozen at the pre-expand position either when
        # lines above grew (that shifts read content out from under them).
        assert chat_view.scroll_offset.y >= target_y, (
            "hydration left the viewport below its target: above-viewport growth uncompensated"
        )
