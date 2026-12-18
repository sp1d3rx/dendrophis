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
from textual.widget import Widget

from dendrophis.ui.widgets.chat.collapsed_history import KEEP_WINDOW, CollapsedHistoryLine
from dendrophis.ui.widgets.chat.message_widgets import UserMessage
from dendrophis.ui.widgets.chat_view import ChatView


class _ChatApp(App):
    def __init__(self, chat_view: ChatView) -> None:
        super().__init__()
        self._chat_view = chat_view

    def on_mount(self) -> None:
        self.mount(self._chat_view)


async def _add_messages(pilot: Pilot, chat_view: ChatView, count: int, wrap: bool = False) -> None:
    for index in range(count):
        text = f"message {index} " + "word " * 10 if wrap else f"message {index}"
        chat_view.add_user_message(text)
        await pilot.pause()


async def _settle(pilot: Pilot, chat_view: ChatView, max_pauses: int = 10) -> None:
    """Pause until the scroll position stops changing (hydration fully drained)."""
    previous = None
    stable = 0
    for _ in range(max_pauses):
        await pilot.pause()
        current = chat_view.scroll_offset.y
        if current == previous and not chat_view._expand_pending:
            stable += 1
            if stable >= 2:
                return
        else:
            stable = 0
        previous = current
    raise AssertionError("view did not settle")


def _expected_anchor(chat_view: ChatView, top: float) -> tuple[Widget, float]:
    """Widget the pass should anchor on at scroll ``top``, and its screen row.

    Mirrors the app rule: the first widget below the hydration zone (collapsed
    lines at or above the top edge) whose margin box extends below the top
    row. Computed from scroll-independent virtual_region geometry while
    settled, so it is valid before the scroll is applied (scroll_to does not
    take effect synchronously).
    """
    zone = {
        entry
        for entry in chat_view._message_widgets
        if isinstance(entry, CollapsedHistoryLine)
        and not entry.is_expanded
        and entry.source is not None
        and entry.parent is not None
        and entry.virtual_region.height
        and entry.virtual_region.y <= top
    }
    for entry in chat_view._message_widgets:
        if entry in zone or entry.parent is None:
            continue
        region = entry.virtual_region_with_margin
        if region.height and region.y + region.height > top:
            return entry, region.y - top
    raise AssertionError("no visible widget to anchor on")


def _anchor_screen_row(chat_view: ChatView, anchor: Widget) -> float:
    """Current screen row of the anchor widget."""
    return anchor.virtual_region_with_margin.y - chat_view.scroll_offset.y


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
        await _settle(pilot, chat_view)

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
        await _settle(pilot, chat_view)
        expanded_now = sum(1 for widget in chat_view._message_widgets if isinstance(widget, UserMessage))
        assert expanded_now > KEEP_WINDOW, "scroll-up did not expand anything"

        # Scroll back to the bottom: re-collapse should reclaim the expansions.
        chat_view.scroll_to(y=chat_view.max_scroll_y, animate=False)
        await _settle(pilot, chat_view)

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
        await _settle(pilot, chat_view)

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
        await _settle(pilot, chat_view)

        chat_view.scroll_to(y=chat_view.max_scroll_y, animate=False)
        # A single settle: the pass (collapse + re-pin) must complete here.
        await pilot.pause()

        assert chat_view.scroll_offset.y == chat_view.max_scroll_y, (
            f"view parked at {chat_view.scroll_offset.y} after re-collapse "
            f"(max_scroll_y={chat_view.max_scroll_y}): two-stage jump"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap", [False, True], ids=["short-summaries", "wrapping-summaries"])
async def test_hydration_anchors_viewport(wrap: bool) -> None:
    """Hydration keeps the viewport-top widget on the exact same screen row.

    Expanding swaps summary lines for multi-row messages; growth above the
    reader pushes their content down, so the scroll offset must follow it.
    The anchor is re-measured from the widget's real post-layout position
    rather than a predicted height delta, so the position is preserved
    exactly — delta-based anchoring drifted by each message's margins and
    lost the reader's place.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12, wrap=wrap)
        await pilot.pause()
        await pilot.pause()

        chat_view._user_scrolled_away = True
        chat_view._is_following = False

        height_before = chat_view.virtual_size.height
        target_y = 6
        anchor, screen_row = _expected_anchor(chat_view, target_y)
        chat_view.scroll_to(y=target_y, animate=False)

        await _settle(pilot, chat_view)

        growth = chat_view.virtual_size.height - height_before
        assert growth > 0, "test setup: expected hydration to grow content"
        assert _anchor_screen_row(chat_view, anchor) == screen_row, (
            f"anchor moved from screen row {screen_row} to "
            f"{_anchor_screen_row(chat_view, anchor)}: hydration cost the reader their position"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap", [False, True], ids=["short-summaries", "wrapping-summaries"])
async def test_hydration_preserves_position_in_long_history(wrap: bool) -> None:
    """Regression: in a long history, hydration must not cost the reader rows.

    Delta-based anchoring under-compensated every hydrated line by its
    margins, so with ~20 collapsed lines above the reader their view shifted
    by ~20 rows — the anchored message left the viewport entirely. The anchor
    must stay on the exact same screen row no matter how much hydrates above
    it.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 30, wrap=wrap)
        await pilot.pause()
        await pilot.pause()

        chat_view._user_scrolled_away = True
        chat_view._is_following = False

        # Mid-history: many collapsed lines above the viewport top hydrate
        # around a full-message anchor.
        target_y = chat_view.max_scroll_y - 5
        anchor, screen_row = _expected_anchor(chat_view, target_y)
        assert not isinstance(anchor, CollapsedHistoryLine), "test setup: anchor should be a full message"
        chat_view.scroll_to(y=target_y, animate=False)

        await _settle(pilot, chat_view)

        assert _anchor_screen_row(chat_view, anchor) == screen_row, (
            f"anchor drifted from screen row {screen_row} to {_anchor_screen_row(chat_view, anchor)} across hydration"
        )


@pytest.mark.asyncio
async def test_hydration_into_prefix_keeps_content_below_zone_stable() -> None:
    """Jumping into the collapsed prefix must not displace content below the zone.

    Regression: anchoring on the topmost visible widget let a hydrating
    summary at the top edge follow to its source, and the full message's
    growth pushed the reader's target content down — the view jumped toward
    older rows and the reader had to scroll back down. The anchor is now the
    first widget BELOW the hydration zone, so all of the zone's growth is
    compensated and content below it stays on the same screen rows.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 30, wrap=True)
        await pilot.pause()
        await pilot.pause()

        chat_view._user_scrolled_away = True
        chat_view._is_following = False

        # Land directly inside the collapsed prefix, leaving summaries below
        # the top edge that survive the pass.
        target_y = 30
        anchor, screen_row = _expected_anchor(chat_view, target_y)
        assert isinstance(anchor, CollapsedHistoryLine), "test setup: anchor should be a surviving summary"
        chat_view.scroll_to(y=target_y, animate=False)

        await _settle(pilot, chat_view)

        assert _anchor_screen_row(chat_view, anchor) == screen_row, (
            f"content below the hydration zone moved from screen row {screen_row} to "
            f"{_anchor_screen_row(chat_view, anchor)}: reader displaced"
        )


@pytest.mark.asyncio
async def test_gradual_scroll_up_never_displaces_content() -> None:
    """Wheel-style scroll-up: a fixed message's screen row moves only by the user's delta.

    Each tick requests 3 rows up; after hydration settles, the reference
    message must sit exactly 3 rows lower on screen than before the tick —
    no extra displacement from hydration growth, in either direction.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 30)
        await pilot.pause()
        await pilot.pause()
        chat_view._user_scrolled_away = True
        chat_view._is_following = False

        # A keep-window full message: never hydrates, always measurable.
        ref = list(chat_view._message_widgets)[25]
        assert not isinstance(ref, CollapsedHistoryLine)
        previous_row = ref.virtual_region_with_margin.y - chat_view.scroll_offset.y

        while chat_view.scroll_offset.y > 0:
            scroll_before = chat_view.scroll_offset.y
            requested = max(0, scroll_before - 3)
            chat_view.scroll_to(y=requested, animate=False)
            await _settle(pilot, chat_view)
            row = ref.virtual_region_with_margin.y - chat_view.scroll_offset.y
            expected = previous_row + (scroll_before - requested)
            assert row == expected, (
                f"tick to y={requested}: reference moved to screen row {row}, "
                f"expected {expected} (user delta {scroll_before - requested})"
            )
            previous_row = row


@pytest.mark.asyncio
async def test_restore_composes_with_user_scroll_during_pass() -> None:
    """A user scroll between the mutation and the restore must compose with
    the compensation, not cancel it.

    Regression: the restore used to skip when the scroll had moved since the
    mutation, leaving that pass's growth uncompensated — the reader's content
    displaced toward older rows by the full growth. The restore now adds the
    user's scroll delta to the measured compensation, so hydration stays
    invisible to the reader's scroll.
    """
    chat_view = ChatView(max_scrollback=50)
    app = _ChatApp(chat_view)
    async with app.run_test(size=(60, 12)) as pilot:
        await pilot.pause()
        await _add_messages(pilot, chat_view, 12)
        await pilot.pause()
        await pilot.pause()
        chat_view._user_scrolled_away = True
        chat_view._is_following = False

        # Apply the scroll without letting the automatic pass run.
        chat_view._expand_pending = True
        target_y = 6
        chat_view.scroll_to(y=target_y, animate=False)
        await pilot.pause()
        await pilot.pause()
        chat_view._expand_pending = False
        top = chat_view.scroll_offset.y
        assert top == target_y

        # Drive one pass manually: zone, anchor, mutation.
        zone = chat_view._hydration_zone(top)
        anchor = chat_view._find_viewport_anchor(top, set(zone))
        assert zone
        assert anchor is not None
        widget, row_offset = anchor
        vr_pre = widget.virtual_region_with_margin.y
        for line in zone:
            chat_view._expand_line(line)
        await pilot.pause()
        await pilot.pause()

        # User scrolls up 4 rows before the restore runs.
        chat_view._expand_pending = True
        chat_view.scroll_to(y=top - 4, animate=False)
        await pilot.pause()
        await pilot.pause()
        chat_view._expand_pending = False

        # Counterfactual: where the anchor would sit if hydration never happened.
        expected_row = vr_pre - chat_view.scroll_offset.y
        chat_view._anchor_after_expand(widget, row_offset, top)
        await pilot.pause()
        await pilot.pause()
        actual_row = _anchor_screen_row(chat_view, widget)
        assert actual_row == expected_row, (
            f"anchor off by {actual_row - expected_row} rows: user scroll during the pass "
            f"was not composed with the hydration compensation"
        )
