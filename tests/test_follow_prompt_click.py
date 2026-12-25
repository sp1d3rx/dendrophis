"""End-to-end pilot test: the FollowPrompt banner must be clickable and snap to bottom."""

from __future__ import annotations

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.widgets import Static

from dendrophis.ui.widgets.chat.message_widgets import UserMessage
from dendrophis.ui.widgets.chat_view import ChatView, FollowPrompt

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]
MouseScrollUp = events.MouseScrollUp


class _TrackingChat(ChatView):
    """ChatView that records every follow check outcome."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.check_log: list[tuple[int, int, int, bool]] = []

    def _do_scroll(self) -> None:
        super()._do_scroll()
        self.check_log.append(
            (
                self.scroll_offset.y,
                self.virtual_size.height,
                self.size.height,
                self._at_bottom(),
            )
        )


class _ChatApp(App):
    def compose(self) -> ComposeResult:
        yield _TrackingChat()


@pytest.mark.asyncio
async def test_banner_click_snaps_to_bottom():
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(30):
            chat.mount(UserMessage(f"line {line_index} " + "x" * 30))
        await pilot.pause()

        # User scrolls up to read scrollback (wheel = explicit intent;
        # programmatic scroll_to is not, layout settling nudges scroll_y).
        # Called directly: post_message is async and would not have landed
        # before the follow check below.
        chat.on_mouse_scroll_up(
            MouseScrollUp(widget=chat, x=20, y=6, delta_x=0, delta_y=-1, button=0, shift=False, meta=False, ctrl=False)
        )
        chat.scroll_to(y=0, animate=False)
        await pilot.pause()
        assert chat.scroll_offset.y == 0

        # Content grows while scrolled up (a tool result is new output) -> banner appears
        chat.add_tool_result("bash", "some output", tool_call_id="call-1")
        await pilot.pause()
        assert chat._follow_prompt is not None
        banner = chat._follow_prompt
        assert banner.region.height > 0, "banner has no rendered region — unclickable"

        # Click it
        await pilot.click(FollowPrompt)
        await pilot.pause()
        assert chat._follow_prompt is None, "banner still showing after click"
        assert chat.scroll_offset.y > 0, "did not snap to bottom"


@pytest.mark.asyncio
async def test_banner_visible_while_scrolled_up():
    """Banner must remain in the visible region even as content grows below."""
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(30):
            chat.mount(UserMessage(f"line {line_index} " + "x" * 30))
        await pilot.pause()

        chat.on_mouse_scroll_up(
            MouseScrollUp(widget=chat, x=20, y=6, delta_x=0, delta_y=-1, button=0, shift=False, meta=False, ctrl=False)
        )
        chat.scroll_to(y=0, animate=False)
        await pilot.pause()
        chat.add_tool_result("bash", "some output", tool_call_id="call-1")  # new output while away
        await pilot.pause()

        banner = chat._follow_prompt
        assert banner is not None
        # Viewport is 12 tall; docked banner should sit inside it
        assert banner.region.y < 12, f"banner region {banner.region} outside viewport"

        # Grow more content; banner region must stay visible
        for line_index in range(10):
            chat.mount(Static(f"more {line_index}"))
        await pilot.pause()
        assert chat._follow_prompt is banner
        assert banner.region.y < 12, f"banner pushed out: {banner.region}"


@pytest.mark.asyncio
async def test_banner_absent_when_only_hydration_grows_content():
    """Scrolling up (hydration) is not new output: no banner without tokens.

    Hydration grows virtual_size by hundreds of rows while the user reads
    scrollback; that growth must never raise the "new output" banner.
    """
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(30):
            chat.add_user_message(f"line {line_index} " + "x" * 30)
            await pilot.pause()
        await pilot.pause()

        chat.on_mouse_scroll_up(
            MouseScrollUp(widget=chat, x=20, y=6, delta_x=0, delta_y=-1, button=0, shift=False, meta=False, ctrl=False)
        )
        chat.scroll_to(y=0, animate=False)
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()

        # Extra follow checks (what a resize or stale timer would do).
        chat._schedule_follow_check()
        await pilot.pause()
        await pilot.pause()
        chat._follow_scroll_end()
        await pilot.pause()

        assert chat._follow_prompt is None, "hydration growth raised the new-output banner"


@pytest.mark.asyncio
async def test_follow_continues_through_thought_bubble_reveal():
    """A thought bubble popping open must not break auto-follow.

    Regression: the bubble reveals via display:none->block with no text
    delta, so the delta-driven follow check never fired and the chat
    stopped tracking new content.
    """
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(20):
            chat.mount(UserMessage(f"line {line_index} " + "x" * 30))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()

        # Start streaming: bubble with thought content gets revealed
        chat.start_assistant_message(model_id="test", loading=False)
        bubble = chat._active_bubble
        assert bubble is not None
        await pilot.pause()  # let the bubble mount and lay out
        offset_before = chat.scroll_offset.y
        bubble.append_reasoning("thinking hard about the problem at hand")
        await pilot.pause(0.05)
        await pilot.pause(0.05)
        await pilot.pause(0.05)
        await pilot.pause(0.05)  # 0.05s flush timer fires; bubble reveals
        await pilot.pause()  # post-layout follow check runs

        # The bubble should now be visible and the view pinned to the bottom
        assert bubble._thought_bubble.styles.display == "block"
        assert chat.scroll_offset.y >= offset_before, f"scrolled backwards: {offset_before} -> {chat.scroll_offset.y}"
        assert chat._at_bottom(), (
            f"lost follow: offset={chat.scroll_offset.y}, "
            f"virtual={chat.virtual_size.height}, viewport={chat.size.height}"
        )
        assert chat._follow_prompt is None, "banner shown despite following"


@pytest.mark.asyncio
async def test_follow_continues_through_waiting_indicator():
    """Mounting the generating/waiting indicator must keep auto-follow."""
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(20):
            chat.mount(UserMessage(f"line {line_index} " + "x" * 30))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()

        chat.start_assistant_message(model_id="test", loading=True)
        bubble = chat._active_bubble
        assert bubble is not None
        await pilot.pause()  # let the bubble mount and lay out
        offset_before = chat.scroll_offset.y
        # Provider goes silent -> 'generating (Ns)' indicator mounts
        bubble.show_generating(3.0)
        await pilot.pause()
        await pilot.pause()
        await pilot.pause()

        assert chat.scroll_offset.y >= offset_before, f"scrolled backwards: {offset_before} -> {chat.scroll_offset.y}"
        assert chat._at_bottom(), (
            f"lost follow: offset={chat.scroll_offset.y}, "
            f"virtual={chat.virtual_size.height}, viewport={chat.size.height}"
        )
        assert chat._follow_prompt is None


@pytest.mark.asyncio
async def test_follow_continues_through_tool_call_widgets():
    """Tool placeholder, execution status, and inline result must keep follow."""
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(20):
            chat.mount(UserMessage(f"line {line_index} " + "x" * 30))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()

        chat.start_assistant_message(model_id="test", loading=False)
        bubble = chat._active_bubble
        assert bubble is not None
        await pilot.pause()
        offset_before = chat.scroll_offset.y

        # 1. Tool call starts streaming: placeholder status line mounts
        chat.add_tool_placeholder(index=0, tool_name="bash", tool_call_id="call-1")
        await pilot.pause()
        await pilot.pause()
        assert chat.scroll_offset.y >= offset_before, "placeholder broke follow"
        assert chat._at_bottom(), "lost follow after placeholder"

        offset_after_placeholder = chat.scroll_offset.y
        # 2. Execution starts: status relabeled / new line mounted
        chat.add_tool_status("bash", "running command", '{"command": "ls"}', index=0, tool_call_id="call-1")
        await pilot.pause()
        await pilot.pause()
        assert chat.scroll_offset.y >= offset_after_placeholder, "status broke follow"
        assert chat._at_bottom(), "lost follow after tool status"

        offset_after_status = chat.scroll_offset.y
        # 3. Tool result arrives: inline result widget mounts
        chat.add_tool_result("bash", "file1.txt\nfile2.txt", "ran ls", '{"command": "ls"}', tool_call_id="call-1")
        await pilot.pause()
        await pilot.pause()
        assert chat.scroll_offset.y >= offset_after_status, "result broke follow"
        assert chat._at_bottom(), "lost follow after tool result"
        assert chat._follow_prompt is None


@pytest.mark.asyncio
async def test_follow_continues_through_async_markdown_render():
    """Markdown renders via an async worker; follow must survive the late growth."""
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(20):
            chat.mount(UserMessage(f"line {line_index} " + "x" * 30))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()

        chat.start_assistant_message(model_id="test", loading=False)
        bubble = chat._active_bubble
        assert bubble is not None
        await pilot.pause()
        offset_before = chat.scroll_offset.y

        # Stream a long response: text accumulates, markdown renders async.
        # The render worker is async, so give it generous time even under
        # load — a fixed short pause races the worker's completion.
        chat.append_text_delta("Here is a detailed answer. " * 30)
        for _ in range(20):
            await pilot.pause(0.05)
            if chat.scroll_offset.y + chat.size.height >= chat.virtual_size.height:
                break

        assert chat.scroll_offset.y >= offset_before, "markdown render broke follow"
        assert chat._at_bottom(), (
            f"lost follow after async markdown: offset={chat.scroll_offset.y}, "
            f"virtual={chat.virtual_size.height}, viewport={chat.size.height}"
        )
        assert chat._follow_prompt is None


@pytest.mark.asyncio
async def test_scroll_away_stops_follow_during_stream():
    """User scrolling up mid-stream must stop follow; reveals must not yank back.

    Regression: _follow_if_streaming scrolled unconditionally during active
    turns, so a tool result or thought reveal yanked the user back down.
    """
    app = _ChatApp()
    async with app.run_test(size=(40, 12)) as pilot:
        chat = app.query_one(ChatView)
        for line_index in range(20):
            chat.mount(UserMessage(f"line {line_index} " + "x" * 30))
        await pilot.pause()
        chat.scroll_end(animate=False)
        await pilot.pause()

        # User scrolls up to read scrollback mid-stream (wheel = explicit
        # user intent; programmatic scroll_to is NOT treated as such because
        # layout settling nudges scroll_y on its own during streaming).
        # Called directly so the intent lands before the streaming reveals.
        chat.on_mouse_scroll_up(
            MouseScrollUp(widget=chat, x=20, y=6, delta_x=0, delta_y=-1, button=0, shift=False, meta=False, ctrl=False)
        )
        chat.scroll_to(y=0, animate=False)
        await pilot.pause()
        assert chat._user_scrolled_away is True

        # Streaming continues: reveals must NOT yank the view back down
        chat.start_assistant_message(model_id="test", loading=False)
        bubble = chat._active_bubble
        assert bubble is not None
        await pilot.pause()
        bubble.show_generating(3.0)
        await pilot.pause()
        await pilot.pause()
        assert chat.scroll_offset.y == 0, f"yanked back: offset={chat.scroll_offset.y}"
        # A status line is not new output: no banner yet.
        assert chat._follow_prompt is None, "banner shown without new tokens"

        # Non-reasoning tokens arrive while away -> banner appears.
        chat.append_text_delta("the answer")
        chat._do_scroll()  # deterministic stand-in for the throttle timer
        await pilot.pause()
        assert chat._follow_prompt is not None, "banner should show once tokens arrive while away"

        # Returning to the bottom via the user path (banner click / input
        # focus -> snap_to_latest) re-arms follow
        chat.snap_to_latest()
        await pilot.pause()
        assert chat._user_scrolled_away is False
        assert chat._follow_prompt is None
