"""Regression: the reasoning bubble must not flicker while it lengthens.

Two races used to fight the growing ThoughtBubble on fast models:

1. The bubble's own viewport. ``_flush_thought`` called ``scroll_end`` right
   after ``body.update()``, but ``virtual_size`` is stale until the next layout
   pass, so the scroll landed above the true bottom by however many lines the
   text had just grown. The newest reasoning sat below the fold until the
   following flush pulled it back — a visible jump every flush while the bubble
   lengthened. The scroll is now corrected after layout, where geometry is fresh.

2. The chat's auto-follow. Delta-driven and reveal-driven scrolls fired
   immediately (out of phase with the layout pass that grows the content), each
   reading stale geometry. Follow is now a single coalesced post-layout check
   that always lands on the true bottom.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.app import App

from dendrophis.ui.widgets.chat.message_widgets import ThoughtBubble
from dendrophis.ui.widgets.chat_view import ChatView

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]


class _BubbleApp(App):
    def __init__(self, bubble: ThoughtBubble) -> None:
        super().__init__()
        self._bubble = bubble

    def on_mount(self) -> None:
        self.mount(self._bubble)


class _ChatApp(App):
    def __init__(self, chat: ChatView) -> None:
        super().__init__()
        self._chat = chat

    def on_mount(self) -> None:
        self.mount(self._chat)


def _at_own_bottom(bubble: ThoughtBubble) -> bool:
    return bubble.scroll_offset.y + bubble.size.height >= bubble.virtual_size.height


@pytest.mark.asyncio
async def test_schedule_bottom_scroll_defers_a_post_layout_correction() -> None:
    """The flush pins the viewport via a correction that runs after layout."""
    bubble = ThoughtBubble()
    app = _BubbleApp(bubble)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        scheduled: list[object] = []
        original = bubble.call_after_refresh
        bubble.call_after_refresh = lambda callback, *a, **k: (  # type: ignore[method-assign]
            scheduled.append(callback),
            original(callback, *a, **k),
        )[1]

        bubble.append_text("line one\nline two\nline three\n")
        await asyncio.sleep(0.15)  # let the 0.10s flush timer fire
        await pilot.pause()

        # A correction was queued for after the layout pass.
        assert bubble._correct_bottom_scroll in scheduled
        # And it has run by now, leaving the bubble pinned to its newest line.
        assert bubble._bottom_scroll_pending is False
        assert _at_own_bottom(bubble)


@pytest.mark.asyncio
async def test_bubble_stays_pinned_to_newest_line_while_lengthening() -> None:
    """Fast streaming: after each flush the bubble shows its newest line."""
    bubble = ThoughtBubble()
    app = _BubbleApp(bubble)
    async with app.run_test(size=(60, 20)) as pilot:
        await pilot.pause()
        last_token = ""
        for token_index in range(120):
            last_token = f"tok{token_index}"
            bubble.append_text(f"{last_token} reasoning " + "x" * 20 + "\n")
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)  # final flush + post-layout correction
        for _ in range(6):
            await pilot.pause()

        assert bubble._total_chars > 0
        assert _at_own_bottom(bubble), (
            f"bubble left above its bottom: offset={bubble.scroll_offset.y} "
            f"virtual={bubble.virtual_size.height} viewport={bubble.size.height}"
        )
        # The newest reasoning is in the rendered body and scrolled into view.
        body_text = str(bubble.query_one("#thought-text").render())
        assert last_token in body_text


@pytest.mark.asyncio
async def test_chat_follows_reasoning_stream_without_banner() -> None:
    """Chat-level: a fast reasoning stream keeps the view pinned, no banner."""
    chat = ChatView(max_scrollback=200)
    app = _ChatApp(chat)
    async with app.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        chat.start_assistant_message(model_id="fast", loading=False)
        await pilot.pause()
        for token_index in range(200):
            chat.append_reasoning_delta(f"t{token_index} " + "w" * 5 + "\n")
            await asyncio.sleep(0.004)
        await asyncio.sleep(0.2)
        for _ in range(6):
            await pilot.pause()

        assert chat._at_bottom(), (
            f"chat lost follow: offset={chat.scroll_offset.y} "
            f"virtual={chat.virtual_size.height} viewport={chat.size.height}"
        )
        assert chat._follow_prompt is None, "banner flashed during followed stream"
