"""Assistant bubble render path: cheap Static segments while streaming,
full CustomMarkdown trees (with copy buttons) swapped in at finalize."""

from __future__ import annotations

import pytest
from textual.app import App
from textual.widgets import Static
from textual.widgets.markdown import MarkdownFence

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.message_widgets import CopyCodeButton, CustomMarkdown


class _BubbleApp(App):
    def __init__(self, bubble: AssistantMessage) -> None:
        super().__init__()
        self._bubble = bubble

    def on_mount(self) -> None:
        self.mount(self._bubble)


async def _settle(pilot, rounds: int = 30) -> None:
    for _ in range(rounds):
        await pilot.pause()


@pytest.mark.asyncio
async def test_streaming_segments_are_statics() -> None:
    bubble = AssistantMessage(model_id="m", loading=False)
    app = _BubbleApp(bubble)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        bubble.append_delta("some **markdown** text")
        await pilot.pause()

        assert bubble._markdown_segments
        assert all(isinstance(segment, Static) for segment in bubble._markdown_segments)
        assert not any(isinstance(segment, CustomMarkdown) for segment in bubble._markdown_segments)


@pytest.mark.asyncio
async def test_finalize_swaps_segments_and_injects_copy_buttons() -> None:
    bubble = AssistantMessage(model_id="m", loading=False)
    app = _BubbleApp(bubble)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        bubble.append_delta("Here is code:\n\n```python\ndef foo():\n    return 42\n```\n\nDone.")
        bubble.finalize()
        await _settle(pilot)

        assert all(isinstance(segment, CustomMarkdown) for segment in bubble._markdown_segments)
        fences = [w for w in bubble.walk_children() if isinstance(w, MarkdownFence)]
        buttons = list(bubble.query(CopyCodeButton))
        assert len(fences) == 1
        assert len(buttons) == len(fences)
        assert "def foo()" in buttons[0]._code


@pytest.mark.asyncio
async def test_finalize_sync_race_flow_does_not_crash() -> None:
    """start -> deltas -> finish with no awaits between (replay-style flow)."""
    bubble = AssistantMessage(model_id="m", loading=False)
    app = _BubbleApp(bubble)
    async with app.run_test(size=(100, 40)) as pilot:
        # No pause between mount and deltas: segment mounts are still in flight.
        bubble.append_delta("text before\n\n```python\nx = 1\n```\n\ntext after")
        bubble.append_reasoning("thinking")
        bubble.append_delta("more text")
        bubble.finalize()
        await _settle(pilot)

        assert all(isinstance(segment, CustomMarkdown) for segment in bubble._markdown_segments)
        assert len(bubble._markdown_segments) >= 2  # text/reasoning/text segments
        buttons = list(bubble.query(CopyCodeButton))
        assert len(buttons) == 1


@pytest.mark.asyncio
async def test_multi_segment_finalize_swaps_all() -> None:
    bubble = AssistantMessage(model_id="m", loading=False)
    app = _BubbleApp(bubble)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        bubble.append_delta("first chunk")
        bubble.append_reasoning("reasoning block")
        bubble.append_delta("second chunk")
        bubble.finalize()
        await _settle(pilot)

        assert len(bubble._markdown_segments) == 2
        assert all(isinstance(segment, CustomMarkdown) for segment in bubble._markdown_segments)
        sources = [segment.source for segment in bubble._markdown_segments]
        assert "first chunk" in sources[0]
        assert "second chunk" in sources[1]
