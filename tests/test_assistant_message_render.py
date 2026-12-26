"""Assistant bubble render path: cheap Static segments while streaming,
full CustomMarkdown trees (with copy buttons) swapped in at finalize."""

from __future__ import annotations

import pytest
from textual.app import App
from textual.widgets import Static
from textual.widgets.markdown import MarkdownFence

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.message_widgets import CopyCodeButton, CustomMarkdown

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]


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


@pytest.mark.asyncio
async def test_replay_pre_mount_finalize_renders_latest_response_without_cancellation_race() -> None:
    """Replaying start/deltas/finalize before on_mount must not cancel the swap worker mid-flight."""
    from types import SimpleNamespace

    from dendrophis.ui.screens.main_events import MainScreenEventHandler
    from dendrophis.ui.widgets.chat_view import ChatView

    class _ReplayApp(App):
        def __init__(self, chat_view: ChatView) -> None:
            super().__init__()
            self._chat_view = chat_view

        def on_mount(self) -> None:
            self.mount(self._chat_view)

    class _NullDebug:
        def write(self, _line: str) -> None:
            pass

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "test"},
        {
            "role": "assistant",
            "reasoning_content": "checking the user prompt",
            "content": 'Noted - "test" received. What kind of test are you running?',
        },
    ]
    chat_view = ChatView(max_scrollback=200)
    app = _ReplayApp(chat_view)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        host = MainScreenEventHandler.__new__(MainScreenEventHandler)
        host._session = SimpleNamespace(context=SimpleNamespace(messages=messages, transcript=messages))
        host._debug_widget = _NullDebug()
        host._replay_context(chat_view)
        await _settle(pilot)

        bubbles = list(chat_view.query(AssistantMessage))
        assert len(bubbles) == 1
        latest_bubble = bubbles[0]
        assert isinstance(latest_bubble._markdown, CustomMarkdown)
        assert all(isinstance(segment, CustomMarkdown) for segment in latest_bubble._markdown_segments)
        assert 'Noted - "test" received.' in latest_bubble._markdown.source
        assert chat_view._at_bottom()


@pytest.mark.asyncio
async def test_chained_tool_calls_without_prose_do_not_mount_empty_markdown_widgets() -> None:
    """Reasoning + tool-call chains without prose must not leave empty CustomMarkdown segments."""
    bubble = AssistantMessage(model_id="m", loading=False)
    app = _BubbleApp(bubble)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        for step_index in range(6):
            call_identifier = f"call_{step_index}"
            bubble.append_reasoning(f"step {step_index} reasoning")
            bubble.add_tool_placeholder(step_index, "read", tool_call_id=call_identifier)
            bubble.add_inline_status(
                "read", "", '{"file_path": "a.py"}', index=step_index, tool_call_id=call_identifier
            )
            bubble.add_inline_result("read", '{"content": "ok"}', "", '{"file_path": "a.py"}', 0, call_identifier)
            await pilot.pause()

        bubble.append_reasoning("final reasoning")
        bubble.append_delta("Final answer after chained tools.")
        bubble.finalize()
        await _settle(pilot)

        assert len(bubble._markdown_segments) == 1
        assert isinstance(bubble._markdown_segments[0], CustomMarkdown)
        assert "Final answer after chained tools." in bubble._markdown_segments[0].source


@pytest.mark.asyncio
async def test_flatten_during_finalize_does_not_raise_mount_error() -> None:
    """Removing/flattening an AssistantMessage while md_finalize is in flight must exit cleanly."""
    from dendrophis.ui.widgets.chat.flattened_history import KEEP_WINDOW
    from dendrophis.ui.widgets.chat_view import ChatView

    chat_view = ChatView(max_scrollback=50)

    class _ChatHost(App):
        def on_mount(self) -> None:
            self.mount(chat_view)

    app = _ChatHost()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        chat_view.start_assistant_message(model_id="m", loading=False)
        chat_view.append_text_delta("segment one\n\n```python\nval = 1\n```")
        chat_view.add_tool_placeholder(0, "bash", tool_call_id="call_0")
        chat_view.append_text_delta("segment two\n\n```python\nval = 2\n```")
        chat_view.finish_assistant_message()
        # Immediately push past KEEP_WINDOW without pausing so flatten races md_finalize.
        for prompt_index in range(KEEP_WINDOW + 2):
            chat_view.add_user_message(f"prompt {prompt_index}")
        await _settle(pilot)
