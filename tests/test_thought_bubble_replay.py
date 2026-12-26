"""Regression: reasoning must survive the save -> load -> replay round trip.

ThoughtBubble.on_mount previously ran its is_mounted-guarded flush and display
update while is_mounted was still False (Textual sets the flag only after Mount
dispatch completes), so a bubble that received its text before mounting —
session replay appends everything synchronously — kept a blank body forever.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from textual.app import App

from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.manager import ContextManager
from dendrophis.session.chat import SessionStats
from dendrophis.session.persister import SessionPersister
from dendrophis.ui.screens.main_events import MainScreenEventHandler
from dendrophis.ui.widgets.chat.message_widgets import ThoughtBubble
from dendrophis.ui.widgets.chat_view import ChatView

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_session,
    pytest.mark.subsystem_ui,
]


class _ChatApp(App):
    def __init__(self, chat: ChatView) -> None:
        super().__init__()
        self._chat = chat

    def on_mount(self) -> None:
        self.mount(self._chat)


class _Dbg:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, line: str) -> None:
        self.lines.append(line)


async def _settle(pilot, rounds: int = 40) -> None:
    for _ in range(rounds):
        await pilot.pause()


def _body_text(bubble: ThoughtBubble) -> str:
    from textual.widgets import Static

    return str(bubble.query_one("#thought-text", Static).render())


@pytest.mark.asyncio
async def test_replay_restores_reasoning_text(tmp_path) -> None:
    config = DendrophisConfig()
    ctx = ContextManager(config)
    ctx.append_user("question one")
    ctx.append_assistant("answer one", reasoning_content="some reasoning text here")
    ctx.append_user("question two")
    ctx.append_assistant("answer two", reasoning_content="more reasoning text")
    persister = SessionPersister(context=ctx, stats=SessionStats(), config=config)
    path = persister.save(session_id="repro1234", session_file=tmp_path / "session-repro.json.xz")
    assert path is not None

    ctx2 = ContextManager(DendrophisConfig())
    loader = SessionPersister(context=ctx2, stats=SessionStats(), config=DendrophisConfig())
    summary, _, _ = loader.load(str(path))
    assert summary is not None

    chat = ChatView(max_scrollback=200)
    app = _ChatApp(chat)
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        host = MainScreenEventHandler.__new__(MainScreenEventHandler)
        host._session = SimpleNamespace(context=ctx2)
        host._debug_widget = _Dbg()
        host._replay_context(chat)
        await _settle(pilot)

        assert host._debug_widget.lines == []
        bubbles = list(chat.query(ThoughtBubble))
        assert len(bubbles) == 2
        # Finalized bubbles rest collapsed with zero child widgets (1 task instead of 3).
        assert all(bubble._collapsed for bubble in bubbles)
        assert all(len(bubble.children) == 0 for bubble in bubbles)
        assert "expand" in str(bubbles[0].render())

        # Expanding mounts the body widget and shows the restored reasoning text.
        bubbles[0].on_click()
        bubbles[1].on_click()
        await _settle(pilot, rounds=10)
        assert bubbles[0]._collapsed is False
        assert _body_text(bubbles[0]) == "some reasoning text here"
        assert _body_text(bubbles[1]) == "more reasoning text"


@pytest.mark.asyncio
async def test_live_streaming_reasoning_still_renders() -> None:
    """The live flow (text arrives after mount) must be unaffected by the fix."""
    from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage

    bubble = AssistantMessage(model_id="m", loading=False)

    class _BubbleApp(App):
        def on_mount(self) -> None:
            self.mount(bubble)

    app = _BubbleApp()
    async with app.run_test(size=(100, 40)) as pilot:
        await pilot.pause()
        bubble.append_reasoning("live reasoning text")
        await _settle(pilot, rounds=10)
        thought = bubble.query_one(ThoughtBubble)
        assert "live reasoning text" in _body_text(thought)
