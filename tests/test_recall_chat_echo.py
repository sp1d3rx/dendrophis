"""/recall must give visible feedback in the chat view, not only the sidebar panel.

Regression: with no memory_association panel mounted (the default before
7f1cd8e), /recall appeared to do nothing at all — the association event had
no consumer and the command gave no chat-line echo or error.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.app import App
from textual.widgets import Static

from dendrophis.events import EventBus, MemoryAssociationEvent
from dendrophis.ui.screens.main import MainScreen
from dendrophis.ui.widgets.chat_view import ChatView

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_ui,
]


class FakeConfig:
    def __init__(self) -> None:
        self.ui = type(
            "UI",
            (),
            {
                "scrollback_limit": 100,
                "sidebar": type("Sidebar", (), {"position": "right", "width": 28, "panels": []})(),
            },
        )()
        self.caching = type("Caching", (), {"pr_enabled": False, "enabled": False})()


class FakeContext:
    def __init__(self) -> None:
        self.token_count = 1000

    def append_system(self, text: str) -> None:
        pass


class _SurfacedAssociation:
    memory_summary = "sticky latch regression"
    memory_content = "scroll-follow latch fix"
    memory_id = "abcdef1234567890"


class FakeSession:
    def __init__(self, event_bus: EventBus) -> None:
        self.config = FakeConfig()
        self.context = FakeContext()
        self._skill_manager = None
        self.recall_calls: list[str] = []
        self.next_association: object | None = _SurfacedAssociation()
        self.association_generator: object | None = object()

    def recall_memory(self, trigger: str = "") -> object | None:
        self.recall_calls.append(trigger)
        return self.next_association

    def load_project_primer(self):
        return None


class Harness(App):
    def __init__(self, session: FakeSession, event_bus: EventBus) -> None:
        super().__init__()
        self._fake_session = session
        self._event_bus = event_bus

    def debug_log(self, text: str) -> None:
        pass

    def on_mount(self) -> None:
        self.push_screen(MainScreen(self._fake_session, self._event_bus))


@pytest.fixture(autouse=True)
def _suppress_startup_hint():
    original_show_hint = MainScreen._show_startup_hint
    MainScreen._show_startup_hint = lambda self: None
    yield
    MainScreen._show_startup_hint = original_show_hint


@pytest.mark.asyncio
async def test_recall_echoes_association_into_chat() -> None:
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = FakeSession(event_bus)
    harness = Harness(session, event_bus)
    try:
        async with harness.run_test() as pilot:
            screen = pilot.app.screen_stack[-1]
            chat_view = screen.query_one(ChatView)

            screen._execute_slash_command("/recall latch")
            await pilot.pause()
            await asyncio.sleep(0.1)
            await pilot.pause()

            assert session.recall_calls == ["latch"]
            rendered_texts = [str(widget.render()) for widget in chat_view.query(Static)]
            assert any("sticky latch regression" in text for text in rendered_texts), (
                f"/recall produced no chat echo: {rendered_texts}"
            )
    finally:
        event_bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_recall_without_store_reports_visibly() -> None:
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = FakeSession(event_bus)
    session.next_association = None
    session.association_generator = None  # no memory store
    harness = Harness(session, event_bus)
    try:
        async with harness.run_test() as pilot:
            screen = pilot.app.screen_stack[-1]
            chat_view = screen.query_one(ChatView)

            screen._execute_slash_command("/recall")
            await pilot.pause()
            await asyncio.sleep(0.1)
            await pilot.pause()

            rendered_texts = [str(widget.render()) for widget in chat_view.query(Static)]
            assert any("no memor" in text.lower() for text in rendered_texts), (
                f"/recall with nothing to surface gave no visible feedback: {rendered_texts}"
            )
    finally:
        event_bus.shutdown(wait=False)
