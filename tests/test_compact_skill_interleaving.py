"""Repro: skill-panel click during an in-flight manual compaction.

Hypothesis under test: clicking a skill while /compact runs disturbs the
compaction worker or its completion rendering ("it forgets it was compacting").

Uses the real EventBus so CompactionStarted/Completed events reach the
MainScreen @listen render handlers exactly as in production.
"""

from __future__ import annotations

import asyncio

import pytest
from textual.app import App
from textual.widgets import Static

from dendrophis.events import (
    CompactionCompletedEvent,
    CompactionStartedEvent,
    EventBus,
)
from dendrophis.ui.screens.main import MainScreen
from dendrophis.ui.widgets.chat_view import ChatView
from dendrophis.ui.widgets.panels.skills_panel import SkillsPanel

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_skills,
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
        self.messages: list[dict] = []

    def append_user(self, text: str, images=None) -> None:
        self.messages.append({"role": "user", "content": text})


class FakeSkill:
    name = "py-style"
    description = "Python style guide"


class FakeSkillManager:
    def __init__(self) -> None:
        self._all_skills = {"py-style": FakeSkill()}
        self.active_skills: dict = {}

    def _resolve_name(self, name: str) -> str:
        return name

    def get_skill(self, name: str):
        return self._all_skills.get(name)

    def list_skills(self):
        return sorted(self._all_skills.keys())

    def activate(self, name: str, args=None) -> bool:
        if name in self._all_skills:
            self.active_skills[name] = self._all_skills[name]
            return True
        return False

    def get_instructions(self) -> str:
        return "fake skill instructions"


class FakeSession:
    def __init__(self, event_bus: EventBus) -> None:
        self.config = FakeConfig()
        self.context = FakeContext()
        self._skill_manager = FakeSkillManager()
        self._event_bus = event_bus
        self.compact_started = asyncio.Event()
        self.compact_release = asyncio.Event()
        self.compact_finished = False
        self.compact_cancelled = False

    async def send_message(self, text: str) -> None:
        await asyncio.sleep(0.2)

    async def compact(self) -> dict:
        """Mimic compactor.compact(): publish start, do slow work, publish done."""
        self._event_bus.publish(CompactionStartedEvent(original_token_count=50_000, threshold=40_000))
        self.compact_started.set()
        try:
            await self.compact_release.wait()
        except asyncio.CancelledError:
            self.compact_cancelled = True
            raise
        self.compact_finished = True
        self._event_bus.publish(
            CompactionCompletedEvent(
                previous_token_count=50_000,
                new_token_count=10_000,
                tokens_reclaimed=40_000,
                summary="fake summary",
            )
        )
        return {"compacted": True, "messages_compacted": 3, "summary": "fake summary"}

    def load_project_primer(self) -> None:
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


async def _drive_repro(pilot, session: FakeSession) -> None:
    screen = pilot.app.screen_stack[-1]

    # Kick off manual compaction like /compact does.
    screen._compact_context()
    await asyncio.wait_for(session.compact_started.wait(), timeout=2)
    await pilot.pause()

    chat_view = screen.query_one(ChatView)
    texts_after_start = [str(widget.render()) for widget in chat_view.query(Static)]
    assert any("compact" in text for text in texts_after_start), f"no compaction start rendered: {texts_after_start}"

    # Simulate clicking a skill in the skills panel mid-compaction.
    screen.post_message(SkillsPanel.SkillClicked(skill_name="py-style"))
    await pilot.pause()
    await pilot.pause()

    # Release the slow compaction and let everything settle.
    session.compact_release.set()
    for _ in range(40):
        await pilot.pause()
        if session.compact_finished:
            break
        await asyncio.sleep(0.05)

    assert not session.compact_cancelled, "compaction worker was cancelled by skill click"
    assert session.compact_finished, "compaction never completed after skill click"

    from dendrophis.ui.widgets.chat.tool_result_widgets import ToolResultMessage

    result_widgets = list(chat_view.query(ToolResultMessage))
    rendered_headers = [str(widget.render()) for widget in result_widgets]
    assert any("50,000 → 10,000" in header for header in rendered_headers), (
        f"compaction result header not rendered after skill click: {rendered_headers}"
    )
    assert any(widget._full_output_content == "fake summary" for widget in result_widgets)
    for result_widget in result_widgets:
        if result_widget._tool_name == "compact_context":
            result_widget.on_click()
    await pilot.pause()
    rendered_texts = [str(widget.render()) for widget in chat_view.query(Static)]
    assert any("fake summary" in text for text in rendered_texts), (
        f"expanded compaction result not rendered after click: {rendered_texts}"
    )


@pytest.mark.asyncio
async def test_send_message_during_compaction_does_not_cancel_it() -> None:
    """Regression: sending a prompt used to silently kill an in-flight compaction.

    Textual's worker manager is app-wide; the compaction worker sharing the
    default exclusive group with send_message meant a new prompt cancelled the
    compaction coroutine mid-summarize (CancelledError bypasses the except
    Exception handler), orphaning the 'Calling tool: compact_context' widget
    and losing the compaction entirely.
    """
    original_show_hint = MainScreen._show_startup_hint
    MainScreen._show_startup_hint = lambda self: None
    try:
        event_bus = EventBus()
        event_bus.set_event_loop(asyncio.get_running_loop())
        session = FakeSession(event_bus)
        harness = Harness(session, event_bus)
        async with harness.run_test() as pilot:
            screen = pilot.app.screen_stack[-1]
            screen._compact_context()
            await asyncio.wait_for(session.compact_started.wait(), timeout=2)

            # User sends a prompt while compaction is still running.
            from dendrophis.ui.widgets.input_bar import InputBar

            screen._process_input(InputBar.Submitted("hello there", []))
            await pilot.pause()

            session.compact_release.set()
            for _ in range(40):
                await pilot.pause()
                if session.compact_finished or session.compact_cancelled:
                    break
                await asyncio.sleep(0.05)

            assert not session.compact_cancelled, "send_message cancelled the in-flight compaction"
            assert session.compact_finished, "compaction never completed after send_message"
    finally:
        MainScreen._show_startup_hint = original_show_hint


@pytest.mark.asyncio
async def test_second_compact_while_busy_is_rejected() -> None:
    original_show_hint = MainScreen._show_startup_hint
    MainScreen._show_startup_hint = lambda self: None
    try:
        event_bus = EventBus()
        event_bus.set_event_loop(asyncio.get_running_loop())
        session = FakeSession(event_bus)
        harness = Harness(session, event_bus)
        async with harness.run_test() as pilot:
            screen = pilot.app.screen_stack[-1]
            chat_view = screen.query_one(ChatView)

            screen._compact_context()
            await asyncio.wait_for(session.compact_started.wait(), timeout=2)

            screen._compact_context()  # second /compact while first is in flight
            await pilot.pause()

            rendered_texts = [str(widget.render()) for widget in chat_view.query(Static)]
            assert any("already in progress" in text for text in rendered_texts), rendered_texts

            session.compact_release.set()
            for _ in range(40):
                await pilot.pause()
                if session.compact_finished:
                    break
                await asyncio.sleep(0.05)
            assert screen._is_compacting is False, "busy guard never released"
    finally:
        MainScreen._show_startup_hint = original_show_hint


@pytest.mark.asyncio
async def test_skill_click_during_compaction_does_not_cancel() -> None:
    original_show_hint = MainScreen._show_startup_hint
    MainScreen._show_startup_hint = lambda self: None  # avoid thread worker touching config_loader
    try:
        event_bus = EventBus()
        event_bus.set_event_loop(asyncio.get_running_loop())
        session = FakeSession(event_bus)
        harness = Harness(session, event_bus)
        async with harness.run_test() as pilot:
            await _drive_repro(pilot, session)
    finally:
        MainScreen._show_startup_hint = original_show_hint
