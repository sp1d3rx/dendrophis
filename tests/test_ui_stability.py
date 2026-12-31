"""Focused regression tests for TUI screen lifecycle, interrupt cleanup, and markup safety."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from textual.app import App
from textual.widgets import Input, Label, OptionList

from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import (
    EventBus,
    StreamingStartedEvent,
    ToolCallStartEvent,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
)
from dendrophis.ui.screens.main import MainScreen
from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen
from dendrophis.ui.screens.model_switcher import ModelSwitcherScreen
from dendrophis.ui.screens.primer_screen import PrimerScreen
from dendrophis.ui.screens.session_picker import SessionPickerScreen
from dendrophis.ui.screens.tool_confirmation import ToolConfirmationScreen
from dendrophis.ui.widgets.chat.tool_result_widgets import RetryStatus
from dendrophis.ui.widgets.chat_view import ChatView
from dendrophis.ui.widgets.input_bar import FileAutocomplete, InputBar

pytestmark = [
        pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_ui,
]


class _StubContext:
    def __init__(self) -> None:
        self.token_count = 0
        self.token_pct = 0.0
        self.messages: list[dict[str, Any]] = []
        self.transcript: list[dict[str, Any]] = []
        self.appended_files: list[tuple[str, str]] = []

    def get_turn_count(self) -> int:
        return 0

    def append_file(self, path: str, content: str) -> None:
        self.appended_files.append((path, content))


class _StubSession:
    def __init__(self) -> None:
        self.config = DendrophisConfig()
        self.config.ui.sidebar.panels = []
        self.config.caching.pr_enabled = False
        self.context = _StubContext()
        self._skill_manager = None
        self.models: list[Any] = []
        self.models_are_fallback = False
        self.session_id = "abcdef1234567890"
        self.cancelled = False
        self.sent_messages: list[str] = []

    def load_project_primer(self) -> None:
        return None

    def cancel_streaming(self) -> None:
        self.cancelled = True

    async def send_message(self, text: str) -> None:
        self.sent_messages.append(text)


class _MainHarness(App[None]):
    def __init__(self, session: _StubSession, event_bus: EventBus) -> None:
        super().__init__()
        self._stub_session = session
        self._event_bus = event_bus
        self.main_screen: MainScreen | None = None

    def debug_log(self, message: str) -> None:
        pass

    def on_mount(self) -> None:
        self.main_screen = MainScreen(self._stub_session, self._event_bus)
        self.push_screen(self.main_screen)


class _BareApp(App[None]):
    pass


@pytest.fixture(autouse=True)
def _suppress_startup_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MainScreen, "_show_startup_hint", lambda self: None)


@pytest.mark.asyncio
@pytest.mark.tier1
async def test_interrupt_stops_watchdog_and_tool_call_timers() -> None:
    """Pressing Escape (action_interrupt) must stop the silence watchdog and tool timers."""
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = _StubSession()
    harness = _MainHarness(session, event_bus)

    try:
        async with harness.run_test() as pilot:
            await pilot.pause()
            screen = harness.main_screen
            assert screen is not None

            event_bus.publish(StreamingStartedEvent(user_message="run tool"))
            event_bus.publish(ToolCallStartEvent(index=0, id="call-0", name="bash"))
            await pilot.pause()

            assert screen._silence_watchdog is not None
            assert 0 in screen._tool_call_generating_timers

            screen.action_interrupt()
            await pilot.pause()

            assert session.cancelled is True
            assert screen._silence_watchdog is None
            assert screen._tool_call_generating_timers == {}
    finally:
        event_bus.shutdown(wait=False)


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_confirmation_cancelled_before_deferred_push_does_not_open_zombie_modal() -> None:
    """A confirmation cancelled before call_later runs must never push a zombie modal."""
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = _StubSession()
    harness = _MainHarness(session, event_bus)

    try:
        async with harness.run_test() as pilot:
            await pilot.pause()
            event_bus.publish(
                ToolConfirmationRequestEvent(
                    request_id="req-race-1",
                    tool_name="bash",
                    arguments='{"command": "echo hi"}',
                    reason="test",
                )
            )
            # Cancel immediately before the deferred call_later pushes the modal.
            event_bus.publish(ToolConfirmationCancelledEvent(request_id="req-race-1"))
            await pilot.pause()
            await pilot.pause()

            assert not isinstance(harness.screen, ToolConfirmationScreen)
    finally:
        event_bus.shutdown(wait=False)


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_autocomplete_select_with_trailing_newline_does_not_raise_index_error() -> None:
    """Selecting autocomplete when InputBar text ends in a newline must not crash with IndexError."""
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = _StubSession()
    harness = _MainHarness(session, event_bus)

    try:
        async with harness.run_test() as pilot:
            await pilot.pause()
            screen = harness.main_screen
            assert screen is not None

            input_bar = screen.query_one(InputBar)
            autocomplete = screen.query_one(FileAutocomplete)
            input_bar.text = "first line\n"
            input_bar.move_cursor((1, 0))
            autocomplete.set_suggestions(["README.md"], kind="file")

            screen.on_input_bar_select_autocomplete(InputBar.SelectAutocomplete())
            await pilot.pause()
            assert input_bar.text == "first line\n"
    finally:
        event_bus.shutdown(wait=False)


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_process_input_handles_unreadable_at_file_gracefully(tmp_path: Path) -> None:
    """Missing/unreadable @file paths must show a chat error instead of crashing _process_input."""
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = _StubSession()
    harness = _MainHarness(session, event_bus)

    try:
        async with harness.run_test() as pilot:
            await pilot.pause()
            screen = harness.main_screen
            assert screen is not None

            missing_path = tmp_path / "vanished.py"
            screen._process_input(InputBar.Submitted(text="inspect @vanished.py", file_paths=[missing_path]))
            await pilot.pause()

            chat_view = screen.query_one(ChatView)
            error_widgets = list(chat_view.query("ErrorMessage"))
            assert len(error_widgets) == 1
    finally:
        event_bus.shutdown(wait=False)


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_model_switcher_dismiss_during_fetch_does_not_crash() -> None:
    """Dismissing ModelSwitcherScreen while fetch_models is in flight must not raise NoMatches."""
    fetch_gate = asyncio.Event()

    class _SlowModelSession(_StubSession):
        async def fetch_models(self) -> None:
            await fetch_gate.wait()

    app = _BareApp()
    async with app.run_test() as pilot:
        screen = ModelSwitcherScreen(_SlowModelSession())
        await app.push_screen(screen)
        await pilot.pause()

        screen.action_dismiss_modal()
        await pilot.pause()
        fetch_gate.set()
        await pilot.pause()
        await asyncio.sleep(0.02)


@pytest.mark.asyncio
@pytest.mark.tier1
async def test_session_picker_preserves_search_query_after_async_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Typing a search filter before _load_sessions completes must filter the loaded sessions."""
    scan_gate = asyncio.Event()

    def _fake_scan(_sessions_dir: Path) -> list[dict[str, Any]]:
        return [
            {
                "session_id": "aaaa1111bbbb2222",
                "fork_name": "alpha",
                "model": "model-a",
                "preview": "fix alpha bug",
                "timestamp": "2026-01-01T00:00:00",
                "message_count": 3,
                "path": str(tmp_path / "a.json"),
            },
            {
                "session_id": "cccc3333dddd4444",
                "fork_name": "beta",
                "model": "model-b",
                "preview": "fix beta bug",
                "timestamp": "2026-01-02T00:00:00",
                "message_count": 2,
                "path": str(tmp_path / "b.json"),
            },
        ]

    sessions_dir = tmp_path / ".config" / "dendrophis" / "sessions"
    sessions_dir.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr("dendrophis.ui.screens.session_picker._scan_session_files", _fake_scan)

    original_to_thread = asyncio.to_thread

    async def _gated_to_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
        await scan_gate.wait()
        return await original_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _gated_to_thread)

    app = _BareApp()
    async with app.run_test() as pilot:
        screen = SessionPickerScreen(_StubSession())
        await app.push_screen(screen)
        await pilot.pause()

        screen.query_one("#session-search", Input).value = "beta"
        scan_gate.set()
        await pilot.pause()
        await asyncio.sleep(0.05)
        await pilot.pause()

        option_list = screen.query_one("#session-list", OptionList)
        assert option_list.option_count == 1
        assert option_list.get_option_at_index(0).id == str(tmp_path / "b.json")


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_memory_viewer_error_after_dismiss_does_not_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failing background gather after MemoryViewerScreen dismiss must not raise NoMatches."""
    fail_gate = asyncio.Event()

    async def _failing_to_thread(*_args: Any, **_kwargs: Any) -> Any:
        await fail_gate.wait()
        raise RuntimeError("db busy [SQLITE_BUSY]")

    monkeypatch.setattr(asyncio, "to_thread", _failing_to_thread)

    session = SimpleNamespace(memory_store=MagicMock(), event_bus=None)
    app = _BareApp()
    async with app.run_test() as pilot:
        screen = MemoryViewerScreen(session)
        await app.push_screen(screen)
        await pilot.pause()

        screen.dismiss()
        await pilot.pause()
        fail_gate.set()
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_primer_screen_save_error_keeps_screen_open() -> None:
    """If saving exclude patterns fails, PrimerScreen must stay open so the error is visible."""
    session = _StubSession()
    session.config_loader = MagicMock()
    session.config_loader.set_config_value.side_effect = OSError("read-only config")
    session.reload_config = MagicMock()

    app = _BareApp()
    async with app.run_test() as pilot:
        screen = PrimerScreen(session)
        await app.push_screen(screen)
        await pilot.pause()

        screen.query_one("#exclude-input", Input).value = "*.log, dist/*"
        screen._save_and_close()
        await pilot.pause()

        assert app.screen is screen
        status_text = str(screen.query_one("#status-label", Label).render())
        assert "Could not save exclude patterns" in status_text


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_retry_status_handles_bracketed_error_messages_without_markup_error() -> None:
    """RetryStatus must render bracketed error strings like '[429]' literally."""
    widget = RetryStatus("HTTP [429] [/red] rate limit [Errno 54]", delay=1.0)
    app = _BareApp()
    async with app.run_test() as pilot:
        await app.mount(widget)
        widget._tick()
        await pilot.pause()
        rendered = str(widget.render())
        assert "[429]" in rendered
        assert "[/red]" in rendered


@pytest.mark.tier1
def test_app_defers_session_load_until_push_main_screen() -> None:
    """--resume with missing API key must defer session load until MainScreen is pushed."""
    from dendrophis.ui.app import DendrophisApp

    app = DendrophisApp.__new__(DendrophisApp)
    app._session_path = "/tmp/saved-session.json"
    app._as_fork = False
    app._event_bus = EventBus()
    app._session = _StubSession()
    app._main_screen = None
    app._debug_widget = None
    scheduled_calls: list[tuple[Any, tuple[Any, ...]]] = []

    app.push_screen = MagicMock()
    app.call_later = lambda callback, *args: scheduled_calls.append((callback, args))

    try:
        app._push_main_screen()
        assert app._session_path is None
        assert any(
            callback == app._load_session_deferred and args == ("/tmp/saved-session.json",)
            for callback, args in scheduled_calls
        )
    finally:
        app._event_bus.shutdown(wait=False)
