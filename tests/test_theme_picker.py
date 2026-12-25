"""Tests for ThemePickerScreen: listing, preview, persistence, cancel-restore."""

from unittest.mock import MagicMock

import pytest

from dendrophis.config.schema import UIColors, UIConfig
from dendrophis.ui.app import CUSTOM_THEME_NAME
from dendrophis.ui.screens.theme_picker import ThemePickerScreen

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_ui,
]


def _make_session(theme: str = CUSTOM_THEME_NAME):
    session_mock = MagicMock()
    session_mock.config.ui = UIConfig(colors=UIColors(), theme=theme)
    return session_mock


@pytest.fixture
def picker_app():
    """A bare Textual App standing in for DendrophisApp.

    The picker only uses app.available_themes / app.theme, both provided by
    the base App; previewing the custom theme calls _apply_custom_theme, which
    we stub since it lives on DendrophisApp.
    """
    from textual.app import App

    app = App()
    app._apply_custom_theme = MagicMock()
    return app


class TestPickerList:
    async def test_lists_custom_first_then_builtins(self, picker_app):
        from textual.widgets import ListItem

        session_mock = _make_session()
        screen = ThemePickerScreen(session_mock)
        async with picker_app.run_test() as pilot:
            picker_app.push_screen(screen)
            await pilot.pause()

            theme_list = screen.query_one("#theme-picker-list")
            item_names = [item.name for item in theme_list.query(ListItem)]
            assert item_names[0] == CUSTOM_THEME_NAME
            builtin_names = sorted(picker_app.available_themes)
            assert sorted(item_names[1:]) == builtin_names

    async def test_active_theme_is_marked(self, picker_app):
        session_mock = _make_session(theme="dracula")
        screen = ThemePickerScreen(session_mock)
        async with picker_app.run_test() as pilot:
            picker_app.push_screen(screen)
            await pilot.pause()

            active_rows = screen.query(".theme-row-active")
            assert len(active_rows) == 1


class TestPickerActions:
    async def test_confirm_persists_and_reloads(self, picker_app):
        session_mock = _make_session()
        screen = ThemePickerScreen(session_mock)
        async with picker_app.run_test() as pilot:
            picker_app.push_screen(screen)
            await pilot.pause()

            screen._confirm("nord")

            session_mock.config_loader.set_config_value.assert_called_once_with(["ui", "theme"], "nord")
            session_mock.reload_config.assert_called_once()

    async def test_confirm_same_theme_skips_write(self, picker_app):
        session_mock = _make_session(theme="nord")
        screen = ThemePickerScreen(session_mock)
        async with picker_app.run_test() as pilot:
            picker_app.push_screen(screen)
            await pilot.pause()

            screen._confirm("nord")

            session_mock.config_loader.set_config_value.assert_not_called()
            session_mock.reload_config.assert_not_called()

    async def test_cancel_restores_previous_theme(self, picker_app):
        session_mock = _make_session(theme="dracula")
        screen = ThemePickerScreen(session_mock)
        async with picker_app.run_test() as pilot:
            picker_app.push_screen(screen)
            await pilot.pause()

            # Opening the picker live-previews the first row; reset the mock
            # so this test only observes the explicit preview + cancel below.
            picker_app._apply_custom_theme.reset_mock()

            # Simulate previewing another theme, then cancelling.
            screen._apply_preview("nord")
            assert picker_app.theme == "nord"

            screen.action_cancel()

            # Cancel restored the theme that was active when the picker opened.
            assert picker_app.theme == "dracula"

    async def test_preview_custom_theme_uses_session_colors(self, picker_app):
        session_mock = _make_session()
        screen = ThemePickerScreen(session_mock)
        async with picker_app.run_test() as pilot:
            picker_app.push_screen(screen)
            await pilot.pause()

            # Opening the picker live-previews the first row (custom); reset
            # and re-preview to observe an explicit call.
            picker_app._apply_custom_theme.reset_mock()
            screen._apply_preview(CUSTOM_THEME_NAME)

            picker_app._apply_custom_theme.assert_called_once_with(session_mock.config.ui.colors)


class TestThemeCommandDispatch:
    """Regression: /theme must route through BOTH MainScreen dispatchers.

    The TUI has two entry points — _process_input (typed commands) and
    _execute_slash_command (argument-less commands, skill clicks). The first
    wiring only patched the former, so /theme hit "Unknown command" in the
    latter. Both must open the picker.
    """

    def _build_screen(self):
        from dendrophis.ui.screens.main_commands import MainScreenCommands

        screen = MainScreenCommands()
        opened: list[bool] = []
        screen._open_theme_picker = lambda: opened.append(True)
        # The feedback path after a command does query_one(ChatView); stub it.
        screen.query_one = MagicMock()
        return screen, opened

    def test_execute_slash_command_opens_picker(self):
        screen, opened = self._build_screen()
        screen._execute_slash_command("/theme")
        assert opened == [True]

    def test_process_input_opens_picker(self):
        from dendrophis.ui.widgets.input_bar import InputBar

        screen, opened = self._build_screen()
        screen._process_input(InputBar.Submitted("/theme", []))
        assert opened == [True]

    def test_execute_slash_command_unknown_still_errors(self):
        """The unknown-command branch must keep working for real typos."""
        screen, opened = self._build_screen()
        screen._session = None  # no skill manager → unknown-command feedback
        screen._execute_slash_command("/definitely-not-a-command")
        assert opened == []


class TestUnifiedDispatchers:
    """The single dispatcher must handle arguments and feedback suppression."""

    def _build_screen(self):
        from unittest.mock import MagicMock

        from dendrophis.ui.screens.main_commands import MainScreenCommands

        screen = MainScreenCommands()
        screen._session = MagicMock()
        # Commands like /fresh emit context events through the bus; some
        # commands read state flags normally set by MainScreen.__init__.
        screen._event_bus = MagicMock()
        screen._is_compacting = False
        screen._streaming_cancelled = False
        chat_view_mock = MagicMock()
        screen.query_one = MagicMock(return_value=chat_view_mock)
        return screen, chat_view_mock

    @staticmethod
    def _messages(chat_view_mock) -> list[str]:
        return [call.args[0] for call in chat_view_mock.add_system_message.call_args_list]

    def test_set_without_argument_suppresses_success_feedback(self):
        screen, chat_view_mock = self._build_screen()
        screen._execute_slash_command("/set")
        messages = self._messages(chat_view_mock)
        assert any("Usage: /set" in message for message in messages)
        assert not any("executed" in message for message in messages)

    def test_set_passes_argument_preserving_case(self):
        screen, _chat_view_mock = self._build_screen()
        screen._session.context.replace_last_assistant.return_value = True
        screen._execute_slash_command("/set  KeepMyCAPS")
        screen._session.context.replace_last_assistant.assert_called_once_with("KeepMyCAPS")

    def test_fork_with_empty_context_suppresses_success_feedback(self):
        screen, chat_view_mock = self._build_screen()
        screen._session.context.messages = []
        screen._execute_slash_command("/fork branchname")
        messages = self._messages(chat_view_mock)
        assert any("Context is empty" in message for message in messages)
        assert not any("executed" in message for message in messages)
        screen._session.fork.assert_not_called()

    def test_fork_with_name_passes_case_preserved_label(self):
        screen, chat_view_mock = self._build_screen()
        screen._session.context.messages = [{"role": "user"}]
        screen._session.fork.return_value = "abcdef123456"
        screen.app = MagicMock()
        screen._execute_slash_command("/fork MyBranch")
        screen._session.fork.assert_called_once_with(name="MyBranch")
        assert any("MyBranch" in message for message in self._messages(chat_view_mock))

    async def test_every_builtin_routes_without_unknown_error(self):
        """No builtin may fall through to the unknown-command branch.

        Uses a real mounted MainScreen (mocked session/bus) because many
        commands touch screen state and widgets a bare mixin lacks.
        """
        from unittest.mock import MagicMock

        from textual.app import App

        from dendrophis.config.schema import UIColors, UIConfig
        from dendrophis.events.bus import EventBus
        from dendrophis.ui.screens.main import MainScreen

        session_mock = MagicMock()
        session_mock.context.messages = []
        # A real UIConfig so Sidebar/panels get valid layout values instead
        # of MagicMock garbage; a real fork id because _fork_command slices it.
        session_mock.config.ui = UIConfig(colors=UIColors())
        session_mock.fork.return_value = "abcdef123456"
        # _compact_context f-strings these into a compaction notice.
        session_mock.model = "test-model"
        session_mock.session_id = "sess1234"
        session_mock.context.token_count = 0
        screen = MainScreen(session=session_mock, event_bus=MagicMock(spec=EventBus))

        messages: list[str] = []
        app = App()
        # /origin calls DendrophisApp._update_title and /theme pushes the real
        # picker (which needs DendrophisApp internals); both are covered by
        # their dedicated dispatch tests, so stub them here. The sweep's job
        # is routing, not the handlers' full behavior.
        app._update_title = MagicMock()  # type: ignore[method-assign]
        screen._open_theme_picker = MagicMock()  # type: ignore[method-assign]
        async with app.run_test() as pilot:
            app.push_screen(screen)
            await pilot.pause()

            chat_view = screen.query_one("ChatView")
            original_add_system_message = chat_view.add_system_message

            def capture(message, *args, **kwargs):
                messages.append(str(message))

            chat_view.add_system_message = capture  # type: ignore[method-assign]
            for command_name in (
                "hello",
                "help",
                "clear",
                "fresh",
                "compact",
                "fork",
                "set",
                "origin",
                "export",
                "theme",
            ):
                messages.clear()
                screen._execute_slash_command(f"/{command_name}")
                await pilot.pause()
                assert not any("Unknown command" in message for message in messages), command_name

            chat_view.add_system_message = original_add_system_message  # type: ignore[method-assign]
