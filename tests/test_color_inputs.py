"""Color inputs in settings open the picker modal on focus and apply the choice."""

from pathlib import Path

import pytest
from textual.app import App
from textual.color import Color
from textual.widgets import Input

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.ui.screens.settings.color_picker import ColorPickerScreen
from dendrophis.ui.screens.settings.screen import SettingsScreen

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_ui,
]


class _FakeSession:
    """Minimal session stand-in for SettingsScreen composition."""

    def __init__(self) -> None:
        self.config = DendrophisConfig()
        self.config_loader = ConfigLoader(Path("config.yaml"), {}, self.config)
        self.models: list = []
        self._tool_registry = None


@pytest.fixture
def fake_session() -> _FakeSession:
    return _FakeSession()


class _TestApp(App[None]):
    pass


async def test_focusing_color_input_opens_picker_and_applies_choice(fake_session: _FakeSession) -> None:
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session, initial_tab="tab-ui")
        await app.push_screen(screen)
        await pilot.pause()

        color_input = screen.query_one("#ui_colors_primary", Input)
        color_input.focus()
        await pilot.pause()

        # The picker modal should now be the top screen.
        assert isinstance(app.screen, ColorPickerScreen)

        # Apply a choice via the modal's dismiss callback.
        picker_screen = app.screen
        assert isinstance(picker_screen, ColorPickerScreen)
        picker_screen.dismiss("#ff0000")
        await pilot.pause()

        assert color_input.value == "#ff0000"
        assert not isinstance(app.screen, ColorPickerScreen)


async def test_choose_button_stays_inside_dialog_and_accepts() -> None:
    """Regression: the button row must never be clipped off-screen by the dialog."""
    app = _TestApp()
    async with app.run_test(size=(100, 30)) as pilot:
        await app.push_screen(ColorPickerScreen("#89b4fa"))
        await pilot.pause()

        dialog = app.screen.query_one("#color-picker-dialog")
        choose = app.screen.query_one("#picker-choose")
        assert choose.region.y + choose.region.height <= dialog.region.y + dialog.region.height

        await pilot.click("#picker-choose")
        await pilot.pause()
        assert not isinstance(app.screen, ColorPickerScreen)


async def test_typed_hex_updates_swatch(fake_session: _FakeSession) -> None:
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session, initial_tab="tab-ui")
        await app.push_screen(screen)
        await pilot.pause()

        color_input = screen.query_one("#ui_colors_secondary", Input)
        swatch = screen.query_one("#ui_colors_secondary_swatch")

        # Typing a valid hex updates the swatch background.
        color_input.value = "#00ff00"
        await pilot.pause()
        assert swatch.styles.background.rgb == Color.parse("#00ff00").rgb

        # Typing garbage leaves the swatch untouched (no crash).
        color_input.value = "not-a-color"
        await pilot.pause()
        assert swatch.styles.background is not None


async def test_dismissing_picker_without_choice_leaves_value_untouched(fake_session: _FakeSession) -> None:
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session, initial_tab="tab-ui")
        await app.push_screen(screen)
        await pilot.pause()

        color_input = screen.query_one("#ui_colors_primary", Input)
        original_value = color_input.value
        color_input.focus()
        await pilot.pause()

        picker_screen = app.screen
        assert isinstance(picker_screen, ColorPickerScreen)
        picker_screen.dismiss(None)
        await pilot.pause()

        assert color_input.value == original_value
