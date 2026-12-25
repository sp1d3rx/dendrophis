"""Tests for DendrophisApp._apply_colors theme selection.

Explicit selection, no inference: ``ui.theme`` names the active theme —
``"dendrophis-custom"`` builds a Theme from ``ui.colors``, any other value
must name one of Textual's built-in themes.

Regression: the original implementation called
``self.stylesheet.update_variables(...)``, an attribute that has never
existed on Textual's App/Stylesheet, so the call always raised AttributeError
and the broad except silently dropped every custom color.
"""

from unittest.mock import MagicMock

import pytest

from dendrophis.config.schema import UIColors, UIConfig
from dendrophis.ui.app import CUSTOM_THEME_NAME, DendrophisApp

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_ui,
]


def _make_session(**ui_fields):
    """A session mock whose config.ui carries the given UI fields."""
    ui_defaults = {"colors": UIColors(), "theme": CUSTOM_THEME_NAME}
    ui_defaults.update(ui_fields)
    session_mock = MagicMock()
    session_mock.config.ui = UIConfig(**ui_defaults)
    return session_mock


class TestCustomThemeActivation:
    async def test_custom_theme_name_activates_colors_theme(self):
        from textual.app import App

        app = App()
        # No stub: exercise the real activation path. The helpers only use
        # register_theme/self.theme (plus debug_log for the fallback), all of
        # which we bind from DendrophisApp onto the bare App stub.
        app._apply_custom_theme = DendrophisApp._apply_custom_theme.__get__(app)
        app.debug_log = DendrophisApp.debug_log.__get__(app)
        async with app.run_test():
            session_mock = _make_session(
                colors=UIColors(
                    primary="#FF0000",
                    secondary="#00FF00",
                    success="#0000FF",
                    warning="#123456",
                    danger="#654321",
                    surface="#101418",
                    text="#E0E0E0",
                    neutral="#ABCDEF",
                )
            )
            app._session = session_mock

            DendrophisApp._apply_colors(app)

            assert app.theme == CUSTOM_THEME_NAME
            theme = app.get_theme(CUSTOM_THEME_NAME)
            assert theme is not None
            assert theme.primary == "#FF0000"
            assert theme.secondary == "#00FF00"
            assert theme.error == "#654321"  # danger maps to error
            # Derived variables the tcss files reference ($panel-darken-2,
            # $text-muted) ride along, pre-blended to hex (the CSS tokenizer
            # rejects darken()/lighten() suffixes in variable values).
            assert theme.variables["panel-darken-2"] == "#0E1215"
            assert theme.variables["panel-lighten-1"] == "#1B1F23"
            assert theme.variables["text-muted"] == "#E0E0E0 60%"


class TestThemeSelection:
    async def test_builtin_theme_name_applies_directly(self):
        from textual.app import App

        app = App()
        async with app.run_test():
            app._session = _make_session(theme="dracula")

            DendrophisApp._apply_colors(app)

            assert app.theme == "dracula"

    async def test_custom_theme_name_delegates_to_custom_helper(self):
        from textual.app import App

        app = App()
        app._apply_custom_theme = MagicMock()  # selection-only test: stub the heavy path
        async with app.run_test():
            app._session = _make_session(theme=CUSTOM_THEME_NAME)

            DendrophisApp._apply_colors(app)

            app._apply_custom_theme.assert_called_once()

    async def test_unknown_theme_keeps_current_and_logs(self):
        from textual.app import App

        app = App()
        app.debug_log = MagicMock()
        async with app.run_test():
            original_theme = app.theme
            app._session = _make_session(theme="definitely-not-a-theme")

            DendrophisApp._apply_colors(app)

            assert app.theme == original_theme
            app.debug_log.assert_called_once()

    async def test_invalid_colors_fall_back_without_raising(self):
        from textual.app import App

        class ExplodingUI:
            colors = property(lambda self: (_ for _ in ()).throw(RuntimeError("no colors")))

        app = App()
        app.debug_log = MagicMock()  # DendrophisApp method the fallback path uses
        async with app.run_test():
            session_mock = MagicMock()
            # NOTE: do not set attributes on type(MagicMock()): that is the
            # shared MagicMock class and would poison every other mock.
            session_mock.config.ui = ExplodingUI()
            app._session = session_mock

            DendrophisApp._apply_colors(app)  # must not raise
            app.debug_log.assert_called_once()
