"""Settings screen layout: bottom fields must be reachable and not covered by buttons.

Regression test for the docked-footer overlap bug where the last fields of a tab
(e.g. Visual Threshold (chars)) were hidden under the Save/Cancel button row.
"""

from pathlib import Path

import pytest
from textual.app import App
from textual.containers import VerticalScroll
from textual.widgets import Input, TabbedContent, TextArea

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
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


def _assert_no_footer_overlap(screen: SettingsScreen) -> None:
    tabbed_region = screen.query_one(TabbedContent).region
    footer_region = screen.query_one("#settings-footer").region
    assert tabbed_region.y + tabbed_region.height <= footer_region.y, (
        f"TabbedContent {tabbed_region} overlaps footer {footer_region}"
    )


async def test_llm_tab_last_field_reachable_at_scroll_bottom(fake_session: _FakeSession) -> None:
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session, initial_tab="tab-llm")
        await app.push_screen(screen)
        await pilot.pause()

        _assert_no_footer_overlap(screen)

        scroll = screen.query_one("#tab-llm VerticalScroll", VerticalScroll)
        scroll.scroll_end(animate=False)
        await pilot.pause()

        last_input = screen.query_one("#llm_visual_threshold_chars", Input)
        input_region = last_input.region
        viewport_region = scroll.region
        assert viewport_region.y <= input_region.y, f"Input {input_region} above viewport {viewport_region}"
        assert input_region.y + input_region.height <= viewport_region.y + viewport_region.height, (
            f"Input {input_region} below viewport bottom {viewport_region}"
        )


async def test_yaml_tab_editor_not_collapsed_or_overlapped(fake_session: _FakeSession) -> None:
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session, initial_tab="tab-yaml")
        await app.push_screen(screen)
        await pilot.pause()

        _assert_no_footer_overlap(screen)

        editor = screen.query_one("#config-editor", TextArea)
        assert editor.region.height > 5, f"YAML editor collapsed to {editor.region.height} rows"
