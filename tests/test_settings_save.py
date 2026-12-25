"""Regression tests for SettingsScreen form serialization and config preservation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from ruamel.yaml import YAML
from textual.app import App
from textual.widgets import Input, Select

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.ui.screens.settings.screen import SettingsScreen

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_ui,
]


class _FakeSession:
    """Minimal session stand-in that captures saved YAML and config switches."""

    def __init__(self, tmp_path: Path, initial_yaml: str) -> None:
        config_path = tmp_path / "dendrophis.yaml"
        config_path.write_text(initial_yaml, encoding="utf-8")
        self.config_loader = ConfigLoader.load(config_path=str(config_path))
        self.config: DendrophisConfig = self.config_loader.config
        self.models: list[Any] = []
        self._tool_registry = None
        self.reloaded_count = 0
        self.switched_paths: list[str] = []

    def reload_config(self) -> None:
        self.reloaded_count += 1
        self.config_loader = ConfigLoader.load(config_path=str(self.config_loader.path))
        self.config = self.config_loader.config

    def switch_config(self, new_path: str) -> None:
        self.switched_paths.append(new_path)


class _TestApp(App[None]):
    pass


@pytest.mark.asyncio
async def test_settings_save_preserves_ui_theme_and_persists_general_fields(tmp_path: Path) -> None:
    """Saving settings must not wipe ui.theme and must persist retention/association fields."""
    initial_yaml = (
        "llm:\n"
        '  base_url: "http://127.0.0.1:9/v1"\n'
        '  api_key: "test-key"\n'
        '  model: "test-model"\n'
        "ui:\n"
        '  theme: "nord"\n'
        "sessions:\n"
        "  session_retention_days: 7\n"
        "memory:\n"
        "  association_min_interval: 5\n"
        "  association_max_interval: 12\n"
    )
    fake_session = _FakeSession(tmp_path, initial_yaml)
    app = _TestApp()

    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session, initial_tab="tab-general-tools")
        await app.push_screen(screen)
        await pilot.pause()

        screen.query_one("#sessions_session_retention_days", Input).value = "30"
        screen.query_one("#memory_association_min_interval", Input).value = "4"
        screen.query_one("#memory_association_max_interval", Input).value = "10"

        screen.action_save()
        await pilot.pause()

    saved_raw = YAML().load(fake_session.config_loader.path.read_text(encoding="utf-8"))
    assert saved_raw["ui"]["theme"] == "nord"
    assert saved_raw["sessions"]["session_retention_days"] == 30
    assert saved_raw["memory"]["association_min_interval"] == 4
    assert saved_raw["memory"]["association_max_interval"] == 10
    assert fake_session.reloaded_count == 1


@pytest.mark.asyncio
async def test_settings_config_select_ignores_blank_selection(tmp_path: Path) -> None:
    """Clearing the config-file Select must not call switch_config with 'NoSelection()'."""
    initial_yaml = 'llm:\n  base_url: "http://127.0.0.1:9/v1"\n  api_key: "k"\n  model: "m"\n'
    fake_session = _FakeSession(tmp_path, initial_yaml)
    app = _TestApp()

    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        select_widget = screen.query_one("#config-file-select", Select)
        screen.on_select_changed(Select.Changed(select_widget, Select.BLANK))
        await pilot.pause()

    assert fake_session.switched_paths == []


@pytest.mark.asyncio
async def test_settings_recalibrate_button_populates_llm_form_and_saves_active_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clicking Recalibrate Model must populate detected LLM settings into the active YAML form."""
    from textual.widgets import Button

    from dendrophis.llm import calibration as calibration_module
    from dendrophis.llm.calibration import ModelCapabilities

    initial_yaml = (
        "llm:\n"
        '  base_url: "http://127.0.0.1:8000/v1"\n'
        '  api_key: "dummy"\n'
        '  model: "local-thinker"\n'
        "  thinking_start_mode: null\n"
        '  tool_mode: "auto"\n'
        '  preserve_reasoning: "always"\n'
    )
    fake_session = _FakeSession(tmp_path, initial_yaml)

    async def fake_calibrate_model(**_kwargs: Any) -> ModelCapabilities:
        return ModelCapabilities(
            model_id="local-thinker",
            provider="local",
            context_window=65536,
            thinking_start_mode="thinking",
            tool_mode="xml",
            preserve_reasoning="never",
            supports_stop=True,
            recommended_stop=["<|im_end|>"],
        )

    monkeypatch.setattr(calibration_module, "calibrate_model", fake_calibrate_model)

    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = SettingsScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        recalibrate_button = screen.query_one("#recalibrate-btn", Button)
        recalibrate_button.press()
        for _step in range(10):
            await pilot.pause()

        assert screen.query_one("#llm_thinking_start_mode", Select).value == "thinking"
        assert screen.query_one("#llm_tool_mode", Select).value == "xml"
        assert screen.query_one("#llm_preserve_reasoning", Select).value == "never"
        assert screen.query_one("#llm_stop", Input).value == "<|im_end|>"

        screen.action_save()
        await pilot.pause()

    saved_raw = YAML().load(fake_session.config_loader.path.read_text(encoding="utf-8"))
    assert saved_raw["llm"]["thinking_start_mode"] == "thinking"
    assert saved_raw["llm"]["tool_mode"] == "xml"
    assert saved_raw["llm"]["preserve_reasoning"] == "never"
    assert saved_raw["llm"]["stop"] == ["<|im_end|>"]
    assert saved_raw["llm"]["context_limit"] == 65536
