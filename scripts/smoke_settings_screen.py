"""Headless smoke test: compose SettingsScreen and verify schema-driven widgets.

Verifies after the permissions/panels unification:
- All widget IDs match what _apply_form_to_raw / _save_permissions expect
- Panel checkboxes render with correct checked states
- Permission selects render from tool registry / CommandCategory
- System prompt TextArea exists (regression fix)
- TEXT_LIST (llm.stop) renders an input, not an error label
- _apply_form_to_raw round-trips without exceptions
"""

import asyncio
import sys

from textual.app import App
from textual.widgets import Checkbox, Input, Label, Select, TextArea

from dendrophis.config.loader import ConfigLoader
from dendrophis.tools.bash_sandbox import CommandCategory
from dendrophis.ui.screens.settings import SettingsScreen
from dendrophis.ui.widgets.panels import PanelRegistry


class FakeSession:
    def __init__(self, loader):
        self.config_loader = loader
        self.config = loader.config
        self.models = None
        self._tool_registry = None


class SmokeApp(App):
    def __init__(self, loader):
        super().__init__()
        self.loader = loader

    def on_mount(self):
        self.push_screen(SmokeApp._make_screen(self.loader))

    @staticmethod
    def _make_screen(loader):
        return SettingsScreen(FakeSession(loader))


async def main():
    loader = ConfigLoader.load("configs/splash.yaml")
    app = SmokeApp(loader)
    failures = []

    async with app.run_test(size=(140, 60)) as pilot:
        await pilot.pause()
        screen = app.screen
        if not isinstance(screen, SettingsScreen):
            print(f"FAIL: active screen is {type(screen)}")
            sys.exit(1)

        # 1. Panel checkboxes
        for panel_id in PanelRegistry.ids():
            try:
                checkbox = screen.query_one(f"#panel_{panel_id}", Checkbox)
            except Exception as exc:
                failures.append(f"panel checkbox missing: {panel_id} ({exc})")
                continue
            expected = panel_id in screen._cfg.ui.sidebar.panels
            if bool(checkbox.value) != expected:
                failures.append(f"panel {panel_id}: value {checkbox.value} != {expected}")

        # 2. Bash category permission selects (dynamic, from enum)
        for category in CommandCategory:
            try:
                screen.query_one(f"#perm_cat_{category.value}", Select)
            except Exception as exc:
                failures.append(f"perm cat select missing: {category.value} ({exc})")

        # 3. Schema-driven permission inputs (IDs must match legacy hand-built IDs)
        for widget_id in ("permissions_allowed_tools", "permissions_bash_allowed_categories"):
            try:
                screen.query_one(f"#{widget_id}", Input)
            except Exception as exc:
                failures.append(f"permission input missing: {widget_id} ({exc})")

        # 4. System prompt regression fix
        try:
            prompt_area = screen.query_one("#system_prompt", TextArea)
            if not prompt_area.text:
                failures.append("system prompt TextArea is empty")
        except Exception as exc:
            failures.append(f"system prompt missing: {exc}")

        # 5. TEXT_LIST regression fix: llm.stop must be an Input named llm_stop
        try:
            screen.query_one("#llm_stop", Input)
        except Exception as exc:
            failures.append(f"llm_stop input missing (TEXT_LIST fallback bug?): {exc}")
        unsupported = 0
        for label in screen.query(Label):
            try:
                if "Unsupported widget type" in label.render().plain:
                    unsupported += 1
            except Exception:
                pass
        if unsupported:
            failures.append(f"unsupported widget labels rendered: {unsupported}")

        # 6. YAML editor present
        try:
            screen.query_one("#config-editor", TextArea)
        except Exception as exc:
            failures.append(f"config editor missing: {exc}")

        # 6b. Config-file dropdown present and initialised to the active config
        try:
            cfg_select = screen.query_one("#config-file-select", Select)
            if str(cfg_select.value) != str(loader.path):
                failures.append(f"config-file-select value {cfg_select.value!r} != active {loader.path}")
        except Exception as exc:
            failures.append(f"config-file-select missing: {exc}")

        # 7. Serialization round-trip
        try:
            serialized = screen._apply_form_to_raw(loader._raw)
            if "llm:" not in serialized:
                failures.append("serialized YAML missing llm section")
        except Exception as exc:
            failures.append(f"_apply_form_to_raw raised: {exc!r}")

        # 8. Schema widget IDs for every field resolve to a real widget
        #    (except SLIDER fields needing max_context plumbing)
        from dendrophis.ui.screens.settings.schema import SETTINGS_SCHEMA, WidgetKind

        for tab in SETTINGS_SCHEMA:
            for group in tab.groups:
                for field in group.fields:
                    if field.widget == WidgetKind.CHECKBOX_GRID:
                        continue  # panels handled above
                    try:
                        screen.query_one(f"#{field.widget_id}")
                    except Exception:
                        failures.append(f"schema field widget missing: {field.widget_id} in {tab.id}")

    if failures:
        print("FAILURES:")
        for failure in failures:
            print(f"  - {failure}")
        sys.exit(1)
    print("ALL SMOKE CHECKS PASSED")


asyncio.run(main())
