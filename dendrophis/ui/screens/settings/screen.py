"""SettingsScreen — full-screen structured config editor."""

from __future__ import annotations

import contextlib
import copy
import io
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rich.markup import escape
from ruamel.yaml import YAML
from textual import on
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.css.query import NoMatches
from textual.screen import Screen
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Header,
    Input,
    Label,
    Select,
    Static,
    Switch,
    TabbedContent,
    TabPane,
    TextArea,
)

from dendrophis.config.loader import discover_config_files
from dendrophis.tools.bash_sandbox import CommandCategory
from dendrophis.ui.screens.settings.color_picker import ColorInput, ColorPickerScreen, normalize_hex
from dendrophis.ui.screens.settings.schema import SETTINGS_SCHEMA, WidgetKind
from dendrophis.ui.screens.settings.widgets import McpServerListEditor, Slider
from dendrophis.ui.widgets.panels import PanelRegistry

if TYPE_CHECKING:
    from dendrophis.session.session import Session


TOOL_PERM_OPTIONS = [("Allow", "allow"), ("Confirm", "confirm"), ("Deny", "deny")]
CAT_PERM_OPTIONS = [("Auto-approve", "auto"), ("Require confirm", "confirm"), ("Deny", "deny")]


class SettingsScreen(Screen):
    """Full-screen config editor."""

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("ctrl+s", "save", "Save"),
        ("escape", "dismiss_modal", "Cancel"),
    ]

    DEFAULT_CSS = """
    SettingsScreen {
        width: 100%;
        height: 100%;
        background: $surface;
    }
    /* Grid rows must match compose() children: config label, switch label,
       config-file select, TabbedContent (1fr), settings-footer (auto).
       Plain vertical layout + docked footer let the TabbedContent overflow
       under the Save/Cancel buttons (textual 8.2.8 fr sizing). */
    #settings-container {
        width: 100%;
        height: 1fr;
        layout: grid;
        grid-size: 1;
        grid-rows: auto auto auto 1fr auto;
        padding: 1 2;
        align-horizontal: center;
    }
    TabbedContent {
        max-width: 120;
        width: 100%;
        height: 1fr;
    }

    .settings-group {
        border: solid $primary 20%;
        background: $surface-darken-1;
        padding: 1 2;
        margin-bottom: 1;
        height: auto;
    }
    .settings-group-title {
        color: $accent;
        text-style: bold;
        margin-bottom: 1;
        width: 100%;
    }
    .column-layout {
        height: auto;
        width: 100%;
    }
    .column-layout > Vertical {
        width: 1fr;
        height: auto;
        padding-right: 4;
    }
    .column-layout > Vertical:last-child {
        padding-right: 0;
    }
    .settings-row {
        layout: vertical;
        height: auto;
        margin-bottom: 1;
        width: 100%;
    }
    .settings-label {
        color: $text;
        text-style: bold;
        padding: 0;
        margin-bottom: 0;
        width: 100%;
    }
    .settings-input {
        width: 100%;
        height: 3;
    }
    .color-input-row {
        width: 100%;
        height: auto;
        align: left middle;
    }
    .color-swatch {
        width: 5;
        height: 3;
        content-align: center middle;
        border: round $panel;
        margin-right: 1;
    }
    .switch-row {
        height: auto;
        margin-bottom: 1;
        width: 100%;
        align: left middle;
    }
    .switch-label {
        width: 1fr;
        color: $text;
        text-style: bold;
    }
    Select {
        width: 100%;
        height: 3;
    }
    .panels-grid {
        layout: grid;
        grid-size: 3;
        grid-gutter: 1 2;
        height: auto;
        margin: 1 0;
    }
    .perm-row {
        height: auto;
        margin-bottom: 1;
        align: left middle;
    }
    .perm-label {
        width: 1fr;
        color: $text;
        text-style: bold;
    }
    .perm-select {
        width: 18;
    }
    .settings-section {
        margin-top: 1;
        margin-bottom: 1;
        border-top: solid $primary 30%;
        padding-top: 1;
        width: 100%;
        text-style: bold;
    }
    #settings-footer {
        height: auto;
        width: 100%;
        align-horizontal: center;
        background: $surface;
    }
    #error-label {
        max-width: 120;
        width: 100%;
        color: $error;
        text-style: bold;
        text-align: center;
    }
    #actions {
        max-width: 120;
        margin-top: 1;
        width: 100%;
        height: auto;
        align-horizontal: center;
    }
    #actions Button {
        margin: 0 1;
    }
    #system_prompt {
        height: 10;
    }
    #config-file-select {
        max-width: 60;
    }
    .calibration-action-row {
        height: auto;
        width: 100%;
        align: left middle;
        margin-bottom: 1;
    }
    .calibration-hint {
        color: $text-muted;
        padding: 1 0 0 2;
        width: 1fr;
    }
    VerticalScroll {
        padding-bottom: 2;
    }
    """

    def __init__(self, session: Session, initial_tab: str = "tab-llm") -> None:
        super().__init__()
        self._session = session
        self._raw = copy.deepcopy(session.config_loader._raw)
        self._cfg = session.config
        self._last_valid_yaml = session.config_loader.raw_yaml
        self._last_tab = initial_tab
        self._initial_tab = initial_tab

    def compose(self) -> ComposeResult:
        # Determine maximum context window from model list or fallback to 128000
        active_model = self._cfg.llm.model
        max_context = max(self._cfg.llm.context_limit, 128000)
        if hasattr(self._session, "models") and self._session.models:
            for model_info in self._session.models:
                if model_info.id == active_model:
                    if model_info.context_window > 0:
                        max_context = model_info.context_window
                    break

        yield Header()
        with Vertical(id="settings-container"):
            yield Label(f"Config: {self._session.config_loader.path}", classes="settings-section")
            yield Label("Switch config file:", classes="settings-label")
            yield self._make_config_file_select()

            with TabbedContent(initial=self._initial_tab):
                # LLM tab
                with TabPane("LLM", id="tab-llm"), VerticalScroll():
                    with Horizontal(classes="calibration-action-row"):
                        yield Button("Recalibrate Model", id="recalibrate-btn", variant="primary")
                        yield Label(
                            "Probe thinking start mode, tool format, reasoning preservation, and stop tokens.",
                            classes="calibration-hint",
                        )
                    yield from self._compose_schema_groups("tab-llm", max_context)

                # UI & Panels tab
                with TabPane("UI & Panels", id="tab-ui"), VerticalScroll():
                    yield from self._compose_schema_groups("tab-ui", max_context)

                # Caching tab
                with TabPane("Caching", id="tab-caching"), VerticalScroll():
                    yield from self._compose_schema_groups("tab-caching", max_context)

                # General & Tools tab
                with TabPane("General & Tools", id="tab-general-tools"), VerticalScroll():
                    with Vertical(classes="settings-group"):
                        yield Label(
                            f"System Prompt (Instructions to Agent \u2014 Loaded from "
                            f"{self._session.config_loader.system_prompt_source})",
                            classes="settings-group-title",
                        )
                        yield TextArea(
                            self._cfg.system_prompt,
                            id="system_prompt",
                            language="markdown",
                        )
                    yield from self._compose_schema_groups("tab-general-tools", max_context)

                # MCP Servers tab
                with TabPane("MCP Servers", id="tab-mcp"), VerticalScroll():
                    yield McpServerListEditor("MCP Servers Config", self._cfg.mcp_servers, id="editor-mcp-servers")

                # Permissions tab
                with TabPane("Permissions", id="tab-permissions"), VerticalScroll():
                    yield from self._make_permissions_tab()
                    yield from self._compose_schema_groups("tab-permissions", max_context)

                # Advanced (YAML) tab
                with TabPane("Advanced (YAML)", id="tab-yaml"):
                    with Horizontal(classes="settings-row"):
                        yield Button("Revert YAML", id="revert-yaml-btn", variant="warning")
                        yield Label(
                            " Edit raw YAML directly. Syntax must be valid to leave this tab.", classes="settings-label"
                        )
                    yield TextArea(
                        self._last_valid_yaml,
                        language="yaml",
                        theme="vscode_dark",
                        id="config-editor",
                    )

            with Vertical(id="settings-footer"):
                yield Label("", id="error-label")
                with Horizontal(id="actions"):
                    yield Button("Save (Ctrl+S)", variant="primary", id="save-btn")
                    yield Button("Cancel (Esc)", id="cancel-btn")

        yield Footer()

    def _make_config_file_select(self) -> Select:
        """Dropdown of available config files (local configs/ + profile configs/)."""
        current = str(self._session.config_loader.path)
        paths = discover_config_files()
        if not any(str(path) == current for path in paths):
            paths.append(Path(current))
        names = [path.name for path in paths]
        options = tuple(
            (path.name if names.count(path.name) == 1 else f"{path.name} ({path.parent.name})", str(path))
            for path in paths
        )
        return Select(options, value=current, id="config-file-select")

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "config-file-select":
            return
        if event.value is Select.BLANK:
            return
        new_path = str(event.value)
        if new_path == str(self._session.config_loader.path):
            return
        try:
            self._session.switch_config(new_path)
        except Exception as switch_error:
            error_text = f"[red]Failed to load config: {escape(str(switch_error))}[/red]"
            self.query_one("#error-label", Label).update(error_text)
            with contextlib.suppress(Exception):
                event.select.value = str(self._session.config_loader.path)
            return
        self.app.switch_screen(SettingsScreen(self._session, initial_tab=self._initial_tab))

    def _get_tab_groups(self, tab_id: str):
        """Get groups for a specific tab."""
        for tab in SETTINGS_SCHEMA:
            if tab.id == tab_id:
                return tab.groups
        return []

    def _compose_schema_groups(self, tab_id: str, max_context: int):
        """Yield schema-driven group widgets for a tab (single generic render path)."""
        for group in self._get_tab_groups(tab_id):
            with Vertical(classes="settings-group"):
                yield Label(group.title, classes="settings-group-title")
                if group.columns <= 1 or len(group.fields) <= 1:
                    for field in group.fields:
                        yield self._build_field_widget(field, max_context)
                else:
                    with Horizontal(classes="column-layout"):
                        with Vertical():
                            for field in group.fields[: len(group.fields) // 2]:
                                yield self._build_field_widget(field, max_context)
                        with Vertical():
                            for field in group.fields[len(group.fields) // 2 :]:
                                yield self._build_field_widget(field, max_context)

    def _get_config_value(self, key_path: tuple[str, ...], default: Any = "") -> Any:
        """Get a config value from nested key path, e.g. ("llm", "base_url")."""
        obj = self._cfg
        for key in key_path:
            obj = obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
        return obj

    def _build_field_widget(self, field, max_context: int):
        """Build a widget for a single field."""
        if field.widget == WidgetKind.INPUT:
            return self._make_input(field)
        if field.widget == WidgetKind.PASSWORD:
            return self._make_input(field, password=True)
        if field.widget == WidgetKind.SELECT:
            return self._make_select(field)
        if field.widget == WidgetKind.SWITCH:
            return self._make_switch(field)
        if field.widget == WidgetKind.SLIDER:
            return self._make_context_slider(field, max_context)
        if field.widget == WidgetKind.TEXT_LIST:
            return self._make_input(field)
        if field.widget == WidgetKind.CHECKBOX_GRID:
            return self._make_checkbox_grid(field)
        if field.widget == WidgetKind.COLOR_INPUT:
            return self._make_color_input(field)

        # Fallback for unsupported widget types (should not happen)
        return Label(f"Unsupported widget type: {field.widget}", classes="error-label")

    def _make_input(self, field, password: bool = False):
        value = self._get_config_value(field.key_path, default="")
        if value is None:
            value = ""
        if isinstance(value, (list, tuple)):
            value = ", ".join(str(item) for item in value)
        return Horizontal(
            Label(field.label, classes="settings-label"),
            Input(
                value=str(value),
                id=field.widget_id,
                password=password,
                classes="settings-input",
            ),
            classes="settings-row",
        )

    def _make_color_input(self, field):
        """Color row: label, live swatch preview, and a hex Input.

        Focusing the input opens the ColorPickerScreen modal; typing a valid
        hex value updates the swatch as you go.
        """
        value = str(self._get_config_value(field.key_path, default="") or "")
        swatch = Static("", id=f"{field.widget_id}_swatch", classes="color-swatch")
        normalized = normalize_hex(value)
        if normalized:
            swatch.styles.background = normalized
        return Horizontal(
            Label(field.label, classes="settings-label"),
            Horizontal(
                swatch,
                ColorInput(value=value, id=field.widget_id, classes="settings-input color-input"),
                classes="color-input-row",
            ),
            classes="settings-row",
        )

    @on(Input.Changed, ".color-input")
    def _on_color_input_changed(self, event: Input.Changed) -> None:
        """Preview the typed color in the swatch as long as it is valid hex."""
        normalized = normalize_hex(event.value)
        if normalized is None:
            return
        swatch = self.query_one(f"#{event.input.id}_swatch", Static)
        swatch.styles.background = normalized

    @on(ColorInput.ColorFocused)
    def _on_color_input_focused(self, event: ColorInput.ColorFocused) -> None:
        """Open the color picker when a color input gains focus.

        Dismissing the picker refocuses the input, which would re-trigger
        this handler; the guard flag breaks that loop.
        """
        if getattr(self, "_color_picker_open", False):
            return
        self._open_color_picker(event.input)

    def _open_color_picker(self, color_input: Input) -> None:
        self._color_picker_open = True

        def apply_choice(chosen_color: str | None) -> None:
            self._color_picker_open = False
            if chosen_color:
                self.query_one(f"#{color_input.id}", Input).value = chosen_color

        self.app.push_screen(ColorPickerScreen(color_input.value), apply_choice)

    def _make_checkbox_grid(self, field):
        """Build a grid of checkboxes, one per registered sidebar panel."""
        checkboxes = [
            Checkbox(
                panel_id.capitalize(),
                value=panel_id in self._cfg.ui.sidebar.panels,
                id=f"panel_{panel_id}",
            )
            for panel_id in PanelRegistry.ids()
        ]
        return Horizontal(*checkboxes, classes="panels-grid")

    def _make_select(self, field):
        return Horizontal(
            Label(field.label, classes="settings-label"),
            Select(field.options, value=str(self._get_config_value(field.key_path, default="")), id=field.widget_id),
            classes="settings-row",
        )

    def _make_switch(self, field):
        return Horizontal(
            Label(field.label, classes="switch-label"),
            Switch(value=bool(self._get_config_value(field.key_path, default=False)), id=field.widget_id),
            classes="switch-row",
        )

    def _make_context_slider(self, field, max_context: int):
        slider = Slider(
            value=self._get_config_value(field.key_path, default=4096),
            min_value=4096,
            max_value=max_context,
            id=field.widget_id,
        )
        return Horizontal(
            Label(field.label, classes="settings-label"),
            slider,
            classes="settings-row",
        )

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if self._last_tab == "tab-yaml" and event.pane.id != "tab-yaml":
            editor = self.query_one("#config-editor", TextArea)
            yaml_parser = YAML()
            try:
                parsed = yaml_parser.load(editor.text)
                if not isinstance(parsed, dict):
                    raise ValueError("Root element must be a dictionary")
                self._raw = parsed
                self._last_valid_yaml = editor.text
                self.query_one("#error-label", Label).update("")
            except Exception as yaml_syntax_error:
                self.query_one("#error-label", Label).update(
                    f"[red]YAML Syntax Error: {escape(str(yaml_syntax_error))}[/red]"
                )
                self.query_one(TabbedContent).active = "tab-yaml"
                return
        elif event.pane.id == "tab-yaml" and self._last_tab != "tab-yaml":
            try:
                synced_yaml = self._apply_form_to_raw(self._raw)
                editor = self.query_one("#config-editor", TextArea)
                editor.text = synced_yaml
                self._last_valid_yaml = synced_yaml
                self.query_one("#error-label", Label).update("")
            except Exception as form_error:
                self.query_one("#error-label", Label).update(f"[red]Form Error: {escape(str(form_error))}[/red]")
                if self._last_tab:
                    self.query_one(TabbedContent).active = self._last_tab
                return

        self._last_tab = event.pane.id

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save-btn":
            self.action_save()
        elif event.button.id == "cancel-btn":
            self.dismiss()
        elif event.button.id == "revert-yaml-btn":
            editor = self.query_one("#config-editor", TextArea)
            editor.text = self._last_valid_yaml
            self.query_one("#error-label", Label).update("[green]Reverted to last valid YAML.[/green]")
        elif event.button.id and event.button.id.startswith("perm-preset-"):
            preset_id = event.button.id.removeprefix("perm-preset-")
            self._apply_permission_preset(preset_id)
        elif event.button.id == "recalibrate-btn":
            model_id = self._get_val("llm_model").strip()
            if not model_id:
                self.query_one("#error-label", Label).update("[red]Please specify a model name to calibrate.[/red]")
                return
            base_url = self._get_val("llm_base_url").strip() or self._cfg.llm.base_url
            api_key = self._get_val("llm_api_key").strip() or self._cfg.llm.api_key
            self.query_one("#error-label", Label).update(
                f"[cyan]Calibrating {escape(model_id)} in background...[/cyan]"
            )

            async def _run_calibration():
                from dendrophis.llm.calibration import (
                    calibrate_model,
                    diff_calibration_changes,
                    format_calibration_changes,
                    format_calibration_summary,
                )

                try:
                    capabilities = await calibrate_model(
                        model_id=model_id,
                        base_url=base_url,
                        api_key=api_key,
                        force=True,
                    )
                    summary_text = format_calibration_summary(capabilities)
                    config_name = self._session.config_loader.path.name
                    saved_llm = self._session.config_loader._raw.get("llm") or {}
                    yaml_changes = diff_calibration_changes(capabilities, saved_llm)
                    changes_text = format_calibration_changes(yaml_changes)
                    if self.is_mounted:
                        self._apply_calibrated_capabilities_to_form(capabilities)
                        if changes_text:
                            self.query_one("#error-label", Label).update(
                                f"[green]Calibrated {escape(model_id)} — changes vs {escape(config_name)}: "
                                f"{escape(changes_text)}. Review and Save (Ctrl+S).[/green]"
                            )
                        else:
                            self.query_one("#error-label", Label).update(
                                f"[green]Calibrated {escape(model_id)} — {escape(config_name)} already matches "
                                f"({escape(summary_text)}).[/green]"
                            )
                    if changes_text:
                        self.notify(
                            f"Calibrated {model_id} — changes vs {config_name}: {changes_text} (Save to apply)",
                            severity="success",
                            timeout=8,
                        )
                    else:
                        self.notify(
                            f"Calibrated {model_id} — {config_name} already matches ({summary_text})",
                            severity="success",
                        )
                except Exception as calibration_error:
                    self.notify(f"Calibration failed: {calibration_error}", severity="error")
                    if self.is_mounted:
                        self.query_one("#error-label", Label).update(
                            f"[red]Calibration failed: {escape(str(calibration_error))}[/red]"
                        )

            self.run_worker(_run_calibration())

    def _apply_calibrated_capabilities_to_form(self, capabilities: Any) -> None:
        """Populate detected calibration recommendations into the Settings form widgets."""
        applicable = capabilities.get_applicable_llm_settings()
        if not applicable:
            return

        select_mappings: list[tuple[str, str]] = []
        if "thinking_start_mode" in applicable:
            select_mappings.append(("llm_thinking_start_mode", str(applicable["thinking_start_mode"])))
        if "tool_mode" in applicable:
            select_mappings.append(("llm_tool_mode", str(applicable["tool_mode"])))
        if "preserve_reasoning" in applicable:
            select_mappings.append(("llm_preserve_reasoning", str(applicable["preserve_reasoning"])))
        if "use_responses_api" in applicable:
            responses_value = applicable["use_responses_api"]
            select_mappings.append(
                ("llm_use_responses_api", "None" if responses_value is None else str(bool(responses_value)))
            )
        if "reasoning_effort" in applicable and applicable["reasoning_effort"] is None:
            select_mappings.append(("llm_reasoning_effort", "None"))

        for widget_id, option_value in select_mappings:
            with contextlib.suppress(Exception):
                self.query_one(f"#{widget_id}", Select).value = option_value

        if "stop" in applicable:
            stop_tokens = applicable["stop"]
            stop_text = ", ".join(stop_tokens) if isinstance(stop_tokens, list) else ""
            with contextlib.suppress(Exception):
                self.query_one("#llm_stop", Input).value = stop_text

        if "context_limit" in applicable:
            detected_context = int(applicable["context_limit"])
            with contextlib.suppress(Exception):
                slider_widget = self.query_one("#llm_context_limit", Slider)
                slider_widget.set_bounds_and_value(
                    detected_context, max_value=max(slider_widget.max_value, detected_context)
                )

        with contextlib.suppress(Exception):
            if self.query_one(TabbedContent).active == "tab-yaml":
                serialized_yaml = self._apply_form_to_raw(self._raw)
                editor = self.query_one("#config-editor", TextArea)
                editor.text = serialized_yaml
                self._last_valid_yaml = serialized_yaml

    def _get_val(self, id_str: str, default: str = "") -> str:
        try:
            val = self.query_one(f"#{id_str}").value
            return str(val) if val is not None else default
        except Exception:
            return default

    def _get_bool(self, id_str: str) -> bool:
        try:
            return bool(self.query_one(f"#{id_str}").value)
        except Exception:
            return False

    def _apply_form_to_raw(self, raw: dict[str, Any]) -> str:
        """Validate form inputs, update ``raw`` dictionary in-place, and return serialized YAML."""

        def set_nested(data_dict: dict[str, Any], keys: list[str], val: Any) -> None:
            current_dict = data_dict
            for key in keys[:-1]:
                if key not in current_dict or not isinstance(current_dict[key], dict):
                    current_dict[key] = {}
                current_dict = current_dict[key]
            current_dict[keys[-1]] = val

        def get_nullable_str(id_str: str) -> str | None:
            val_str = self._get_val(id_str).strip()
            return val_str if val_str else None

        def parse_required_int(id_str: str, default_str: str, label_name: str) -> int:
            val_str = self._get_val(id_str, default_str).strip() or default_str
            try:
                return int(val_str)
            except ValueError as parse_err:
                raise ValueError(f"Invalid integer for {label_name}: {val_str!r}") from parse_err

        def parse_required_float(id_str: str, default_str: str, label_name: str) -> float:
            val_str = self._get_val(id_str, default_str).strip() or default_str
            try:
                return float(val_str)
            except ValueError as parse_err:
                raise ValueError(f"Invalid number for {label_name}: {val_str!r}") from parse_err

        def parse_nullable_int(id_str: str, label_name: str) -> int | None:
            val_str = self._get_val(id_str).strip()
            if not val_str or val_str == "None":
                return None
            try:
                return int(val_str)
            except ValueError as parse_err:
                raise ValueError(f"Invalid integer for {label_name}: {val_str!r}") from parse_err

        def parse_nullable_float(id_str: str, label_name: str) -> float | None:
            val_str = self._get_val(id_str).strip()
            if not val_str or val_str == "None":
                return None
            try:
                return float(val_str)
            except ValueError as parse_err:
                raise ValueError(f"Invalid number for {label_name}: {val_str!r}") from parse_err

        # Validate all numeric inputs upfront before mutating raw
        max_tokens = parse_required_int("llm_max_tokens", "4096", "Max Tokens")
        temperature = parse_required_float("llm_temperature", "0.2", "Temperature")
        context_limit = parse_required_int("llm_context_limit", "128000", "Context Limit")
        timeout_seconds = parse_required_float("llm_timeout", "120.0", "Timeout")
        top_k = parse_nullable_int("llm_top_k", "Top K")
        top_p = parse_nullable_float("llm_top_p", "Top P")
        min_p = parse_nullable_float("llm_min_p", "Min P")
        repetition_penalty = parse_nullable_float("llm_repetition_penalty", "Repetition Penalty")
        presence_penalty = parse_required_float("llm_presence_penalty", "0.0", "Presence Penalty")
        frequency_penalty = parse_required_float("llm_frequency_penalty", "0.0", "Frequency Penalty")
        compaction_threshold = parse_required_float("llm_compaction_threshold", "0.85", "Compaction Threshold")
        visual_threshold_chars = parse_required_int("llm_visual_threshold_chars", "1000", "Visual Threshold")
        scrollback_limit = parse_required_int("ui_scrollback_limit", "200", "Scrollback Limit")
        sidebar_width = parse_required_int("ui_sidebar_width", "28", "Sidebar Width")
        stable_turns = parse_required_int("caching_tier2_file_blocks_stable_turns", "3", "File Caching Stable Turns")
        min_turns = parse_required_int(
            "caching_tier2_project_understanding_min_turns", "5", "Project Context Min Turns"
        )
        max_consecutive_failures = parse_required_int("tools_max_consecutive_failures", "3", "Max Consecutive Failures")
        session_retention_days = parse_required_int("sessions_session_retention_days", "0", "Session Retention")
        association_min_interval = parse_required_int(
            "memory_association_min_interval", "8", "Association Min Interval"
        )
        association_max_interval = parse_required_int(
            "memory_association_max_interval", "15", "Association Max Interval"
        )

        # Snapshot outgoing model's pre-edit settings if the user switched llm.model in the form.
        from dendrophis.config.schema import PER_MODEL_LLM_KEYS

        existing_llm_raw = raw.get("llm") if isinstance(raw.get("llm"), dict) else {}
        previous_model_id = existing_llm_raw.get("model") if isinstance(existing_llm_raw, dict) else None
        previous_model_snapshot = (
            {
                setting_key: copy.deepcopy(existing_llm_raw[setting_key])
                for setting_key in PER_MODEL_LLM_KEYS
                if setting_key in existing_llm_raw
            }
            if isinstance(previous_model_id, str) and previous_model_id
            else {}
        )

        set_nested(raw, ["llm", "base_url"], self._get_val("llm_base_url"))
        set_nested(raw, ["llm", "api_key"], self._get_val("llm_api_key"))
        set_nested(raw, ["llm", "model"], self._get_val("llm_model"))
        set_nested(raw, ["llm", "max_tokens"], max_tokens)
        set_nested(raw, ["llm", "temperature"], temperature)
        set_nested(raw, ["llm", "context_limit"], context_limit)
        set_nested(raw, ["llm", "timeout"], timeout_seconds)

        reasoning = self._get_val("llm_reasoning_effort")
        set_nested(raw, ["llm", "reasoning_effort"], None if reasoning == "None" else reasoning)

        thinking_start_mode = self._get_val("llm_thinking_start_mode")
        set_nested(
            raw,
            ["llm", "thinking_start_mode"],
            None if thinking_start_mode == "None" else thinking_start_mode,
        )

        set_nested(raw, ["llm", "code_writer_model"], get_nullable_str("llm_code_writer_model"))
        set_nested(raw, ["llm", "code_reviewer_model"], get_nullable_str("llm_code_reviewer_model"))
        set_nested(raw, ["llm", "top_k"], top_k)
        set_nested(raw, ["llm", "top_p"], top_p)
        set_nested(raw, ["llm", "min_p"], min_p)
        set_nested(raw, ["llm", "repetition_penalty"], repetition_penalty)
        set_nested(raw, ["llm", "presence_penalty"], presence_penalty)
        set_nested(raw, ["llm", "frequency_penalty"], frequency_penalty)
        set_nested(raw, ["llm", "compaction_threshold"], compaction_threshold)

        stop_val = self._get_val("llm_stop").strip()
        stop_list = [item.strip() for item in stop_val.split(",") if item.strip()] if stop_val else None
        set_nested(raw, ["llm", "stop"], stop_list)

        set_nested(raw, ["llm", "prompt_cache_key"], get_nullable_str("llm_prompt_cache_key"))
        set_nested(raw, ["llm", "tool_mode"], self._get_val("llm_tool_mode", "auto"))

        set_nested(raw, ["llm", "visual_system_prompt"], self._get_val("llm_visual_system_prompt") == "True")
        set_nested(raw, ["llm", "visual_compaction"], self._get_val("llm_visual_compaction") == "True")
        set_nested(raw, ["llm", "visual_tool_results"], self._get_val("llm_visual_tool_results") == "True")
        set_nested(raw, ["llm", "visual_user_prompts"], self._get_val("llm_visual_user_prompts") == "True")
        set_nested(raw, ["llm", "visual_threshold_chars"], visual_threshold_chars)

        responses_val = self._get_val("llm_use_responses_api")
        if responses_val == "True":
            set_nested(raw, ["llm", "use_responses_api"], True)
        elif responses_val == "False":
            set_nested(raw, ["llm", "use_responses_api"], False)
        else:
            set_nested(raw, ["llm", "use_responses_api"], None)

        set_nested(raw, ["llm", "preserve_reasoning"], self._get_val("llm_preserve_reasoning", "always"))
        set_nested(raw, ["llm", "continuation_nudge"], self._get_val("llm_continuation_nudge", "True") == "True")

        # Keep llm.model_settings synchronized for the active model (and preserve outgoing model on rename).
        active_model_id = raw["llm"].get("model")
        model_settings_map = raw["llm"].get("model_settings")
        if not isinstance(model_settings_map, dict):
            model_settings_map = {}
            raw["llm"]["model_settings"] = model_settings_map
        if (
            isinstance(previous_model_id, str)
            and previous_model_id
            and previous_model_id != active_model_id
            and previous_model_snapshot
        ):
            model_settings_map[previous_model_id] = previous_model_snapshot
        if isinstance(active_model_id, str) and active_model_id:
            model_settings_map[active_model_id] = {
                setting_key: copy.deepcopy(raw["llm"][setting_key])
                for setting_key in PER_MODEL_LLM_KEYS
                if setting_key in raw["llm"]
            }

        # Save UI Config Settings (ui.theme is managed by /theme and raw YAML)
        set_nested(raw, ["ui", "mode"], self._get_val("ui_mode", "tui"))
        set_nested(raw, ["ui", "scrollback_limit"], scrollback_limit)
        set_nested(raw, ["ui", "sidebar", "position"], self._get_val("ui_sidebar_position", "right"))
        set_nested(raw, ["ui", "sidebar", "width"], sidebar_width)

        # Read panel selections from widgets, but preserve existing config if widgets aren't available
        try:
            selected_panels = [
                panel_id for panel_id in PanelRegistry.ids() if self.query_one(f"#panel_{panel_id}", Checkbox).value
            ]
            set_nested(raw, ["ui", "sidebar", "panels"], selected_panels)
        except Exception:
            # If we can't read the widgets, don't overwrite existing config
            pass

        # Save Colors
        set_nested(raw, ["ui", "colors", "primary"], self._get_val("ui_colors_primary"))
        set_nested(raw, ["ui", "colors", "secondary"], self._get_val("ui_colors_secondary"))
        set_nested(raw, ["ui", "colors", "success"], self._get_val("ui_colors_success"))
        set_nested(raw, ["ui", "colors", "warning"], self._get_val("ui_colors_warning"))
        set_nested(raw, ["ui", "colors", "danger"], self._get_val("ui_colors_danger"))
        set_nested(raw, ["ui", "colors", "surface"], self._get_val("ui_colors_surface"))
        set_nested(raw, ["ui", "colors", "text"], self._get_val("ui_colors_text"))
        set_nested(raw, ["ui", "colors", "neutral"], self._get_val("ui_colors_neutral"))

        # Save Caching Settings
        set_nested(raw, ["caching", "enabled"], self._get_bool("caching_enabled"))
        set_nested(raw, ["caching", "tier1_system_prompt"], self._get_bool("caching_tier1_system_prompt"))
        set_nested(raw, ["caching", "tier1_tool_definitions"], self._get_bool("caching_tier1_tool_definitions"))
        set_nested(raw, ["caching", "tier2_file_blocks"], self._get_bool("caching_tier2_file_blocks"))
        set_nested(raw, ["caching", "tier2_file_blocks_stable_turns"], stable_turns)
        set_nested(
            raw, ["caching", "tier2_project_understanding"], self._get_bool("caching_tier2_project_understanding")
        )
        set_nested(raw, ["caching", "tier2_project_understanding_min_turns"], min_turns)
        set_nested(raw, ["caching", "tier3_on_compaction"], self._get_bool("caching_tier3_on_compaction"))
        set_nested(raw, ["caching", "pr_enabled"], self._get_bool("caching_pr_enabled"))

        # Save General & Tools Settings
        set_nested(raw, ["memory_db"], self._get_val("memory_db"))
        set_nested(raw, ["debug_log"], self._get_val("debug_log"))
        set_nested(raw, ["sessions", "session_retention_days"], session_retention_days)
        set_nested(raw, ["memory", "base_url"], self._get_val("memory_base_url"))
        set_nested(raw, ["memory", "api_key"], self._get_val("memory_api_key"))
        set_nested(raw, ["memory", "model"], self._get_val("memory_model"))
        memory_dimension = parse_nullable_int("memory_dimension", "Embedding Dimension")
        set_nested(raw, ["memory", "dimension"], memory_dimension)
        set_nested(raw, ["memory", "association_min_interval"], association_min_interval)
        set_nested(raw, ["memory", "association_max_interval"], association_max_interval)
        set_nested(raw, ["tools", "max_consecutive_failures"], max_consecutive_failures)
        set_nested(raw, ["tools", "parallel_tools"], self._get_bool("tools_parallel_tools"))
        set_nested(raw, ["tools", "os_sandbox"], self._get_bool("tools_os_sandbox"))

        if self._session.config_loader.system_prompt_source != "system.md":
            set_nested(raw, ["system_prompt"], self.query_one("#system_prompt", TextArea).text)

        mcp_servers = self.query_one("#editor-mcp-servers", McpServerListEditor).get_servers_dict()
        raw["mcp_servers"] = mcp_servers

        # Save Permissions additional settings
        self._save_permissions(raw)
        allowed_tools_val = self._get_val("permissions_allowed_tools").strip()
        allowed_tools_list = [item.strip() for item in allowed_tools_val.split(",") if item.strip()]
        set_nested(raw, ["permissions", "allowed_tools"], allowed_tools_list)

        allowed_cats_val = self._get_val("permissions_bash_allowed_categories").strip()
        allowed_cats_list = [item.strip() for item in allowed_cats_val.split(",") if item.strip()]
        set_nested(raw, ["permissions", "bash", "allowed_categories"], allowed_cats_list)

        yaml_dumper = YAML()
        yaml_dumper.preserve_quotes = True
        buf = io.StringIO()
        yaml_dumper.dump(raw, buf)
        return buf.getvalue()

    def _make_permissions_tab(self):
        """Yield the dynamic permission selects (per-tool, per-bash-category).

        These are generated from the runtime tool registry and CommandCategory enum,
        so they cannot live in the static schema. The global limits inputs are
        schema-driven (tab-permissions group).
        """
        perms = self._cfg.permissions
        denied = set(perms.denied_tools)
        confirm = set(perms.require_confirmation)
        auto = set(perms.auto_approve_tools)
        allowed = set(perms.allowed_tools)

        registry = self._session._tool_registry
        tool_names = []
        if registry:
            for tool_name in registry.names():
                tool_instance = registry.get(tool_name)
                if tool_instance and tool_instance.permission_controlled:
                    tool_names.append(tool_name)

        bash = perms.bash
        auto_cats = set(bash.auto_approve_categories)
        denied_cats = set(bash.denied_categories)

        from dendrophis.permissions.presets import PERMISSION_PRESETS

        with Horizontal(classes="settings-row"):
            for preset in PERMISSION_PRESETS:
                yield Button(preset.label, id=f"perm-preset-{preset.preset_id}")
            yield Label(" Apply a preset, then Save (Ctrl+S).", classes="settings-label")

        with Horizontal(classes="column-layout"):
            with Vertical():
                yield Label("Tool Permissions", classes="settings-group-title")
                for name in tool_names:
                    # Show the effective decision: deny wins, a non-empty
                    # allowed_tools allowlist denies unlisted tools, explicit
                    # allow lists auto-accept, everything else defaults to confirm.
                    if name in denied or (allowed and name not in allowed):
                        val = "deny"
                    elif name in confirm:
                        val = "confirm"
                    elif name in auto or name in allowed:
                        val = "allow"
                    else:
                        val = "confirm"
                    yield Horizontal(
                        Label(name, classes="perm-label"),
                        Select(TOOL_PERM_OPTIONS, value=val, id=f"perm_tool_{name}", classes="perm-select"),
                        classes="perm-row",
                    )

            with Vertical():
                yield Label("Bash Category Permissions", classes="settings-group-title")
                for category in CommandCategory:
                    if category.value in denied_cats:
                        val = "deny"
                    elif category.value in auto_cats:
                        val = "auto"
                    else:
                        val = "confirm"
                    label = category.value.replace("_", " ").title()
                    yield Horizontal(
                        Label(label, classes="perm-label"),
                        Select(CAT_PERM_OPTIONS, value=val, id=f"perm_cat_{category.value}", classes="perm-select"),
                        classes="perm-row",
                    )

    def _apply_permission_preset(self, preset_id: str) -> None:
        from dendrophis.permissions.presets import PERMISSION_PRESETS_BY_ID, resolve_preset_decisions

        preset = PERMISSION_PRESETS_BY_ID.get(preset_id)
        if preset is None:
            return
        registry = self._session._tool_registry
        tool_names = [
            tool_name
            for tool_name in (registry.names() if registry else [])
            if (tool_instance := registry.get(tool_name)) and tool_instance.permission_controlled
        ]
        category_names = [category.value for category in CommandCategory]
        tool_decisions, category_decisions = resolve_preset_decisions(preset_id, tool_names, category_names)
        for tool_name, decision in tool_decisions.items():
            with contextlib.suppress(NoMatches):
                self.query_one(f"#perm_tool_{tool_name}", Select).value = decision
        for category_name, decision in category_decisions.items():
            with contextlib.suppress(NoMatches):
                self.query_one(f"#perm_cat_{category_name}", Select).value = decision
        self.query_one("#error-label", Label).update(
            f"[green]Applied '{escape(preset.label)}' preset — press Ctrl+S to save.[/green]"
        )

    def action_save(self) -> None:
        error_label = self.query_one("#error-label", Label)

        active_tab = self.query_one(TabbedContent).active
        if active_tab == "tab-yaml":
            try:
                editor = self.query_one("#config-editor", TextArea)
                self._session.config_loader.save(editor.text)
                self._session.reload_config()
                self.dismiss()
                return
            except Exception as save_exception:
                error_label.update(f"[red]YAML Error: {escape(str(save_exception))}[/red]")
                return

        try:
            serialized_yaml = self._apply_form_to_raw(self._raw)
            self._session.config_loader.save(serialized_yaml)
            self._session.reload_config()
            error_label.update("")
            self.dismiss()
        except Exception as save_exception:
            error_label.update(f"[red]Error: {escape(str(save_exception))}[/red]")

    def _save_permissions(self, raw: dict) -> None:
        registry = self._session._tool_registry
        tool_names = []
        if registry:
            for tool_name in registry.names():
                tool_instance = registry.get(tool_name)
                if tool_instance and tool_instance.permission_controlled:
                    tool_names.append(tool_name)

        denied_tools: list[str] = []
        require_confirmation: list[str] = []
        auto_approve_tools: list[str] = []
        for name in tool_names:
            try:
                val = self.query_one(f"#perm_tool_{name}", Select).value
            except Exception:
                continue
            if val == "deny":
                denied_tools.append(str(name))
            elif val == "confirm":
                require_confirmation.append(str(name))
            else:  # "allow" — persist explicitly so it overrides self-declared confirmation
                auto_approve_tools.append(str(name))

        denied_cats: list[str] = []
        auto_cats: list[str] = []
        for category in CommandCategory:
            try:
                val = self.query_one(f"#perm_cat_{category.value}", Select).value
            except Exception:
                continue
            if val == "deny":
                denied_cats.append(category.value)
            elif val == "auto":
                auto_cats.append(category.value)

        if "permissions" not in raw or not isinstance(raw["permissions"], dict):
            raw["permissions"] = {}
        permissions_dict = raw["permissions"]
        registered_tool_set = set(tool_names)
        for list_key, updated_list in (
            ("denied_tools", denied_tools),
            ("require_confirmation", require_confirmation),
            ("auto_approve_tools", auto_approve_tools),
        ):
            existing_entries = permissions_dict.get(list_key)
            if isinstance(existing_entries, list):
                preserved_offline = [
                    str(entry_name)
                    for entry_name in existing_entries
                    if isinstance(entry_name, str) and entry_name not in registered_tool_set
                ]
                updated_list.extend(entry_name for entry_name in preserved_offline if entry_name not in updated_list)
        permissions_dict["denied_tools"] = denied_tools
        permissions_dict["require_confirmation"] = require_confirmation
        permissions_dict["auto_approve_tools"] = auto_approve_tools
        if "bash" not in permissions_dict:
            permissions_dict["bash"] = {}
        permissions_dict["bash"]["denied_categories"] = denied_cats
        permissions_dict["bash"]["auto_approve_categories"] = auto_cats

    def action_dismiss_modal(self) -> None:
        self.dismiss()
