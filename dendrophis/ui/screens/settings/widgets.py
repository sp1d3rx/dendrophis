"""Reusable widgets for the settings screen: MCP server editor and numeric slider."""

from __future__ import annotations

from typing import Any

from textual import events
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.reactive import reactive
from textual.widget import Widget
from textual.widgets import Button, Input, Label, Switch


class McpServerEntryRow(Vertical):
    """Dynamic container for editing a single MCP server configuration."""

    DEFAULT_CSS = """
    McpServerEntryRow {
        height: auto;
        margin-bottom: 2;
        padding: 1;
        border: solid $primary 30%;
        background: $surface-darken-1;
    }
    .mcp-header-row {
        height: auto;
        margin-bottom: 1;
        align: left middle;
    }
    .mcp-name-label {
        width: auto;
        margin-right: 1;
        align: left middle;
    }
    .mcp-name-input {
        width: 25;
        margin-right: 2;
        height: 3;
    }
    .mcp-enabled-switch {
        margin-right: 2;
    }
    .mcp-del-btn {
        width: 10;
    }
    .mcp-fields-row {
        height: auto;
        margin-bottom: 1;
    }
    .mcp-field-col {
        width: 1fr;
        padding-right: 2;
        height: auto;
    }
    .mcp-field-col:last-child {
        padding-right: 0;
    }
    .mcp-label {
        color: $text;
        text-style: bold;
        margin-bottom: 0;
    }
    .mcp-input {
        width: 100%;
        height: 3;
    }
    """

    def __init__(
        self,
        server_name: str,
        command: str,
        arguments: list[str],
        env_vars: dict[str, str] | None,
        enabled: bool,
        url: str | None = None,
    ) -> None:
        super().__init__()
        self._initial_name = server_name
        self._initial_command = command or ""
        self._initial_args = arguments
        self._initial_env = env_vars or {}
        self._initial_enabled = enabled
        self._initial_url = url or ""

    def compose(self) -> ComposeResult:
        with Horizontal(classes="mcp-header-row"):
            yield Label("Server Name:", classes="mcp-name-label")
            yield Input(value=self._initial_name, placeholder="e.g. gkeep", classes="mcp-name-input")
            yield Switch(value=self._initial_enabled, classes="mcp-enabled-switch")
            yield Button("Delete", variant="error", classes="mcp-del-btn")

        with Horizontal(classes="mcp-fields-row"):
            with Vertical(classes="mcp-field-col"):
                yield Label("Command", classes="mcp-label")
                yield Input(value=self._initial_command, placeholder="e.g. npx", classes="mcp-input mcp-command")

            with Vertical(classes="mcp-field-col"):
                yield Label("URL (SSE)", classes="mcp-label")
                yield Input(value=self._initial_url, placeholder="e.g. http://...", classes="mcp-input mcp-url")

            with Vertical(classes="mcp-field-col"):
                yield Label("Arguments (comma-separated)", classes="mcp-label")
                arguments_string = ", ".join(self._initial_args)
                yield Input(
                    value=arguments_string,
                    placeholder="e.g. -y, @modelcontextprotocol/server-postgres",
                    classes="mcp-input mcp-args",
                )

            with Vertical(classes="mcp-field-col"):
                yield Label("Env Variables (KEY=VAL, comma-separated)", classes="mcp-label")
                env_string = ", ".join(f"{env_key}={env_value}" for env_key, env_value in self._initial_env.items())
                yield Input(
                    value=env_string,
                    placeholder="e.g. DB_URL=postgresql://localhost",
                    classes="mcp-input mcp-env",
                )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.has_class("mcp-del-btn"):
            self.remove()

    def get_data(self) -> dict:
        switch = self.query_one(Switch)

        server_name = self.query_one(".mcp-name-input", Input).value.strip()
        command = self.query_one(".mcp-command", Input).value.strip()
        url = self.query_one(".mcp-url", Input).value.strip()
        args_str = self.query_one(".mcp-args", Input).value
        env_str = self.query_one(".mcp-env", Input).value
        enabled = switch.value

        arguments_list = []
        if args_str.strip():
            arguments_list = [argument.strip() for argument in args_str.split(",") if argument.strip()]

        env_dict = {}
        if env_str.strip():
            for part in env_str.split(","):
                part = part.strip()
                if not part:
                    continue
                if "=" in part:
                    env_key, env_value = part.split("=", 1)
                    env_dict[env_key.strip()] = env_value.strip()

        config = {
            "enabled": enabled,
        }
        if command:
            config["command"] = command
        if arguments_list:
            config["args"] = arguments_list
        if env_dict:
            config["env"] = env_dict
        if url:
            config["url"] = url

        return {
            "name": server_name,
            "config": config,
        }


class McpServerListEditor(Vertical):
    """Editor for a list of MCP servers."""

    DEFAULT_CSS = """
    McpServerListEditor {
        height: auto;
        margin-bottom: 1;
        padding: 1;
    }
    .add-mcp-btn {
        margin-top: 1;
        width: 25;
    }
    """

    def __init__(self, title: str, initial_servers: dict[str, Any], id: str) -> None:
        super().__init__(id=id)
        self._title = title
        self._initial_servers = initial_servers

    def compose(self) -> ComposeResult:
        yield Label(self._title, classes="settings-section")
        with Vertical(id="mcp-container"):
            for server_name, server_config in self._initial_servers.items():
                command = (
                    server_config.command if hasattr(server_config, "command") else server_config.get("command", "")
                )
                args = server_config.args if hasattr(server_config, "args") else server_config.get("args", [])
                env = server_config.env if hasattr(server_config, "env") else server_config.get("env", {})
                enabled = (
                    server_config.enabled if hasattr(server_config, "enabled") else server_config.get("enabled", True)
                )
                url = server_config.url if hasattr(server_config, "url") else server_config.get("url", "")
                yield McpServerEntryRow(server_name, command, args, env, enabled, url)
        yield Button("+ Add MCP Server", classes="add-mcp-btn", variant="success")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.has_class("add-mcp-btn"):
            self.query_one("#mcp-container").mount(McpServerEntryRow("", "", [], {}, True, ""))

    def get_servers_dict(self) -> dict[str, dict]:
        servers_dictionary = {}
        for row in self.query(McpServerEntryRow):
            data = row.get_data()
            name = data["name"]
            if name:
                servers_dictionary[name] = data["config"]
        return servers_dictionary


class Slider(Widget, can_focus=True):
    """A custom slider widget for numerical values, snapping to 32k detents."""

    DEFAULT_CSS = """
    Slider {
        width: 100%;
        height: 3;
        background: $surface;
        border: tall transparent;
        padding: 0 1;
        align: left middle;
    }
    Slider:focus {
        border: tall $accent;
    }
    """

    value = reactive(0)

    class Changed(Message):
        """Emitted when the slider value changes."""

        def __init__(self, value: int) -> None:
            super().__init__()
            self.value = value

    def __init__(
        self,
        value: int,
        min_value: int,
        max_value: int,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.min_value = min_value
        self.max_value = max_value
        self.detents: list[int] = []
        self._rebuild_detents()
        self.value = self._snap_to_detent(value)

    def _rebuild_detents(self, extra_value: int | None = None) -> None:
        """Build 32k-spaced detents between min_value and max_value, optionally including an exact value."""
        detents_list = [self.min_value]
        step_size = 32768
        current_step = step_size
        while current_step <= self.max_value:
            if current_step > self.min_value:
                detents_list.append(current_step)
            current_step += step_size
        if self.max_value not in detents_list:
            detents_list.append(self.max_value)
        if extra_value is not None and extra_value >= self.min_value:
            detents_list.append(extra_value)
        self.detents = sorted(set(detents_list))

    def _snap_to_detent(self, target_value: int) -> int:
        return min(self.detents, key=lambda detent: abs(detent - target_value))

    def _current_detent_index(self) -> int:
        if self.value in self.detents:
            return self.detents.index(self.value)
        nearest = self._snap_to_detent(self.value)
        return self.detents.index(nearest)

    def set_bounds_and_value(self, target_value: int, max_value: int | None = None) -> None:
        """Update max_value/detents safely and select target_value without crashing render()."""
        clamped_target = max(self.min_value, int(target_value))
        if max_value is not None:
            self.max_value = max(self.min_value, int(max_value))
        if clamped_target > self.max_value:
            self.max_value = clamped_target
        self._rebuild_detents(extra_value=clamped_target)
        self.value = clamped_target

    def render(self) -> str:
        # Calculate visual progress based on detent index
        total_detents = len(self.detents)
        current_index = self._current_detent_index()

        track_width = self.size.width - 20  # Reserve space for the value label
        if track_width <= 0:
            track_width = 20

        progress_ratio = current_index / (total_detents - 1) if total_detents > 1 else 0.0

        pointer_position = int(progress_ratio * track_width)
        pointer_position = max(0, min(pointer_position, track_width))

        completed_track = "\u2588" * pointer_position
        slider_pointer = "\u25cf"
        remaining_track = "\u2591" * max(0, track_width - pointer_position - 1)

        # Format label (e.g. 32k, 64k)
        display_label = f"{self.value // 1024}k" if self.value >= 1024 else str(self.value)

        return f"[{completed_track}{slider_pointer}{remaining_track}] {display_label}"

    def key_left(self) -> None:
        current_index = self._current_detent_index()
        self.value = self.detents[max(0, current_index - 1)]
        self.post_message(self.Changed(self.value))

    def key_right(self) -> None:
        current_index = self._current_detent_index()
        self.value = self.detents[min(len(self.detents) - 1, current_index + 1)]
        self.post_message(self.Changed(self.value))

    def on_click(self, click_event: events.Click) -> None:
        self.focus()
        track_width = self.size.width - 20
        if track_width <= 0:
            return

        # Estimate the detent target from click position
        relative_click_x = click_event.x - 2  # Account for border/padding
        progress_ratio = relative_click_x / track_width
        progress_ratio = max(0.0, min(progress_ratio, 1.0))

        target_value = self.min_value + progress_ratio * (self.max_value - self.min_value)
        self.value = min(self.detents, key=lambda detent: abs(detent - target_value))
        self.post_message(self.Changed(self.value))
