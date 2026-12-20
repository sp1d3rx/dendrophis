"""Tool-result and retry-status widgets for the chat log."""

from __future__ import annotations

import json
from typing import Any, NamedTuple

from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Static

from dendrophis.ui.widgets.chat.formatting import _escape_markup_value, _format_tool_args


class ProcessedToolResult(NamedTuple):
    """Display-ready form of a raw tool result."""

    full_output_content: str
    is_error: bool
    parsed_bash: Any | None


def process_tool_result(tool_name: str, content: str, consecutive_failures: int = 0) -> ProcessedToolResult:
    """Process raw tool-result content into display form.

    Shared by ToolResultMessage and history flattening so old tool results
    render exactly like the live widget without mounting one.
    """
    is_error = consecutive_failures > 0
    parsed_bash: Any | None = None
    if tool_name == "bash" and content:
        try:
            parsed_bash = json.loads(content)
            if isinstance(parsed_bash, dict) and parsed_bash.get("returncode", 0) != 0:
                is_error = True
        except json.JSONDecodeError:
            # Bash output is not JSON; treat it as plain text.
            parsed_bash = None

    if tool_name == "bash":
        # isinstance guard: non-dict JSON (e.g. a list) has no .get.
        bash_payload = parsed_bash if isinstance(parsed_bash, dict) else {}
        stdout = str(bash_payload.get("stdout") or "").strip()
        stderr = str(bash_payload.get("stderr") or "").strip()
        combined = [part for part in (stdout, stderr) if part]
        full_output_content = "\n".join(combined) if combined else (content or "")
    elif tool_name in ("edit", "edit_function") and content:
        try:
            parsed_result = json.loads(content)
            if isinstance(parsed_result, dict) and "diff" in parsed_result:
                full_output_content = parsed_result["diff"]
            else:
                full_output_content = content
        except json.JSONDecodeError:
            # Not JSON; show the raw content as-is.
            full_output_content = content
    else:
        full_output_content = content or ""
    return ProcessedToolResult(full_output_content, is_error, parsed_bash)


class ToolResultMessage(Vertical):
    """Displays tool call results with success/failure indicator."""

    DEFAULT_CSS = """
    ToolResultMessage {
        margin: 0;
        padding: 0 1;
        height: auto;
    }
    ToolResultMessage .success {
        color: $success;
    }
    ToolResultMessage .error {
        color: $error;
    }
    ToolResultMessage .content {
        color: $text;
        background: $surface-darken-1;
        padding: 0 1;
        margin-top: 1;
    }
    ToolResultMessage .expansion-hint {
        color: $text-muted;
        background: $surface-darken-1;
        padding: 0 1;
    }
    """

    def __init__(
        self, tool_name: str, content: str, description: str = "", arguments: str = "", consecutive_failures: int = 0
    ) -> None:
        super().__init__()
        self._tool_name = tool_name
        self._content = content
        self._description = description
        self._arguments = arguments
        self._show_detail = consecutive_failures >= 2
        self._expanded = False

        processed = process_tool_result(tool_name, content, consecutive_failures)
        self._is_error = processed.is_error
        self._parsed_bash = processed.parsed_bash
        self._full_output_content = processed.full_output_content

    def on_mount(self) -> None:
        """Initialize widget states once mounted."""
        self._update_display_state()

    def on_click(self) -> None:
        """Toggle expanded view on click."""
        self._expanded = not self._expanded
        self._update_display_state()

    def _update_display_state(self) -> None:
        """Update visibility and text of child widgets based on expansion state."""
        lines_count = len(self._full_output_content.splitlines())
        is_bash = self._tool_name == "bash"

        # 1. Update content widget
        if is_bash:
            self._content_static.styles.display = "block" if self._full_output_content else "none"
            if lines_count > 10 and not self._expanded:
                truncated_content = "\n".join(self._full_output_content.splitlines()[:10])
                self._content_static.update(truncated_content)
            else:
                self._content_static.update(self._full_output_content)
        else:
            show_content = self._expanded or (self._is_error and self._show_detail)
            self._content_static.styles.display = "block" if (show_content and self._full_output_content) else "none"
            self._content_static.update(self._full_output_content)

        # 2. Update hint widget
        if is_bash and lines_count > 10:
            self._hint_static.styles.display = "block"
            if self._expanded:
                self._hint_static.update("(click to collapse)")
            else:
                self._hint_static.update(f"... ({lines_count - 10} more lines, click to expand)")
        else:
            self._hint_static.styles.display = "none"

    def compose(self) -> ComposeResult:
        """Render tool name with key arguments; show error detail only on repeated failures."""
        display_args = _format_tool_args(self._tool_name, self._arguments, self._content)

        exit_str = ""
        if isinstance(self._parsed_bash, dict):
            returncode = self._parsed_bash.get("returncode", 0)
            exit_str = " [green](exit: 0)[/green]" if returncode == 0 else f" [red](exit: {returncode})[/red]"

        escaped_description = _escape_markup_value(self._description) if self._description else ""

        label = f"{self._tool_name}{display_args}{exit_str}"
        if escaped_description:
            label = f"{label} ({escaped_description})"

        header_classes = "error" if self._is_error else "success"
        yield Static(f"[{header_classes}]●[/{header_classes}] {label}", classes=header_classes)

        self._content_static = Static("", markup=False, classes="content")
        yield self._content_static

        self._hint_static = Static("", markup=False, classes="expansion-hint")
        yield self._hint_static


class RetryStatus(Static):
    """Animated countdown shown while waiting for a retry."""

    DEFAULT_CSS = """
    RetryStatus {
        color: $warning;
        text-style: bold italic;
        margin: 0 0 0 1;
        padding: 0 1;
    }
    """

    def __init__(self, message: str, delay: float) -> None:
        super().__init__(markup=False)
        self._message = message
        self._remaining = delay

    def on_mount(self) -> None:
        self.set_interval(0.1, self._tick)

    def _tick(self) -> None:
        if self._remaining <= 0:
            self.update(f"🔄 {self._message}. Retrying now...")
        else:
            self.update(f"🔄 {self._message}. Retrying in {self._remaining:.1f}s...")
            self._remaining -= 0.1
