"""Tool-result and retry-status widgets for the chat log."""

from __future__ import annotations

import json
from typing import Any, NamedTuple

from rich.text import Text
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


class ToolResultMessage(Static):
    """Single leaf widget displaying tool call results with click-to-expand output."""

    DEFAULT_CSS = """
    ToolResultMessage {
        margin: 0;
        padding: 0 1;
        height: auto;
    }
    """

    def __init__(
        self, tool_name: str, content: str, description: str = "", arguments: str = "", consecutive_failures: int = 0
    ) -> None:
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
        self._output_lines: list[str] | None = None
        self._header_text = self._build_header_text()
        super().__init__(self._build_display_text(), markup=False)

    def _build_header_text(self) -> Text:
        """Build the styled 1-line tool header once."""
        display_args = _format_tool_args(self._tool_name, self._arguments, self._content)

        exit_str = ""
        if isinstance(self._parsed_bash, dict):
            returncode = self._parsed_bash.get("returncode", 0)
            exit_str = " [green](exit: 0)[/green]" if returncode == 0 else f" [red](exit: {returncode})[/red]"

        escaped_description = _escape_markup_value(self._description) if self._description else ""
        label = f"{self._tool_name}{display_args}{exit_str}"
        if escaped_description:
            label = f"{label} ({escaped_description})"

        indicator_color = "red" if self._is_error else "green"
        return Text.from_markup(f"[{indicator_color}]●[/{indicator_color}] {label}")

    def _get_output_lines(self) -> list[str]:
        if self._output_lines is None:
            self._output_lines = self._full_output_content.splitlines()
        return self._output_lines

    def _build_display_text(self) -> Text:
        """Build the visible Rich Text without parsing hidden payloads when collapsed."""
        is_bash = self._tool_name == "bash"
        show_content = is_bash or self._expanded or (self._is_error and self._show_detail)
        if not show_content or not self._full_output_content:
            return self._header_text

        rendered = self._header_text.copy()
        if is_bash:
            output_lines = self._get_output_lines()
            lines_count = len(output_lines)
            if lines_count > 10 and not self._expanded:
                rendered.append("\n\n")
                rendered.append("\n".join(output_lines[:10]))
                rendered.append(f"\n... ({lines_count - 10} more lines, click to expand)", style="dim")
            elif lines_count > 10:
                rendered.append("\n\n")
                rendered.append(self._full_output_content)
                rendered.append("\n(click to collapse)", style="dim")
            else:
                rendered.append("\n\n")
                rendered.append(self._full_output_content)
        else:
            rendered.append("\n\n")
            rendered.append(self._full_output_content)
        return rendered

    def on_click(self) -> None:
        """Toggle expanded view on click."""
        self._expanded = not self._expanded
        self._update_display_state()

    def _update_display_state(self) -> None:
        """Refresh displayed renderable after expansion state changes."""
        self.update(self._build_display_text())


class RetryStatus(Static):
    """Animated countdown shown while waiting for a retry."""

    DEFAULT_CSS = """
    RetryStatus {
        height: 1;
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
            self.update(f"🔄 {self._message}. Retrying now...", layout=False)
        else:
            self.update(f"🔄 {self._message}. Retrying in {self._remaining:.1f}s...", layout=False)
            self._remaining -= 0.1
