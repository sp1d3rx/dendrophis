"""Simple chat-log widgets: system messages, errors, and hint banners."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.widgets import Static


class ErrorMessage(Static):
    """Chat bubble displaying a stream or tool error."""

    DEFAULT_CSS = """
    ErrorMessage {
        color: $error;
        margin: 1 0 0 0;
        padding: 0 1;
    }
    ErrorMessage .label { text-style: bold; }
    """

    def __init__(self, text: str) -> None:
        super().__init__()
        self._text = text

    def compose(self) -> ComposeResult:
        yield Static("⚠ Error", classes="label")
        yield Static(self._text, markup=False)


class SystemMessage(Static):
    """Italicised status line for internal events (e.g. model switches)."""

    DEFAULT_CSS = """
    SystemMessage {
        color: $text-muted;
        text-style: italic;
        margin: 1 0 0 0;
        padding: 0 1;
        border-left: double $panel;
    }
    """

    def __init__(self, text: str) -> None:
        super().__init__(f"⚙ {text}")
        # Durable copy for the flatten path: str(render()) would lose markup
        # and control characters, so flattening reads this instead.
        self._text = text


class HintBanner(Static):
    """Small hint banner shown once at startup."""

    DEFAULT_CSS = """
    HintBanner {
        color: $text-muted;
        text-style: italic;
        margin: 1 0 0 0;
        padding: 0 1;
        border-left: heavy $primary;
        height: auto;
    }
    """

    def __init__(self, text: str, icon: str = "💡") -> None:
        super().__init__(f"{icon} {text}")
