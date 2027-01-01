"""ApiKeyPrompt — modal screen for first-run endpoint and optional API key setup."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class ApiKeyPromptScreen(ModalScreen[str]):
    """Prompts for an OpenAI-compatible endpoint URL and optional API key."""

    DEFAULT_CSS = """
    ApiKeyPromptScreen {
        align: center middle;
    }
    ApiKeyPromptScreen Vertical {
        width: 68;
        height: auto;
        padding: 2 4;
        background: $surface;
        border: round $accent;
    }
    ApiKeyPromptScreen Label { margin-bottom: 1; }
    ApiKeyPromptScreen Input { margin-bottom: 1; }
    """

    def __init__(self, session: Session) -> None:
        super().__init__()
        self._session = session

    def compose(self) -> ComposeResult:
        current_url = self._session.config.llm.base_url
        heading = "Set up your LLM endpoint." if not current_url else "Update LLM connection."
        subtitle = (
            "Enter an OpenAI-compatible base URL and optional API key (leave blank for local servers).\n"
            "You can also set [italic]DENDROPHIS_API_KEY[/italic] in your environment."
        )
        if current_url:
            subtitle = (
                f"Current endpoint: [accent]{escape(current_url)}[/accent]\n"
                "Update the URL or API key below (leave key blank for local servers)."
            )
        with Vertical():
            yield Label(f"[bold]{heading}[/bold]")
            yield Label(subtitle)
            yield Label("Endpoint URL")
            yield Input(
                value=current_url,
                placeholder="http://localhost:11434/v1 or https://api.openai.com/v1",
                id="url-input",
            )
            yield Label("API Key (optional)")
            yield Input(placeholder="sk-... (leave blank if not required)", password=True, id="key-input")
            yield Label("", id="error-label")
            yield Button("Continue to Model Picker", variant="primary", id="ok-btn")

    def on_mount(self) -> None:
        target_id = "#key-input" if self._session.config.llm.base_url else "#url-input"
        self.query_one(target_id, Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "url-input":
            self.query_one("#key-input", Input).focus()
            return
        self._save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "ok-btn":
            self._save()

    def _save(self) -> None:
        base_url = self.query_one("#url-input", Input).value.strip()
        api_key = self.query_one("#key-input", Input).value.strip()
        error_label = self.query_one("#error-label", Label)
        if not base_url:
            error_label.update("[red]Endpoint URL cannot be empty.[/red]")
            return
        if not base_url.startswith(("http://", "https://")):
            error_label.update("[red]Endpoint URL must start with http:// or https://.[/red]")
            return
        self._session.set_endpoint(base_url, api_key)
        self.dismiss(api_key)
