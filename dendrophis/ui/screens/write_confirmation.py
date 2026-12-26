"""Screen for human approval of new file writes, showing the content."""

from __future__ import annotations

import contextlib
from typing import ClassVar

from rich.markup import escape
from rich.syntax import Syntax
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from dendrophis.events import EventBus, WriteApprovalEvent, WriteProposalEvent
from dendrophis.ui.common import lexer_for_path, truncate_preview

_lexer_for = lexer_for_path


class WriteConfirmationScreen(ModalScreen[bool]):
    """Modal dialog showing file content for write approval."""

    DEFAULT_CSS = """
    WriteConfirmationScreen {
        align: center middle;
    }
    WriteConfirmationScreen:focus {
        outline: none;
    }
    #dialog {
        width: 90%;
        max-width: 120;
        height: 80%;
        background: $panel;
        border: thick $primary;
        padding: 1;
    }
    #dialog Label {
        width: 100%;
        text-align: center;
    }
    #file-info {
        text-align: center;
        margin-bottom: 1;
        color: $accent;
    }
    #content-container {
        background: $surface-darken-1;
        margin-bottom: 1;
        height: 1fr;
        overflow: auto;
        border: solid $surface;
    }
    #content-container Static {
        padding: 1;
        width: 100%;
    }
    #buttons {
        width: 100%;
        height: auto;
        align: center middle;
    }
    #buttons Button {
        margin: 0 1;
    }
    """

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("escape", "dismiss_reject", "Reject"),
    ]

    def __init__(self, event: WriteProposalEvent, event_bus: EventBus) -> None:
        super().__init__()
        self.request_id = event.request_id
        self.file_path = event.file_path
        self.content = event.content
        self.event_bus = event_bus
        self._responded = False

    def compose(self) -> ComposeResult:
        lexer = _lexer_for(self.file_path)
        preview_content = truncate_preview(self.content)
        with Vertical(id="dialog"):
            yield Label("[bold]Write Approval Required[/bold]")
            yield Label(f"New file: {escape(self.file_path)}", id="file-info")

            with Vertical(id="content-container"):
                yield Static(Syntax(preview_content, lexer=lexer, theme="monokai", word_wrap=False, line_numbers=True))

            with Horizontal(id="buttons"):
                yield Button("Approve (Enter)", variant="primary", id="approve")
                yield Button("Reject (Esc)", variant="error", id="reject")

    def on_mount(self) -> None:
        self.query_one("#approve", Button).focus()

    def mark_cancelled(self) -> None:
        """Mark this modal cancelled so it can never publish a stale approval."""
        self._responded = True

    def on_screen_resume(self) -> None:
        """Auto-dismiss if this modal was cancelled while buried in the stack."""
        if self._responded:
            with contextlib.suppress(Exception):
                self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if self._responded:
            return
        self._responded = True
        approved = event.button.id == "approve"
        self.event_bus.publish(WriteApprovalEvent(request_id=self.request_id, approved=approved))
        with contextlib.suppress(Exception):
            self.dismiss(approved)

    def action_dismiss_reject(self) -> None:
        if self._responded:
            return
        self._responded = True
        self.event_bus.publish(WriteApprovalEvent(request_id=self.request_id, approved=False))
        with contextlib.suppress(Exception):
            self.dismiss(False)
