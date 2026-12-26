"""Screen for human approval of Python code execution, showing the code for review."""

from __future__ import annotations

import contextlib
from typing import ClassVar

from rich.syntax import Syntax
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Label, Static

from dendrophis.events import EventBus, PythonExecApprovalEvent, PythonExecProposalEvent
from dendrophis.ui.screens.write_confirmation import truncate_preview


class PythonExecConfirmationScreen(ModalScreen[bool]):
    """Modal dialog showing Python code for execution approval."""

    DEFAULT_CSS = """
    PythonExecConfirmationScreen {
        align: center middle;
    }
    PythonExecConfirmationScreen:focus {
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
    #code-info {
        text-align: center;
        margin-bottom: 1;
        color: $accent;
    }
    #code-container {
        background: $surface-darken-1;
        margin-bottom: 1;
        height: 1fr;
        overflow: auto;
        border: solid $surface;
    }
    #code-container Static {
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

    def __init__(self, event: PythonExecProposalEvent, event_bus: EventBus) -> None:
        super().__init__()
        self.request_id = event.request_id
        self.code = event.code
        self.event_bus = event_bus
        self._responded = False

    def compose(self) -> ComposeResult:
        preview_code = truncate_preview(self.code)
        with Vertical(id="dialog"):
            yield Label("[bold]Python Execution Approval Required[/bold]")
            yield Label("The agent wants to execute:", id="code-info")

            with Vertical(id="code-container"):
                yield Static(
                    Syntax(preview_code, lexer="python", theme="monokai", word_wrap=True, line_numbers=True),
                    id="code-display",
                )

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
        self.event_bus.publish(PythonExecApprovalEvent(request_id=self.request_id, approved=approved))
        with contextlib.suppress(Exception):
            self.dismiss(approved)

    def action_dismiss_reject(self) -> None:
        if self._responded:
            return
        self._responded = True
        self.event_bus.publish(PythonExecApprovalEvent(request_id=self.request_id, approved=False))
        with contextlib.suppress(Exception):
            self.dismiss(False)
