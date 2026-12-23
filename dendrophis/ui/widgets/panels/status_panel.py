"""StatusPanel — displays current activity status with colored indicators."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from dendrophis.events import (
    EventBus,
    MessageSentEvent,
    StreamingFinishedEvent,
    StreamingStartedEvent,
    TextDeltaEvent,
    ToolCallStartEvent,
    ToolCallStreamingEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
    WaitingForInputEvent,
    listen,
)
from dendrophis.ui.widgets.panels.base import TextPanel

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class StatusPanel(TextPanel):
    """Panel showing current activity status with colored indicators."""

    REFRESH_INTERVAL = 0.5  # Handle flashing via refresh interval

    # Seconds per flash half-cycle; the flash phase is derived from the
    # monotonic clock so render_value() stays idempotent.
    _FLASH_HALF_CYCLE_SECONDS = REFRESH_INTERVAL

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        self._event_bus = event_bus

        # Activity states
        self._message_sent = False
        self._streaming = False
        self._waiting_input = True
        self._tool_calling = False

    def on_mount(self) -> None:
        self._events = self._event_bus.bind(self)
        super().on_mount()  # Start refresh interval

    def on_unmount(self) -> None:
        """Unsubscribe to prevent memory leaks."""
        self._events.unsubscribe_all()

    def _on_refresh_tick(self) -> None:
        """Drive the flash effect: the tick itself now lands on the opposite
        clock phase, so re-rendering here flips the visible indicator color."""
        self.update_value()

    @listen
    def _on_streaming_started(self, event: StreamingStartedEvent) -> None:
        self._message_sent = True
        self._waiting_input = False
        self._tool_calling = False
        self.update_value()

    @listen
    def _on_tool_call_streaming(self, event: ToolCallStreamingEvent) -> None:
        # A tool call is being built in the stream — light up as soon as it
        # starts, not only once execution begins.
        self._tool_calling = True
        self.update_value()

    @listen
    def _on_tool_call_start(self, event: ToolCallStartEvent) -> None:
        self._tool_calling = True
        self.update_value()

    @listen
    def _on_text_delta(self, event: TextDeltaEvent) -> None:
        if not self._streaming:
            self._streaming = True
            self.update_value()

    @listen
    def _on_streaming_finished(self, event: StreamingFinishedEvent) -> None:
        self._streaming = False
        self.update_value()

    @listen
    def _on_tool_execution_started(self, event: ToolExecutionStartedEvent) -> None:
        self._tool_calling = True
        self._waiting_input = False
        self.update_value()

    @listen
    def _on_tool_execution_finished(self, event: ToolExecutionFinishedEvent) -> None:
        self._tool_calling = False
        self.update_value()

    @listen
    def _on_message_sent(self, event: MessageSentEvent) -> None:
        self._message_sent = True
        self._waiting_input = False
        self._tool_calling = False
        self.update_value()

    @listen
    def _on_waiting_for_input(self, event: WaitingForInputEvent) -> None:
        self._waiting_input = True
        self._streaming = False
        self._message_sent = False
        self._tool_calling = False
        self.update_value()

    def render_value(self) -> str:
        """Render the status display.

        The flash phase is derived from the monotonic clock (not a mutable
        flag flipped per render), so repeated renders at the same instant are
        idempotent and the flash rate is stable regardless of how many
        state-change events arrive between ticks.
        """
        flash_on = int(time.monotonic() / self._FLASH_HALF_CYCLE_SECONDS) % 2 == 1

        # Dot indicators
        s_dot = "[#89b4fa]●[/]" if self._message_sent else "[dim]○[/]"
        c_dot = "[#a6e3a1]●[/]" if self._streaming else "[dim]○[/]"
        w_dot = "[#f9e2af]●[/]" if self._waiting_input else "[dim]○[/]"
        t_dot = "[#f38ba8]●[/]" if self._tool_calling else "[dim]○[/]"

        # Flashing effect for active items
        if flash_on:
            if self._message_sent:
                s_dot = "[#b4befe]●[/]"
            if self._streaming:
                c_dot = "[#94e2d5]●[/]"
            if self._waiting_input:
                w_dot = "[#fef08a]●[/]"
            if self._tool_calling:
                t_dot = "[#eba0ac]●[/]"

        return f"{s_dot} Send    {c_dot} Stream\n{w_dot} Ready   {t_dot} Tool"
