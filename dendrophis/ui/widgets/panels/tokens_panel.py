"""TokensPanel — displays prompt/completion token counts."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dendrophis.events import EventBus, StatsUpdatedEvent, listen
from dendrophis.ui.widgets.panels.base import TextPanel

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class TokensPanel(TextPanel):
    """Panel showing token usage statistics."""

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        self._session = session
        self._event_bus = event_bus
        # Local cache of stats
        self._prompt_tokens: int = 0
        self._completion_tokens: int = 0
        self._visual_tokens_saved: int = 0

    def on_mount(self) -> None:
        self._events = self._event_bus.bind(self)
        # Initialize from current session state
        self._prompt_tokens = self._session.stats.prompt_tokens
        self._completion_tokens = self._session.stats.completion_tokens
        self._visual_tokens_saved = getattr(self._session.stats, "visual_tokens_saved", 0)
        super().on_mount()

    def on_unmount(self) -> None:
        """Unsubscribe to prevent memory leaks."""
        self._events.unsubscribe_all()

    @listen
    def _on_stats_updated(self, event: StatsUpdatedEvent) -> None:
        """Update local cache when stats change."""
        self._prompt_tokens = event.prompt_tokens
        self._completion_tokens = event.completion_tokens
        # visual_tokens_saved may be absent on stats snapshots that predate it.
        self._visual_tokens_saved = getattr(self._session.stats, "visual_tokens_saved", 0)
        self.update_value()

    def render_value(self) -> str:
        """Return the token display string."""
        total = self._prompt_tokens + self._completion_tokens
        display_text = f"[#89dceb]{total:,}[/] [dim](P:{self._prompt_tokens:,} C:{self._completion_tokens:,})[/]"
        if self._visual_tokens_saved > 0:
            display_text += f" [green](🖼️ -{self._visual_tokens_saved:,})[/green]"
        return display_text
