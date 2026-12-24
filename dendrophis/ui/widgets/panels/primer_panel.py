"""PrimerPanel — displays project primer state.

Shows only primer facts (project, tracked files, scout coverage, staleness).
The old "Context gathering / Context learning" turn-count line was removed:
it implied a staged understanding phase that no longer exists — context
comes from the primer manifest plus on-demand file reads from turn 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.markup import escape

from dendrophis.events import (
    ConfigReloadedEvent,
    ContextUpdatedEvent,
    EventBus,
    PrimerLoadedEvent,
    PrimerScreenRequest,
    ScoutProgressEvent,
    listen,
)
from dendrophis.ui.widgets.panels.base import TextPanel

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class PrimerPanel(TextPanel):
    """Panel showing project primer status: project name, tracked files, scout coverage."""

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        self._session = session
        self._event_bus = event_bus
        self._primer_loaded: bool = False
        self._primer_file_count: int = 0
        self._primer_project_name: str = "?"
        self._primer_summarised_count: int = 0
        self._primer_stale_count: int = 0
        self._primer_manifest_tokens: int = 0

    def on_mount(self) -> None:
        self._events = self._event_bus.bind(self)
        self._update_from_session()
        super().on_mount()

    def on_unmount(self) -> None:
        self._events.unsubscribe_all()

    def on_click(self) -> None:
        """Open the primer screen when clicked."""
        self._event_bus.publish(PrimerScreenRequest())

    def _update_from_session(self) -> None:
        """Initialize local cache from session state."""
        info = self._session.load_project_primer()
        if info:
            self._primer_loaded = True
            self._primer_file_count = info.get("file_count", 0)
            self._primer_project_name = info.get("project_name", "?")
            self._primer_summarised_count = info.get("summarised_count", 0)
            self._primer_stale_count = info.get("stale_count", 0)
            self._primer_manifest_tokens = info.get("manifest_tokens", 0)
        else:
            self._primer_loaded = False
            self._primer_file_count = 0
            self._primer_project_name = "?"
            self._primer_summarised_count = 0
            self._primer_stale_count = 0
            self._primer_manifest_tokens = 0

    @listen
    def _on_context_updated(self, event: ContextUpdatedEvent) -> None:
        """Refresh staleness view on turn boundaries (hashes are re-verified on load)."""
        self.update_value()

    @listen
    def _on_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        """Refresh primer state when caching.pr_enabled or config changes."""
        self._update_from_session()
        self.update_value()

    @listen
    def _on_primer_loaded(self, event: PrimerLoadedEvent) -> None:
        """Update primer info when primer is loaded."""
        self._primer_loaded = event.project_id is not None
        self._primer_file_count = event.file_count
        self._primer_project_name = event.project_name or "?"
        self._primer_summarised_count = event.summarised_count
        self._primer_stale_count = event.stale_count
        self._primer_manifest_tokens = event.manifest_tokens
        self.update_value()

    @listen
    def _on_scout_progress(self, event: ScoutProgressEvent) -> None:
        """Advance the scouting progress counter as each file is summarised."""
        self._primer_loaded = True
        self._primer_file_count = event.file_count
        self._primer_summarised_count = event.summarised_count
        self._primer_stale_count = event.stale_count
        self.update_value()

    @staticmethod
    def _format_token_size(token_count: int) -> str:
        """Render a token count in k-notation (1000 -> '1k', 1200 -> '1.2k')."""
        if token_count >= 1000:
            value = f"{token_count / 1000:.1f}"
            if value.endswith(".0"):
                value = value[:-2]
            return f"{value}k"
        return str(token_count)

    @staticmethod
    def _bar(done_count: int, total_count: int, width: int = 10) -> str:
        """Render a small filled/unfilled coverage bar."""
        filled = min(done_count, total_count) * width // total_count if total_count else 0
        return "[#94e2d5]" + "█" * filled + "[dim]" + "░" * (width - filled) + "[/]"

    def render_value(self) -> str:
        """Return the primer status display string."""
        if not self._primer_loaded:
            return "[dim]No primer[/dim]\n[dim]Created automatically on the first file edit.[/dim]"

        # Scout coverage line: green when fully summarised, yellow while the
        # background scout is still working.
        if self._primer_file_count == 0:
            coverage_line = "[dim]0 files tracked[/dim]"
        elif self._primer_summarised_count >= self._primer_file_count:
            coverage_line = (
                f"{self._bar(self._primer_summarised_count, self._primer_file_count)} "
                f"[#94e2d5]{self._primer_file_count}[/] [dim]scouted[/dim]"
            )
        else:
            coverage_line = (
                f"{self._bar(self._primer_summarised_count, self._primer_file_count)} "
                f"[#f9e2af]{self._primer_summarised_count}/{self._primer_file_count}[/] [dim]scouting…[/dim]"
            )

        lines = [f"[bold]{escape(self._primer_project_name)}[/]", coverage_line]
        if self._primer_stale_count > 0:
            lines.append(f"[#f9e2af]{self._primer_stale_count} changed[/]")
        if self._primer_manifest_tokens > 0:
            lines.append(f"[dim]{self._format_token_size(self._primer_manifest_tokens)} tokens[/dim]")

        return "\n".join(lines)
