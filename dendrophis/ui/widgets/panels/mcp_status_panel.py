"""McpStatusPanel — displays status of enabled MCP servers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.markup import escape

from dendrophis.events import ConfigReloadedEvent, EventBus, McpSyncCompletedEvent, listen
from dendrophis.ui.widgets.panels.base import TextPanel

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class McpStatusPanel(TextPanel):
    """Panel showing active MCP server statuses."""

    REFRESH_INTERVAL = 2.0

    DEFAULT_CSS = """
    McpStatusPanel {
        border: solid #cba6f7;
    }
    McpStatusPanel:hover {
        border: solid #89b4fa;
    }
    """

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        self._session = session
        self._event_bus = event_bus
        # Last sync outcome: ConfigReloadedEvent fires before the background
        # sync finishes, so failures are only visible once this event lands.
        self._last_sync_error: str | None = None

    def on_mount(self) -> None:
        self._events = self._event_bus.bind(self)
        super().on_mount()

    def on_unmount(self) -> None:
        self._events.unsubscribe_all()

    @listen
    def _on_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        self.update_value()

    @listen
    def _on_mcp_sync_completed(self, event: McpSyncCompletedEvent) -> None:
        """Refresh against post-sync state and surface sync failures."""
        self._last_sync_error = event.error if not event.success else None
        self.update_value()

    def _on_refresh_tick(self) -> None:
        self.update_value()

    def render_value(self) -> str:
        """Render statuses of enabled MCP servers."""
        manager = getattr(self._session, "mcp_manager", None)
        if not manager:
            return "[dim]No MCP Manager[/dim]"

        enabled_servers = {
            name: server_config for name, server_config in manager.config.mcp_servers.items() if server_config.enabled
        }
        lines: list[str] = []
        if not enabled_servers and not self._last_sync_error:
            return "[dim]No enabled servers[/dim]"
        if self._last_sync_error:
            lines.append(f"[#f38ba8]sync failed:[/] {escape(self._last_sync_error[:80])}")
        for name in sorted(enabled_servers.keys()):
            escaped_name = escape(name)
            if manager.is_server_connected(name):
                lines.append(f"[#a6e3a1]●[/] {escaped_name}")
            else:
                lines.append(f"[#f38ba8]○[/] {escaped_name}")
        return "\n".join(lines)
