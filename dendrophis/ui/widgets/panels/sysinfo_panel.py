"""SysInfoPanel — displays system information with sparklines."""

from __future__ import annotations

import logging
import platform
from typing import TYPE_CHECKING

import psutil
from textual.app import ComposeResult
from textual.widgets import Sparkline, Static

from dendrophis.ui.widgets.panels.event_panel import EventPanel

if TYPE_CHECKING:
    from dendrophis.events import EventBus
    from dendrophis.session.session import Session

logger = logging.getLogger(__name__)


class SysInfoPanel(EventPanel):
    """Panel showing system metrics with sparklines."""

    REFRESH_INTERVAL = 5.0

    DEFAULT_CSS = """
    SysInfoPanel Static {
        margin-top: 1;
    }
    SysInfoPanel Sparkline {
        height: 1;
        color: #a6adc8;
    }
    SysInfoPanel Sparkline.warning {
        color: #f9e2af;
    }
    SysInfoPanel Sparkline.critical {
        color: #f38ba8;
    }
    """

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        # Unused by this panel today, but kept to match the (session, event_bus)
        # constructor contract every panel must satisfy for the sidebar.
        self._session = session
        self._event_bus = event_bus

        # History for sparklines
        self._max_history = 30
        self._cpu_history: list[float] = []
        self._mem_history: list[float] = []

        # Widgets
        self._header_label = Static()
        self._cpu_label = Static()
        self._cpu_sparkline = Sparkline(data=[0.0], summary_function=max)
        self._mem_label = Static()
        self._mem_sparkline = Sparkline(data=[0.0], summary_function=max)

    def compose(self) -> ComposeResult:
        yield self._header_label
        yield self._cpu_label
        yield self._cpu_sparkline
        yield self._mem_label
        yield self._mem_sparkline

    def on_mount(self) -> None:
        super().on_mount()
        self._on_refresh_tick()

    def _on_refresh_tick(self) -> None:
        """Update metrics and sparklines."""
        try:
            needs_layout = not getattr(self, "_labels_rendered_once", False)
            self._labels_rendered_once = True

            # Update Header
            self._header_label.update(
                f"[#a6adc8]{platform.system()}[/] [dim]{platform.release()}[/]",
                layout=needs_layout,
            )

            # CPU
            cpu_usage = psutil.cpu_percent()
            self._cpu_history.append(cpu_usage)
            self._cpu_history = self._cpu_history[-self._max_history :]
            self._cpu_sparkline.data = self._cpu_history
            self._cpu_label.update(f"CPU: [#a6adc8]{cpu_usage:>4.0f}%[/]", layout=needs_layout)

            # CPU threshold coloring (higher is worse)
            if cpu_usage >= 90:
                self._cpu_sparkline.add_class("critical")
                self._cpu_sparkline.remove_class("warning")
            elif cpu_usage >= 70:
                self._cpu_sparkline.add_class("warning")
                self._cpu_sparkline.remove_class("critical")
            else:
                self._cpu_sparkline.remove_class("critical", "warning")

            # Memory
            mem = psutil.virtual_memory()
            mem_avail_mb = mem.available / (1024 * 1024)
            # Use % available for the sparkline to show headroom
            mem_avail_pct = (mem.available / mem.total) * 100
            self._mem_history.append(mem_avail_pct)
            self._mem_history = self._mem_history[-self._max_history :]
            self._mem_sparkline.data = self._mem_history
            self._mem_label.update(f"Mem: [#a6adc8]{mem_avail_mb:.0f} MB avail[/]", layout=needs_layout)

            # Memory threshold coloring (lower available % is worse)
            mem_used_pct = 100 - mem_avail_pct
            if mem_used_pct >= 95:
                self._mem_sparkline.add_class("critical")
                self._mem_sparkline.remove_class("warning")
            elif mem_used_pct >= 80:
                self._mem_sparkline.add_class("warning")
                self._mem_sparkline.remove_class("critical")
            else:
                self._mem_sparkline.remove_class("critical", "warning")

        except Exception as sampling_error:
            # psutil can fail in restricted environments (containers, sandboxes);
            # keep the panel usable but surface the cause in the log.
            logger.warning("SysInfoPanel metric sampling failed: %s", sampling_error, exc_info=True)
            self._header_label.update(f"System: Error ({sampling_error})")
            self._cpu_label.update("CPU: N/A")
            self._mem_label.update("Mem: N/A")
