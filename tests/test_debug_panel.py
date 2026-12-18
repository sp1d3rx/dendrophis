"""DebugPanel surfaces live runtime internals (threads, tasks, widgets, tokens)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

from dendrophis.events import EventBus
from dendrophis.ui.widgets.panels.debug_panel import DebugPanel
from dendrophis.ui.widgets.panels.registry import PanelRegistry


def test_debug_panel_is_auto_discovered() -> None:
    PanelRegistry.discover()
    assert "debug" in PanelRegistry.ids(), "DebugPanel not registered under panel_id 'debug'"


def test_debug_panel_renders_thread_count() -> None:
    session = SimpleNamespace(stats=SimpleNamespace(prompt_tokens=1234, completion_tokens=56))
    event_bus = EventBus()
    panel = DebugPanel(session, event_bus)

    rendered = panel.render_value()

    assert "threads:" in rendered
    # active_count is always >= 1 for the running test process.
    assert str(threading.active_count()) in rendered


def test_debug_panel_degrades_without_stats() -> None:
    session = SimpleNamespace(stats=None)
    event_bus = EventBus()
    panel = DebugPanel(session, event_bus)

    rendered = panel.render_value()

    # Tokens omitted gracefully; core counters still present.
    assert "prompt:" not in rendered
    assert "threads:" in rendered
