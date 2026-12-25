"""DebugPanel surfaces live runtime internals (threads, tasks, widgets, tokens)."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from dendrophis.events import EventBus
from dendrophis.ui.widgets.panels.debug_panel import DebugPanel
from dendrophis.ui.widgets.panels.registry import PanelRegistry

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_ui,
]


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


@pytest.mark.asyncio
async def test_debug_panel_tick_rerenders_live_stats() -> None:
    """The refresh timer must actually re-render: a tick with changed stats
    has to push the new numbers into the widget.

    Regression: Panel._on_refresh_tick is a no-op, so a TextPanel that only
    sets REFRESH_INTERVAL rendered once at mount and froze until restart.
    """
    import asyncio

    from textual.app import App

    stats = SimpleNamespace(prompt_tokens=1234, completion_tokens=56)
    session = SimpleNamespace(stats=stats)
    panel = DebugPanel(session, EventBus())

    class Host(App):
        def on_mount(self) -> None:
            self.mount(panel)

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()

        updates: list[object] = []
        original_update = panel.update

        def capturing_update(content, **kwargs):
            updates.append(content)
            return original_update(content, **kwargs)

        panel.update = capturing_update  # type: ignore[method-assign]

        # Change live state, then fire the tick the timer would fire.
        stats.prompt_tokens = 9999
        panel._on_refresh_tick()
        await pilot.pause()

        assert updates, "refresh tick did not re-render the panel"
        # Token counts render comma-formatted ("9,999").
        assert any("9,999" in str(content) for content in updates), f"tick rendered stale content: {updates}"


@pytest.mark.asyncio
async def test_text_panel_refresh_timer_fires_update() -> None:
    """End-to-end: with REFRESH_INTERVAL set, the mounted panel's timer
    drives update_value without any manual call."""
    import asyncio

    from textual.app import App

    from dendrophis.ui.widgets.panels.base import TextPanel

    class CountingPanel(TextPanel):
        REFRESH_INTERVAL = 0.05
        tick_count = 0

        def render_value(self) -> str:
            type(self).tick_count += 1
            return f"ticks:{type(self).tick_count}"

    CountingPanel.tick_count = 0
    panel = CountingPanel()

    class Host(App):
        def on_mount(self) -> None:
            self.mount(panel)

    app = Host()
    async with app.run_test() as pilot:
        await pilot.pause()
        after_mount = CountingPanel.tick_count
        # Give the timer a couple of ticks' worth of real time.
        await asyncio.sleep(0.15)
        await pilot.pause()
        assert CountingPanel.tick_count > after_mount, "timer never drove a re-render (tick count frozen)"
