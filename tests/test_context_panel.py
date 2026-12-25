"""Regression tests for ContextPanel and EventBridge context percentage synchronization."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dendrophis.events import ConfigReloadedEvent, ContextUpdatedEvent, EventBus, ModelSwitchedEvent
from dendrophis.ui.widgets.panels.context_panel import ContextPanel
from dendrophis.web.bridge import EventBridge

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_ui,
    pytest.mark.subsystem_web,
]


def _make_fake_session(token_count: int, context_limit: int) -> SimpleNamespace:
    config = SimpleNamespace(llm=SimpleNamespace(context_limit=context_limit))
    context = SimpleNamespace(
        token_count=token_count,
        token_pct=(token_count / context_limit) if context_limit > 0 else 0.0,
    )
    return SimpleNamespace(config=config, context=context)


def test_context_panel_recomputes_percentage_when_model_context_window_changes() -> None:
    """Loading a session before fetch_models clamps context_limit must not leave stale token_pct."""
    session = _make_fake_session(token_count=125_000, context_limit=1_048_576)
    bus = EventBus()
    panel = ContextPanel(session=session, event_bus=bus)
    panel.update_value = lambda: None  # type: ignore[method-assign]

    # Session loads under initial 1M config limit -> ~11.9%.
    panel._on_context_updated(
        ContextUpdatedEvent(
            token_count=125_000,
            token_pct=125_000 / 1_048_576,
            turn_count=10,
            full_chat_restored=True,
        )
    )
    assert "11.9%" in panel.render_value()

    # fetch_models clamps context_limit to 196,608 and emits ModelSwitchedEvent.
    session.config.llm.context_limit = 196_608
    panel._on_model_switched(ModelSwitchedEvent(model_id="test-model", context_window=196_608))

    rendered = panel.render_value()
    assert "63.6%" in rendered
    assert "125,000 / 196,608" in rendered


def test_context_panel_recomputes_percentage_on_config_reload() -> None:
    session = _make_fake_session(token_count=50_000, context_limit=200_000)
    bus = EventBus()
    panel = ContextPanel(session=session, event_bus=bus)
    panel.update_value = lambda: None  # type: ignore[method-assign]

    panel._on_context_updated(
        ContextUpdatedEvent(token_count=50_000, token_pct=0.25, turn_count=2, full_chat_restored=False)
    )
    assert "25.0%" in panel.render_value()

    session.config.llm.context_limit = 100_000
    panel._on_config_reloaded(ConfigReloadedEvent(external=False))

    rendered = panel.render_value()
    assert "50.0%" in rendered
    assert "50,000 / 100,000" in rendered


def test_web_bridge_recomputes_context_pct_on_model_switched() -> None:
    bridge = EventBridge(initial_model="test-model", context_limit=1_048_576)
    bridge._handle_context_updated(
        ContextUpdatedEvent(
            token_count=125_000,
            token_pct=125_000 / 1_048_576,
            turn_count=10,
            full_chat_restored=True,
        )
    )
    assert bridge._session_stats["context_pct"] == 11.9

    bridge._handle_model_switched(ModelSwitchedEvent(model_id="test-model", context_window=196_608))
    assert bridge._session_stats["context_limit"] == 196_608
    assert bridge._session_stats["context_pct"] == 63.6
