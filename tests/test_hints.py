"""Tests for the startup hints system."""

from __future__ import annotations

import json

import pytest

from dendrophis import hints
from dendrophis.config.schema import DendrophisConfig, MemoryConfig


@pytest.fixture
def clean_state(tmp_path, monkeypatch):
    """Point hint state at a temp file so tests don't touch the real one."""
    state_path = tmp_path / "hints.json"
    monkeypatch.setattr(hints, "HINTS_STATE_PATH", state_path)
    return state_path


def _config_without_embeddings() -> DendrophisConfig:
    config = DendrophisConfig()
    config.memory = MemoryConfig(base_url="", model="")
    return config


def _config_with_embeddings() -> DendrophisConfig:
    config = DendrophisConfig()
    config.memory = MemoryConfig(base_url="http://localhost:8000/v1", model="Qwen3-Embedding-0.6B-8bit")
    return config


def test_embedding_hint_gated_on_configuration(clean_state) -> None:
    pool = hints._build_pool(_config_without_embeddings())
    assert any("embedding" in hint.text.lower() for hint in pool)

    pool = hints._build_pool(_config_with_embeddings())
    assert not any("embedding" in hint.text.lower() for hint in pool)


def test_pick_hint_returns_text_and_records_it(clean_state) -> None:
    config = _config_without_embeddings()
    hint_text = hints.pick_hint(config)
    assert hint_text is not None
    assert isinstance(hint_text, str)

    state = json.loads(clean_state.read_text())
    assert hint_text in state["shown"]


def test_pick_hint_avoids_recently_shown(clean_state) -> None:
    config = _config_without_embeddings()
    pool = hints._build_pool(config)
    all_texts = {hint.text for hint in pool}

    # Show every hint once; each pick should still return a valid hint,
    # and after a full cycle the state resets and keeps rotating.
    seen: set[str] = set()
    for _ in range(len(pool) * 3):
        hint_text = hints.pick_hint(config)
        assert hint_text in all_texts
        seen.add(hint_text)

    # Over enough picks, every hint should have appeared at least once.
    assert seen == all_texts


def test_pick_hint_state_capped(clean_state) -> None:
    config = _config_without_embeddings()
    for _ in range(50):
        hints.pick_hint(config)

    state = json.loads(clean_state.read_text())
    assert len(state["shown"]) <= 20


def test_pick_hint_survives_corrupt_state(clean_state, monkeypatch) -> None:
    clean_state.write_text("not json {{{")
    config = _config_without_embeddings()
    hint_text = hints.pick_hint(config)
    assert hint_text is not None


def test_hint_event_is_publishable() -> None:
    from dendrophis.events import HintEvent

    event = HintEvent(text="test hint")
    assert event.text == "test hint"
