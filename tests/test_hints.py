"""Tests for the startup hints system."""

from __future__ import annotations

import json

import pytest

from dendrophis import hints
from dendrophis.config.schema import DendrophisConfig, MemoryConfig

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
]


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


def test_sidebar_hint_gated_in_ansi_mode(clean_state) -> None:
    config = _config_without_embeddings()
    config.ui.mode = "tui"
    pool = hints._build_pool(config)
    assert any("sidebar" in hint.text.lower() for hint in pool)

    config.ui.mode = "ansi"
    pool = hints._build_pool(config)
    assert not any("sidebar" in hint.text.lower() for hint in pool)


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
    assert event.icon == "💡"

    info_event = HintEvent(text="config file loaded: ~/x.toml", icon="📄")
    assert info_event.icon == "📄"


# --- problem checks ---


def test_check_ansi_mode(clean_state) -> None:
    config = _config_with_embeddings()
    config.ui.mode = "tui"
    assert hints._check_ansi_mode(config) is None

    config.ui.mode = "ansi"
    hint = hints._check_ansi_mode(config)
    assert hint is not None
    assert "ANSI" in hint

    # Nudge is one-shot: second call returns None.
    assert hints._check_ansi_mode(config) is None


def test_check_memory_db_unwritable(clean_state, tmp_path) -> None:
    config = _config_with_embeddings()
    # A file where a directory should be -> mkdir fails
    blocker = tmp_path / "blocker"
    blocker.write_text("x")
    config.memory_db = str(blocker / "memory.db")
    hint = hints._check_memory_db(config)
    assert hint is not None
    assert "isn't writable" in hint


def test_check_memory_db_writable(clean_state, tmp_path) -> None:
    config = _config_with_embeddings()
    config.memory_db = str(tmp_path / "sub" / "memory.db")
    assert hints._check_memory_db(config) is None


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_probe_embeddings_unreachable(clean_state, monkeypatch) -> None:
    config = _config_with_embeddings()

    def _raise(*args, **kwargs):
        raise ConnectionError("nope")

    monkeypatch.setattr(hints.httpx, "get", _raise)
    hint = hints._probe_embeddings(config)
    assert hint is not None
    assert "didn't respond" in hint


def test_probe_embeddings_model_missing(clean_state, monkeypatch) -> None:
    config = _config_with_embeddings()

    def _fake_get(*args, **kwargs):
        return _FakeResponse({"data": [{"id": "some-other-model"}]})

    monkeypatch.setattr(hints.httpx, "get", _fake_get)
    hint = hints._probe_embeddings(config)
    assert hint is not None
    assert "not found" in hint


def test_probe_embeddings_healthy(clean_state, monkeypatch) -> None:
    config = _config_with_embeddings()

    def _fake_get(*args, **kwargs):
        return _FakeResponse({"data": [{"id": config.memory.model}]})

    monkeypatch.setattr(hints.httpx, "get", _fake_get)
    assert hints._probe_embeddings(config) is None


def test_probe_embeddings_skipped_when_unconfigured(clean_state, monkeypatch) -> None:
    config = _config_without_embeddings()

    def _raise(*args, **kwargs):
        raise AssertionError("probe should not run when embeddings unconfigured")

    monkeypatch.setattr(hints.httpx, "get", _raise)
    assert hints._probe_embeddings(config) is None


def test_check_problem_priority(clean_state, monkeypatch) -> None:
    """Memory DB problem wins over ANSI mode and embedding probe."""
    config = _config_with_embeddings()
    config.ui.mode = "ansi"
    blocker = clean_state.parent / "blocker-file"
    blocker.write_text("x")
    config.memory_db = str(blocker / "memory.db")

    monkeypatch.setattr(hints.httpx, "get", lambda *a, **k: _FakeResponse({"data": [{"id": "other"}]}))
    hint = hints.check_problem(config)
    assert hint is not None
    assert "isn't writable" in hint


def test_check_problem_returns_none_when_healthy(clean_state, monkeypatch) -> None:
    config = _config_with_embeddings()
    config.ui.mode = "tui"
    config.memory_db = str(clean_state.parent / "memory.db")
    monkeypatch.setattr(hints.httpx, "get", lambda *a, **k: _FakeResponse({"data": [{"id": config.memory.model}]}))
    assert hints.check_problem(config) is None
