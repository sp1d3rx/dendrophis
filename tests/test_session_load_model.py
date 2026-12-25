"""Resuming a session must switch the active model like switch_model does.

Regression: Session.load_session restored the saved model only via the
persister's side-effect mutation of the shared config and emitted only
Context/Stats events. Chat ran the restored model, but UI panels that cache
model state from ModelSwitchedEvent kept showing the pre-load model.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from dendrophis.config.loader import ConfigLoader
from dendrophis.events import ModelSwitchedEvent
from dendrophis.llm.models import ModelInfo
from dendrophis.session.session import Session

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_session,
]
CONFIG_ENV_VARS = ("DENDROPHIS_API_KEY", "DENDROPHIS_BASE_URL", "DENDROPHIS_MODEL", "DENDROPHIS_CONFIG")


class _RecordingBus:
    def __init__(self) -> None:
        self.published: list[object] = []

    def publish(self, event: object) -> None:
        self.published.append(event)


class _StubPersister:
    def __init__(self, summary: dict[str, object]) -> None:
        self._summary = summary

    def load(self, path: str, as_fork: bool = False) -> tuple[dict[str, object], str, Path | None]:
        return self._summary, "loaded-session-id", Path(path)


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for env_var in CONFIG_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    path = tmp_path / "dendrophis.yaml"
    path.write_text("llm:\n  model: current-model\n  api_key: test-key\n  base_url: http://127.0.0.1:9/v1\n")
    return path


def test_load_session_emits_model_switched_for_saved_model(config_file: Path) -> None:
    bus = _RecordingBus()
    load_result = ConfigLoader.load(str(config_file))
    session = Session(
        config_loader=load_result.loader,
        event_bus=bus,  # type: ignore[arg-type]
        persister=_StubPersister({"model": "saved-model", "fork_name": None, "parent_session_id": None}),
    )
    session.models_by_id = {"saved-model": ModelInfo(id="saved-model", context_window=8192)}
    session.config.llm.context_limit = 131072

    summary = session.load_session("session-loaded.json.xz")

    assert summary is not None
    assert session.config.llm.model == "saved-model"
    assert session.llm._config.model == "saved-model"
    assert session.config.llm.context_limit == 8192
    switched = [event for event in bus.published if isinstance(event, ModelSwitchedEvent)]
    assert len(switched) == 1
    assert switched[0].model_id == "saved-model"
    assert switched[0].context_window == 8192
