"""Surface log: per-turn record of surfaced memory associations.

Developer observability behind memory.surface_log_enabled: every association
injected into context appends one JSONL line (trigger, memory id, score,
confidence) so association thresholds can be tuned against real turns.
"""

from __future__ import annotations

import json

import pytest

from dendrophis.config.schema import DendrophisConfig, MemoryConfig
from dendrophis.events import MemoryAssociationEvent
from dendrophis.session.chat import ChatOrchestrator

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
]


def _association(memory_id: str = "abcdef1234567890") -> MemoryAssociationEvent:
    return MemoryAssociationEvent(
        trigger="fix the scroll bug",
        memory_content="scroll-follow latch fix",
        memory_summary="sticky latch regression",
        memory_id=memory_id,
        relevance_score=0.61234,
        confidence="strong",
        when="earlier today",
        source="project",
    )


def _orchestrator_with_surface_log(tmp_path, *, enabled: bool) -> ChatOrchestrator:
    config = DendrophisConfig()
    config.memory = MemoryConfig(
        surface_log_enabled=enabled,
        surface_log_path=str(tmp_path / "surface_log.jsonl"),
    )
    return ChatOrchestrator(
        context=object(),  # _record_surface never touches context
        llm=object(),  # type: ignore[arg-type]
        stats=object(),  # type: ignore[arg-type]
        config=config,
        event_bus=object(),  # type: ignore[arg-type]
        understanding_detector=None,  # type: ignore[arg-type]
        tool_registry=None,  # type: ignore[arg-type]
        tool_executor_session=None,  # type: ignore[arg-type]
        skill_manager=None,  # type: ignore[arg-type]
        compactor=lambda *args, **kwargs: None,
        session_id="test-session-0001",
    )


def test_record_surface_writes_jsonl_line(tmp_path) -> None:
    orchestrator = _orchestrator_with_surface_log(tmp_path, enabled=True)
    orchestrator._record_surface(_association())

    log_lines = (tmp_path / "surface_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 1
    surface_record = json.loads(log_lines[0])
    assert surface_record["memory_id"].startswith("abcdef1234567890")
    assert surface_record["trigger"] == "fix the scroll bug"
    assert surface_record["relevance_score"] == 0.6123
    assert surface_record["confidence"] == "strong"
    assert surface_record["injected"] is True
    assert surface_record["session_id"] == "test-session-0001"


def test_record_surface_appends_multiple_lines(tmp_path) -> None:
    orchestrator = _orchestrator_with_surface_log(tmp_path, enabled=True)
    orchestrator._record_surface(_association("1111111111111111"))
    orchestrator._record_surface(_association("2222222222222222"))

    log_lines = (tmp_path / "surface_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 2


def test_record_surface_disabled_writes_nothing(tmp_path) -> None:
    orchestrator = _orchestrator_with_surface_log(tmp_path, enabled=False)
    orchestrator._record_surface(_association())

    assert not (tmp_path / "surface_log.jsonl").exists()


def test_record_surface_default_path_when_unset(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    config = DendrophisConfig()
    config.memory = MemoryConfig(surface_log_enabled=True, surface_log_path="")
    orchestrator = ChatOrchestrator(
        context=object(),  # type: ignore[arg-type]
        llm=object(),  # type: ignore[arg-type]
        stats=object(),  # type: ignore[arg-type]
        config=config,
        event_bus=object(),  # type: ignore[arg-type]
        understanding_detector=None,  # type: ignore[arg-type]
        tool_registry=None,  # type: ignore[arg-type]
        tool_executor_session=None,  # type: ignore[arg-type]
        skill_manager=None,  # type: ignore[arg-type]
        compactor=lambda *args, **kwargs: None,
        session_id="test-session-0002",
    )
    orchestrator._record_surface(_association())

    default_log_path = tmp_path / ".config" / "dendrophis" / "surface_log.jsonl"
    assert default_log_path.exists()


def test_record_surface_never_raises_on_unwritable_path(tmp_path) -> None:
    config = DendrophisConfig()
    config.memory = MemoryConfig(
        surface_log_enabled=True,
        surface_log_path=str(tmp_path / "a" / "b" / "c" / "d" / "surface_log.jsonl"),
    )
    orchestrator = ChatOrchestrator(
        context=object(),  # type: ignore[arg-type]
        llm=object(),  # type: ignore[arg-type]
        stats=object(),  # type: ignore[arg-type]
        config=config,
        event_bus=object(),  # type: ignore[arg-type]
        understanding_detector=None,  # type: ignore[arg-type]
        tool_registry=None,  # type: ignore[arg-type]
        tool_executor_session=None,  # type: ignore[arg-type]
        skill_manager=None,  # type: ignore[arg-type]
        compactor=lambda *args, **kwargs: None,
        session_id="test-session-0003",
    )
    # mkdir of nested parents succeeds, so make the failure explicit: point
    # the log at a directory path (open() on a directory raises IsADirectoryError).
    config.memory.surface_log_path = str(tmp_path)
    orchestrator.config = config
    orchestrator._record_surface(_association())  # must not raise


def test_surface_log_config_defaults_off() -> None:
    config = DendrophisConfig()
    assert config.memory.surface_log_enabled is False
    assert config.memory.surface_log_path == ""


@pytest.mark.parametrize("enabled", [True, False])
def test_surface_log_roundtrips_through_from_dict(enabled: bool) -> None:
    config = DendrophisConfig.from_dict(
        {
            "memory": {
                "surface_log_enabled": enabled,
                "surface_log_path": "/tmp/custom_surface.jsonl",
            }
        }
    )
    assert config.memory.surface_log_enabled is enabled
    assert config.memory.surface_log_path == "/tmp/custom_surface.jsonl"
