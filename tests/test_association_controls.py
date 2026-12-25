"""Memory association controls: configurable interval and forced recall.

Covers the two knobs added on top of the "this reminds me of..." generator:
- memory.association_min_interval / association_max_interval config (constructor
  kwargs with the historic 8..15 defaults preserved), and
- ChatOrchestrator.surfaced_memories plus forced surfacing on demand instead of
  waiting for the random turn interval.
"""

from __future__ import annotations

import time

import pytest

from dendrophis.config.schema import DendrophisConfig, MemoryConfig
from dendrophis.events import EventBus, MemoryAssociationEvent, MemoryRecallRequestEvent
from dendrophis.memory.association import MemoryAssociationGenerator
from dendrophis.memory.models import MemoryEntry, MemorySearchResult
from dendrophis.session.chat import ChatOrchestrator

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_memory,
]
MEMORY_ID = "abcdef1234567890"


class _FakeStore:
    """Minimal MemoryStore stand-in for association generation."""

    def __init__(self) -> None:
        self.entries = [
            MemoryEntry(
                id=MEMORY_ID,
                content="scroll-follow latch fix",
                summary="sticky latch regression",
                created_at="2026-12-01T10:00:00",
                source="auto",
            )
        ]

    def list_memories(self, **kwargs) -> list[MemoryEntry]:
        return list(self.entries)


class _FakeSearcher:
    def __init__(self, store: _FakeStore) -> None:
        self._store = store

    def search_semantic(self, query, **kwargs):
        return None  # force the keyword path

    def search(self, query, **kwargs):
        top = self._store.entries[0]
        return [MemorySearchResult(memory=top, score=0.7, method="hybrid")]


def _generator(store: _FakeStore | None = None) -> MemoryAssociationGenerator:
    generator = MemoryAssociationGenerator(store or _FakeStore())
    # Deterministic scoring path for assertions
    generator._searcher = _FakeSearcher(generator._store)
    return generator


def _orchestrator(
    *,
    association_generator: MemoryAssociationGenerator | None,
    config: DendrophisConfig | None = None,
    event_bus=None,
    context=None,
) -> ChatOrchestrator:
    if event_bus is None:
        event_bus = object()
    return ChatOrchestrator(
        context=context or _ContextSpy(),  # type: ignore[arg-type]
        llm=object(),  # type: ignore[arg-type]
        stats=object(),  # type: ignore[arg-type]
        config=config or DendrophisConfig(),
        event_bus=event_bus,  # type: ignore[arg-type]
        understanding_detector=None,  # type: ignore[arg-type]
        tool_registry=None,  # type: ignore[arg-type]
        tool_executor_session=None,  # type: ignore[arg-type]
        skill_manager=None,  # type: ignore[arg-type]
        compactor=lambda *args, **kwargs: None,
        association_generator=association_generator,
        session_id="test-session-0001",
    )


# --- Configurable interval ---------------------------------------------------


def test_default_interval_is_unchanged():
    generator = _generator()
    assert 8 <= generator._next_trigger <= 15


def test_configured_interval_bounds_respected():
    generator = MemoryAssociationGenerator(_FakeStore(), association_min_interval=4, association_max_interval=6)
    samples = {generator._random_trigger_interval() for _ in range(50)}
    assert samples <= {4, 5, 6}


def test_configured_interval_invalid_bounds_fall_back_to_default():
    generator = MemoryAssociationGenerator(_FakeStore(), association_min_interval=15, association_max_interval=4)
    assert generator._association_min_interval == 8
    assert generator._association_max_interval == 15


def test_memory_config_exposes_association_interval_fields():
    config = MemoryConfig()
    assert config.association_min_interval == 8
    assert config.association_max_interval == 15


# --- Forced recall ------------------------------------------------------------


def test_force_recall_surfaces_association_and_appends_context():
    bus = _BusSpy()
    context = _ContextSpy()
    orchestrator = _orchestrator(association_generator=_generator(), event_bus=bus, context=context)

    association = orchestrator._surface_association("force recall probe")

    assert association is not None
    assert association.memory_id == MEMORY_ID
    assert orchestrator.surfaced_memories == [(MEMORY_ID, "sticky latch regression")]
    assert context.appended_system
    assert f"ID: {MEMORY_ID[:8]}" in context.appended_system[0]
    assert isinstance(bus.events[0], MemoryAssociationEvent)


def test_empty_recall_trigger_uses_last_user_message():
    """Empty /recall must associate against the last user message, not a meta trigger.

    Regression: handlers substituted the literal string 'recall request', which
    deterministically matched memories about recall/memory behavior instead of
    whatever the session was actually about.
    """
    seen_triggers: list[str] = []

    class _TriggerCapturingGenerator:
        def _generate_association(self, trigger: str):
            seen_triggers.append(trigger)
            return

    context = _ContextSpy()
    context.messages = [
        {"role": "system", "content": "you are dex"},
        {"role": "user", "content": "[2026-12-17 23:00] fix the scroll latch"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "[2026-12-17 23:10] now the tool pairing bug"},
    ]
    orchestrator = _orchestrator(
        association_generator=_TriggerCapturingGenerator(), event_bus=_BusSpy(), context=context
    )

    orchestrator._surface_association("")

    assert seen_triggers == ["[2026-12-17 23:10] now the tool pairing bug"]


def test_empty_recall_trigger_without_user_messages_stays_empty():
    """Fresh session with no user turns: pass empty trigger through (random association path)."""
    seen_triggers: list[str] = []

    class _TriggerCapturingGenerator:
        def _generate_association(self, trigger: str):
            seen_triggers.append(trigger)
            return

    orchestrator = _orchestrator(
        association_generator=_TriggerCapturingGenerator(), event_bus=_BusSpy(), context=_ContextSpy()
    )

    orchestrator._surface_association("   ")

    assert seen_triggers == [""]


def test_force_recall_without_generator_is_noop():
    orchestrator = _orchestrator(association_generator=None)

    assert orchestrator._surface_association("force recall probe") is None
    assert orchestrator.surfaced_memories == []


def test_recall_request_event_routes_to_orchestrator():
    bus = EventBus()
    orchestrator = _orchestrator(association_generator=_generator(), event_bus=bus)

    bus.subscribe(MemoryRecallRequestEvent, lambda event: orchestrator._surface_association(event.trigger))
    bus.publish(MemoryRecallRequestEvent(trigger="probe", request_id="req-1"))

    deadline = time.monotonic() + 2
    while not orchestrator.surfaced_memories and time.monotonic() < deadline:
        time.sleep(0.02)

    assert orchestrator.surfaced_memories == [(MEMORY_ID, "sticky latch regression")]
    bus.shutdown()


class _ContextSpy:
    def __init__(self) -> None:
        self.appended_system: list[str] = []
        self.messages: list[dict] = []

    def append_system(self, text: str) -> None:
        self.appended_system.append(text)


class _BusSpy:
    def __init__(self) -> None:
        self.events = []

    def publish(self, event) -> None:
        self.events.append(event)
