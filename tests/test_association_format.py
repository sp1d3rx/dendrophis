"""Surfaced-memory formatting must show the full memory ID.

Truncated 8-char IDs break recall_memory calls (recall_memory with a
truncated id returned "Memory not found" - the surfaced ID must be the
complete id).
"""

from __future__ import annotations

import pytest

from dendrophis.events import MemoryAssociationEvent
from dendrophis.memory.association import MemoryAssociationGenerator

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_memory,
]


def _association(confidence: str) -> MemoryAssociationEvent:
    return MemoryAssociationEvent(
        trigger="fix the scroll bug",
        memory_content="full memory body",
        memory_summary="sticky latch regression",
        memory_id="d0cfc996b34e4e3c",
        relevance_score=0.61,
        confidence=confidence,
        when="earlier today",
        source="global",
    )


def test_format_association_shows_full_id_for_all_confidences() -> None:
    for confidence in ("strong", "weak", "random"):
        rendered = MemoryAssociationGenerator.format_association(_association(confidence))
        assert "(ID: d0cfc996b34e4e3c)" in rendered, f"{confidence}: {rendered}"
