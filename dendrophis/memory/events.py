"""Helpers for building memory-related bus events from store state.

Shared by the memory tools (save/search/delete) and UI surfaces (e.g. the
memory viewer's direct delete/edit), so every mutation path can publish a
consistent MemoryStatsUpdatedEvent instead of drifting.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from dendrophis.events.types import MemoryStatsUpdatedEvent

if TYPE_CHECKING:
    from dendrophis.memory.memory import MemoryStore


def stats_updated_event(store: MemoryStore) -> MemoryStatsUpdatedEvent | None:
    """Build a MemoryStatsUpdatedEvent from the store, or None on failure.

    Stats are a nice-to-have notification: a stats failure must never break
    the underlying memory operation, so errors are swallowed here.
    """
    try:
        stats = store.get_stats()
    except Exception:
        return None
    return MemoryStatsUpdatedEvent(
        total_memories=stats.total_memories,
        total_projects=stats.total_projects,
        total_tags=stats.total_tags,
        top_tags=[(tag_name, tag_count) for tag_name, tag_count in stats.top_tags],
    )
