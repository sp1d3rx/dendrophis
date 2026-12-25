"""Tests that memory tools publish memory events on the bus (web bridge consumers)."""

from __future__ import annotations

import pytest

from dendrophis.events.types import (
    MemorySavedEvent,
    MemorySearchRequest,
    MemorySearchResponse,
    MemoryStatsUpdatedEvent,
)
from dendrophis.memory.events import stats_updated_event
from dendrophis.memory.memory import MemoryStore
from dendrophis.tools.builtins.memory import DeleteMemoryTool, SaveMemoryTool, SearchMemoryTool

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_memory,
    pytest.mark.subsystem_tools,
]


class FakeBus:
    """Minimal event bus double: records published events."""

    def __init__(self) -> None:
        self.published: list[object] = []

    def publish(self, event: object) -> None:
        self.published.append(event)


@pytest.fixture
def store(tmp_path):
    return MemoryStore(str(tmp_path / "events_test.db"), nlp=None)


@pytest.fixture
def bus():
    return FakeBus()


@pytest.mark.asyncio
async def test_save_memory_publishes_saved_and_stats_events(store, bus):
    tool = SaveMemoryTool(store, event_bus=bus)
    result = await tool.execute(content="Prefers tab indentation.", tags=["preference"], project_id="proj_a")

    assert result["success"] is True
    saved_events = [event for event in bus.published if isinstance(event, MemorySavedEvent)]
    stats_events = [event for event in bus.published if isinstance(event, MemoryStatsUpdatedEvent)]
    assert len(saved_events) == 1
    assert saved_events[0].memory_id == result["memory_id"]
    assert saved_events[0].content == "Prefers tab indentation."
    assert saved_events[0].tags == ["preference"]
    assert len(stats_events) == 1
    assert stats_events[0].total_memories == 1


@pytest.mark.asyncio
async def test_search_memory_publishes_search_response(store, bus):
    store.save_memory(content="python style guide", tags=["python"], project_id="proj_a")
    tool = SearchMemoryTool(store, event_bus=bus)
    result = await tool.execute(query="python style", project_id="proj_a")

    response_events = [event for event in bus.published if isinstance(event, MemorySearchResponse)]
    assert len(response_events) == 1
    assert response_events[0].query == "python style"
    assert response_events[0].count == result["count"]
    assert response_events[0].results == result["results"]


@pytest.mark.asyncio
async def test_search_memory_publishes_request_before_response(store, bus):
    """Search intent (MemorySearchRequest) is announced before the response."""
    store.save_memory(content="python style guide", tags=["python"], project_id="proj_a")
    tool = SearchMemoryTool(store, event_bus=bus)
    await tool.execute(query="python style", tag=None, project_id="proj_a", limit=3)

    request_events = [event for event in bus.published if isinstance(event, MemorySearchRequest)]
    assert len(request_events) == 1
    assert request_events[0].query == "python style"
    assert request_events[0].limit == 3
    # Request precedes the response on the bus.
    assert bus.published.index(request_events[0]) < len(bus.published) - 1


@pytest.mark.asyncio
async def test_search_failure_publishes_no_response(store, bus, monkeypatch):
    """A search that raises still announced its request but no response."""

    def exploding_search(*args, **kwargs):
        raise RuntimeError("index corrupted")

    monkeypatch.setattr(store, "list_memories", exploding_search)
    tool = SearchMemoryTool(store, event_bus=bus)
    result = await tool.execute()

    assert "error" in result
    response_events = [event for event in bus.published if isinstance(event, MemorySearchResponse)]
    assert response_events == []


def test_stats_updated_event_helper(store):
    store.save_memory(content="alpha", tags=["greek"], project_id="proj_a")
    event = stats_updated_event(store)
    assert isinstance(event, MemoryStatsUpdatedEvent)
    assert event.total_memories == 1
    assert event.top_tags == [("greek", 1)]


def test_stats_updated_event_helper_swallows_failures(store, monkeypatch):
    def exploding_stats():
        raise RuntimeError("db locked")

    monkeypatch.setattr(store, "get_stats", exploding_stats)
    assert stats_updated_event(store) is None


@pytest.mark.asyncio
async def test_delete_memory_publishes_stats_event(store, bus):
    entry = store.save_memory(content="temporary note", project_id="proj_a")
    tool = DeleteMemoryTool(store, event_bus=bus)
    result = await tool.execute(memory_id=entry.id)

    assert result["success"] is True
    stats_events = [event for event in bus.published if isinstance(event, MemoryStatsUpdatedEvent)]
    assert len(stats_events) == 1
    assert stats_events[0].total_memories == 0


@pytest.mark.asyncio
async def test_delete_missing_memory_publishes_nothing(store, bus):
    tool = DeleteMemoryTool(store, event_bus=bus)
    result = await tool.execute(memory_id="does-not-exist")

    assert result["success"] is False
    assert bus.published == []


@pytest.mark.asyncio
async def test_tools_work_without_event_bus(store):
    """event_bus is optional: direct construction (tests, scripts) still works."""
    save_tool = SaveMemoryTool(store)
    result = await save_tool.execute(content="no bus here", project_id="proj_a")
    assert result["success"] is True

    search_tool = SearchMemoryTool(store)
    result = await search_tool.execute(query="no bus", project_id="proj_a")
    assert result["success"] is True

    delete_tool = DeleteMemoryTool(store)
    memory_id = result["results"][0]["memory_id"]
    result = await delete_tool.execute(memory_id=memory_id)
    assert result["success"] is True


@pytest.mark.asyncio
async def test_save_failure_publishes_nothing(store, bus, monkeypatch):
    def exploding_save(**kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(store, "save_memory", exploding_save)
    tool = SaveMemoryTool(store, event_bus=bus)
    result = await tool.execute(content="will fail", project_id="proj_a")

    assert "error" in result
    assert bus.published == []
