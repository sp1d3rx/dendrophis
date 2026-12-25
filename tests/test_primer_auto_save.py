"""Tests for PrimerManager's bus-driven primer auto-save.

The manager subscribes to ToolExecutionFinishedEvent and saves the primer on
the first successful file mutation, driven by the tool's self-declared
metadata carried on the event (mutates_files + arguments). The executor no
longer calls a module-global saver directly.

EventBus dispatches handlers via call_soon_threadsafe, so bus-driven tests
are async and yield to the loop before asserting.
"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest

from dendrophis.events import EventBus, ToolExecutionFinishedEvent
from dendrophis.session.primer import PrimerManager

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_primer,
]


class FakeTool:
    def __init__(self, name: str, mutates_files: bool, file_path_params=("file_path",)) -> None:
        self.name = name
        self.mutates_files = mutates_files
        self.file_path_params = file_path_params


class FakeRegistry:
    def __init__(self, tools: dict[str, FakeTool]) -> None:
        self._tools = tools

    def get(self, name: str):
        return self._tools.get(name)


def make_manager(bus, saver, tools=None):
    registry = FakeRegistry(tools or {})
    return PrimerManager(
        context=MagicMock(),
        understanding_detector=MagicMock(),
        event_bus=bus,
        saver=saver,
        tool_registry=registry,
    )


def finished_event(tool_name: str, arguments: str = "{}", success: bool = True, mutates: bool = True):
    return ToolExecutionFinishedEvent(
        tool_name=tool_name,
        success=success,
        tool_call_id="c1",
        arguments=arguments,
        mutates_files=mutates,
    )


@pytest.mark.asyncio
async def test_first_mutation_saves_primer_with_declared_paths():
    bus = EventBus()
    saves: list = []
    tools = {
        "edit": FakeTool("edit", True),
        "patch": FakeTool("patch", True, file_path_params=("file_path", "edits[].file_path")),
    }
    make_manager(bus, lambda files: saves.append(files) or "proj-1", tools)
    bus.publish(finished_event("edit", '{"file_path": "src/app.py"}'))
    await asyncio.sleep(0)

    assert saves == [["src/app.py"]]


@pytest.mark.asyncio
async def test_only_first_mutation_saves():
    bus = EventBus()
    saves: list = []
    make_manager(bus, lambda files: saves.append(files) or "proj-1", {"edit": FakeTool("edit", True)})
    bus.publish(finished_event("edit", '{"file_path": "a.py"}'))
    bus.publish(finished_event("edit", '{"file_path": "b.py"}'))
    await asyncio.sleep(0)

    assert len(saves) == 1


@pytest.mark.asyncio
async def test_non_mutating_tools_never_save():
    bus = EventBus()
    saves: list = []
    make_manager(bus, lambda files: saves.append(files), {"read": FakeTool("read", False)})
    bus.publish(finished_event("read", '{"file_path": "a.py"}', mutates=False))
    await asyncio.sleep(0)

    assert saves == []


@pytest.mark.asyncio
async def test_failed_mutation_does_not_save():
    """A mutating tool whose execution failed must not capture the primer."""
    bus = EventBus()
    saves: list = []
    make_manager(bus, lambda files: saves.append(files), {"edit": FakeTool("edit", True)})
    bus.publish(finished_event("edit", '{"file_path": "a.py"}', success=False))
    await asyncio.sleep(0)

    assert saves == []
    # The capture flag is not consumed by a failure: a later successful
    # mutation still triggers the one-time save.
    bus.publish(finished_event("edit", '{"file_path": "b.py"}', success=True))
    await asyncio.sleep(0)
    assert saves == [["b.py"]]


@pytest.mark.asyncio
async def test_saver_exception_is_swallowed_and_capture_not_retried():
    bus = EventBus()
    calls: list = []

    def exploding_saver(files):
        calls.append(files)
        raise RuntimeError("disk full")

    make_manager(bus, exploding_saver, {"edit": FakeTool("edit", True)})
    bus.publish(finished_event("edit", '{"file_path": "a.py"}'))
    bus.publish(finished_event("edit", '{"file_path": "b.py"}'))
    await asyncio.sleep(0)

    assert len(calls) == 1


@pytest.mark.asyncio
async def test_unknown_tool_saves_without_paths():
    """Missing registry entry: still save once, with no extra paths."""
    bus = EventBus()
    saves: list = []
    make_manager(bus, lambda files: saves.append(files), {})
    bus.publish(finished_event("edit", '{"file_path": "a.py"}'))
    await asyncio.sleep(0)

    assert saves == [None]


@pytest.mark.asyncio
async def test_manager_without_bus_never_saves():
    """No bus: the manager never subscribes, so nothing can trigger a save."""
    bus = EventBus()
    saves: list = []
    # A bus-less manager holds no subscription; a real bus published on the
    # same event must not reach it.
    inert_manager = make_manager(None, lambda files: saves.append(files), {"edit": FakeTool("edit", True)})
    subscribed_manager = make_manager(bus, lambda files: saves.append(files), {"edit": FakeTool("edit", True)})
    assert inert_manager._auto_save_subscription is None
    assert subscribed_manager._auto_save_subscription is not None

    bus.publish(finished_event("edit", '{"file_path": "a.py"}'))
    await asyncio.sleep(0)

    # Only the subscribed manager's saver fired.
    assert saves == [["a.py"]]


@pytest.mark.asyncio
async def test_close_unsubscribes():
    bus = EventBus()
    saves: list = []
    manager = make_manager(bus, lambda files: saves.append(files), {"edit": FakeTool("edit", True)})
    manager.close()
    manager.close()  # idempotent
    bus.publish(finished_event("edit", '{"file_path": "a.py"}'))
    await asyncio.sleep(0)

    assert saves == []
