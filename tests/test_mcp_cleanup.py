"""Tests for deterministic resource release in the MCP manager.

After the migration to dendrophis.tools.mini_mcp (no official SDK), the
original F2/F3/F4 leaks are structurally gone: connect_server closes its own
connection on failure, and MCPManager holds no partial contexts. These tests
guard the new invariants:

- A failed connect leaves no session, tool, or launch-config state behind.
- aclose cancels AND awaits in-flight connect tasks (no post-cleanup state).
- A wedged connect never blocks initialize_servers (detached reporter).
"""

from __future__ import annotations

import asyncio
import sys
from typing import ClassVar
from unittest.mock import AsyncMock, patch

import pytest

from dendrophis.config.schema import DendrophisConfig
from dendrophis.tools.mcp import MCPManager
from dendrophis.tools.registry import ToolRegistry


def _make_manager(mcp_servers: dict) -> MCPManager:
    config = DendrophisConfig.from_dict({"mcp_servers": mcp_servers})
    config.debug_log = None  # Avoid opening a real log file for stdio servers
    registry = ToolRegistry()
    return MCPManager(config, registry, debug_logger=lambda msg: None)


class _FakeClient:
    """Stand-in for MiniMCPClient whose connect blocks until cancelled."""

    instances: ClassVar[list[_FakeClient]] = []

    def __init__(self) -> None:
        self.closed = False
        _FakeClient.instances.append(self)

    async def list_tools(self):
        await asyncio.Event().wait()  # Hang until the task is cancelled.
        return []

    async def _close_connection(self) -> None:
        self.closed = True


def _hanging_connect_factory():
    """Return an async connect_server replacement that yields a hanging client."""

    async def _connect(**kwargs):
        return _FakeClient()

    return _connect


@pytest.mark.asyncio
async def test_connect_failure_leaves_no_state() -> None:
    manager = _make_manager({"stdio-srv": {"command": "python", "args": []}})

    async def _failing_connect(**kwargs):
        raise OSError("spawn failed")

    with patch("dendrophis.tools.mcp.connect_server", _failing_connect):
        await manager._connect_server("stdio-srv", manager.config.mcp_servers["stdio-srv"])

    assert "stdio-srv" not in manager._sessions
    assert "stdio-srv" not in manager._launch_configs
    assert manager._connect_errors.get("stdio-srv") == "spawn failed"
    assert not manager.tool_registry.names()


@pytest.mark.asyncio
async def test_tool_list_failure_cleans_up_session() -> None:
    manager = _make_manager({"stdio-srv": {"command": "python", "args": []}})

    client = AsyncMock()
    client.list_tools.side_effect = RuntimeError("handshake timeout")
    client._connection.close = AsyncMock()

    async def _ok_connect(**kwargs):
        return client

    with patch("dendrophis.tools.mcp.connect_server", _ok_connect):
        await manager._connect_server("stdio-srv", manager.config.mcp_servers["stdio-srv"])

    assert "stdio-srv" not in manager._sessions
    client._connection.close.assert_awaited_once()
    assert not manager.tool_registry.names()


@pytest.mark.asyncio
async def test_aclose_awaits_cancelled_connect_task_and_cleans_partial_state() -> None:
    manager = _make_manager({"hang-srv": {"command": "python", "args": []}})
    _FakeClient.instances = []

    with patch("dendrophis.tools.mcp.connect_server", _hanging_connect_factory()):
        await manager.initialize_servers()
        # Let the connect task run until it hangs inside list_tools.
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        # Precondition: the connect succeeded and the task is mid-list_tools.
        assert len(_FakeClient.instances) == 1
        assert "hang-srv" in manager._sessions

        await manager.aclose()

    connect_task = manager._tasks[0]
    # The task was cancelled AND fully awaited by aclose.
    assert connect_task.cancelled() is True
    assert connect_task.done() is True
    # Session and tools were released after the task unwound.
    assert "hang-srv" not in manager._sessions
    assert not manager.tool_registry.names()


@pytest.mark.asyncio
async def test_wedged_connect_does_not_block_initialize_servers() -> None:
    """A connect that never completes must not make initialize_servers hang."""
    from dendrophis.events.types import McpSyncCompletedEvent

    config = DendrophisConfig.from_dict({"mcp_servers": {"hang-srv": {"url": "http://127.0.0.1:9/mcp"}}})
    config.debug_log = None

    published: list[object] = []

    class FakeBus:
        def publish(self, event):
            published.append(event)

    manager = MCPManager(config, ToolRegistry(), debug_logger=lambda msg: None, event_bus=FakeBus())

    with patch("dendrophis.tools.mcp.connect_server", _hanging_connect_factory()):
        await asyncio.wait_for(manager.initialize_servers(), timeout=2.0)  # must not hang

    # No event yet: the connect never settled.
    assert not [event for event in published if isinstance(event, McpSyncCompletedEvent)]

    await manager.aclose()
