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

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_tools,
]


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


@pytest.mark.asyncio
async def test_stdio_connection_handles_responses_over_64kib() -> None:
    """StdioConnection must not crash readline() on JSON-RPC payloads > 64 KiB."""
    from dendrophis.tools.mini_mcp import StdioConnection

    server_script = (
        "import json, sys\n"
        "for raw_line in sys.stdin:\n"
        "    req = json.loads(raw_line)\n"
        "    reply = {'jsonrpc': '2.0', 'id': req['id'], 'result': {'blob': 'A' * 100000}}\n"
        "    sys.stdout.write(json.dumps(reply) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    connection = StdioConnection(sys.executable, ["-c", server_script])
    await connection.start()
    try:
        response = await asyncio.wait_for(connection.request("test/big"), timeout=5.0)
        assert len(response["blob"]) == 100000
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_stdio_connection_survives_timed_out_request_and_late_reply() -> None:
    """Cancelling a timed-out request must not crash _read_loop on the late reply."""
    from dendrophis.tools.mini_mcp import StdioConnection

    server_script = (
        "import json, sys, time\n"
        "for raw_line in sys.stdin:\n"
        "    req = json.loads(raw_line)\n"
        "    if req['method'] == 'slow':\n"
        "        time.sleep(0.15)\n"
        "    reply = {'jsonrpc': '2.0', 'id': req['id'], 'result': {'method': req['method']}}\n"
        "    sys.stdout.write(json.dumps(reply) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    connection = StdioConnection(sys.executable, ["-c", server_script])
    await connection.start()
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(connection.request("slow"), timeout=0.03)
        assert not connection._pending
        # Wait for the late reply from 'slow' to be processed by _read_loop
        await asyncio.sleep(0.2)
        follow_up = await asyncio.wait_for(connection.request("fast"), timeout=5.0)
        assert follow_up == {"method": "fast"}
    finally:
        await connection.close()


@pytest.mark.asyncio
async def test_connect_server_closes_connection_when_cancelled_mid_handshake() -> None:
    """Cancelling connect_server() mid-handshake must still close the spawned connection."""
    from dendrophis.tools.mini_mcp import StdioConnection, connect_server

    closed_called = False
    started_event = asyncio.Event()

    async def _fake_start(self) -> None:
        started_event.set()

    async def _hanging_request(self, method: str, params=None):
        await asyncio.Event().wait()

    async def _fake_close(self) -> None:
        nonlocal closed_called
        closed_called = True

    with (
        patch.object(StdioConnection, "start", _fake_start),
        patch.object(StdioConnection, "request", _hanging_request),
        patch.object(StdioConnection, "close", _fake_close),
    ):
        connect_task = asyncio.create_task(connect_server(command="python", args=[]))
        await started_event.wait()
        await asyncio.sleep(0)
        connect_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await connect_task

    assert closed_called is True


@pytest.mark.asyncio
async def test_http_connection_flushes_sse_without_trailing_blank_line_and_forwards_session_id() -> None:
    """HTTPConnection parses final SSE events without trailing blank lines and sends Mcp-Session-Id."""
    from dendrophis.tools.mini_mcp import HTTPConnection

    captured_headers: list[dict[str, str]] = []

    class _FakeResponse:
        def __init__(self, text: str, headers: dict[str, str]) -> None:
            self.text = text
            self.content = text.encode()
            self.headers = headers

        def raise_for_status(self) -> None:
            return None

    class _FakeSession:
        def __init__(self) -> None:
            self._call_count = 0

        async def post(self, url: str, json: dict, headers: dict[str, str]):
            self._call_count += 1
            captured_headers.append(dict(headers))
            if self._call_count == 1:
                return _FakeResponse(
                    'data: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}',
                    {"content-type": "text/event-stream", "mcp-session-id": "sess-42"},
                )
            return _FakeResponse(
                '{"jsonrpc":"2.0","id":2,"result":{"step":2}}',
                {"content-type": "application/json"},
            )

    connection = HTTPConnection("http://127.0.0.1:9999/mcp")
    connection._session = _FakeSession()

    first_result = await connection.request("initialize")
    second_result = await connection.request("tools/list")

    assert first_result == {"ok": True}
    assert second_result == {"step": 2}
    assert "Mcp-Session-Id" not in captured_headers[0]
    assert captured_headers[1].get("Mcp-Session-Id") == "sess-42"


@pytest.mark.asyncio
async def test_sync_servers_skips_in_flight_connect_and_cleanup_purges_disabled_tools() -> None:
    """sync_servers must not start a duplicate connect while one is already in flight,
    and _cleanup_server must also purge disabled MCP tools."""
    manager = _make_manager({"slow-srv": {"command": "python", "args": []}})
    connect_calls = 0
    release_connect = asyncio.Event()

    mock_client = AsyncMock()
    mock_client.list_tools.return_value = [
        {"name": "slow_tool", "description": "Slow tool", "inputSchema": {"type": "object", "properties": {}}}
    ]
    mock_client._connection.close = AsyncMock()

    async def _gated_connect(**kwargs):
        nonlocal connect_calls
        connect_calls += 1
        await release_connect.wait()
        return mock_client

    with patch("dendrophis.tools.mcp.connect_server", _gated_connect):
        await manager.initialize_servers()
        await asyncio.sleep(0)
        # Calling sync_servers while slow-srv is mid-connect must not launch a second connect.
        await manager.sync_servers()
        assert connect_calls == 1

        release_connect.set()
        await asyncio.gather(*manager._tasks)

    assert "slow_tool" in manager.tool_registry.names()
    # Disable the tool, then clean up the server: the disabled entry must be purged too.
    manager.tool_registry.remove("slow_tool")
    assert manager.tool_registry.is_disabled("slow_tool") is True

    await manager._cleanup_server("slow-srv")
    assert manager.tool_registry.is_disabled("slow_tool") is False
    await manager.aclose()


@pytest.mark.asyncio
async def test_is_server_connected_false_during_list_tools_and_dead_session_evicted() -> None:
    """Half-initialized servers do not report connected; dead MCPError sessions are evicted."""
    from dendrophis.tools.mini_mcp import MCPError

    manager = _make_manager({"flaky-srv": {"command": "python", "args": []}})
    listing_started = asyncio.Event()
    release_listing = asyncio.Event()

    mock_client = AsyncMock()
    mock_client.close = AsyncMock()

    async def _gated_list_tools():
        listing_started.set()
        await release_listing.wait()
        return [{"name": "ping", "description": "Ping", "inputSchema": {"type": "object", "properties": {}}}]

    mock_client.list_tools = _gated_list_tools
    mock_client.call_tool.side_effect = MCPError("MCP server closed the connection.")

    async def _ok_connect(**_kwargs):
        return mock_client

    with patch("dendrophis.tools.mcp.connect_server", _ok_connect):
        connect_task = asyncio.create_task(
            manager._connect_server("flaky-srv", manager.config.mcp_servers["flaky-srv"])
        )
        await listing_started.wait()
        assert manager.is_server_connected("flaky-srv") is False
        release_listing.set()
        await connect_task

    assert manager.is_server_connected("flaky-srv") is True
    with pytest.raises(RuntimeError, match="closed"):
        await manager.execute_tool("flaky-srv", "ping", {})
    assert manager.is_server_connected("flaky-srv") is False
    assert "flaky-srv" not in manager._sessions
    mock_client._connection.close.assert_awaited_once()
    await manager.aclose()


@pytest.mark.asyncio
async def test_mini_mcp_client_cycle_guard_close_and_sse_keepalive() -> None:
    """MiniMCPClient detects cursor cycles, resets initialized on close, and HTTPConnection skips non-JSON SSE."""
    from dendrophis.tools.mini_mcp import HTTPConnection, MCPError, MiniMCPClient

    class _CyclicConnection:
        def __init__(self) -> None:
            self.closed = False

        async def start(self) -> None:
            return None

        async def notify(self, _method: str, _params=None) -> None:
            return None

        async def request(self, method: str, params=None):
            if method == "initialize":
                return {"protocolVersion": "2025-11-25", "serverInfo": {"name": "cyclic"}}
            if method == "tools/list":
                return {"tools": [], "nextCursor": "loop-forever"}
            return {}

        async def close(self) -> None:
            self.closed = True

    connection = _CyclicConnection()
    client = MiniMCPClient(connection)
    await client.connect()
    with pytest.raises(MCPError, match="cycle"):
        await client.list_tools()

    await client.close()
    assert connection.closed is True
    assert client._initialized is False

    # HTTPConnection skips non-JSON SSE keepalive comments and resets session ID on close.
    class _FakeResponse:
        def __init__(self, text: str, headers: dict[str, str]) -> None:
            self.text = text
            self.content = text.encode()
            self.headers = headers

        def raise_for_status(self) -> None:
            return None

    class _FakeHttpSession:
        async def post(self, _url: str, json: dict, headers: dict[str, str]):
            return _FakeResponse(
                'data: keepalive\n\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n',
                {"content-type": "text/event-stream", "mcp-session-id": "sess-99"},
            )

        async def aclose(self) -> None:
            return None

    http_conn = HTTPConnection("http://127.0.0.1:9/mcp")
    http_conn._session = _FakeHttpSession()
    result = await http_conn.request("ping")
    assert result == {"ok": True}
    assert http_conn._mcp_session_id == "sess-99"
    await http_conn.close()
    assert http_conn._mcp_session_id is None


@pytest.mark.asyncio
async def test_stdio_connection_eof_clears_process_and_start_is_idempotent() -> None:
    """Unexpected subprocess exit transitions StdioConnection to CLOSED without hanging future requests."""
    from dendrophis.tools.mini_mcp import MCPError, StdioConnection

    connection = StdioConnection(sys.executable, ["-c", "import sys; sys.exit(0)"])
    await connection.start()
    try:
        # Second start() is a no-op (does not replace or leak the running subprocess).
        first_process = connection._process
        await connection.start()
        assert connection._process is first_process

        # Wait for EOF read loop to finish.
        await asyncio.sleep(0.15)
        assert connection._process is None
        with pytest.raises(MCPError, match="not running"):
            await connection.request("ping")
    finally:
        await connection.close()
