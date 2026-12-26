"""Minimal, dependency-free MCP client (JSON-RPC 2.0 over stdio and HTTP).

Replaces the official ``mcp`` SDK for dendrophis's client-only needs: spawn a
server, initialize, list tools, call tools, close. Everything is plain dicts —
no pydantic anywhere on the path.

Spec references: protocol revisions 2024-11-05 through 2025-11-25 use the
initialize handshake; 2026-07-28 uses a stateless envelope which this client
does not implement (servers negotiate down to the newest handshake revision).
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import json
import logging
import os
import sys
from typing import Any, ClassVar

import dendrophis

logger = logging.getLogger(__name__)

CLIENT_INFO: dict[str, str] = {"name": "dendrophis", "version": dendrophis.__version__}
# Offer the newest handshake revision; servers counter-offer their own.
PROTOCOL_VERSION = "2025-11-25"
# Revisions we accept if the server counters with something older.
SUPPORTED_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"})


class MCPError(RuntimeError):
    """A JSON-RPC error response or protocol violation from a server."""


def _rpc_request(request_id: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _rpc_notification(method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    message: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    return message


# Allow large JSON-RPC responses (tool outputs, large schemas) over stdio
# instead of asyncio's 64 KiB StreamReader default, which crashes readline().
_STDIO_STREAM_LIMIT = 16 * 1024 * 1024
_MAX_TOOL_LIST_PAGES = 100


class _TransportState(enum.Enum):
    """Explicit lifecycle state for StdioConnection and HTTPConnection."""

    CREATED = "created"
    RUNNING = "running"
    CLOSED = "closed"


class _ClientState(enum.Enum):
    """Explicit lifecycle state for MiniMCPClient."""

    UNINITIALIZED = "uninitialized"
    INITIALIZED = "initialized"
    CLOSED = "closed"


class StdioConnection:
    """JSON-RPC peer over a subprocess's stdin/stdout (newline-delimited)."""

    def __init__(self, command: str, args: list[str], env: dict[str, str] | None = None) -> None:
        self._command = command
        self._args = args
        self._env = env
        self._process: asyncio.subprocess.Process | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._reader_task: asyncio.Task | None = None
        self._write_lock = asyncio.Lock()
        self._state = _TransportState.CREATED

    async def start(self) -> None:
        if self._state == _TransportState.RUNNING and self._process is not None:
            return
        env = os.environ.copy()
        if self._env:
            env.update(self._env)
        self._process = await asyncio.create_subprocess_exec(
            self._command,
            *self._args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=env,
            limit=_STDIO_STREAM_LIMIT,
        )
        self._state = _TransportState.RUNNING
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        process = self._process
        assert process is not None, "read loop started before start()"
        assert process.stdout is not None, "subprocess stdout pipe missing"
        try:
            while True:
                line = await process.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("[MCP] skipping non-JSON line from server")
                    continue
                self._dispatch(message)
        finally:
            self._state = _TransportState.CLOSED
            if self._process is process:
                self._process = None
            # Server died or closed stdout: fail everything still in flight.
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(MCPError("MCP server closed the connection."))
            self._pending.clear()

    def _dispatch(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        if "method" in message and request_id is None:
            return  # Server-initiated notification; client-only mode ignores it.
        if request_id in self._pending:
            future = self._pending.pop(request_id)
            if future.done():
                return
            if "error" in message:
                error = message["error"] or {}
                future.set_exception(MCPError(f"{error.get('message', 'unknown error')}"))
            else:
                future.set_result(message.get("result"))

    async def _write_json_line(self, payload: str) -> None:
        async with self._write_lock:
            process = self._process
            if self._state != _TransportState.RUNNING or process is None or process.stdin is None:
                raise MCPError("MCP server process is not running.")
            try:
                process.stdin.write(payload.encode())
                await process.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, AttributeError, OSError) as write_error:
                raise MCPError("MCP server process is not running.") from write_error

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        if self._state != _TransportState.RUNNING or self._process is None or self._process.stdin is None:
            raise MCPError("MCP server process is not running.")
        self._next_id += 1
        request_id = self._next_id
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            payload = json.dumps(_rpc_request(request_id, method, params)) + "\n"
            await self._write_json_line(payload)
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        payload = json.dumps(_rpc_notification(method, params)) + "\n"
        await self._write_json_line(payload)

    async def close(self) -> None:
        self._state = _TransportState.CLOSED
        process, self._process = self._process, None
        reader_task, self._reader_task = self._reader_task, None
        if process is not None:
            with contextlib.suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=5.0)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
        if reader_task is not None:
            reader_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader_task
        for future in self._pending.values():
            if not future.done():
                future.set_exception(MCPError("MCP server closed the connection."))
        self._pending.clear()


class HTTPConnection:
    """JSON-RPC peer over streamable HTTP (POST JSON, read SSE or JSON response)."""

    def __init__(self, url: str, verify_ssl: bool = True) -> None:
        self._url = url
        self._verify_ssl = verify_ssl
        self._session: Any = None
        self._next_id = 0
        self._mcp_session_id: str | None = None
        self._state = _TransportState.CREATED

    # The Streamable HTTP transport requires this Accept header on every POST;
    # servers reject requests that omit either media type (HTTP 406).
    _ACCEPT_HEADER: ClassVar[dict[str, str]] = {"Accept": "application/json, text/event-stream"}

    async def start(self) -> None:
        if self._state == _TransportState.RUNNING and self._session is not None:
            return
        import httpx

        self._session = httpx.AsyncClient(verify=self._verify_ssl, timeout=60.0)
        self._state = _TransportState.RUNNING

    async def _post(self, payload: dict[str, Any]) -> Any:
        if self._session is None:
            raise MCPError("HTTP MCP connection is not started.")
        headers = dict(self._ACCEPT_HEADER)
        if self._mcp_session_id:
            headers["Mcp-Session-Id"] = self._mcp_session_id
        response = await self._session.post(self._url, json=payload, headers=headers)
        response.raise_for_status()
        session_id = response.headers.get("mcp-session-id")
        if session_id:
            self._mcp_session_id = session_id
        content_type = response.headers.get("content-type", "")
        if content_type.startswith("text/event-stream"):
            return await self._read_sse_response(response)
        if not response.content:
            return None  # Notification ack or accepted-for-processing.
        return json.loads(response.text)

    @staticmethod
    def _parse_sse_data_lines(data_lines: list[str]) -> dict[str, Any] | None:
        raw_payload = "\n".join(data_lines)
        try:
            message = json.loads(raw_payload)
        except json.JSONDecodeError:
            logger.debug("[MCP] skipping non-JSON SSE event payload")
            return None
        return message if isinstance(message, dict) else None

    async def _read_sse_response(self, response: Any) -> Any:
        # The response object is already fully buffered; parse its SSE body.
        result: Any = None
        data_lines: list[str] = []
        for raw_line in response.text.splitlines():
            if raw_line.startswith("data:"):
                data_lines.append(raw_line[5:].strip())
            elif raw_line == "" and data_lines:
                message = self._parse_sse_data_lines(data_lines)
                data_lines = []
                if message is not None and ("result" in message or "error" in message):
                    result = message
        if data_lines:
            message = self._parse_sse_data_lines(data_lines)
            if message is not None and ("result" in message or "error" in message):
                result = message
        return result

    async def request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        self._next_id += 1
        message = _rpc_request(self._next_id, method, params)
        response = await self._post(message)
        if response is None:
            raise MCPError(f"MCP server returned no response to '{method}'.")
        if "error" in response:
            error = response["error"] or {}
            raise MCPError(f"{error.get('message', 'unknown error')}")
        return response.get("result")

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        await self._post(_rpc_notification(method, params))

    async def close(self) -> None:
        self._state = _TransportState.CLOSED
        self._mcp_session_id = None
        if self._session is not None:
            await self._session.aclose()
            self._session = None


class MiniMCPClient:
    """Minimal MCP client: initialize handshake, tool listing, tool calls.

    Transport is chosen by the caller (StdioConnection or HTTPConnection);
    this class only speaks the protocol.
    """

    def __init__(self, connection: Any) -> None:
        self._connection = connection
        self._state = _ClientState.UNINITIALIZED

    @property
    def _initialized(self) -> bool:
        return self._state == _ClientState.INITIALIZED

    @_initialized.setter
    def _initialized(self, value: bool) -> None:
        self._state = _ClientState.INITIALIZED if value else _ClientState.UNINITIALIZED

    async def connect(self) -> dict[str, Any]:
        """Run the initialize handshake and return the server's info."""
        if self._state == _ClientState.CLOSED:
            raise MCPError("MCP client is closed.")
        await self._connection.start()
        result = await self._connection.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": CLIENT_INFO,
            },
        )
        if not isinstance(result, dict):
            raise MCPError(f"Unexpected initialize response: {result!r}")
        negotiated = result.get("protocolVersion")
        if negotiated not in SUPPORTED_PROTOCOL_VERSIONS:
            raise MCPError(f"Server negotiated unsupported protocol version {negotiated!r}.")
        await self._connection.notify("notifications/initialized")
        self._state = _ClientState.INITIALIZED
        return result.get("serverInfo") or {}

    async def close(self) -> None:
        """Mark the client CLOSED and close its underlying transport."""
        self._state = _ClientState.CLOSED
        await self._connection.close()

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the server's tool declarations as plain dicts."""
        if self._state != _ClientState.INITIALIZED:
            raise MCPError("Client is not initialized; call connect() first.")
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _page_index in range(_MAX_TOOL_LIST_PAGES):
            params: dict[str, Any] = {} if cursor is None else {"cursor": cursor}
            result = await self._connection.request("tools/list", params)
            tools.extend(result.get("tools") or [])
            next_cursor = result.get("nextCursor")
            if not next_cursor:
                return tools
            if next_cursor in seen_cursors:
                raise MCPError("MCP tools/list pagination cycle detected.")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        raise MCPError("MCP tools/list pagination page limit exceeded.")

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
        """Call a tool and return its content blocks as plain dicts."""
        if self._state != _ClientState.INITIALIZED:
            raise MCPError("Client is not initialized; call connect() first.")
        result = await self._connection.request("tools/call", {"name": name, "arguments": arguments})
        if not isinstance(result, dict):
            raise MCPError(f"Unexpected tools/call response: {result!r}")
        return result.get("content") or []


async def connect_server(
    command: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    url: str | None = None,
    verify_ssl: bool = True,
) -> MiniMCPClient:
    """Build and initialize a client for either transport. Raises MCPError on failure."""
    if url:
        connection: Any = HTTPConnection(url, verify_ssl=verify_ssl)
    elif command:
        connection = StdioConnection(command, args or [], env)
    else:
        raise MCPError("Either 'command' or 'url' must be provided.")
    client = MiniMCPClient(connection)
    try:
        await client.connect()
    except BaseException:
        with contextlib.suppress(Exception):
            await connection.close()
        raise
    return client


if __name__ == "__main__":  # pragma: no cover - manual smoke test hook
    print(f"dendrophis mini-MCP client, protocol {PROTOCOL_VERSION}, python {sys.version.split()[0]}")
