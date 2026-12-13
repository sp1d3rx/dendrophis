"""Model Context Protocol (MCP) tool integration and connection management."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import mcp.client.streamable_http as streamable_http_module
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from dendrophis.config.schema import DendrophisConfig
from dendrophis.events.protocol import IEventBus
from dendrophis.events.types import McpSyncCompletedEvent
from dendrophis.tools.base import BaseTool
from dendrophis.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class MCPTool(BaseTool):
    """A Dendrophis tool that delegates execution to an MCP server."""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        server_name: str,
        manager: MCPManager,
    ) -> None:
        self._name = name
        self._description = description
        self._parameters = parameters
        self._server_name = server_name
        self._manager = manager

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def parameters(self) -> dict[str, Any]:
        return self._parameters

    async def execute(self, **kwargs: Any) -> Any:
        return await self._manager.execute_tool(self._server_name, self._name, kwargs)


class HTTPClientContextManager:
    """Async context manager to wrap httpx.AsyncClient and streamable_http_client."""

    def __init__(self, url: str, verify_ssl: bool) -> None:
        self.url = url
        self.verify_ssl = verify_ssl
        self.http_client: Any = None
        self.stream_ctx: Any = None

    async def __aenter__(self) -> tuple[Any, Any]:
        self.http_client = httpx.AsyncClient(verify=self.verify_ssl)
        await self.http_client.__aenter__()
        self.stream_ctx = streamable_http_module.streamable_http_client(url=self.url, http_client=self.http_client)
        try:
            read_stream, write_stream, _get_session_id = await self.stream_ctx.__aenter__()
        except BaseException:
            with contextlib.suppress(Exception):
                await self.http_client.__aexit__(None, None, None)
            self.http_client = None
            self.stream_ctx = None
            raise
        return read_stream, write_stream

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        errors: list[BaseException] = []
        if self.stream_ctx:
            try:
                await self.stream_ctx.__aexit__(exc_type, exc_val, exc_tb)
            except BaseException as error:
                errors.append(error)
        if self.http_client:
            try:
                await self.http_client.__aexit__(exc_type, exc_val, exc_tb)
            except BaseException as error:
                errors.append(error)
        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise ExceptionGroup("MCP HTTP context teardown failed", errors)


class MCPManager:
    """Manages connections to multiple MCP servers and registers their tools."""

    def __init__(
        self,
        config: DendrophisConfig,
        tool_registry: ToolRegistry,
        debug_logger: Callable[[str], None] | None = None,
        event_bus: IEventBus | None = None,
    ) -> None:
        self.config = config
        self.tool_registry = tool_registry
        self.debug_logger = debug_logger
        # Optional: used to publish McpSyncCompletedEvent when a sync or
        # initialization pass finishes. Wiring keeps the manager bus-free in
        # tests; session UI consumers get the event via SessionFactory.
        self._event_bus = event_bus
        self._sessions: dict[str, ClientSession] = {}
        self._contexts: dict[str, Any] = {}
        self._tasks: list[asyncio.Task[None]] = []
        # Per-server connect failures from the current sync pass, so
        # initialize_servers can report an aggregate outcome without changing
        # _connect_server's log-and-swallow contract.
        self._connect_errors: dict[str, str] = {}
        # Detached watcher task that publishes McpSyncCompletedEvent once the
        # current connect batch settles (see _spawn_sync_reporter).
        self._sync_reporter_task: asyncio.Task | None = None
        self._launch_configs: dict[str, tuple[str, tuple[str, ...], tuple[tuple[str, str], ...], str | None]] = {}

    def log(self, message: str) -> None:
        if self.debug_logger:
            self.debug_logger(f"[MCP] {message}")
        else:
            logger.info("[MCP] %s", message)

    def is_server_connected(self, server_name: str) -> bool:
        """Return whether a named server currently has a live client session.

        Public accessor so UI consumers (e.g. McpStatusPanel) do not reach
        into the private ``_sessions`` mapping.
        """
        return server_name in self._sessions

    def _publish_sync_completed(self, success: bool, error: str | None = None) -> None:
        """Publish McpSyncCompletedEvent describing the post-sync state."""
        if self._event_bus is None:
            return
        connected = sorted(self._sessions.keys())
        tool_count = sum(1 for tool in self.tool_registry.all() if isinstance(tool, MCPTool))
        try:
            self._event_bus.publish(
                McpSyncCompletedEvent(
                    success=success,
                    error=error,
                    connected_servers=connected,
                    tool_count=tool_count,
                )
            )
        except Exception as publish_error:
            self.log(f"Failed to publish MCP sync completion event: {publish_error}")

    async def initialize_servers(self) -> None:
        """Start and connect to all configured MCP servers."""
        if not self.config.mcp_servers:
            self.log("No MCP servers configured.")
            return

        self._tasks = [task for task in self._tasks if not task.done()]
        self._connect_errors.clear()
        for name, cfg in self.config.mcp_servers.items():
            if not cfg.enabled:
                self.log(f"MCP server '{name}' is disabled in configuration.")
                continue
            self._tasks.append(asyncio.create_task(self._connect_server(name, cfg)))
        # Report the aggregate outcome once all per-server connects settle so
        # UI consumers refresh against the final state, not a partial one.
        # _connect_server keeps its log-and-swallow contract; failures are
        # collected in _connect_errors and surfaced via the event instead.
        # Report the aggregate outcome in a detached watcher rather than
        # awaiting the connect tasks here. MCP handshakes can hang on a wedged
        # server, and initialize_servers is awaited during startup; awaiting
        # the tasks would let one bad server block the whole app. The watcher
        # self-cancels once every connect settles (or when it is cancelled),
        # so it never keeps the process alive.
        if self._tasks and self._event_bus is not None:
            self._spawn_sync_reporter(list(self._tasks))

    def _spawn_sync_reporter(self, connect_tasks: list[asyncio.Task]) -> None:
        """Publish McpSyncCompletedEvent once the given connect tasks settle."""

        async def _report() -> None:
            try:
                await asyncio.gather(*connect_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                # Shutdown/cancel: nothing left to report.
                return
            if self._connect_errors:
                first_name, first_error = next(iter(self._connect_errors.items()))
                self._publish_sync_completed(success=False, error=f"{first_name}: {first_error}")
            else:
                self._publish_sync_completed(success=True)

        self._sync_reporter_task = asyncio.create_task(_report())

    @staticmethod
    def _open_debug_log(debug_log_path: str):
        log_path = Path(debug_log_path).expanduser()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        return open(log_path, "a", encoding="utf-8")

    async def _connect_server(self, name: str, cfg: Any) -> None:
        env = os.environ.copy()
        if cfg.env:
            env.update(cfg.env)

        if cfg.url:
            self.log(f"Connecting to MCP server '{name}' via HTTP: {cfg.url}")
            verify_ssl = env.get("NODE_TLS_REJECT_UNAUTHORIZED") != "0"
            ctx: Any = HTTPClientContextManager(cfg.url, verify_ssl)
            server_params = None
        else:
            self.log(f"Connecting to MCP server '{name}' via command: {cfg.command} {' '.join(cfg.args)}")
            ctx = None
            server_params = StdioServerParameters(
                command=cfg.command,
                args=cfg.args,
                env=env,
            )

        log_file = None
        if not cfg.url and self.config.debug_log:
            try:
                log_file = await asyncio.to_thread(self._open_debug_log, self.config.debug_log)
            except Exception as exc:
                self.log(f"Failed to open debug log for MCP redirection: {exc}")

        try:
            if cfg.url:
                self._contexts[name] = ctx
                read, write = await ctx.__aenter__()
            else:
                assert server_params is not None
                try:
                    ctx = stdio_client(server_params, errlog=log_file)
                    self._contexts[name] = ctx
                    read, write = await ctx.__aenter__()
                finally:
                    if log_file:
                        await asyncio.to_thread(log_file.close)

            session = ClientSession(read, write)
            await session.__aenter__()
            self._sessions[name] = session

            await session.initialize()
            self.log(f"Initialized MCP session with '{name}'")

            env_tuple = tuple(sorted(cfg.env.items())) if cfg.env else ()
            self._launch_configs[name] = (cfg.command, tuple(cfg.args) if cfg.args else (), env_tuple, cfg.url)

            tools_result = await session.list_tools()
            self.log(f"Discovered tools from '{name}': {[tool_item.name for tool_item in tools_result.tools]}")

            for mcp_tool in tools_result.tools:
                schema = mcp_tool.inputSchema
                if hasattr(schema, "model_dump"):
                    schema = schema.model_dump()
                elif hasattr(schema, "dict"):
                    schema = schema.dict()

                tool = MCPTool(
                    name=mcp_tool.name,
                    description=mcp_tool.description or "",
                    parameters=schema,
                    server_name=name,
                    manager=self,
                )
                self.tool_registry.add(tool)
                self.log(f"Registered MCP tool '{mcp_tool.name}' from '{name}'")

        except Exception as error:
            self.log(f"Failed to connect to MCP server '{name}': {error}")
            self._connect_errors[name] = str(error)
            await self._cleanup_server(name)

    async def execute_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> Any:
        session = self._sessions.get(server_name)
        if not session:
            raise ValueError(f"MCP server '{server_name}' is not connected.")

        self.log(f"Calling tool '{tool_name}' on server '{server_name}' with args: {arguments}")
        result = await session.call_tool(tool_name, arguments=arguments)

        text_parts = []
        for content in result.content:
            if hasattr(content, "text"):
                text_parts.append(content.text)
            elif isinstance(content, dict) and "text" in content:
                text_parts.append(content["text"])
            else:
                text_parts.append(str(content))
        return "\n".join(text_parts)

    async def _cleanup_server(self, name: str) -> None:
        session = self._sessions.pop(name, None)
        if session:
            try:
                await session.__aexit__(None, None, None)
            except BaseException as error:
                self.log(f"Error closing session for '{name}': {error}")

        ctx = self._contexts.pop(name, None)
        if ctx:
            try:
                await ctx.__aexit__(None, None, None)
            except BaseException as error:
                self.log(f"Error exiting context for '{name}': {error}")

        self._launch_configs.pop(name, None)

        for tool_name in list(self.tool_registry._tools.keys()):
            tool = self.tool_registry.get(tool_name)
            if isinstance(tool, MCPTool) and tool._server_name == name:
                self.tool_registry.purge(tool_name)
                self.log(f"Removed MCP tool '{tool_name}' associated with server '{name}'")

    async def sync_servers(self) -> None:
        """Synchronize running servers with current configuration."""
        self._tasks = [task for task in self._tasks if not task.done()]
        active_names = set(self._sessions.keys())
        config_names = set(self.config.mcp_servers.keys())

        to_stop = []
        for name in active_names:
            if name not in config_names:
                to_stop.append(name)
            else:
                cfg = self.config.mcp_servers[name]
                if not cfg.enabled:
                    to_stop.append(name)
                else:
                    env_tuple = tuple(sorted(cfg.env.items())) if cfg.env else ()
                    current_launch = (cfg.command, tuple(cfg.args) if cfg.args else (), env_tuple, cfg.url)
                    if self._launch_configs.get(name) != current_launch:
                        to_stop.append(name)

        for name in to_stop:
            self.log(f"Stopping MCP server '{name}' due to config reload.")
            await self._cleanup_server(name)

        for name, cfg in self.config.mcp_servers.items():
            if cfg.enabled and name not in self._sessions:
                task = asyncio.create_task(self._connect_server(name, cfg))
                self._tasks.append(task)

    async def aclose(self) -> None:
        self.log("Closing all MCP servers...")
        # Stop the sync reporter first: it gathers the connect tasks and would
        # otherwise outlive cleanup.
        if self._sync_reporter_task is not None and not self._sync_reporter_task.done():
            self._sync_reporter_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._sync_reporter_task
        self._sync_reporter_task = None
        pending_tasks = [task for task in self._tasks if not task.done()]
        for task in pending_tasks:
            task.cancel()
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)

        servers = list(self._sessions.keys()) + list(self._contexts.keys())
        for name in set(servers):
            await self._cleanup_server(name)
        self.log("All MCP servers closed.")
