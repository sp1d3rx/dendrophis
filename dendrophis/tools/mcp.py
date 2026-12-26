"""Model Context Protocol (MCP) tool integration and connection management.

Speaks the protocol directly via dendrophis.tools.mini_mcp (plain JSON-RPC,
no pydantic, no official SDK).
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import logging
import os
from collections.abc import Callable
from typing import Any

from dendrophis.config.schema import DendrophisConfig
from dendrophis.events.protocol import IEventBus
from dendrophis.events.types import McpSyncCompletedEvent
from dendrophis.tools.base import BaseTool
from dendrophis.tools.mini_mcp import MCPError, MiniMCPClient, connect_server
from dendrophis.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def _extract_content_text(content_items: Any) -> str:
    """Join MCP tool-result content into model-facing text, dropping unusable parts.

    Non-text content (images, audio) is summarized rather than str()'d: pydantic
    models print as their full field dump, which would flood the context.
    """
    text_parts: list[str] = []
    for content in content_items or []:
        text = getattr(content, "text", None)
        if not isinstance(text, str):
            nested = getattr(content, "resource", None)
            if nested is not None:
                text = getattr(nested, "text", None)  # EmbeddedResource -> TextResourceContents
        if isinstance(text, str):
            text_parts.append(text)
        elif isinstance(content, dict) and isinstance(content.get("text"), str):
            text_parts.append(content["text"])
        else:
            kind = getattr(content, "type", None) or (content.get("type") if isinstance(content, dict) else None)
            text_parts.append(f"[{kind or 'non-text'} content omitted]")
    return "\n".join(text_parts)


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


class _ServerState(enum.Enum):
    """Explicit lifecycle state for one configured MCP server."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    READY = "ready"
    FAILED = "failed"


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
        self._sessions: dict[str, MiniMCPClient] = {}
        self._server_states: dict[str, _ServerState] = {}
        self._connecting_servers: set[str] = set()
        self._connect_tasks: dict[str, asyncio.Task[None]] = {}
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
        """Return whether a named server has finished connecting and listing tools.

        Public accessor so UI consumers (e.g. McpStatusPanel) do not reach
        into private mappings or see half-initialized sessions mid-handshake.
        """
        return server_name in self._sessions and server_name not in self._connecting_servers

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
        self._connect_tasks = {
            server_name: task for server_name, task in self._connect_tasks.items() if not task.done()
        }
        self._connect_errors.clear()
        for name, cfg in self.config.mcp_servers.items():
            if not cfg.enabled:
                self.log(f"MCP server '{name}' is disabled in configuration.")
                continue
            connect_task = asyncio.create_task(self._connect_server(name, cfg))
            self._connect_tasks[name] = connect_task
            self._tasks.append(connect_task)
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
            self._spawn_sync_reporter(list(self._tasks), batch_server_names=set(self._connect_tasks.keys()))

    def _spawn_sync_reporter(
        self,
        connect_tasks: list[asyncio.Task],
        *,
        batch_server_names: set[str] | None = None,
    ) -> None:
        """Publish McpSyncCompletedEvent once the given connect tasks settle."""
        if self._sync_reporter_task is not None and not self._sync_reporter_task.done():
            self._sync_reporter_task.cancel()

        async def _report() -> None:
            try:
                await asyncio.gather(*connect_tasks, return_exceptions=True)
            except asyncio.CancelledError:
                # Shutdown/cancel: nothing left to report.
                return
            scoped_errors = (
                {
                    server_name: error_text
                    for server_name, error_text in self._connect_errors.items()
                    if server_name in batch_server_names
                }
                if batch_server_names is not None
                else self._connect_errors
            )
            if scoped_errors:
                first_name, first_error = next(iter(scoped_errors.items()))
                self._publish_sync_completed(success=False, error=f"{first_name}: {first_error}")
            else:
                self._publish_sync_completed(success=True)

        self._sync_reporter_task = asyncio.create_task(_report())

    @staticmethod
    def _launch_config_tuple(cfg: Any) -> tuple[str, tuple[str, ...], tuple[tuple[str, str], ...], str | None]:
        env_tuple = tuple(sorted(cfg.env.items())) if cfg.env else ()
        return (cfg.command, tuple(cfg.args) if cfg.args else (), env_tuple, cfg.url)

    async def _connect_server(self, name: str, cfg: Any) -> None:
        self._connecting_servers.add(name)
        self._server_states[name] = _ServerState.CONNECTING
        self._launch_configs[name] = self._launch_config_tuple(cfg)
        try:
            if cfg.url:
                self.log(f"Connecting to MCP server '{name}' via HTTP: {cfg.url}")
            else:
                self.log(f"Connecting to MCP server '{name}' via command: {cfg.command} {' '.join(cfg.args)}")

            # The server's own env block may carry the TLS override (as the old SDK
            # path did via env.update); check it before falling back to process env.
            effective_env = {**os.environ, **(cfg.env or {})}
            verify_ssl = effective_env.get("NODE_TLS_REJECT_UNAUTHORIZED") != "0"
            try:
                client = await connect_server(
                    command=cfg.command,
                    args=list(cfg.args),
                    env=dict(cfg.env) if cfg.env else None,
                    url=cfg.url,
                    verify_ssl=verify_ssl,
                )
            except Exception as error:
                self.log(f"Failed to connect to MCP server '{name}': {error}")
                self._connect_errors[name] = str(error)
                self._server_states[name] = _ServerState.FAILED
                self._launch_configs.pop(name, None)
                return

            previous_client = self._sessions.get(name)
            if previous_client is not None and previous_client is not client:
                with contextlib.suppress(BaseException):
                    if isinstance(previous_client, MiniMCPClient):
                        await previous_client.close()
                    else:
                        await previous_client._connection.close()

            self._sessions[name] = client
            self._launch_configs[name] = self._launch_config_tuple(cfg)

            try:
                tools = await client.list_tools()
            except Exception as error:
                self.log(f"Failed to list tools from MCP server '{name}': {error}")
                self._connect_errors[name] = str(error)
                await self._cleanup_server(name)
                self._server_states[name] = _ServerState.FAILED
                return

            self.log(f"Discovered tools from '{name}': {[tool['name'] for tool in tools]}")
            for mcp_tool in tools:
                tool = MCPTool(
                    name=mcp_tool["name"],
                    description=mcp_tool.get("description") or "",
                    parameters=mcp_tool.get("inputSchema") or {"type": "object", "properties": {}},
                    server_name=name,
                    manager=self,
                )
                existing_tool = self.tool_registry.get(tool.name) or self.tool_registry._disabled_tools.get(tool.name)
                if existing_tool is not None and not isinstance(existing_tool, MCPTool):
                    self.log(f"Skipping MCP tool '{tool.name}' from '{name}': collides with built-in tool")
                    continue
                self.tool_registry.add(tool)
                self.log(f"Registered MCP tool '{mcp_tool['name']}' from '{name}'")
            self._server_states[name] = _ServerState.READY
        finally:
            self._connecting_servers.discard(name)
            current_task = asyncio.current_task()
            if self._connect_tasks.get(name) is current_task:
                self._connect_tasks.pop(name, None)

    # Upper bound on a single MCP tool call; servers can hang without failing.
    _EXECUTE_TIMEOUT_SECONDS = 60.0

    async def execute_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any]) -> Any:
        client = self._sessions.get(server_name)
        if not client:
            raise ValueError(f"MCP server '{server_name}' is not connected.")

        self.log(f"Calling tool '{tool_name}' on server '{server_name}' with args: {arguments}")
        try:
            content = await asyncio.wait_for(
                client.call_tool(tool_name, arguments),
                timeout=self._EXECUTE_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            raise TimeoutError(
                f"MCP tool '{tool_name}' on server '{server_name}' "
                f"did not respond within {self._EXECUTE_TIMEOUT_SECONDS:.0f}s."
            ) from None
        except MCPError as mcp_error:
            error_lower = str(mcp_error).lower()
            if "closed" in error_lower or "not running" in error_lower:
                await self._cleanup_server(server_name)
            raise RuntimeError(f"MCP tool '{tool_name}' on server '{server_name}' failed: {mcp_error}") from mcp_error
        except Exception as error:
            raise RuntimeError(f"MCP tool '{tool_name}' on server '{server_name}' failed: {error}") from error

        return _extract_content_text(content)

    async def _cleanup_server(self, name: str) -> None:
        client = self._sessions.pop(name, None)
        self._server_states[name] = _ServerState.DISCONNECTED
        if client is not None:
            try:
                if isinstance(client, MiniMCPClient):
                    await client.close()
                else:
                    await client._connection.close()
            except BaseException as error:
                self.log(f"Error closing connection for '{name}': {error}")

        self._launch_configs.pop(name, None)

        all_registered_tools = {
            **self.tool_registry._disabled_tools,
            **self.tool_registry._tools,
        }
        for tool_name, tool in all_registered_tools.items():
            if isinstance(tool, MCPTool) and tool._server_name == name:
                self.tool_registry.purge(tool_name)
                self.log(f"Removed MCP tool '{tool_name}' associated with server '{name}'")

    async def sync_servers(self) -> None:
        """Synchronize running servers with current configuration."""
        self._tasks = [task for task in self._tasks if not task.done()]
        self._connect_tasks = {
            server_name: task for server_name, task in self._connect_tasks.items() if not task.done()
        }
        active_names = set(self._sessions.keys()) | set(self._connecting_servers) | set(self._connect_tasks.keys())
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
                    current_launch = self._launch_config_tuple(cfg)
                    if self._launch_configs.get(name) != current_launch:
                        to_stop.append(name)

        if to_stop:
            tasks_to_cancel: list[asyncio.Task[None]] = []
            for name in to_stop:
                self.log(f"Stopping MCP server '{name}' due to config reload.")
                self._connect_errors.pop(name, None)
                pending_connect = self._connect_tasks.pop(name, None)
                if pending_connect is not None and not pending_connect.done():
                    pending_connect.cancel()
                    tasks_to_cancel.append(pending_connect)
            if tasks_to_cancel:
                await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
            await asyncio.gather(*(self._cleanup_server(name) for name in to_stop), return_exceptions=True)

        # Drop stale errors for servers no longer configured or disabled.
        for error_server_name in list(self._connect_errors.keys()):
            if (
                error_server_name not in self.config.mcp_servers
                or not self.config.mcp_servers[error_server_name].enabled
            ):
                self._connect_errors.pop(error_server_name, None)

        new_tasks: list[asyncio.Task[None]] = []
        new_server_names: set[str] = set()
        for name, cfg in self.config.mcp_servers.items():
            if (
                cfg.enabled
                and name not in self._sessions
                and name not in self._connecting_servers
                and name not in self._connect_tasks
            ):
                self._connect_errors.pop(name, None)
                task = asyncio.create_task(self._connect_server(name, cfg))
                self._connect_tasks[name] = task
                self._tasks.append(task)
                new_tasks.append(task)
                new_server_names.add(name)

        if self._event_bus is not None:
            if new_tasks:
                self._spawn_sync_reporter(new_tasks, batch_server_names=new_server_names)
            else:
                if self._sync_reporter_task is not None and not self._sync_reporter_task.done():
                    self._sync_reporter_task.cancel()
                if self._connect_errors:
                    first_name, first_error = next(iter(self._connect_errors.items()))
                    self._publish_sync_completed(success=False, error=f"{first_name}: {first_error}")
                else:
                    self._publish_sync_completed(success=True)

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
        self._connect_tasks.clear()

        active_server_names = list(self._sessions.keys())
        if active_server_names:
            await asyncio.gather(*(self._cleanup_server(name) for name in active_server_names), return_exceptions=True)
        self._connect_errors.clear()
        self._connecting_servers.clear()
        self._launch_configs.clear()
        self._server_states.clear()
        self.log("All MCP servers closed.")
