"""Unit tests for Model Context Protocol (MCP) integration."""

from __future__ import annotations

import asyncio
import json
import threading
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from textual.widgets import Switch

from dendrophis.config.schema import DendrophisConfig
from dendrophis.session.tools import SessionToolExecutor
from dendrophis.tools.mcp import MCPManager, MCPTool
from dendrophis.tools.registry import ToolRegistry
from dendrophis.ui.screens.settings import McpServerEntryRow, McpServerListEditor
from dendrophis.ui.widgets.panels.mcp_status_panel import McpStatusPanel

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_tools,
    pytest.mark.subsystem_ui,
]


def test_mcp_config_schema() -> None:
    """Verify that MCP server configs are correctly parsed in DendrophisConfig."""
    config = DendrophisConfig.from_dict(
        {
            "mcp_servers": {
                "test-server": {
                    "command": "python",
                    "args": ["-m", "test_mcp"],
                    "env": {"TEST_VAR": "123"},
                },
                "disabled-server": {
                    "command": "node",
                    "enabled": False,
                },
            }
        }
    )
    assert "test-server" in config.mcp_servers
    assert config.mcp_servers["test-server"].command == "python"
    assert config.mcp_servers["test-server"].args == ["-m", "test_mcp"]
    assert config.mcp_servers["test-server"].env == {"TEST_VAR": "123"}
    assert config.mcp_servers["test-server"].enabled is True

    assert "disabled-server" in config.mcp_servers
    assert config.mcp_servers["disabled-server"].enabled is False


@pytest.mark.asyncio
async def test_mcp_manager_init_and_registration() -> None:
    """Verify that MCPManager connects to servers, registers tools, delegates calls, and closes resources."""
    config = DendrophisConfig.from_dict(
        {
            "mcp_servers": {
                "test-server": {
                    "command": "python",
                    "args": [],
                }
            }
        }
    )

    registry = ToolRegistry()
    manager = MCPManager(config, registry)

    # Mock MiniMCPClient: plain-dict tool declarations and content blocks.
    mock_client = AsyncMock()
    mock_client.list_tools.return_value = [
        {
            "name": "mcp_echo",
            "description": "Echoes input",
            "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}},
        }
    ]
    mock_client.call_tool.return_value = [{"type": "text", "text": "hello world"}]

    async def _fake_connect(**kwargs):
        return mock_client

    with patch("dendrophis.tools.mcp.connect_server", _fake_connect):
        await manager.initialize_servers()

        # Wait for background tasks to complete
        await asyncio.gather(*manager._tasks)

        assert "mcp_echo" in registry.names()
        tool = registry.get("mcp_echo")
        assert isinstance(tool, MCPTool)
        assert tool.name == "mcp_echo"
        assert tool.description == "Echoes input"
        assert tool.parameters == {"type": "object", "properties": {"msg": {"type": "string"}}}

        # Test execution
        result = await tool.execute(msg="hello")
        assert result == "hello world"
        mock_client.call_tool.assert_called_once_with("mcp_echo", {"msg": "hello"})

        # Test aclose
        await manager.aclose()
        mock_client._connection.close.assert_called_once()


@pytest.mark.asyncio
async def test_mcp_manager_disabled_server() -> None:
    """Verify that disabled MCP servers are not initialized."""
    config = DendrophisConfig.from_dict(
        {
            "mcp_servers": {
                "disabled-server": {
                    "command": "python",
                    "enabled": False,
                }
            }
        }
    )

    registry = ToolRegistry()
    manager = MCPManager(config, registry)

    mock_connect = AsyncMock()
    with patch("dendrophis.tools.mcp.connect_server", mock_connect):
        await manager.initialize_servers()
        await asyncio.gather(*manager._tasks)

        assert not registry.names()
        mock_connect.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_manager_sync_servers() -> None:
    """Verify that sync_servers dynamically starts new and stops disabled/removed servers."""
    config = DendrophisConfig.from_dict(
        {
            "mcp_servers": {
                "server-a": {
                    "command": "python",
                    "enabled": True,
                },
                "server-b": {
                    "command": "python",
                    "enabled": False,
                },
            }
        }
    )

    registry = ToolRegistry()
    manager = MCPManager(config, registry)

    # Mock MiniMCPClient per server: plain-dict tool declarations.
    mock_client_a = AsyncMock()
    mock_client_a.list_tools.return_value = [{"name": "tool_a", "inputSchema": {}}]
    mock_client_b = AsyncMock()
    mock_client_b.list_tools.return_value = [{"name": "tool_b", "inputSchema": {}}]

    # Distinguish by call order: first connect is server-a, second is server-b.
    clients_in_order = [mock_client_a, mock_client_b]

    async def _ordered_connect(**kwargs):
        return clients_in_order.pop(0)

    with patch("dendrophis.tools.mcp.connect_server", _ordered_connect):
        # 1. Initial connection (server-a enabled, server-b disabled)
        await manager.initialize_servers()
        await asyncio.gather(*manager._tasks)

        assert "tool_a" in registry.names()
        assert "tool_b" not in registry.names()

        # 2. Modify config: disable server-a, enable server-b
        config.mcp_servers["server-a"].enabled = False
        config.mcp_servers["server-b"].enabled = True

        # Clear tasks list to wait for the new sync task
        manager._tasks.clear()

        await manager.sync_servers()
        if manager._tasks:
            await asyncio.gather(*manager._tasks)

        # 3. Verify server-a tools were removed, and server-b tools were registered
        assert "tool_a" not in registry.names()
        assert "tool_b" in registry.names()

        # Verify server-a was cleaned up
        mock_client_a._connection.close.assert_called_once()


@pytest.mark.asyncio
async def test_mcp_disabled_tool_validation() -> None:
    """Verify that disabled tools result in a specific 'disabled' error message."""
    registry = ToolRegistry()

    # Create a dummy tool and add/remove it to mark it as disabled
    class DummyTool:
        def __init__(self, name: str) -> None:
            self.name = name

    dummy = DummyTool("disabled_mcp_tool")
    registry.add(dummy)
    registry.remove("disabled_mcp_tool")

    assert registry.is_disabled("disabled_mcp_tool") is True

    config = DendrophisConfig.from_dict({})

    # Setup SessionToolExecutor
    cancel_flag = threading.Event()
    executor = SessionToolExecutor(
        tool_registry=registry,
        tool_executor=None,
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results={},
        cancel_flag=cancel_flag,
        emit=lambda event: None,
    )

    # Mock a tool call
    mock_tool_call = MagicMock()
    mock_tool_call.name = "disabled_mcp_tool"
    mock_tool_call.id = "call_123"
    mock_tool_call.arguments = "{}"

    # Verify execution return value
    results = await executor.execute([mock_tool_call])
    assert len(results) == 1
    result = results[0]
    assert result.tool_call_id == "call_123"
    assert result.name == "disabled_mcp_tool"

    content = json.loads(result.content)
    assert "error" in content
    assert "disabled_mcp_tool" in content["error"]
    assert "currently disabled and is not available" in content["error"]


def test_mcp_status_panel_integration() -> None:
    """Consolidated test cases for McpStatusPanel widget."""
    # Case 1: no manager on session
    mock_session = MagicMock()
    mock_session.mcp_manager = None
    mock_event_bus = MagicMock()

    panel = McpStatusPanel(session=mock_session, event_bus=mock_event_bus)
    output = panel.render_value()
    assert output == "[dim]No MCP Manager[/dim]"

    # Case 2: no enabled servers
    mock_manager = MagicMock()
    mock_manager.config.mcp_servers = {}
    mock_session.mcp_manager = mock_manager

    panel = McpStatusPanel(session=mock_session, event_bus=mock_event_bus)
    output = panel.render_value()
    assert output == "[dim]No enabled servers[/dim]"

    # Case 3: rendering different connection states
    mock_server_gkeep = MagicMock(enabled=True)
    mock_server_postgres = MagicMock(enabled=False)
    mock_server_filesystem = MagicMock(enabled=True)

    mock_manager.config.mcp_servers = {
        "gkeep": mock_server_gkeep,
        "postgres": mock_server_postgres,
        "filesystem": mock_server_filesystem,
    }
    mock_manager.is_server_connected.side_effect = lambda server_name: server_name == "gkeep"

    panel = McpStatusPanel(session=mock_session, event_bus=mock_event_bus)
    output = panel.render_value()

    lines = output.split("\n")
    assert len(lines) == 2
    assert "filesystem" in lines[0]
    assert "○" in lines[0]
    assert "gkeep" in lines[1]
    assert "●" in lines[1]

    # Case 4: subscription behavior
    panel.set_interval = MagicMock()
    panel.on_mount()
    mock_event_bus.bind.assert_called_once_with(panel)

    panel.on_unmount()
    panel._events.unsubscribe_all.assert_called_once()


def test_settings_mcp_integration() -> None:
    """Consolidated test cases for MCP configuration settings UI row and list editor."""
    # Case 1: McpServerEntryRow initialization
    row = McpServerEntryRow(
        server_name="gkeep",
        command="npx",
        arguments=["-y", "mcp-gkeep"],
        env_vars={"GKEEP_TOKEN": "my-secret-token"},
        enabled=True,
        url="http://127.0.0.1:8443/mcp",
    )
    assert row._initial_name == "gkeep"
    assert row._initial_command == "npx"
    assert row._initial_args == ["-y", "mcp-gkeep"]
    assert row._initial_env == {"GKEEP_TOKEN": "my-secret-token"}
    assert row._initial_enabled is True
    assert row._initial_url == "http://127.0.0.1:8443/mcp"

    # Case 2: McpServerEntryRow extraction
    mock_input_name = MagicMock()
    mock_input_name.value = "  postgres-mcp  "

    mock_input_command = MagicMock()
    mock_input_command.value = "  docker  "

    mock_input_url = MagicMock()
    mock_input_url.value = "  http://127.0.0.1:5432/mcp  "

    mock_input_args = MagicMock()
    mock_input_args.value = "run, -i, --rm"

    mock_input_env = MagicMock()
    mock_input_env.value = "DB_HOST=127.0.0.1, DB_PORT=5432"

    mock_switch = MagicMock()
    mock_switch.value = False

    def mock_query_one(selector, expected_type=None):
        if selector == "Switch" or selector is Switch:
            return mock_switch
        selector_str = str(selector)
        if ".mcp-name-input" in selector_str:
            return mock_input_name
        if ".mcp-command" in selector_str:
            return mock_input_command
        if ".mcp-url" in selector_str:
            return mock_input_url
        if ".mcp-args" in selector_str:
            return mock_input_args
        if ".mcp-env" in selector_str:
            return mock_input_env
        return MagicMock()

    row.query_one = mock_query_one

    extracted_data = row.get_data()
    assert extracted_data["name"] == "postgres-mcp"
    assert extracted_data["config"]["command"] == "docker"
    assert extracted_data["config"]["url"] == "http://127.0.0.1:5432/mcp"
    assert extracted_data["config"]["args"] == ["run", "-i", "--rm"]
    assert extracted_data["config"]["env"] == {
        "DB_HOST": "127.0.0.1",
        "DB_PORT": "5432",
    }
    assert extracted_data["config"]["enabled"] is False

    # Case 3: McpServerListEditor list accumulation
    initial_configs = {
        "gkeep": MagicMock(command="npx", args=["mcp-gkeep"], env={}, enabled=True),
        "postgres": MagicMock(
            command="docker",
            args=["run"],
            env={"PORT": "5432"},
            enabled=False,
        ),
    }

    editor = McpServerListEditor(
        title="MCP Servers",
        initial_servers=initial_configs,
        id="test-editor",
    )

    mock_row_gkeep = MagicMock()
    mock_row_gkeep.get_data.return_value = {
        "name": "gkeep",
        "config": {
            "command": "npx",
            "args": ["mcp-gkeep"],
            "env": None,
            "enabled": True,
        },
    }

    mock_row_postgres = MagicMock()
    mock_row_postgres.get_data.return_value = {
        "name": "postgres",
        "config": {
            "command": "docker",
            "args": ["run"],
            "env": {"PORT": "5432"},
            "enabled": False,
        },
    }

    editor.query = MagicMock(return_value=[mock_row_gkeep, mock_row_postgres])

    servers_dictionary = editor.get_servers_dict()
    assert "gkeep" in servers_dictionary
    assert servers_dictionary["gkeep"]["command"] == "npx"
    assert servers_dictionary["gkeep"]["enabled"] is True

    assert "postgres" in servers_dictionary
    assert servers_dictionary["postgres"]["command"] == "docker"
    assert servers_dictionary["postgres"]["env"] == {"PORT": "5432"}
    assert servers_dictionary["postgres"]["enabled"] is False


# ── McpSyncCompletedEvent ────────────────────────────────────────────────────


class FakeBus:
    """Minimal event bus double: records published events."""

    def __init__(self) -> None:
        self.published: list[object] = []

    def publish(self, event: object) -> None:
        self.published.append(event)


def _make_connected_client_mock(tool_name: str = "mcp_echo") -> AsyncMock:
    """Build a MiniMCPClient mock for a healthy MCP server (plain-dict protocol)."""
    mock_client = AsyncMock()
    mock_client.list_tools.return_value = [
        {
            "name": tool_name,
            "description": "Test tool",
            "inputSchema": {"type": "object", "properties": {}},
        }
    ]
    return mock_client


@pytest.mark.asyncio
async def test_initialize_servers_publishes_success_event() -> None:
    """initialize_servers stays fire-and-forget; a detached reporter publishes
    the success McpSyncCompletedEvent once connects settle."""
    from dendrophis.events.types import McpSyncCompletedEvent

    config = DendrophisConfig.from_dict({"mcp_servers": {"test-server": {"command": "python", "args": []}}})
    registry = ToolRegistry()
    bus = FakeBus()
    manager = MCPManager(config, registry, event_bus=bus)

    mock_client = _make_connected_client_mock()

    async def _fake_connect(**kwargs):
        return mock_client

    with patch("dendrophis.tools.mcp.connect_server", _fake_connect):
        await manager.initialize_servers()
        # initialize_servers returned without awaiting the connects; let the
        # detached reporter task settle.
        for _ in range(20):
            if any(isinstance(event, McpSyncCompletedEvent) for event in bus.published):
                break
            await asyncio.sleep(0.01)

    sync_events = [event for event in bus.published if isinstance(event, McpSyncCompletedEvent)]
    assert len(sync_events) == 1
    assert sync_events[0].success is True
    assert sync_events[0].error is None
    assert sync_events[0].connected_servers == ["test-server"]
    assert sync_events[0].tool_count == 1

    await manager.aclose()


@pytest.mark.asyncio
async def test_initialize_servers_publishes_failure_event_on_connect_error() -> None:
    """A failing connect yields a failure event via the reporter, not a crash."""
    from dendrophis.events.types import McpSyncCompletedEvent

    config = DendrophisConfig.from_dict({"mcp_servers": {"bad-server": {"command": "nonexistent-binary", "args": []}}})
    registry = ToolRegistry()
    bus = FakeBus()
    manager = MCPManager(config, registry, event_bus=bus)

    async def _failing_connect(**kwargs):
        raise OSError("spawn failed")

    with patch("dendrophis.tools.mcp.connect_server", _failing_connect):
        await manager.initialize_servers()  # must not raise
        for _ in range(20):
            if any(isinstance(event, McpSyncCompletedEvent) for event in bus.published):
                break
            await asyncio.sleep(0.01)

    sync_events = [event for event in bus.published if isinstance(event, McpSyncCompletedEvent)]
    assert len(sync_events) == 1
    assert sync_events[0].success is False
    assert "spawn failed" in (sync_events[0].error or "")
    assert sync_events[0].connected_servers == []


@pytest.mark.asyncio
async def test_manager_without_bus_publishes_nothing() -> None:
    """No event bus wired: sync still completes, no reporter spawned (bus-less use)."""
    config = DendrophisConfig.from_dict({"mcp_servers": {"test-server": {"command": "python", "args": []}}})
    registry = ToolRegistry()
    manager = MCPManager(config, registry)

    mock_client = _make_connected_client_mock()

    async def _fake_connect(**kwargs):
        return mock_client

    with patch("dendrophis.tools.mcp.connect_server", _fake_connect):
        await manager.initialize_servers()

    assert manager._sync_reporter_task is None
    await manager.aclose()


@pytest.mark.asyncio
async def test_wedged_connect_does_not_block_initialize_servers() -> None:
    """A connect that never completes must not make initialize_servers hang.

    Regression guard: the sync outcome is reported by a detached watcher, so
    a wedged MCP server can never block app startup.
    """
    from dendrophis.events.types import McpSyncCompletedEvent

    config = DendrophisConfig.from_dict({"mcp_servers": {"hang-srv": {"url": "http://127.0.0.1:9/mcp"}}})
    config.debug_log = None
    bus = FakeBus()
    manager = MCPManager(config, ToolRegistry(), debug_logger=lambda msg: None, event_bus=bus)

    async def _hanging_connect(**kwargs):
        hanging_client = AsyncMock()
        hanging_client.list_tools.side_effect = lambda: asyncio.Event().wait()
        return hanging_client

    with patch("dendrophis.tools.mcp.connect_server", _hanging_connect):
        await asyncio.wait_for(manager.initialize_servers(), timeout=2.0)  # must not hang

    # No event yet: the connect never settled.
    assert not [event for event in bus.published if isinstance(event, McpSyncCompletedEvent)]

    await manager.aclose()
