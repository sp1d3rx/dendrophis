"""Unit tests for SessionToolExecutor verifying it in isolation."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any

import pytest

from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import (
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
)
from dendrophis.permissions import Decision, PermissionPolicy
from dendrophis.session.tools import SessionToolExecutor

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_permissions,
    pytest.mark.subsystem_primer,
    pytest.mark.subsystem_tools,
]


class MockTool:
    """Mock tool implementation for testing."""

    def __init__(
        self,
        name: str,
        self_confirming: bool = False,
        mutates_files: bool = False,
        requires_confirmation: bool = False,
        file_path_params: tuple[str, ...] = ("file_path",),
    ) -> None:
        self.name = name
        self._self_confirming = self_confirming
        self.mutates_files = mutates_files
        self.requires_confirmation = requires_confirmation
        self.file_path_params = file_path_params
        self.silent = False

    @property
    def self_confirming(self) -> bool:
        return self._self_confirming


class MockToolRegistry:
    """Mock tool registry for testing."""

    def __init__(self, tools: dict[str, MockTool]) -> None:
        self.tools = tools

    def get(self, name: str) -> MockTool | None:
        return self.tools.get(name)


class MockToolResult:
    """Mock tool result for testing."""

    def __init__(self, tool_call_id: str, name: str, content: str) -> None:
        self.tool_call_id = tool_call_id
        self.name = name
        self.content = content


class MockToolExecutor:
    """Mock tool executor for testing."""

    async def execute(self, tool_call: Any) -> MockToolResult:
        return MockToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=f'{{"result": "executed {tool_call.name}"}}',
        )


class MockToolCall:
    """Mock tool call for testing."""

    def __init__(self, id: str, name: str, arguments: str = "{}", index: int = 0) -> None:
        self.id = id
        self.name = name
        self.arguments = arguments
        self.index = index


@pytest.mark.anyio
async def test_execute_allowed_tool() -> None:
    """Test that allowed tools execute immediately without confirmation."""
    tool_registry = MockToolRegistry({"read": MockTool("read", self_confirming=False)})
    tool_executor = MockToolExecutor()
    events_list: list[Any] = []

    def emit_event(event: Any) -> None:
        events_list.append(event)

    pending_confirmations: dict[str, bool] = {}
    confirmation_results: dict[str, bool] = {}
    cancel_flag = threading.Event()

    # Permission config allowing "read"
    config = DendrophisConfig()
    config.permissions.allowed_tools = ["read"]

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results=confirmation_results,
        cancel_flag=cancel_flag,
        emit=emit_event,
    )

    tool_calls = [
        MockToolCall(
            id="call_001",
            name="read",
            arguments='{"file_path": "test.txt"}',
            index=0,
        )
    ]

    results = await session_tool_executor.execute(tool_calls)
    assert len(results) == 1
    assert results[0].tool_call_id == "call_001"
    assert results[0].name == "read"
    assert "executed read" in results[0].content

    # Check that ToolExecutionStartedEvent and ToolExecutionFinishedEvent were emitted
    assert len(events_list) == 2
    assert isinstance(events_list[0], ToolExecutionStartedEvent)
    assert events_list[0].tool_call_id == "call_001"
    assert isinstance(events_list[1], ToolExecutionFinishedEvent)


@pytest.mark.anyio
async def test_execute_denied_tool() -> None:
    """Test that denied tools return an immediate error and do not execute."""
    tool_registry = MockToolRegistry({"write": MockTool("write", self_confirming=False)})
    tool_executor = MockToolExecutor()
    events_list: list[Any] = []

    def emit_event(event: Any) -> None:
        events_list.append(event)

    pending_confirmations: dict[str, bool] = {}
    confirmation_results: dict[str, bool] = {}
    cancel_flag = threading.Event()

    # Permission config denying "write"
    config = DendrophisConfig()
    config.permissions.denied_tools = ["write"]

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results=confirmation_results,
        cancel_flag=cancel_flag,
        emit=emit_event,
    )

    tool_calls = [
        MockToolCall(
            id="call_002",
            name="write",
            arguments='{"file_path": "test.txt", "content": "hello"}',
            index=0,
        )
    ]

    results = await session_tool_executor.execute(tool_calls)
    assert len(results) == 1
    assert results[0].tool_call_id == "call_002"
    assert "error" in results[0].content
    assert "not permitted" in results[0].content

    # No execution events should be emitted, as it was blocked immediately
    assert len(events_list) == 0


@pytest.mark.anyio
async def test_execute_confirmation_flow_approved() -> None:
    """Test that a tool requiring confirmation executes after being approved."""
    tool_registry = MockToolRegistry({"write": MockTool("write", self_confirming=False)})
    tool_executor = MockToolExecutor()
    events_list: list[Any] = []

    def emit_event(event: Any) -> None:
        events_list.append(event)

    pending_confirmations: dict[str, bool] = {}
    confirmation_results: dict[str, bool] = {}
    cancel_flag = threading.Event()

    # Config with write requiring confirmation
    config = DendrophisConfig()
    config.permissions.require_confirmation = ["write"]

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results=confirmation_results,
        cancel_flag=cancel_flag,
        emit=emit_event,
    )

    tool_calls = [
        MockToolCall(
            id="call_003",
            name="write",
            arguments='{"file_path": "test.txt", "content": "hello"}',
            index=0,
        )
    ]

    # Run execute in a task since it will yield to poll for confirmation
    execute_task = asyncio.create_task(session_tool_executor.execute(tool_calls))

    # Wait for the confirmation request event to be emitted
    while not events_list:
        await asyncio.sleep(0.01)

    assert isinstance(events_list[0], ToolConfirmationRequestEvent)
    request_id = events_list[0].request_id
    assert request_id in pending_confirmations

    # Approve the confirmation
    session_tool_executor.respond_to_confirmation(request_id, True)

    # Await the execution result
    results = await execute_task
    assert len(results) == 1
    assert results[0].tool_call_id == "call_003"
    assert "executed write" in results[0].content

    # Check events
    assert len(events_list) == 3
    assert isinstance(events_list[0], ToolConfirmationRequestEvent)
    assert isinstance(events_list[1], ToolExecutionStartedEvent)
    assert isinstance(events_list[2], ToolExecutionFinishedEvent)


@pytest.mark.anyio
async def test_execute_missing_required_arguments() -> None:
    """Test that a tool call with missing required arguments fails immediately without confirmation."""

    class MockToolWithParams:
        def __init__(self, name: str) -> None:
            self.name = name
            self.self_confirming = False
            self.silent = False
            self.parameters = {
                "type": "object",
                "properties": {"required_arg": {"type": "string"}},
                "required": ["required_arg"],
            }

    tool_registry = MockToolRegistry({"write": MockToolWithParams("write")})
    tool_executor = MockToolExecutor()
    events_list: list[Any] = []

    def emit_event(event: Any) -> None:
        events_list.append(event)

    pending_confirmations: dict[str, bool] = {}
    confirmation_results: dict[str, bool] = {}
    cancel_flag = threading.Event()

    # Config with write requiring confirmation
    config = DendrophisConfig()
    config.permissions.require_confirmation = ["write"]

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results=confirmation_results,
        cancel_flag=cancel_flag,
        emit=emit_event,
    )

    # Tool call with missing "required_arg"
    tool_calls = [
        MockToolCall(
            id="call_004",
            name="write",
            arguments='{"other_arg": "value"}',
            index=0,
        )
    ]

    results = await session_tool_executor.execute(tool_calls)
    assert len(results) == 1
    assert results[0].tool_call_id == "call_004"
    assert "Missing required parameter" in results[0].content

    # No confirmation request event should be emitted
    assert not events_list


@pytest.mark.anyio
async def test_execute_parallel_tool_calls_ordering() -> None:
    """Test that parallel tool call execution preserves the original order of tool calls in results."""
    tool_registry = MockToolRegistry(
        {
            "write": MockTool("write", self_confirming=False),
            "read": MockTool("read", self_confirming=False),
        }
    )
    tool_executor = MockToolExecutor()
    events_list: list[Any] = []

    def emit_event(event: Any) -> None:
        events_list.append(event)

    pending_confirmations: dict[str, bool] = {}
    confirmation_results: dict[str, bool] = {}
    cancel_flag = threading.Event()

    # Config: write requires confirmation, read is allowed immediately
    config = DendrophisConfig()
    config.permissions.require_confirmation = ["write"]
    config.permissions.allowed_tools = ["write", "read"]

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=tool_executor,
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results=confirmation_results,
        cancel_flag=cancel_flag,
        emit=emit_event,
    )

    # First tool requires confirmation (write), second tool is auto-allowed (read)
    tool_calls = [
        MockToolCall(
            id="call_write_001",
            name="write",
            arguments='{"file_path": "test.txt", "content": "hello"}',
            index=0,
        ),
        MockToolCall(
            id="call_read_002",
            name="read",
            arguments='{"file_path": "test.txt"}',
            index=1,
        ),
    ]

    execute_task = asyncio.create_task(session_tool_executor.execute(tool_calls))

    # Wait for the confirmation request for write tool
    while not events_list:
        await asyncio.sleep(0.01)

    assert isinstance(events_list[0], ToolConfirmationRequestEvent)
    request_identifier = events_list[0].request_id

    # Approve write tool call
    session_tool_executor.respond_to_confirmation(request_identifier, True)

    results = await execute_task
    assert len(results) == 2

    # Results MUST be in original tool_calls order: write (index 0) first, read (index 1) second
    assert results[0].tool_call_id == "call_write_001"
    assert results[0].name == "write"
    assert results[1].tool_call_id == "call_read_002"
    assert results[1].name == "read"


@pytest.mark.anyio
async def test_parallel_execution_runs_concurrently() -> None:
    """With parallel_tools enabled, independent tools in a batch run concurrently."""
    tool_registry = MockToolRegistry({"read": MockTool("read"), "write": MockTool("write")})
    events_list: list[Any] = []

    in_flight = 0
    max_in_flight = 0

    class SlowToolExecutor:
        async def execute(self, tool_call: Any) -> MockToolResult:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return MockToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                content=f'{{"result": "executed {tool_call.name}"}}',
            )

    config = DendrophisConfig()
    config.permissions.allowed_tools = ["read", "write"]

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=SlowToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results={},
        cancel_flag=threading.Event(),
        emit=lambda event: events_list.append(event),
    )

    tool_calls = [
        MockToolCall(id="call_a", name="read", arguments="{}", index=0),
        MockToolCall(id="call_b", name="write", arguments="{}", index=1),
    ]

    results = await session_tool_executor.execute(tool_calls)
    assert len(results) == 2
    # Order preserved even though execution overlapped
    assert results[0].tool_call_id == "call_a"
    assert results[1].tool_call_id == "call_b"
    # Both tools were in flight at the same time
    assert max_in_flight == 2


@pytest.mark.anyio
async def test_parallel_disabled_runs_sequentially() -> None:
    """With parallel_tools disabled, tools in a batch run one at a time."""
    tool_registry = MockToolRegistry({"read": MockTool("read"), "write": MockTool("write")})

    in_flight = 0
    max_in_flight = 0

    class SlowToolExecutor:
        async def execute(self, tool_call: Any) -> MockToolResult:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            await asyncio.sleep(0.05)
            in_flight -= 1
            return MockToolResult(
                tool_call_id=tool_call.id,
                name=tool_call.name,
                content=f'{{"result": "executed {tool_call.name}"}}',
            )

    config = DendrophisConfig()
    config.permissions.allowed_tools = ["read", "write"]
    config.tools.parallel_tools = False

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=SlowToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results={},
        cancel_flag=threading.Event(),
        emit=lambda event: None,
    )

    tool_calls = [
        MockToolCall(id="call_a", name="read", arguments="{}", index=0),
        MockToolCall(id="call_b", name="write", arguments="{}", index=1),
    ]

    results = await session_tool_executor.execute(tool_calls)
    assert len(results) == 2
    assert results[0].tool_call_id == "call_a"
    assert results[1].tool_call_id == "call_b"
    # Never overlapped
    assert max_in_flight == 1


@pytest.mark.anyio
async def test_confirmation_cancel_flag_resolves_wait() -> None:
    """Setting the cancel flag while awaiting confirmation resolves the wait promptly."""
    tool_registry = MockToolRegistry({"write": MockTool("write")})
    events_list: list[Any] = []
    cancel_flag = threading.Event()

    config = DendrophisConfig()
    config.permissions.require_confirmation = ["write"]

    session_tool_executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=MockToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results={},
        cancel_flag=cancel_flag,
        emit=lambda event: events_list.append(event),
    )

    tool_calls = [MockToolCall(id="call_c", name="write", arguments="{}", index=0)]

    execute_task = asyncio.create_task(session_tool_executor.execute(tool_calls))

    while not events_list:
        await asyncio.sleep(0.01)
    assert isinstance(events_list[0], ToolConfirmationRequestEvent)

    # Cancel while the executor is waiting for the user
    cancel_flag.set()
    results = await asyncio.wait_for(execute_task, timeout=5.0)

    assert len(results) == 1
    assert "error" in results[0].content
    cancelled_events = [event for event in events_list if isinstance(event, ToolConfirmationCancelledEvent)]
    assert cancelled_events
    assert cancelled_events[0].reason == "cancelled"


def _make_event_capturing_executor(events: list, allowed_tools: list[str]):
    """Build a SessionToolExecutor that records every emitted event."""
    config = DendrophisConfig()
    config.permissions.allowed_tools = allowed_tools
    return SessionToolExecutor(
        tool_registry=MockToolRegistry(
            {
                "read": MockTool("read"),
                "edit": MockTool("edit", mutates_files=True),
                "write": MockTool("write", mutates_files=True),
            }
        ),
        tool_executor=MockToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results={},
        cancel_flag=threading.Event(),
        emit=events.append,
    )


@pytest.mark.anyio
async def test_finished_event_carries_mutation_metadata() -> None:
    """Finished events carry the tool's raw arguments and mutates_files flag.

    The primer auto-save consumer (PrimerManager) reacts to these fields on
    the bus, so the executor must not drop them.
    """
    events: list[Any] = []
    executor = _make_event_capturing_executor(events, ["read", "edit"])

    await executor.execute([MockToolCall(id="c1", name="edit", arguments='{"file_path": "src/app.py"}')])
    finished_events = [event for event in events if isinstance(event, ToolExecutionFinishedEvent)]
    assert len(finished_events) == 1
    assert finished_events[0].mutates_files is True
    assert finished_events[0].arguments == '{"file_path": "src/app.py"}'
    assert finished_events[0].success is True


@pytest.mark.anyio
async def test_finished_event_marks_read_only_tools_non_mutating() -> None:
    """Non-mutating tools emit mutates_files=False."""
    events: list[Any] = []
    executor = _make_event_capturing_executor(events, ["read"])

    await executor.execute([MockToolCall(id="c1", name="read", arguments='{"file_path": "a.py"}')])

    finished_events = [event for event in events if isinstance(event, ToolExecutionFinishedEvent)]
    assert len(finished_events) == 1
    assert finished_events[0].mutates_files is False


@pytest.mark.anyio
async def test_tool_declared_confirmation_triggers_dialog() -> None:
    """A self-declaring requires_confirmation tool prompts when the config lists are empty
    (unlisted tools default to confirm)."""
    tool_registry = MockToolRegistry({"delete_memory": MockTool("delete_memory", requires_confirmation=True)})
    events_list: list[Any] = []
    pending_confirmations: dict[str, bool] = {}
    confirmation_results: dict[str, bool] = {}

    config = DendrophisConfig()  # require_confirmation defaults to empty
    executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=MockToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results=confirmation_results,
        cancel_flag=threading.Event(),
        emit=events_list.append,
    )

    execute_task = asyncio.create_task(
        executor.execute([MockToolCall(id="c1", name="delete_memory", arguments='{"memory_id": "m1"}')])
    )

    while not events_list:
        await asyncio.sleep(0.01)

    assert isinstance(events_list[0], ToolConfirmationRequestEvent)
    executor.respond_to_confirmation(events_list[0].request_id, True)
    results = await execute_task
    assert "executed delete_memory" in results[0].content


def _make_executor(events_list: list, tool_registry: MockToolRegistry, config: DendrophisConfig) -> SessionToolExecutor:
    return SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=MockToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results={},
        cancel_flag=threading.Event(),
        emit=events_list.append,
    )


def test_policy_tri_state_with_fail_safe_default() -> None:
    """deny > confirm > explicit allow; a tool listed nowhere defaults to CONFIRM."""
    config = DendrophisConfig()
    config.permissions.auto_approve_tools = ["delete_memory"]
    policy = PermissionPolicy.from_config(config)
    assert policy.is_explicitly_allowed("delete_memory") is True
    assert policy.is_explicitly_allowed("read") is False
    assert policy.check_tool("delete_memory") == Decision.ALLOW
    assert policy.check_tool("read") == Decision.CONFIRM  # unlisted -> fail-safe default

    config_allowed = DendrophisConfig()
    config_allowed.permissions.allowed_tools = ["delete_memory"]
    allowed_policy = PermissionPolicy.from_config(config_allowed)
    assert allowed_policy.is_explicitly_allowed("delete_memory") is True
    assert allowed_policy.check_tool("delete_memory") == Decision.ALLOW
    assert allowed_policy.check_tool("read") == Decision.DENY  # strict allowlist

    config_denied = DendrophisConfig()
    config_denied.permissions.denied_tools = ["delete_memory"]
    config_denied.permissions.auto_approve_tools = ["delete_memory"]
    denied_policy = PermissionPolicy.from_config(config_denied)
    assert denied_policy.check_tool("delete_memory") == Decision.DENY

    config_confirm = DendrophisConfig()
    config_confirm.permissions.require_confirmation = ["delete_memory"]
    config_confirm.permissions.auto_approve_tools = ["delete_memory"]
    confirm_policy = PermissionPolicy.from_config(config_confirm)
    assert confirm_policy.check_tool("delete_memory") == Decision.CONFIRM  # confirm beats allow on conflict


@pytest.mark.anyio
async def test_auto_approve_tools_overrides_tool_declared_confirmation() -> None:
    """Config allow (auto_approve_tools) auto-accepts a tool that self-declares requires_confirmation."""
    tool_registry = MockToolRegistry({"delete_memory": MockTool("delete_memory", requires_confirmation=True)})
    events_list: list[Any] = []
    config = DendrophisConfig()
    config.permissions.auto_approve_tools = ["delete_memory"]
    executor = _make_executor(events_list, tool_registry, config)

    results = await executor.execute([MockToolCall(id="c1", name="delete_memory", arguments='{"memory_id": "m1"}')])

    assert "executed delete_memory" in results[0].content
    assert not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list)


@pytest.mark.anyio
async def test_allowed_tools_membership_also_auto_accepts() -> None:
    """Being in the strict allowed_tools list counts as an explicit allow too."""
    tool_registry = MockToolRegistry({"delete_memory": MockTool("delete_memory", requires_confirmation=True)})
    events_list: list[Any] = []
    config = DendrophisConfig()
    config.permissions.allowed_tools = ["delete_memory"]
    executor = _make_executor(events_list, tool_registry, config)

    results = await executor.execute([MockToolCall(id="c1", name="delete_memory", arguments='{"memory_id": "m1"}')])

    assert "executed delete_memory" in results[0].content
    assert not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list)


@pytest.mark.anyio
async def test_denied_tool_beats_auto_approve() -> None:
    """denied_tools has top precedence: the call is blocked, never prompted, never run."""
    tool_registry = MockToolRegistry({"delete_memory": MockTool("delete_memory", requires_confirmation=True)})
    events_list: list[Any] = []
    config = DendrophisConfig()
    config.permissions.auto_approve_tools = ["delete_memory"]
    config.permissions.denied_tools = ["delete_memory"]
    executor = _make_executor(events_list, tool_registry, config)

    results = await executor.execute([MockToolCall(id="c1", name="delete_memory", arguments='{"memory_id": "m1"}')])

    assert "not permitted" in results[0].content
    assert not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list)


@pytest.mark.anyio
async def test_unlisted_tool_defaults_to_confirm() -> None:
    """Fail-safe default: a tool listed in no permission list prompts for confirmation."""
    tool_registry = MockToolRegistry({"read": MockTool("read")})
    events_list: list[Any] = []
    config = DendrophisConfig()  # all permission lists empty
    executor = _make_executor(events_list, tool_registry, config)

    execute_task = asyncio.create_task(executor.execute([MockToolCall(id="c1", name="read", arguments="{}")]))
    while not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list):
        await asyncio.sleep(0.01)
    request = next(event for event in events_list if isinstance(event, ToolConfirmationRequestEvent))
    assert "default to confirm" in request.reason
    executor.respond_to_confirmation(request.request_id, True)
    results = await execute_task
    assert "executed read" in results[0].content


@pytest.mark.anyio
async def test_rejection_blocks_unlisted_tool() -> None:
    """Denying at the prompt (or via denied_tools) means the tool never runs."""
    tool_registry = MockToolRegistry({"read": MockTool("read")})
    events_list: list[Any] = []
    config = DendrophisConfig()
    executor = _make_executor(events_list, tool_registry, config)

    execute_task = asyncio.create_task(executor.execute([MockToolCall(id="c1", name="read", arguments="{}")]))
    while not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list):
        await asyncio.sleep(0.01)
    request = next(event for event in events_list if isinstance(event, ToolConfirmationRequestEvent))
    executor.respond_to_confirmation(request.request_id, False)
    results = await execute_task
    assert "rejected by user" in results[0].content


@pytest.mark.anyio
async def test_internal_non_permission_controlled_tool_auto_allows() -> None:
    """permission_controlled=False tools (e.g. ask_multiple_choice) run without the generic prompt."""
    internal_tool = MockTool("ask_multiple_choice")
    internal_tool.permission_controlled = False  # type: ignore[attr-defined]
    tool_registry = MockToolRegistry({"ask_multiple_choice": internal_tool})
    events_list: list[Any] = []
    config = DendrophisConfig()  # unlisted -> would default to confirm
    executor = _make_executor(events_list, tool_registry, config)

    results = await executor.execute([MockToolCall(id="c1", name="ask_multiple_choice", arguments="{}")])
    assert "executed ask_multiple_choice" in results[0].content
    assert not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list)


@pytest.mark.anyio
async def test_denied_internal_tool_still_blocked() -> None:
    """denied_tools wins even for permission_controlled=False internal tools."""
    internal_tool = MockTool("ask_multiple_choice")
    internal_tool.permission_controlled = False  # type: ignore[attr-defined]
    tool_registry = MockToolRegistry({"ask_multiple_choice": internal_tool})
    events_list: list[Any] = []
    config = DendrophisConfig()
    config.permissions.denied_tools = ["ask_multiple_choice"]
    executor = _make_executor(events_list, tool_registry, config)

    results = await executor.execute([MockToolCall(id="c1", name="ask_multiple_choice", arguments="{}")])
    assert "not permitted" in results[0].content


@pytest.mark.anyio
async def test_require_confirmation_list_prompts_for_tool() -> None:
    """Config confirm (require_confirmation) prompts even for a non-self-declaring tool."""
    tool_registry = MockToolRegistry({"read": MockTool("read")})
    events_list: list[Any] = []
    config = DendrophisConfig()
    config.permissions.require_confirmation = ["read"]
    executor = _make_executor(events_list, tool_registry, config)

    execute_task = asyncio.create_task(executor.execute([MockToolCall(id="c1", name="read", arguments="{}")]))
    while not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list):
        await asyncio.sleep(0.01)
    request = next(event for event in events_list if isinstance(event, ToolConfirmationRequestEvent))
    executor.respond_to_confirmation(request.request_id, True)
    results = await execute_task
    assert "executed read" in results[0].content


@pytest.mark.anyio
async def test_patch_tool_path_extraction_uses_declared_file_path_params() -> None:
    """Path extraction follows the tool's file_path_params, including list-item specs.

    Pure-function coverage for the extraction used by PrimerManager's
    auto-save handler; the save-on-first-mutation behavior itself is covered
    in tests/test_primer_auto_save.py.
    """
    from dendrophis.session.primer import mutation_paths_from_tool_call

    patch_tool = MockTool(
        "patch",
        mutates_files=True,
        file_path_params=("file_path", "edits[].file_path"),
    )
    patch_arguments = json.dumps(
        {
            "file_path": "main.py",
            "edits": [
                {"search": "a", "replace": "b", "file_path": "other.py"},
                {"search": "c", "replace": "d", "file_path": "third.py"},
            ],
        }
    )

    assert mutation_paths_from_tool_call(patch_tool, patch_arguments) == ["main.py", "other.py", "third.py"]
    # Non-mutating tools extract nothing.
    assert mutation_paths_from_tool_call(MockTool("read"), patch_arguments) is None


@pytest.mark.anyio
async def test_cancel_cleans_all_pending_confirmations_and_skips_parallel_approved() -> None:
    """Cancelling during multi-tool confirmation must cancel every pending confirmation
    and must NOT execute auto-approved sibling tools in the parallel batch."""
    executed_tool_ids: list[str] = []

    class TrackingExecutor:
        async def execute(self, tool_call: Any) -> MockToolResult:
            executed_tool_ids.append(tool_call.id)
            return MockToolResult(tool_call_id=tool_call.id, name=tool_call.name, content='{"ok": true}')

    tool_registry = MockToolRegistry(
        {
            "read": MockTool("read"),
            "write": MockTool("write"),
            "edit": MockTool("edit"),
        }
    )
    events_list: list[Any] = []
    pending_confirmations: dict[str, bool] = {}
    cancel_flag = threading.Event()

    config = DendrophisConfig()
    config.tools.parallel_tools = True
    config.permissions.auto_approve_tools = ["read"]
    config.permissions.require_confirmation = ["write", "edit"]

    executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=TrackingExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results={},
        cancel_flag=cancel_flag,
        emit=events_list.append,
    )

    tool_calls = [
        MockToolCall(id="call_read", name="read", arguments="{}", index=0),
        MockToolCall(id="call_write", name="write", arguments="{}", index=1),
        MockToolCall(id="call_edit", name="edit", arguments="{}", index=2),
    ]
    execute_task = asyncio.create_task(executor.execute(tool_calls))

    while len([event for event in events_list if isinstance(event, ToolConfirmationRequestEvent)]) < 1:
        await asyncio.sleep(0.01)

    # Confirmations are emitted sequentially so UI modals never stack: only the
    # first pending tool is prompted while awaiting user action.
    requested_ids = {event.request_id for event in events_list if isinstance(event, ToolConfirmationRequestEvent)}
    assert len(requested_ids) == 1

    cancel_flag.set()
    await asyncio.wait_for(execute_task, timeout=5.0)

    # Second confirmation was never emitted after cancellation.
    all_requested_ids = {event.request_id for event in events_list if isinstance(event, ToolConfirmationRequestEvent)}
    assert all_requested_ids == requested_ids
    cancelled_ids = {event.request_id for event in events_list if isinstance(event, ToolConfirmationCancelledEvent)}
    assert cancelled_ids == requested_ids
    assert pending_confirmations == {}
    assert executor._confirmation_futures == {}
    assert executed_tool_ids == []


@pytest.mark.anyio
async def test_task_cancellation_during_confirmation_stops_watcher_and_cleans_pending() -> None:
    """Task-level asyncio.CancelledError must stop the cancel watcher and clear pending confirmations."""
    tool_registry = MockToolRegistry({"write": MockTool("write")})
    events_list: list[Any] = []
    pending_confirmations: dict[str, bool] = {}
    config = DendrophisConfig()
    config.permissions.require_confirmation = ["write"]

    executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=MockToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations=pending_confirmations,
        confirmation_results={},
        cancel_flag=threading.Event(),
        emit=events_list.append,
    )

    execute_task = asyncio.create_task(executor.execute([MockToolCall(id="call_w", name="write", arguments="{}")]))
    while not any(isinstance(event, ToolConfirmationRequestEvent) for event in events_list):
        await asyncio.sleep(0.01)

    execute_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await execute_task

    assert executor._cancel_watcher_task is None
    assert pending_confirmations == {}
    assert executor._confirmation_futures == {}
    assert any(isinstance(event, ToolConfirmationCancelledEvent) for event in events_list)


@pytest.mark.anyio
async def test_late_confirmation_response_does_not_leak_and_silent_flag_restores() -> None:
    """Late responses for non-pending IDs are ignored, singleton silent flag is restored,
    and BashTool precomputed simulation cache is non-destructive."""
    from dendrophis.tools.builtins.filesystem.bash import BashTool

    self_confirming_tool = MockTool("write", self_confirming=True)
    self_confirming_tool.silent = False
    tool_registry = MockToolRegistry({"write": self_confirming_tool})
    confirmation_results: dict[str, bool] = {}
    config = DendrophisConfig()
    config.permissions.allowed_tools = ["write"]

    executor = SessionToolExecutor(
        tool_registry=tool_registry,
        tool_executor=MockToolExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results=confirmation_results,
        cancel_flag=threading.Event(),
        emit=lambda _event: None,
    )

    executor.respond_to_confirmation("stale_req_after_timeout", True)
    assert "stale_req_after_timeout" not in confirmation_results

    await executor._execute_single_tool(MockToolCall(id="call_s", name="write", arguments="{}"), silent=True)
    assert self_confirming_tool.silent is False

    bash_tool = BashTool()
    bash_tool.set_precomputed_simulation("echo ok", object())
    assert "echo ok" in bash_tool._precomputed_simulations
    await bash_tool.execute(command="echo ok", description="echo")
    assert "echo ok" in bash_tool._precomputed_simulations
