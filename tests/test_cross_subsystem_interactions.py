"""Regression tests for cross-subsystem interaction bugs."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import pytest

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig, MCPServerConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import (
    EventBus,
    McpSyncCompletedEvent,
    ReasoningEffortChangedEvent,
    ReasoningEffortChangeRequest,
    TemperatureChangedEvent,
    TemperatureChangeRequest,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
)
from dendrophis.llm.calibration import ModelCapabilities, ModelOverrideStore
from dendrophis.llm.client import LLMClient
from dendrophis.llm.compactor import _pinned_start
from dendrophis.llm.visual_prompt import is_vlm_model
from dendrophis.session.chat import ChatOrchestrator
from dendrophis.session.factory import SessionFactory
from dendrophis.session.persister import SessionPersister
from dendrophis.session.session import SessionStats
from dendrophis.session.subagents import SubagentBootstrapper
from dendrophis.session.tools import SessionToolExecutor
from dendrophis.subagents.handlers.code_reviewer import CodeReviewerHandler
from dendrophis.subagents.handlers.code_writer import CodeWriterHandler
from dendrophis.tools.builtins.interaction import AskMultipleChoiceTool
from dendrophis.tools.builtins.python_exec import PythonExecTool
from dendrophis.tools.executor import ToolResult
from dendrophis.tools.interactive.base import InteractiveBaseTool
from dendrophis.tools.mcp import MCPManager
from dendrophis.tools.registry import ToolRegistry
from dendrophis.ui.screens.settings.widgets import Slider

pytestmark = [
        pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_session,
    pytest.mark.subsystem_subagents,
    pytest.mark.subsystem_tools,
    pytest.mark.subsystem_ui,
]


@pytest.mark.tier1
def test_config_loader_save_suppresses_spurious_external_reload(tmp_path: Path) -> None:
    """Internal ConfigLoader.save() must not trigger external reload on check_config_changes()."""
    config_file = tmp_path / "dendrophis.yaml"
    config_file.write_text("llm:\n  model: openai/gpt-4o\n  api_key: test-key\n", encoding="utf-8")
    loader = ConfigLoader.load(str(config_file)).loader
    event_bus = EventBus()
    session = SessionFactory.create_session(config_loader=loader, event_bus=event_bus)

    reloaded_flags: list[bool] = []
    original_apply = session._apply_loaded_config

    def spy_apply(*, external: bool = True) -> None:
        reloaded_flags.append(external)
        original_apply(external=external)

    session._apply_loaded_config = spy_apply  # type: ignore[method-assign]

    loader.save()
    assert loader.last_saved_mtime_ns is not None
    assert session.check_config_changes() is False
    assert reloaded_flags == []


@pytest.mark.tier1
def test_slider_accepts_non_detent_calibrated_context_limits() -> None:
    """Slider must render and step cleanly when given a non-detent calibrated context_limit."""
    slider = Slider(value=32768, min_value=8192, max_value=131072)
    slider.set_bounds_and_value(196608, max_value=200000)

    rendered = slider.render()
    assert rendered is not None
    assert slider.value == 196608

    slider.key_right()
    assert slider.value == 200000
    slider.key_left()
    assert slider.value == 196608


@pytest.mark.tier1
def test_is_vlm_model_prefers_calibration_override_over_keywords(tmp_path: Path) -> None:
    """Explicit calibrated supports_vlm=False must override keyword heuristics like 'vision'."""
    override_store = ModelOverrideStore(path=tmp_path / "overrides.yaml")
    override_store.set(ModelCapabilities(model_id="custom/super-vision-model", supports_vlm=False))
    override_store.save()

    with patch("dendrophis.llm.visual_prompt.ModelOverrideStore", return_value=override_store):
        assert is_vlm_model("custom/super-vision-model") is False


@pytest.mark.tier1
def test_current_model_supports_tools_respects_native_mode_and_calibration(tmp_path: Path) -> None:
    """Explicit tool_mode='native' or calibrated supports_tools=True must enable tools on unknown models."""
    override_store = ModelOverrideStore(path=tmp_path / "overrides.yaml")
    override_store.set(ModelCapabilities(model_id="custom/unlisted-coder", supports_tools=True, tool_mode="native"))
    override_store.save()

    config = DendrophisConfig()
    config.llm.model = "custom/unlisted-coder"
    config.llm.base_url = "https://api.example.com/v1"
    config.llm.tool_mode = "native"
    context = ContextManager(config=config)
    stats = SessionStats()

    orchestrator = ChatOrchestrator(
        context=context,
        llm=MagicMock(),
        stats=stats,
        config=config,
        event_bus=EventBus(),
        understanding_detector=MagicMock(),
        tool_registry=ToolRegistry(),
        tool_executor_session=MagicMock(),
        skill_manager=MagicMock(),
        compactor=MagicMock(),
    )
    empty_store = ModelOverrideStore(path=tmp_path / "empty_overrides.yaml")
    with patch("dendrophis.llm.calibration.ModelOverrideStore", return_value=empty_store):
        assert orchestrator.current_model_supports_tools() is True

    config.llm.tool_mode = "auto"
    with patch("dendrophis.llm.calibration.ModelOverrideStore", return_value=override_store):
        assert orchestrator.current_model_supports_tools() is True


@pytest.mark.tier1
def test_compactor_does_not_pin_prior_summary_and_strips_timestamped_skill_msg() -> None:
    """Second compaction must not pin a prior [Context summary] and skill refresh must strip timestamps."""
    messages_after_first_compaction = [
        {"role": "system", "content": "You are Dendrophis."},
        {"role": "assistant", "content": "[Context summary — earlier conversation compacted]\n\nSummary one."},
        {"role": "user", "content": "Follow-up question"},
        {"role": "assistant", "content": "Follow-up answer"},
    ]
    assert _pinned_start(messages_after_first_compaction) == 1

    timestamped_skill_message = {
        "role": "user",
        "content": "[2026-12-20 12:34:56] [System: Skill 'refactor' activated]\nBody",
    }
    reanchored_skill_message = {
        "role": "system",
        "content": "[System: Active Skills Instructions]\nBody",
    }
    assert ChatOrchestrator._is_stale_skill_activation(timestamped_skill_message, {"refactor"}) is True
    assert ChatOrchestrator._is_stale_skill_activation(reanchored_skill_message, {"refactor"}) is True


@pytest.mark.tier1
def test_session_persister_load_resets_transient_stats(tmp_path: Path) -> None:
    """Loading a session must reset transient stats fields before restoring saved totals."""
    stats = SessionStats()
    stats.tokens_per_sec = 88.5
    stats.time_to_first_token = 1.4
    stats.total_cost_usd = 9.99

    persister_config = DendrophisConfig()
    context = ContextManager(config=persister_config)
    context.append_user("hello")
    context.append_assistant("world")
    persister = SessionPersister(
        context=context,
        stats=stats,
        config=persister_config,
    )
    persister.DEFAULT_SESSIONS_DIR = tmp_path
    saved_path = persister.save("session-one", session_file=tmp_path / "session-one.json.xz")
    assert saved_path is not None

    stats.tokens_per_sec = 42.0
    stats.time_to_first_token = 2.5
    loaded = persister.load(saved_path)
    assert loaded is not None
    assert stats.tokens_per_sec == 0.0
    assert stats.time_to_first_token == 0.0


@pytest.mark.tier1
def test_session_load_resets_understanding_skills_and_memory_verdict_state(tmp_path: Path) -> None:
    """Session.load_session() must clear active skills, understanding state, and surfaced memory tracking."""
    config_file = tmp_path / "dendrophis.yaml"
    config_file.write_text("llm:\n  model: openai/gpt-4o\n  api_key: test-key\n", encoding="utf-8")
    loader = ConfigLoader.load(str(config_file)).loader
    event_bus = EventBus()
    session = SessionFactory.create_session(config_loader=loader, event_bus=event_bus)
    session._persister.DEFAULT_SESSIONS_DIR = tmp_path

    session.context.append_user("initial prompt")
    session.context.append_assistant("initial reply")
    saved_path = session.save_session()
    assert saved_path is not None

    session._chat.surfaced_memories.append(("mem-1", "summary"))
    session._chat._verdict_cursor = 5
    session._understanding_detector.record_user_message("Read files", 1)
    if session.skill_manager is not None:
        session.skill_manager.active_skills["dummy-skill"] = []

    loaded = session.load_session(saved_path)
    assert loaded is not None
    assert session._chat.surfaced_memories == []
    assert session._chat._verdict_cursor == 0
    assert session._understanding_detector.is_established() is False
    assert session._understanding_detector.get_understanding_checkpoint_turn() == -1
    if session.skill_manager is not None:
        assert session.skill_manager.active_skills == {}


@pytest.mark.anyio
async def test_session_tool_executor_emits_confirmations_sequentially_and_cancels_inflight() -> None:
    """Confirmations must emit one at a time, and cancel_flag must abort an in-flight tool promptly."""

    class DummyTool:
        self_confirming = False
        permission_controlled = True
        silent = False
        parameters: ClassVar[dict[str, Any]] = {"type": "object", "properties": {}}

        def execution_timeout(self, arguments: dict[str, Any]) -> float | None:
            return 30.0

    class DummyCall:
        def __init__(self, call_id: str, name: str, index: int) -> None:
            self.id = call_id
            self.name = name
            self.arguments = "{}"
            self.index = index

    tool_started = asyncio.Event()
    tool_cancelled = asyncio.Event()

    class SlowExecutor:
        async def execute(self, tool_call: Any) -> ToolResult:
            tool_started.set()
            try:
                await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                tool_cancelled.set()
                raise
            return ToolResult(tool_call_id=tool_call.id, name=tool_call.name, content='{"ok": true}')

    registry = MagicMock()
    registry.get.return_value = DummyTool()

    config = DendrophisConfig()
    config.permissions.require_confirmation = ["write", "edit"]
    events: list[Any] = []
    cancel_flag = threading.Event()
    executor = SessionToolExecutor(
        tool_registry=registry,
        tool_executor=SlowExecutor(),
        event_bus=None,
        config=config,
        pending_confirmations={},
        confirmation_results={},
        cancel_flag=cancel_flag,
        emit=events.append,
    )

    calls = [DummyCall("call_1", "write", 0), DummyCall("call_2", "edit", 1)]
    run_task = asyncio.create_task(executor.execute(calls))

    while len([ev for ev in events if isinstance(ev, ToolConfirmationRequestEvent)]) < 1:
        await asyncio.sleep(0.01)

    # Strictly one confirmation request emitted while waiting for the first response.
    first_requests = [ev for ev in events if isinstance(ev, ToolConfirmationRequestEvent)]
    assert len(first_requests) == 1
    assert first_requests[0].tool_name == "write"

    # Approve the first, verify the second is emitted next.
    executor.respond_to_confirmation(first_requests[0].request_id, True)
    while len([ev for ev in events if isinstance(ev, ToolConfirmationRequestEvent)]) < 2:
        await asyncio.sleep(0.01)

    second_requests = [ev for ev in events if isinstance(ev, ToolConfirmationRequestEvent)]
    assert len(second_requests) == 2
    assert second_requests[1].tool_name == "edit"

    # Approve the second so SlowExecutor starts, then trigger cancel_flag.
    executor.respond_to_confirmation(second_requests[1].request_id, True)
    await asyncio.wait_for(tool_started.wait(), timeout=2.0)

    cancel_flag.set()
    results = await asyncio.wait_for(run_task, timeout=2.0)
    assert tool_cancelled.is_set()
    assert any("cancelled" in item.content.lower() for item in results)


@pytest.mark.anyio
async def test_interactive_tools_emit_cancelled_event_on_task_cancel() -> None:
    """Cancelling InteractiveBaseTool or AskMultipleChoiceTool must publish ToolConfirmationCancelledEvent."""
    event_bus = EventBus()
    cancelled_events: list[ToolConfirmationCancelledEvent] = []
    event_bus.subscribe(ToolConfirmationCancelledEvent, cancelled_events.append)

    mc_tool = AskMultipleChoiceTool(event_bus=event_bus)
    mc_task = asyncio.create_task(mc_tool.execute(question="Pick one", options=["A", "B"]))
    await asyncio.sleep(0.02)
    mc_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await mc_task
    assert len(cancelled_events) == 1
    assert cancelled_events[0].reason == "cancelled"

    base_tool = MagicMock()
    base_tool.name = "dummy_interactive"
    base_tool.description = "desc"
    base_tool.parameters = {"type": "object", "properties": {}}

    class DummyInteractiveTool(InteractiveBaseTool):
        async def execute(self, **kwargs: Any) -> dict[str, Any]:
            return {}

    interactive = DummyInteractiveTool(
        event_bus=event_bus,
        base_tool=base_tool,
        approval_event_type=ToolConfirmationCancelledEvent,
        preview_type="diff",
    )
    wait_task = asyncio.create_task(interactive._wait_for_approval("req-interactive", MagicMock()))
    await asyncio.sleep(0.02)
    wait_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wait_task
    assert any(ev.request_id == "req-interactive" and ev.reason == "cancelled" for ev in cancelled_events)


@pytest.mark.anyio
async def test_mcp_sync_servers_cancels_inflight_connect_and_publishes_completion() -> None:
    """MCPManager.sync_servers() cancels in-flight connects for disabled servers and emits McpSyncCompletedEvent."""
    config = DendrophisConfig()
    config.mcp_servers = {
        "slow_server": MCPServerConfig(command="fake-cmd", args=[], enabled=True),
    }
    event_bus = EventBus()
    sync_events: list[McpSyncCompletedEvent] = []
    event_bus.subscribe(McpSyncCompletedEvent, sync_events.append)

    connect_started = asyncio.Event()
    connect_cancelled = asyncio.Event()

    async def slow_connect(**_kwargs: Any) -> Any:
        connect_started.set()
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            connect_cancelled.set()
            raise

    manager = MCPManager(config=config, tool_registry=ToolRegistry(), event_bus=event_bus)
    with patch("dendrophis.tools.mcp.connect_server", side_effect=slow_connect):
        await manager.initialize_servers()
        await asyncio.wait_for(connect_started.wait(), timeout=2.0)

        config.mcp_servers["slow_server"].enabled = False
        await manager.sync_servers()

        assert connect_cancelled.is_set()
        assert len(sync_events) >= 1
        assert sync_events[-1].success is True
        assert sync_events[-1].connected_servers == []
    await manager.aclose()


@pytest.mark.tier1
def test_subagent_bootstrapper_update_runtime_refreshes_reviewer_and_dedicated_clients() -> None:
    """update_runtime() must update CodeReviewerHandler.llm and clear cached _dedicated_llm_client."""
    old_config = DendrophisConfig()
    old_config.llm.model = "old/model"
    old_config.llm.code_writer_model = "old/writer"
    old_config.llm.code_reviewer_model = "old/reviewer"

    old_client = MagicMock(spec=LLMClient)
    new_client = MagicMock(spec=LLMClient)

    reviewer = CodeReviewerHandler(llm_client=old_client, config=old_config)
    writer = CodeWriterHandler(llm_client=old_client, config=old_config)

    # Simulate already-instantiated dedicated clients
    writer._dedicated_llm_client = MagicMock(spec=LLMClient)
    reviewer._dedicated_llm_client = MagicMock(spec=LLMClient)

    bootstrapper = SubagentBootstrapper(llm_client=old_client, memory_store=None, config=old_config)
    bootstrapper._handlers = [writer, reviewer]

    new_config = DendrophisConfig()
    new_config.llm.model = "new/model"
    new_config.llm.code_writer_model = ""
    new_config.llm.code_reviewer_model = ""

    bootstrapper.update_runtime(llm_client=new_client, config=new_config)

    assert writer._dedicated_llm_client is None
    assert reviewer._dedicated_llm_client is None
    assert reviewer.llm is new_client
    assert writer.llm is new_client


@pytest.mark.anyio
async def test_python_exec_isolates_parent_stdio_and_cancels_cleanly() -> None:
    """PythonExecTool must not mutate parent sys.stdout/sys.stderr and must kill child on cancellation."""
    tool = PythonExecTool()
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    result = await tool.execute(code="import sys; print('isolated'); value = 7 * 6", description="Verify isolation")
    assert result["success"] is True
    assert result["stdout"].strip() == "isolated"
    assert result["local_variables"]["value"] == 42
    assert sys.stdout is original_stdout
    assert sys.stderr is original_stderr

    hanging_task = asyncio.create_task(
        tool.execute(code="import time\ntime.sleep(30)", description="Test cancellation")
    )
    await asyncio.sleep(0.15)
    hanging_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(hanging_task, timeout=3.0)


def _wait_for_dispatched(condition: Callable[[], bool], timeout: float = 5.0) -> None:
    """Block until the event bus has delivered the state described by *condition*.

    A bare EventBus has no event loop attached, so publish() dispatches handlers
    on its fallback thread pool; assertions made immediately after a publish race
    the worker thread. Waiting on the real condition (rather than a fixed sleep)
    keeps the test deterministic and fails loudly instead of hanging.
    """
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            raise AssertionError(f"event bus dispatch did not settle within {timeout}s")
        time.sleep(0.001)


@pytest.mark.tier1
def test_per_model_llm_settings_preserved_across_model_switches_and_reloads(tmp_path: Path) -> None:
    """Switching models snapshots outgoing LLM settings and restores the incoming model's saved profile."""
    config_file = tmp_path / "dendrophis.yaml"
    config_file.write_text(
        "llm:\n"
        "  model: model-alpha\n"
        "  api_key: test-key\n"
        "  top_k: 20\n"
        "  top_p: 0.9\n"
        "  temperature: 0.25\n"
        "  thinking_start_mode: thinking\n"
        "  tool_mode: xml\n"
        "  context_limit: 262144\n",
        encoding="utf-8",
    )
    loader = ConfigLoader.load(str(config_file)).loader
    event_bus = EventBus()
    temp_events: list[TemperatureChangedEvent] = []
    reasoning_events: list[ReasoningEffortChangedEvent] = []
    event_bus.subscribe(TemperatureChangedEvent, temp_events.append)
    event_bus.subscribe(ReasoningEffortChangedEvent, reasoning_events.append)

    session = SessionFactory.create_session(config_loader=loader, event_bus=event_bus)
    assert session.config.llm.top_k == 20
    assert session.config.llm.temperature == 0.25

    # Switch to model-beta (first visit) and configure model-beta's own preferred settings.
    session.switch_model("model-beta")
    session.config_loader.set_llm_value("top_k", 64)
    session.config_loader.set_llm_value("top_p", 0.95)
    session.config_loader.set_llm_value("thinking_start_mode", "text")
    session.config_loader.set_llm_value("tool_mode", "native")
    session.config_loader.set_llm_value("context_limit", 65536)
    session.apply_loaded_config(external=False)
    event_bus.publish(TemperatureChangeRequest(temperature=0.7))
    event_bus.publish(ReasoningEffortChangeRequest(reasoning_effort="high"))
    _wait_for_dispatched(
        lambda: session.config.llm.temperature == 0.7 and session.config.llm.reasoning_effort == "high"
    )

    assert session.config.llm.top_k == 64
    assert session.config.llm.temperature == 0.7
    assert session.config.llm.reasoning_effort == "high"
    assert session.config.llm.thinking_start_mode == "text"
    assert session.config.llm.tool_mode == "native"

    # Switch back to model-alpha -> model-alpha's top_k=20, temp=0.25, etc. are restored!
    session.switch_model("model-alpha")
    _wait_for_dispatched(
        lambda: (
            any(ev.temperature == 0.25 for ev in temp_events)
            and any(ev.reasoning_effort is None for ev in reasoning_events)
        )
    )
    assert session.config.llm.model == "model-alpha"
    assert session.config.llm.top_k == 20
    assert session.config.llm.top_p == 0.9
    assert session.config.llm.temperature == 0.25
    assert session.config.llm.reasoning_effort is None
    assert session.config.llm.thinking_start_mode == "thinking"
    assert session.config.llm.tool_mode == "xml"
    assert session.config.llm.context_limit == 262144
    assert session.llm._config.top_k == 20
    assert any(ev.temperature == 0.25 for ev in temp_events)
    assert any(ev.reasoning_effort is None for ev in reasoning_events)

    # Reload from disk and switch to model-beta -> model-beta's top_k=64, temp=0.7 persisted in YAML!
    reloaded_loader = ConfigLoader.load(str(config_file)).loader
    reloaded_session = SessionFactory.create_session(config_loader=reloaded_loader, event_bus=EventBus())
    reloaded_session.switch_model("model-beta")
    assert reloaded_session.config.llm.top_k == 64
    assert reloaded_session.config.llm.top_p == 0.95
    assert reloaded_session.config.llm.temperature == 0.7
    assert reloaded_session.config.llm.reasoning_effort == "high"
    assert reloaded_session.config.llm.thinking_start_mode == "text"
    assert reloaded_session.config.llm.tool_mode == "native"
    assert reloaded_session.config.llm.context_limit == 65536


@pytest.mark.tier1
def test_switch_model_uses_calibration_fallback_when_unseen(tmp_path: Path) -> None:
    """Switching to a calibrated model without a saved profile applies its calibrated settings."""
    config_file = tmp_path / "dendrophis.yaml"
    config_file.write_text(
        "llm:\n  model: model-alpha\n  api_key: test-key\n  top_k: 20\n  thinking_start_mode: text\n",
        encoding="utf-8",
    )
    override_store = ModelOverrideStore(path=tmp_path / "overrides.yaml")
    override_store.set(
        ModelCapabilities(
            model_id="model-gamma",
            context_window=196608,
            supports_tools=True,
            tool_mode="native",
            thinking_start_mode="thinking",
            preserve_reasoning="current",
        )
    )
    override_store.save()

    loader = ConfigLoader.load(str(config_file)).loader
    session = SessionFactory.create_session(config_loader=loader, event_bus=EventBus())

    with patch("dendrophis.llm.calibration.ModelOverrideStore", return_value=override_store):
        session.switch_model("model-gamma")

    assert session.config.llm.model == "model-gamma"
    assert session.config.llm.thinking_start_mode == "thinking"
    assert session.config.llm.tool_mode == "native"
    assert session.config.llm.preserve_reasoning == "current"
    assert session.config.llm.context_limit == 196608
    # Outgoing model-alpha's settings were preserved before switching away.
    assert session.config.llm.model_settings["model-alpha"]["top_k"] == 20
    assert session.config.llm.model_settings["model-alpha"]["thinking_start_mode"] == "text"
