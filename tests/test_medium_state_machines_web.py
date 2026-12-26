"""Ring-2 regression tests for Batch 13 Medium Web Observability state machines (#56-#65)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dendrophis.events.types import (
    ErrorEvent,
    StatsUpdatedEvent,
    StreamingStartedEvent,
    SubagentTaskFinishedEvent,
    SubagentTaskStartedEvent,
    ToolCallStartEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
    ToolResultEvent,
)
from dendrophis.web.bridge import EventBridge
from dendrophis.web.server import WebObservabilityServer, _ServerState

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_web,
]


@pytest.mark.asyncio
async def test_web_server_stop_before_start_and_double_start_guard() -> None:
    """#56: stop() before start() exits immediately; double start_background() returns same task."""
    server = WebObservabilityServer(bridge=MagicMock())
    await server.stop()
    assert server._state == _ServerState.STOPPED

    # Calling start() after stop() returns immediately without binding/serving.
    await server.start()
    assert server._state == _ServerState.STOPPED

    started = asyncio.Event()
    release = asyncio.Event()

    async def _controlled_start() -> None:
        started.set()
        await release.wait()

    server.start = _controlled_start  # type: ignore[method-assign]
    first_task = server.start_background()
    second_task = server.start_background()
    assert second_task is first_task
    await started.wait()

    stop_one = asyncio.create_task(server.stop())
    stop_two = asyncio.create_task(server.stop())
    await asyncio.sleep(0.02)
    assert not stop_one.done()
    assert not stop_two.done()
    release.set()
    await asyncio.gather(stop_one, stop_two)
    assert first_task.done()
    assert server._task is None
    assert server._stopping_task is None
    assert server._state == _ServerState.STOPPED


def test_bridge_parallel_nodes_error_status_and_tps_rollup() -> None:
    """#57 & #65: parallel same-name calls stay executing until all complete; error status is sticky; TPS rolls up."""
    bridge = EventBridge()
    assert not hasattr(bridge, "_active_tool_id")

    # Parallel same-name tool calls keep subagent-read executing until BOTH finish.
    bridge._handle_tool_start(ToolCallStartEvent(index=0, id="call-1", name="read"))
    bridge._handle_tool_start(ToolCallStartEvent(index=1, id="call-2", name="read"))
    bridge._handle_tool_exec_start(
        ToolExecutionStartedEvent(
            tool_name="read",
            description="first",
            arguments='{"file_path":"a.py"}',
            tool_call_index=0,
            tool_call_id="call-1",
        )
    )
    bridge._handle_tool_exec_start(
        ToolExecutionStartedEvent(
            tool_name="read",
            description="second",
            arguments='{"file_path":"b.py"}',
            tool_call_index=1,
            tool_call_id="call-2",
        )
    )
    bridge._handle_tool_exec_finish(
        ToolExecutionFinishedEvent(tool_name="read", success=False, tool_call_id="call-1", duration_seconds=0.2)
    )
    assert bridge._subagents["subagent-read"]["status"] == "executing"

    # A ToolResultEvent with consecutive_failures=0 must NOT erase error status from exec_finish(success=False).
    bridge._handle_tool_result(
        ToolResultEvent(
            tool_call_id="call-1",
            name="read",
            content="err",
            description="first",
            arguments='{"file_path":"a.py"}',
            consecutive_failures=0,
        )
    )
    by_id = {entry["id"]: entry for entry in bridge._tool_executions}
    assert by_id["call-1"]["status"] == "error"
    assert bridge._subagents["subagent-read"]["status"] == "executing"

    bridge._handle_tool_exec_finish(
        ToolExecutionFinishedEvent(tool_name="read", success=True, tool_call_id="call-2", duration_seconds=0.1)
    )
    assert bridge._subagents["subagent-read"]["status"] == "idle"

    # Parallel same-name subagents keep agent-scout executing until both finish.
    bridge._handle_subagent_started(
        SubagentTaskStartedEvent(task_id="task-1", agent_name="scout", payload={"task": "one"})
    )
    bridge._handle_subagent_started(
        SubagentTaskStartedEvent(task_id="task-2", agent_name="scout", payload={"task": "two"})
    )
    bridge._handle_subagent_finished(SubagentTaskFinishedEvent(task_id="task-1", agent_name="scout", success=True))
    assert bridge._subagents["agent-scout"]["status"] == "executing"
    bridge._handle_subagent_finished(SubagentTaskFinishedEvent(task_id="task-2", agent_name="scout", success=True))
    assert bridge._subagents["agent-scout"]["status"] == "idle"

    # Turn error rolls up accumulated TPS samples and marks active nodes/tools as error.
    bridge._handle_stream_start(StreamingStartedEvent(user_message="hello"))
    bridge._handle_stats_updated(
        StatsUpdatedEvent(
            prompt_tokens=10,
            completion_tokens=5,
            total_cost_usd=0.0,
            tokens_per_sec=40.0,
            time_to_first_token=0.1,
        )
    )
    bridge._handle_tool_start(ToolCallStartEvent(index=2, id="call-3", name="bash"))
    bridge._handle_error(ErrorEvent(message="boom"))
    assert bridge._session_stats["avg_tokens_per_sec"] == 40.0
    assert bridge._speed_turn_count == 1
    assert bridge._subagents["subagent-bash"]["status"] == "error"
    assert bridge._subagents["dendrophis-core"]["status"] == "idle"
    assert {entry["id"]: entry for entry in bridge._tool_executions}["call-3"]["status"] == "error"

    # Unfinalized prior turn also rolls up TPS on next StreamingStartedEvent.
    bridge._handle_stream_start(StreamingStartedEvent(user_message="second"))
    bridge._handle_stats_updated(
        StatsUpdatedEvent(
            prompt_tokens=10,
            completion_tokens=5,
            total_cost_usd=0.0,
            tokens_per_sec=60.0,
            time_to_first_token=0.1,
        )
    )
    bridge._handle_stream_start(StreamingStartedEvent(user_message="third"))
    assert bridge._session_stats["avg_tokens_per_sec"] == 50.0
    assert bridge._speed_turn_count == 2


@pytest.mark.asyncio
async def test_bridge_calibration_task_guard_and_detach_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    """#58: start_calibration() rejects overlapping runs and detach_event_bus() cancels active task."""
    bridge = EventBridge()
    bridge._config_session = SimpleNamespace(
        config=SimpleNamespace(llm=SimpleNamespace(base_url="http://localhost:9", api_key="k")),
        config_loader=SimpleNamespace(_raw={"llm": {}}),
    )

    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _slow_calibration(model_id: str, base_url: str, api_key: str) -> None:
        del model_id, base_url, api_key
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(bridge, "_run_calibration", _slow_calibration)
    assert bridge.start_calibration({"model_id": "test-model"}) is None
    assert bridge._calibration_task is not None
    await started.wait()

    overlap_error = bridge.start_calibration({"model_id": "test-model"})
    assert overlap_error is not None
    assert "progress" in overlap_error.lower()

    bridge.detach_event_bus()
    await asyncio.wait_for(cancelled.wait(), timeout=1.0)
    assert bridge._calibration_task is None


def test_app_js_medium_state_machine_invariants() -> None:
    """#58-#65: verify frontend state guards exist in dendrophis/web/static/app.js."""
    app_js = Path("dendrophis/web/static/app.js").read_text(encoding="utf-8")
    index_html = Path("dendrophis/web/static/index.html").read_text(encoding="utf-8")

    # #58 calibration UI latch
    assert "let settingsCalibrating = false;" in app_js
    assert "syncCalibrationButtonState();" in app_js
    # #59 structured phase + reconnect reset
    assert "sidebarActivityState === 'connecting' || sidebarActivityState === 'disconnected'" in app_js
    assert "payload.phase === 'turn_start'" in app_js
    assert "payload.phase === 'turn_complete'" in app_js
    # #60 smooth scroll latch
    assert "let chatProgrammaticScrollUntil = 0;" in app_js
    # #61 persisted panel sanitization
    assert "function sanitizePanelLayout()" in app_js
    assert "visibleCount === 0" in app_js
    # #62 WS/REST clear parity & favorite toggle guard
    assert "socket.send(JSON.stringify({ type: 'command', text: '/clear' }));" in app_js
    assert "let favoriteToggleInFlight = false;" in app_js
    # #63 debounced/abortable file autocomplete
    assert "let fileAutocompleteSeq = 0;" in app_js
    assert "cancelPendingFileAutocomplete();" in app_js
    # #64 inspector close & memory search race/eviction
    assert "function closeInspectorDrawer()" in app_js
    assert "let memorySearchSeq = 0;" in app_js
    assert "memoryFullCache.delete(memoryEntry.id);" in app_js
    assert "memoryNodesMap.delete(memoryEntry.id);" in app_js
    # #65 shadow TPS double-count guard
    assert "let serverProvidesAvgTps = false;" in app_js
    assert "!serverProvidesAvgTps && clientTurnTpsSamples > 0" in app_js
    # cache-bust bumped and brand assets wired
    assert "/static/app.js?v=2.0.23" in index_html
    assert "dendrophis-logo.png" in index_html
    assert "dendrophis-mark.png" in index_html
    assert 'id="app-splash"' in index_html
