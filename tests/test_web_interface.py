"""Tests for the Dendrophis Web Observability interface."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from dendrophis.cli import build_parser
from dendrophis.events.bus import EventBus
from dendrophis.events.types import (
    MemorySavedEvent,
    ReasoningDeltaEvent,
    StreamingStartedEvent,
    ToolCallStartEvent,
    ToolResultEvent,
    TrackFileRequest,
)
from dendrophis.web.bridge import EventBridge
from dendrophis.web.server import create_app

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_cli,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_web,
]


def test_cli_web_parser_flags() -> None:
    """Test that --web and --web-port flags are properly parsed by CLI parser."""
    parser = build_parser()
    args = parser.parse_args(["--web", "--web-port", "9320"])
    assert args.web is True
    assert args.web_port == 9320


def test_cli_web_default_port() -> None:
    """Test that default web port is 9320."""
    parser = build_parser()
    args = parser.parse_args(["--web"])
    assert args.web is True
    assert args.web_port == 9320


@pytest.mark.asyncio
async def test_event_bridge_broadcasting() -> None:
    """Test that EventBridge transforms EventBus events into JSON payloads."""
    bus = EventBus(max_workers=2)
    loop = asyncio.get_running_loop()
    bus.set_event_loop(loop)

    bridge = EventBridge(history_size=50)
    bridge.attach_event_bus(bus)

    # Mock WebSocket client
    mock_ws = AsyncMock()
    initial = bridge.register_client(mock_ws)

    # Initial history snapshot should have SUBAGENT_STATE and FILESYSTEM_CHANGE
    assert len(initial) >= 2
    assert initial[0]["type"] == "SUBAGENT_STATE"
    assert initial[1]["type"] == "FILESYSTEM_CHANGE"

    # Emit streaming start event
    bus.publish(StreamingStartedEvent(user_message="Hello Dendrophis"))
    await asyncio.sleep(0.05)

    # Emit reasoning delta
    bus.publish(ReasoningDeltaEvent(delta="Analyzing problem structure..."))
    await asyncio.sleep(0.05)

    # Emit tool call event
    bus.publish(ToolCallStartEvent(index=0, id="call_12345", name="view_file"))
    await asyncio.sleep(0.05)

    # Emit memory saved event
    bus.publish(
        MemorySavedEvent(
            memory_id="mem_01",
            content="User prefers Python 3.11",
            tags=["preference"],
            source="session",
        )
    )
    await asyncio.sleep(0.05)

    # Emit track file request
    bus.publish(TrackFileRequest(path="dendrophis/cli.py"))
    await asyncio.sleep(0.05)

    # Verify history in bridge recorded events
    types = [item["type"] for item in bridge._history]
    assert "THOUGHT_LOG" in types
    assert "SUBAGENT_STATE" in types
    assert "MEMORY_RETRIEVAL" in types
    assert "FILESYSTEM_CHANGE" in types


def test_fastapi_app_creation() -> None:
    """Test FastAPI application creation and endpoint routes."""
    bridge = EventBridge()
    app = create_app(bridge)
    assert app is not None
    assert app.title == "Dendrophis Web Observability Interface"


def test_is_allowed_origin() -> None:
    """Test origin validation for CSWSH protection."""
    from dendrophis.web.server import _is_allowed_origin

    # Allowed: loopback origins
    assert _is_allowed_origin(None) is True
    assert _is_allowed_origin("http://localhost:9320") is True
    assert _is_allowed_origin("http://127.0.0.1:9320") is True
    assert _is_allowed_origin("http://[::1]:9320") is True

    # Forbidden: foreign origins
    assert _is_allowed_origin("https://evil.example.com") is False
    assert _is_allowed_origin("http://attacker.local") is False

    # Allowed: explicit allowlist
    assert (
        _is_allowed_origin(
            "https://trusted.internal",
            allowed_origins={"https://trusted.internal"},
        )
        is True
    )


def test_ensure_secure_dir_and_file(tmp_path: Path) -> None:
    """Test directory (0700) and file (0600) permission hardening."""
    import stat

    from dendrophis.utils import ensure_secure_dir, ensure_secure_file

    secure_directory = tmp_path / "nested_directory"
    ensure_secure_dir(secure_directory)
    assert secure_directory.is_dir()
    directory_mode = stat.S_IMODE(secure_directory.stat().st_mode)
    assert directory_mode == 0o700

    secure_file = secure_directory / "sensitive.txt"
    secure_file.write_text("classified")
    ensure_secure_file(secure_file)
    assert secure_file.is_file()
    file_mode = stat.S_IMODE(secure_file.stat().st_mode)
    assert file_mode == 0o600


@pytest.mark.asyncio
async def test_event_bridge_coalescing_subagents_stats_and_diffs() -> None:
    """Test stream coalescing, subagent tracking, file diff extraction, and session stats."""
    from dendrophis.events.types import (
        CompactionCompletedEvent,
        ContextUpdatedEvent,
        MessageSentEvent,
        ModelSwitchedEvent,
        StatsUpdatedEvent,
        SubagentProgressEvent,
        SubagentTaskFinishedEvent,
        SubagentTaskStartedEvent,
        TextDeltaEvent,
        ToolExecutionFinishedEvent,
        ToolExecutionStartedEvent,
        ToolResultEvent,
    )

    bus = EventBus(max_workers=2)
    loop = asyncio.get_running_loop()
    bus.set_event_loop(loop)

    bridge = EventBridge(history_size=50, initial_model="nvidia/Qwen3.8-27B-NVFP4", context_limit=131072)
    bridge.attach_event_bus(bus)

    # 1. Multi-chunk reasoning and text deltas should coalesce under a single stream_id
    bus.publish(ReasoningDeltaEvent(delta="First part "))
    bus.publish(ReasoningDeltaEvent(delta="second part."))
    bus.publish(TextDeltaEvent(delta="Hello "))
    bus.publish(TextDeltaEvent(delta="world!"))
    await asyncio.sleep(0.05)

    thought_entries = [
        item for item in bridge._history if item["type"] == "THOUGHT_LOG" and item["payload"].get("level") == "thought"
    ]
    assert len(thought_entries) == 1
    assert thought_entries[0]["payload"]["text"] == "First part second part."

    assistant_entries = [
        item
        for item in bridge._history
        if item["type"] == "THOUGHT_LOG" and item["payload"].get("level") == "assistant"
    ]
    assert len(assistant_entries) == 1
    assert assistant_entries[0]["payload"]["text"] == "Hello world!"

    # 2. Dendrophis file tool tracking + diff extraction
    bus.publish(ToolCallStartEvent(index=0, id="call_edit_1", name="edit"))
    bus.publish(
        ToolExecutionStartedEvent(
            tool_name="edit",
            description="Update config",
            arguments='{"file_path": "dendrophis/cli.py"}',
            tool_call_index=0,
        )
    )
    bus.publish(
        ToolExecutionFinishedEvent(
            tool_name="edit",
            success=True,
            tool_call_id="call_edit_1",
            duration_seconds=0.125,
        )
    )
    bus.publish(
        ToolResultEvent(
            tool_call_id="call_edit_1",
            name="edit",
            content='{"success": true, "diff": "--- a/dendrophis/cli.py\\n+++ b/dendrophis/cli.py\\n+new_line"}',
            description="Update config",
            arguments='{"file_path": "dendrophis/cli.py"}',
            consecutive_failures=0,
        )
    )
    await asyncio.sleep(0.05)

    assert bridge._tracked_files.get("dendrophis/cli.py") == "modified"
    assert "+new_line" in bridge._file_details["dendrophis/cli.py"]["diff"]
    assert any(exec_item["id"] == "call_edit_1" for exec_item in bridge._tool_executions)

    # 3. Real subagent lifecycle
    bus.publish(
        SubagentTaskStartedEvent(
            task_id="sub_01",
            agent_name="researcher",
            payload={"question": "Find all event handlers"},
        )
    )
    bus.publish(
        SubagentProgressEvent(
            task_id="sub_01",
            agent_name="researcher",
            log_line="Scanning dendrophis/ui/screens",
        )
    )
    bus.publish(
        SubagentTaskFinishedEvent(
            task_id="sub_01",
            agent_name="researcher",
            success=True,
            result={"matches": 12},
        )
    )
    await asyncio.sleep(0.05)

    assert "agent-researcher" in bridge._subagents
    assert bridge._subagents["agent-researcher"]["kind"] == "subagent"
    assert bridge._subagents["agent-researcher"]["status"] == "idle"

    # 4. Session stats, message sent, model switch, context & compaction
    bus.publish(MessageSentEvent(message_text="Check observability metrics"))
    bus.publish(ModelSwitchedEvent(model_id="qwen3-coder", context_window=65536))
    bus.publish(
        StatsUpdatedEvent(
            prompt_tokens=10000,
            completion_tokens=500,
            total_cost_usd=0.0125,
            tokens_per_sec=48.5,
            time_to_first_token=0.42,
            cached_tokens=8000,
        )
    )
    bus.publish(ContextUpdatedEvent(token_count=10500, token_pct=0.16, turn_count=3))
    bus.publish(
        CompactionCompletedEvent(
            previous_token_count=55000,
            new_token_count=12000,
            tokens_reclaimed=43000,
            summary="Compacted history summary",
        )
    )
    await asyncio.sleep(0.05)

    assert bridge._session_stats["model"] == "qwen3-coder"
    assert bridge._session_stats["context_limit"] == 65536
    assert bridge._session_stats["cache_hit_pct"] == 80.0
    assert bridge._session_stats["compactions_count"] == 1
    assert bridge._session_stats["tokens_reclaimed"] == 43000


@pytest.mark.asyncio
async def test_live_websocket_and_snapshot_over_uvicorn() -> None:
    """Verify real WebSocket (/ws) and HTTP (/api/snapshot) connections work over uvicorn."""
    import json
    import socket

    import httpx
    import websockets

    from dendrophis.web.server import WebObservabilityServer

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as temp_socket:
        temp_socket.bind(("127.0.0.1", 0))
        free_port = temp_socket.getsockname()[1]

    bus = EventBus(max_workers=2)
    bus.set_event_loop(asyncio.get_running_loop())

    bridge = EventBridge(history_size=20, initial_model="test-live-model", context_limit=65536)
    bridge.attach_event_bus(bus)

    server = WebObservabilityServer(bridge=bridge, host="127.0.0.1", port=free_port)
    server.start_background()

    try:
        # Wait for uvicorn to listen
        for _ in range(40):
            try:
                async with httpx.AsyncClient() as http_client:
                    response = await http_client.get(f"http://127.0.0.1:{free_port}/api/snapshot")
                    if response.status_code == 200:
                        break
            except Exception:
                await asyncio.sleep(0.05)

        async with websockets.connect(f"ws://127.0.0.1:{free_port}/ws") as ws_client:
            first_raw = await asyncio.wait_for(ws_client.recv(), timeout=2.0)
            first_msg = json.loads(first_raw)
            assert first_msg["type"] == "SUBAGENT_STATE"

            # Drain remaining initial snapshot items
            for _ in range(5):
                await asyncio.wait_for(ws_client.recv(), timeout=2.0)

            # Publish a live event on EventBus and verify it arrives over WebSocket
            bus.publish(StreamingStartedEvent(user_message="Live test prompt"))
            live_raw = await asyncio.wait_for(ws_client.recv(), timeout=2.0)
            live_msg = json.loads(live_raw)
            assert live_msg["type"] == "THOUGHT_LOG"
            assert "Live test prompt" in live_msg["payload"]["text"]
    finally:
        await server.stop()
        bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_quit_endpoint_invokes_handler() -> None:
    """POST /api/quit calls the registered on_quit handler; 503 when absent."""
    import socket

    import requests

    from dendrophis.web.server import WebObservabilityServer

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]

    quit_calls: list[int] = []
    bridge = EventBridge(history_size=10)
    server = WebObservabilityServer(bridge=bridge, port=free_port, on_quit=lambda: quit_calls.append(1))
    server.start_background()
    try:
        await asyncio.sleep(0.1)
        response = await asyncio.to_thread(requests.post, f"http://127.0.0.1:{free_port}/api/quit", timeout=5)
        assert response.status_code == 200
        assert response.json() == {"status": "quitting"}
        assert quit_calls == [1]
    finally:
        await server.stop()

    plain_server = WebObservabilityServer(bridge=bridge, port=free_port)
    plain_server.start_background()
    try:
        await asyncio.sleep(0.1)
        plain_response = await asyncio.to_thread(requests.post, f"http://127.0.0.1:{free_port}/api/quit", timeout=5)
        assert plain_response.status_code == 503
    finally:
        await plain_server.stop()


@pytest.mark.asyncio
async def test_settings_endpoint_applies_change() -> None:
    """POST /api/settings routes temperature through TemperatureChangeRequest."""
    import socket

    import requests

    from dendrophis.events.types import TemperatureChangeRequest
    from dendrophis.web.server import WebObservabilityServer

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]

    bus = EventBus(max_workers=2)
    bus.set_event_loop(asyncio.get_running_loop())
    bridge = EventBridge(history_size=20)
    bridge.attach_event_bus(bus)
    bridge.set_settings_provider(lambda: {"temperature": 0.7})
    received: list[TemperatureChangeRequest] = []
    bus.subscribe(TemperatureChangeRequest, lambda event: received.append(event))

    server = WebObservabilityServer(bridge=bridge, port=free_port)
    server.start_background()
    try:
        await asyncio.sleep(0.1)
        response = await asyncio.to_thread(
            requests.post,
            f"http://127.0.0.1:{free_port}/api/settings",
            json={"key": "temperature", "value": "0.7"},
            timeout=5,
        )
        assert response.status_code == 200
        await asyncio.sleep(0.1)
        assert len(received) == 1
        assert received[0].temperature == 0.7

        bad_response = await asyncio.to_thread(
            requests.post,
            f"http://127.0.0.1:{free_port}/api/settings",
            json={"key": "nope", "value": 1},
            timeout=5,
        )
        assert bad_response.status_code == 400
    finally:
        await server.stop()
        bus.shutdown(wait=False)


def test_get_memories_payload_lists_and_searches(tmp_path: Path) -> None:
    """EventBridge.get_memories_payload lists via list_memories and searches via MemorySearcher."""
    from types import SimpleNamespace

    from dendrophis.memory.memory import MemoryStore

    store = MemoryStore(db_path=tmp_path / "memory.db")
    try:
        store.save_memory(content="Alpha deployment uses blue-green cutover", tags=["deploy"])
        store.save_memory(content="Beta parser handles YAML anchors cleanly", tags=["parser"])

        bridge = EventBridge(history_size=10)
        bridge.set_config_session(SimpleNamespace(memory_store=store))

        listed = bridge.get_memories_payload("", limit=50)
        assert listed["available"] is True
        assert len(listed["memories"]) == 2

        searched = bridge.get_memories_payload("YAML anchors", limit=50)
        assert searched["available"] is True
        assert len(searched["memories"]) >= 1
        assert "YAML anchors" in searched["memories"][0]["content"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_tool_exec_start_emits_tool_call_id() -> None:
    """_handle_tool_exec_start includes tool_call_id in its THOUGHT_LOG broadcast."""
    from dendrophis.events.types import ToolExecutionStartedEvent

    bus = EventBus(max_workers=2)
    bus.set_event_loop(asyncio.get_running_loop())

    bridge = EventBridge(history_size=20)
    bridge.attach_event_bus(bus)

    bus.publish(ToolCallStartEvent(index=0, id="call_corr_42", name="search_memory"))
    bus.publish(
        ToolExecutionStartedEvent(
            tool_name="search_memory",
            description="Running search_memory",
            arguments='{"query": "conventions"}',
            tool_call_index=0,
        )
    )
    await asyncio.sleep(0.05)

    exec_logs = [
        item
        for item in bridge._history
        if item["type"] == "THOUGHT_LOG"
        and item["payload"].get("level") == "tool"
        and "Executing" in item["payload"].get("text", "")
    ]
    assert len(exec_logs) == 1
    assert exec_logs[0]["payload"]["tool_call_id"] == "call_corr_42"
    bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_event_bridge_speed_tps_history_and_average() -> None:
    """EventBridge mirrors TUI SpeedPanel: 30-sample TPS history, turn-weighted avg, and reset."""
    from dendrophis.events.types import SessionResetEvent, StatsUpdatedEvent, StreamingFinishedEvent

    bus = EventBus(max_workers=2)
    bus.set_event_loop(asyncio.get_running_loop())

    bridge = EventBridge(history_size=100)
    bridge.attach_event_bus(bus)

    # Turn 1: 35 samples -> capped to last 30 (6.0..35.0), turn mean = 18.0
    bus.publish(StreamingStartedEvent(user_message="turn one"))
    for sample_index in range(1, 36):
        bus.publish(
            StatsUpdatedEvent(
                prompt_tokens=100,
                completion_tokens=sample_index,
                total_cost_usd=0.001,
                tokens_per_sec=float(sample_index),
                time_to_first_token=0.4,
                cached_tokens=0,
            )
        )
    bus.publish(StreamingFinishedEvent())
    await asyncio.sleep(0.08)

    snapshot_after_turn1 = bridge._stats_snapshot()
    assert len(snapshot_after_turn1["tps_history"]) == 30
    assert snapshot_after_turn1["tps_history"][0] == 6.0
    assert snapshot_after_turn1["tps_history"][-1] == 35.0
    assert snapshot_after_turn1["avg_tokens_per_sec"] == 18.0

    # Turn 2 start clears sparkline history but preserves session avg_tokens_per_sec
    bus.publish(StreamingStartedEvent(user_message="turn two"))
    await asyncio.sleep(0.05)
    snapshot_turn2_start = bridge._stats_snapshot()
    assert snapshot_turn2_start["tps_history"] == []
    assert snapshot_turn2_start["avg_tokens_per_sec"] == 18.0

    # Turn 2 mean = 42.0 -> turn-weighted session avg = (18.0 + 42.0) / 2 = 30.0
    bus.publish(
        StatsUpdatedEvent(
            prompt_tokens=200,
            completion_tokens=50,
            total_cost_usd=0.002,
            tokens_per_sec=40.0,
            time_to_first_token=0.3,
            cached_tokens=0,
        )
    )
    bus.publish(
        StatsUpdatedEvent(
            prompt_tokens=200,
            completion_tokens=100,
            total_cost_usd=0.003,
            tokens_per_sec=44.0,
            time_to_first_token=0.3,
            cached_tokens=0,
        )
    )
    bus.publish(StreamingFinishedEvent())
    await asyncio.sleep(0.08)

    snapshot_after_turn2 = bridge._stats_snapshot()
    assert snapshot_after_turn2["tps_history"] == [40.0, 44.0]
    assert snapshot_after_turn2["avg_tokens_per_sec"] == 30.0

    # Session reset clears history and average
    bus.publish(SessionResetEvent())
    await asyncio.sleep(0.05)
    snapshot_after_reset = bridge._stats_snapshot()
    assert snapshot_after_reset["tps_history"] == []
    assert snapshot_after_reset["avg_tokens_per_sec"] == 0.0
    bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_memory_search_broadcasts_query_field() -> None:
    """_handle_memory_search attaches the originating query to MEMORY_RETRIEVAL payloads."""
    from dendrophis.events.types import MemorySearchResponse

    bus = EventBus(max_workers=2)
    bus.set_event_loop(asyncio.get_running_loop())

    bridge = EventBridge(history_size=20)
    bridge.attach_event_bus(bus)

    bus.publish(
        MemorySearchResponse(
            query="user conventions",
            results=[
                {
                    "memory_id": "mem_abc_123",
                    "summary": "Prefers descriptive variable names",
                    "score": 0.91,
                    "tags": ["style", "naming"],
                }
            ],
            count=1,
        )
    )
    await asyncio.sleep(0.05)

    matching_events = [
        item
        for item in bridge._history
        if item["type"] == "MEMORY_RETRIEVAL" and item["payload"].get("id") == "mem_abc_123"
    ]
    assert len(matching_events) == 1
    payload = matching_events[0]["payload"]
    assert payload["query"] == "user conventions"
    assert payload["relevance"] == 0.91
    assert payload["content"] == "Prefers descriptive variable names"
    assert payload["tags"] == ["style", "naming"]
    bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_sysinfo_endpoint_returns_metrics() -> None:
    """GET /api/sysinfo returns CPU and memory telemetry for the sidebar SysInfo panel."""
    import socket

    import httpx

    from dendrophis.web.server import WebObservabilityServer

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]

    bridge = EventBridge(history_size=10)
    server = WebObservabilityServer(bridge=bridge, port=free_port)
    server.start_background()
    try:
        for _ in range(40):
            try:
                async with httpx.AsyncClient() as http_client:
                    response = await http_client.get(f"http://127.0.0.1:{free_port}/api/sysinfo")
                    if response.status_code == 200:
                        body = response.json()
                        assert body["available"] is True
                        assert isinstance(body["cpu_pct"], (int, float))
                        assert isinstance(body["mem_avail_mb"], (int, float))
                        assert isinstance(body["mem_avail_pct"], (int, float))
                        assert isinstance(body["mem_used_pct"], (int, float))
                        return
            except Exception:
                await asyncio.sleep(0.05)
        raise AssertionError("GET /api/sysinfo did not respond with 200")
    finally:
        await server.stop()


def test_build_settings_payload_includes_ui_theme(tmp_path: Path) -> None:
    """build_settings_payload exposes ui_theme so the Web UI knows when custom colors apply."""
    from types import SimpleNamespace

    from dendrophis.web.settings import build_settings_payload

    config_obj = SimpleNamespace(
        ui=SimpleNamespace(
            theme="dendrophis-custom",
            mode="tui",
            scrollback_limit=200,
            sidebar=SimpleNamespace(position="right", width=28, panels=["status"]),
            colors=SimpleNamespace(
                primary="#60A5FA",
                secondary="#A78BFA",
                success="#4ADE80",
                warning="#FBBF24",
                danger="#F87171",
                surface="#14171C",
                text="#D8DEE9",
                neutral="#9CA3AF",
            ),
        ),
        llm=SimpleNamespace(
            base_url="",
            api_key="",
            timeout=120.0,
            model="test-model",
            code_writer_model=None,
            code_reviewer_model=None,
            context_limit=128000,
            compaction_threshold=0.85,
            max_tokens=4096,
            temperature=0.2,
            top_k=None,
            top_p=0.95,
            reasoning_effort=None,
            thinking_start_mode=None,
            preserve_reasoning="always",
            prompt_cache_key=None,
            tool_mode="auto",
            use_responses_api=None,
            stop=None,
            visual_system_prompt=False,
            visual_compaction=False,
            visual_tool_results=False,
            visual_user_prompts=False,
            visual_threshold_chars=1000,
        ),
        tools=SimpleNamespace(max_consecutive_failures=3, parallel_tools=True),
        permissions=SimpleNamespace(
            denied_tools=[],
            require_confirmation=[],
            auto_approve_tools=[],
            allowed_tools=[],
            bash=SimpleNamespace(denied_categories=[], auto_approve_categories=[], allowed_categories=[]),
        ),
        caching=SimpleNamespace(
            enabled=True,
            tier1_system_prompt=True,
            tier1_tool_definitions=True,
            tier2_file_blocks=True,
            tier2_file_blocks_stable_turns=3,
            tier2_project_understanding=True,
            tier2_project_understanding_min_turns=5,
            pr_enabled=False,
            primer_exclude_patterns=[],
        ),
        memory=SimpleNamespace(
            base_url="",
            api_key="",
            model="",
            dimension=1024,
            association_min_interval=8,
            association_max_interval=15,
        ),
        memory_db=str(tmp_path / "memory.db"),
        system_prompt="",
        mcp_servers={},
    )
    stub_loader = SimpleNamespace(
        path=tmp_path / "config.yaml",
        system_prompt_source="default",
        raw_yaml="",
    )
    stub_session = SimpleNamespace(config=config_obj, config_loader=stub_loader)
    payload = build_settings_payload(stub_session)
    assert payload["ui_theme"] == "dendrophis-custom"


@pytest.mark.asyncio
async def test_get_memory_by_id_endpoint_returns_full_content(tmp_path: Path) -> None:
    """GET /api/memories/{id} returns full untruncated memory content (exact or prefix match)."""
    import socket
    from types import SimpleNamespace

    import httpx

    from dendrophis.memory.memory import MemoryStore
    from dendrophis.web.server import WebObservabilityServer

    store = MemoryStore(db_path=tmp_path / "memory.db")
    long_content = "Detailed architectural rule: " + ("always name variables descriptively. " * 25)
    assert len(long_content) > 600
    saved_entry = store.save_memory(content=long_content, tags=["style", "naming"])

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]

    bridge = EventBridge(history_size=10)
    bridge.set_config_session(SimpleNamespace(memory_store=store))
    server = WebObservabilityServer(bridge=bridge, port=free_port)
    server.start_background()
    try:
        for _ in range(40):
            try:
                async with httpx.AsyncClient() as http_client:
                    response = await http_client.get(f"http://127.0.0.1:{free_port}/api/memories/{saved_entry.id}")
                    if response.status_code == 200:
                        body = response.json()
                        assert body["available"] is True
                        assert body["memory"]["id"] == saved_entry.id
                        assert body["memory"]["content"] == long_content
                        assert body["memory"]["tags"] == ["style", "naming"]

                        prefix_resp = await http_client.get(
                            f"http://127.0.0.1:{free_port}/api/memories/{saved_entry.id[:8]}"
                        )
                        assert prefix_resp.status_code == 200
                        assert prefix_resp.json()["memory"]["content"] == long_content

                        missing_resp = await http_client.get(
                            f"http://127.0.0.1:{free_port}/api/memories/nonexistent-id-xyz"
                        )
                        assert missing_resp.status_code == 404
                        return
            except Exception:
                await asyncio.sleep(0.05)
        raise AssertionError("GET /api/memories/{id} did not respond with 200")
    finally:
        await server.stop()
        store.close()


def test_memory_tool_result_does_not_emit_synthetic_memory_retrieval() -> None:
    """Memory tool results stay in TOOL_TIMELINE without emitting truncated mem-tool-* MEMORY_RETRIEVAL events."""
    bridge = EventBridge(history_size=20)
    raw_json_output = '{"success": true, "memory_id": "abc123", "content": "example"}'
    tool_result_event = ToolResultEvent(
        name="save_memory",
        tool_call_id="call_mem_987654",
        content=raw_json_output,
        arguments='{"content": "example"}',
        description="save memory",
        consecutive_failures=0,
    )

    bridge._handle_tool_result(tool_result_event)

    timeline_events = [
        history_item
        for history_item in bridge._history
        if history_item["type"] == "TOOL_TIMELINE"
        and history_item["payload"].get("execution", {}).get("id") == "call_mem_987654"
    ]
    assert len(timeline_events) == 1
    assert timeline_events[0]["payload"]["execution"]["output"] == raw_json_output

    synthetic_memory_events = [
        history_item
        for history_item in bridge._history
        if history_item["type"] == "MEMORY_RETRIEVAL"
        and str(history_item["payload"].get("id", "")).startswith("mem-tool-")
    ]
    assert synthetic_memory_events == []


def test_apply_settings_changes_separates_permissions_and_preserves_previous_model_settings(
    tmp_path: Path,
) -> None:
    """tool_permissions and category_permissions must not cross-contaminate, and changing
    llm.model must preserve the previous model's PER_MODEL_LLM_KEYS."""
    from types import SimpleNamespace

    from ruamel.yaml import YAML

    from dendrophis.config.loader import ConfigLoader
    from dendrophis.web.settings import apply_settings_changes

    config_file = tmp_path / "dendrophis.yaml"
    config_file.write_text(
        "llm:\n"
        '  base_url: "http://127.0.0.1:8000/v1"\n'
        '  api_key: "key"\n'
        '  model: "model-alpha"\n'
        "  temperature: 0.2\n"
        "  context_limit: 65536\n"
        "permissions:\n"
        "  auto_approve_tools: []\n"
        "  denied_tools: []\n"
        "  require_confirmation: []\n"
        "  bash:\n"
        "    auto_approve_categories: []\n"
        "    denied_categories: []\n",
        encoding="utf-8",
    )
    loader = ConfigLoader.load(config_path=str(config_file))
    reloaded = []
    fake_session = SimpleNamespace(config_loader=loader, reload_config=lambda: reloaded.append(True))

    error = apply_settings_changes(
        fake_session,
        {
            "changes": [
                {"key_path": ["llm", "model"], "value": "model-beta"},
                {"key_path": ["llm", "temperature"], "value": "0.8"},
            ],
            "tool_permissions": [
                {"name": "read_file", "value": "allow"},
                {"name": "write_file", "value": "confirm"},
                {"name": "bad_tool", "value": "deny"},
            ],
            "category_permissions": [
                {"name": "git_read", "value": "auto"},
                {"name": "destructive", "value": "deny"},
            ],
        },
    )
    assert error is None
    assert reloaded == [True]

    saved = YAML().load(config_file.read_text(encoding="utf-8"))
    perms = saved["permissions"]
    assert perms["auto_approve_tools"] == ["read_file"]
    assert perms["require_confirmation"] == ["write_file"]
    assert perms["denied_tools"] == ["bad_tool"]
    assert perms["bash"]["auto_approve_categories"] == ["git_read"]
    assert perms["bash"]["denied_categories"] == ["destructive"]

    assert saved["llm"]["model"] == "model-beta"
    assert saved["llm"]["model_settings"]["model-alpha"]["temperature"] == 0.2
    assert saved["llm"]["model_settings"]["model-alpha"]["context_limit"] == 65536
    assert saved["llm"]["model_settings"]["model-beta"]["temperature"] == 0.8


@pytest.mark.asyncio
async def test_broadcast_timeout_closes_client_websocket(monkeypatch) -> None:
    """Timed-out WebSocket send unregisters and closes the socket with code 1011."""
    import dendrophis.web.bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_SEND_TIMEOUT_S", 0.05, raising=False)

    class _HangingClosableWS:
        def __init__(self) -> None:
            self.send_started = False
            self.close_calls: list[tuple[int, str]] = []

        async def send_text(self, message: str) -> None:
            self.send_started = True
            await asyncio.Event().wait()

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.close_calls.append((code, reason))

    bridge = EventBridge()
    slow_client = _HangingClosableWS()
    bridge.register_client(slow_client)

    bridge.broadcast("THOUGHT_LOG", {"text": "ping"})
    await asyncio.sleep(0.18)

    assert slow_client.send_started
    assert slow_client not in bridge._clients
    assert slow_client.close_calls
    assert slow_client.close_calls[0][0] == 1011
    assert bridge._send_tasks == set()


@pytest.mark.asyncio
async def test_client_queue_overflow_drops_and_closes_slow_client(monkeypatch) -> None:
    """Exceeding _CLIENT_QUEUE_MAX closes the lagging client for resync instead of dropping silently."""
    import dendrophis.web.bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_CLIENT_QUEUE_MAX", 3, raising=False)

    slow_client = AsyncMock()
    bridge = EventBridge()
    bridge.register_client(slow_client, defer_drain=True)

    for message_index in range(4):
        bridge.broadcast("THOUGHT_LOG", {"text": f"msg-{message_index}", "level": "info"})
    await asyncio.sleep(0.02)

    assert slow_client not in bridge._clients
    slow_client.close.assert_awaited()
    assert slow_client.close.call_args.kwargs.get("code") == 1008


@pytest.mark.asyncio
async def test_clear_screen_mid_stream_discards_buffered_deltas() -> None:
    """Clearing mid-stream discards pending deltas so pre-clear text never resurrects."""
    from dendrophis.events.types import TextDeltaEvent

    bridge = EventBridge()
    bridge._handle_text_delta(TextDeltaEvent(delta="before clear"))
    bridge.clear_screen()
    bridge._handle_text_delta(TextDeltaEvent(delta="after clear"))
    bridge._flush_pending_stream_deltas(dispatch=False)

    thought_entries = [entry for entry in bridge._history if entry["type"] == "THOUGHT_LOG"]
    assert len(thought_entries) == 1
    assert thought_entries[0]["payload"]["text"] == "after clear"
    assert "before clear" not in str(list(bridge._history))


@pytest.mark.asyncio
async def test_interleaved_reasoning_and_response_streams_use_distinct_stream_ids() -> None:
    """Switching reasoning -> response -> reasoning emits separate chronological bubbles."""
    from dendrophis.events.types import TextDeltaEvent

    bridge = EventBridge()
    bridge._handle_reasoning(ReasoningDeltaEvent(delta="think1"))
    bridge._handle_text_delta(TextDeltaEvent(delta="resp1"))
    bridge._handle_reasoning(ReasoningDeltaEvent(delta="think2"))
    bridge._flush_pending_stream_deltas(dispatch=False)

    thought_entries = [entry for entry in bridge._history if entry["type"] == "THOUGHT_LOG"]
    assert [entry["payload"]["level"] for entry in thought_entries] == ["thought", "assistant", "thought"]
    assert [entry["payload"]["text"] for entry in thought_entries] == ["think1", "resp1", "think2"]
    stream_ids = [entry["payload"]["stream_id"] for entry in thought_entries]
    assert len(set(stream_ids)) == 3


@pytest.mark.asyncio
async def test_clear_screen_and_session_reset_clear_pending_approvals() -> None:
    """clear_screen() and _reset_session_visual_state() clear stale pending approval kinds."""
    from dendrophis.events.types import ToolConfirmationRequestEvent

    event_bus = EventBus(max_workers=2)
    event_bus.set_event_loop(asyncio.get_running_loop())
    bridge = EventBridge()
    bridge.attach_event_bus(event_bus)

    bridge._handle_tool_confirmation_request(
        ToolConfirmationRequestEvent(request_id="req-live", tool_name="bash", arguments="ls", reason="check")
    )
    assert bridge.respond_to_approval(None, {"request_id": "req-live", "approved": True}) is None

    bridge._handle_tool_confirmation_request(
        ToolConfirmationRequestEvent(request_id="req-clear", tool_name="bash", arguments="ls", reason="check")
    )
    bridge.clear_screen()
    clear_error = bridge.respond_to_approval(None, {"request_id": "req-clear", "approved": True})
    assert clear_error is not None
    assert "No pending approval" in clear_error

    bridge._handle_tool_confirmation_request(
        ToolConfirmationRequestEvent(request_id="req-reset", tool_name="bash", arguments="ls", reason="check")
    )
    bridge._reset_session_visual_state()
    reset_error = bridge.respond_to_approval(None, {"request_id": "req-reset", "approved": True})
    assert reset_error is not None
    assert "No pending approval" in reset_error

    bridge._handle_tool_confirmation_request(
        ToolConfirmationRequestEvent(request_id="req-nobus", tool_name="bash", arguments="ls", reason="check")
    )
    bridge.event_bus = None
    nobus_error = bridge.respond_to_approval(None, {"request_id": "req-nobus", "approved": True})
    assert nobus_error is not None
    assert "no event bus" in nobus_error
    assert "req-nobus" in bridge._pending_approval_kinds

    event_bus.shutdown(wait=False)


def test_subagent_thought_logs_include_agent_name() -> None:
    """Subagent start/progress/finish THOUGHT_LOG payloads carry agent_name for UI filtering."""
    from dendrophis.events.types import (
        SubagentProgressEvent,
        SubagentTaskFinishedEvent,
        SubagentTaskStartedEvent,
    )

    bridge = EventBridge()
    bridge._handle_subagent_started(
        SubagentTaskStartedEvent(task_id="scout-1", agent_name="scout", payload={"task": "scan"})
    )
    bridge._handle_subagent_progress(
        SubagentProgressEvent(task_id="scout-1", agent_name="scout", log_line="reading files")
    )
    bridge._handle_subagent_finished(
        SubagentTaskFinishedEvent(task_id="scout-1", agent_name="scout", success=True, result={})
    )

    thought_entries = [entry for entry in bridge._history if entry["type"] == "THOUGHT_LOG"]
    assert len(thought_entries) == 3
    assert all(entry["payload"].get("agent_name") == "scout" for entry in thought_entries)


@pytest.mark.asyncio
async def test_web_themes_api_and_traversal_guard() -> None:
    """GET /api/themes lists built-in CSS themes and /api/themes/{id}.css enforces safe IDs."""
    import httpx

    bridge = EventBridge()
    app = create_app(bridge)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        list_response = await http_client.get("/api/themes")
        assert list_response.status_code == 200
        payload = list_response.json()
        themes = payload["themes"]
        theme_ids = [entry["id"] for entry in themes]
        assert theme_ids[:2] == ["obsidian", "dendrophis"]
        for required_id in ("monokai", "tokyo-night", "amber-noir", "daylight"):
            assert required_id in theme_ids

        css_response = await http_client.get("/api/themes/dendrophis.css")
        assert css_response.status_code == 200
        assert css_response.headers["content-type"].startswith("text/css")
        assert "@theme-name: Dendrophis Emerald" in css_response.text

        invalid_response = await http_client.get("/api/themes/bad!name.css")
        assert invalid_response.status_code == 400

        traversal_response = await http_client.get("/api/themes/..%2Fstyle.css")
        assert traversal_response.status_code in (400, 404)

        missing_response = await http_client.get("/api/themes/does-not-exist.css")
        assert missing_response.status_code == 404


def test_web_theme_discovery_prefers_user_override(tmp_path: Path) -> None:
    """User themes under user_themes_dir override built-ins with matching IDs."""
    from dendrophis.web.server import _discover_web_themes, _resolve_web_theme_file

    static_dir = Path("dendrophis/web/static")
    user_dir = tmp_path / "web_themes"
    user_dir.mkdir()
    override_file = user_dir / "monokai.css"
    override_file.write_text(
        "/* @theme-name: Custom Monokai */\n"
        "/* @theme-description: User override */\n"
        "/* @theme-swatches: #101010, #202020 */\n"
        ":root { --bg-dark: #101010; }\n",
        encoding="utf-8",
    )

    discovered = _discover_web_themes(static_dir, user_themes_dir=user_dir)
    monokai_entry = next(entry for entry in discovered if entry["id"] == "monokai")
    assert monokai_entry["name"] == "Custom Monokai"
    assert monokai_entry["description"] == "User override"
    assert monokai_entry["source"] == "user"
    assert monokai_entry["swatches"] == ["#101010", "#202020"]

    resolved = _resolve_web_theme_file("monokai", static_dir, user_themes_dir=user_dir)
    assert resolved == override_file.resolve()


def test_apply_settings_changes_auto_activates_custom_theme() -> None:
    """Saving any ui.colors.* field automatically sets ui.theme to dendrophis-custom."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from dendrophis.web.settings import apply_settings_changes

    saved_texts: list[str] = []
    loader = SimpleNamespace(
        _raw={"ui": {"theme": "monokai", "colors": {"primary": "#3B82F6"}}},
        system_prompt_source="config",
        save=saved_texts.append,
    )
    reload_mock = MagicMock()
    session_stub = SimpleNamespace(config_loader=loader, reload_config=reload_mock)

    error_message = apply_settings_changes(
        session_stub,
        {"changes": [{"key_path": ["ui", "colors", "primary"], "value": "#14B89A"}]},
    )
    assert error_message is None
    assert reload_mock.called
    assert len(saved_texts) == 1
    assert "theme: dendrophis-custom" in saved_texts[0]
    assert "#14B89A" in saved_texts[0]


def test_session_restore_replays_chat_history_and_clears_stale_logs() -> None:
    """full_chat_restored broadcasts CHAT_HISTORY and clears prior chat/approval entries."""
    from types import SimpleNamespace

    from dendrophis.events.types import ContextUpdatedEvent

    bridge = EventBridge()
    context_stub = SimpleNamespace(
        transcript=[
            {"role": "system", "content": "Base system prompt"},
            {"role": "user", "content": "[2026-12-25 18:00 MST] Check the repo"},
            {
                "role": "assistant",
                "reasoning_content": "Let me inspect files.",
                "content": "Checking now.",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "README.md\n"},
            {"role": "tool", "tool_call_id": "call-2", "name": "read", "content": '{"error": "missing"}'},
            {"role": "system", "content": "Restored notice"},
        ],
        messages=[],
    )
    session_stub = SimpleNamespace(
        session_id="restored-1234",
        _session_file="/tmp/restored.json",
        context=context_stub,
        config=SimpleNamespace(ui=SimpleNamespace(scrollback_limit=200)),
    )
    bridge.set_config_session(session_stub)
    bridge.broadcast("THOUGHT_LOG", {"text": "old message", "level": "user"})
    bridge.broadcast("APPROVAL", {"request_id": "old-req", "kind": "tool_confirmation", "phase": "request"})

    bridge._handle_context_updated(
        ContextUpdatedEvent(token_count=120, token_pct=0.05, turn_count=1, full_chat_restored=True)
    )

    snapshot = bridge.get_snapshot()
    chat_entries = [entry for entry in snapshot if entry["type"] == "CHAT_HISTORY"]
    assert len(chat_entries) == 1
    messages = chat_entries[0]["payload"]["messages"]
    assert [entry["role"] for entry in messages] == ["user", "assistant", "tool", "tool", "system"]
    assert messages[0]["content"] == "Check the repo"
    assert messages[1]["reasoning"] == "Let me inspect files."
    assert messages[1]["tool_calls"][0]["name"] == "bash"
    assert messages[2]["tool_name"] == "bash"
    assert messages[2]["is_error"] is False
    assert messages[3]["is_error"] is True
    assert messages[4]["content"] == "Restored notice"
    assert not any(entry["type"] == "THOUGHT_LOG" for entry in snapshot)
    assert not any(entry["type"] == "APPROVAL" for entry in snapshot)


def test_apply_permission_changes_syncs_allowed_tools_allowlist() -> None:
    """Updating tool/category permissions stays synchronized when allowlists are non-empty."""
    from dendrophis.web.settings import _apply_permission_changes

    raw_config = {
        "permissions": {
            "allowed_tools": ["read", "edit"],
            "bash": {"allowed_categories": ["filesystem_read", "network"]},
        }
    }
    _apply_permission_changes(
        raw_config,
        tool_permissions=[
            {"name": "read", "value": "allow"},
            {"name": "edit", "value": "deny"},
            {"name": "bash", "value": "confirm"},
        ],
        category_permissions=[
            {"name": "filesystem_read", "value": "auto"},
            {"name": "network", "value": "deny"},
            {"name": "process_control", "value": "confirm"},
        ],
    )

    perms = raw_config["permissions"]
    assert perms["denied_tools"] == ["edit"]
    assert perms["require_confirmation"] == ["bash"]
    assert perms["auto_approve_tools"] == ["read"]
    assert perms["allowed_tools"] == ["read", "bash"]
    assert perms["bash"]["denied_categories"] == ["network"]
    assert perms["bash"]["auto_approve_categories"] == ["filesystem_read"]
    assert perms["bash"]["allowed_categories"] == ["filesystem_read", "process_control"]


def test_approval_card_running_completion_and_bash_preview_wiring() -> None:
    """app.js wires approval card tool name, bash preview, timeline completion, and CHAT_HISTORY."""
    app_js = Path("dendrophis/web/static/app.js").read_text(encoding="utf-8")
    assert "case 'CHAT_HISTORY':" in app_js
    assert "function renderChatHistoryReplay(payload)" in app_js
    assert "cardEl.dataset.approvalToolName = approvalToolName;" in app_js
    assert "chat-approval-cmd" in app_js
    assert "chat-approval-desc" in app_js
    assert "syncApprovalRunningState(incoming);" in app_js
    assert "cardToolName === 'edit' && toolName === 'patch'" in app_js


@pytest.mark.asyncio
async def test_memory_patch_endpoint_updates_content_and_tags() -> None:
    """PATCH /api/memories/{id} updates content and deduplicated tags and rejects empty content."""
    from types import SimpleNamespace

    import httpx

    stored_record = {
        "id": "mem-12345678",
        "content": "Original note",
        "summary": "",
        "tags": ["alpha"],
        "source": "agent",
        "project_id": "global",
        "session_id": "sess-1",
        "created_at": "2026-12-26T00:00:00",
        "updated_at": "2026-12-26T00:00:00",
    }

    class _FakeMemoryStore:
        def update_memory(self, memory_id: str, **fields):
            if memory_id != stored_record["id"]:
                return None
            stored_record.update(fields)
            stored_record["updated_at"] = "2026-12-26T01:00:00"
            return SimpleNamespace(to_dict=lambda: dict(stored_record, embedding_blob=b"ignored"))

    bridge = EventBridge()
    bridge.set_config_session(SimpleNamespace(memory_store=_FakeMemoryStore()))
    app = create_app(bridge)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http_client:
        bad_response = await http_client.patch("/api/memories/mem-12345678", json={"content": "   "})
        assert bad_response.status_code == 400

        missing_response = await http_client.patch("/api/memories/nope", json={"content": "Updated"})
        assert missing_response.status_code == 404

        ok_response = await http_client.patch(
            "/api/memories/mem-12345678",
            json={"content": "Updated note", "tags": ["beta", "alpha", "beta", " "]},
        )
        assert ok_response.status_code == 200
        payload = ok_response.json()
        assert payload["available"] is True
        assert payload["memory"]["content"] == "Updated note"
        assert payload["memory"]["tags"] == ["beta", "alpha"]
        assert "embedding_blob" not in payload["memory"]


def test_parallel_tool_calls_do_not_cross_wire_in_bridge_or_chat_js() -> None:
    """Bridge broadcasts tool_call index and app.js isolates parallel tool_call_id rows."""
    from dendrophis.events.types import ToolCallStartEvent

    bridge = EventBridge()
    bridge._handle_tool_start(ToolCallStartEvent(index=0, id="call-a", name="read"))
    bridge._handle_tool_start(ToolCallStartEvent(index=1, id="call-b", name="read"))
    bridge._handle_tool_start(ToolCallStartEvent(index=2, id="call-c", name="glob"))

    tool_logs = [entry["payload"] for entry in bridge._history if entry["type"] == "THOUGHT_LOG"]
    assert [(entry["tool_call_id"], entry["index"]) for entry in tool_logs] == [
        ("call-a", 0),
        ("call-b", 1),
        ("call-c", 2),
    ]

    app_js = Path("dendrophis/web/static/app.js").read_text(encoding="utf-8")
    assert "matchPlaceholder: !toolCallId," in app_js
    assert "chatToolArgLinesByIndex.set(callIndex, toolEntry);" in app_js
    assert "(!argEntry.toolCallId || argEntry.toolCallId === payload.id)" in app_js


def test_run_slash_command_dispatches_all_bundled_skills_aliases_and_normal() -> None:
    """Every bundled skill, its aliases, args, and /normal|/stop dispatch cleanly via SendMessageRequest."""
    from types import SimpleNamespace

    from dendrophis.events.types import SendMessageRequest
    from dendrophis.skills.manager import BUNDLED_SKILLS_DIR, SkillManager

    skill_manager = SkillManager(BUNDLED_SKILLS_DIR)
    skill_manager.load_skills()
    bundled_names = skill_manager.list_skills()
    assert "caveman" in bundled_names

    published_requests: list[SendMessageRequest] = []

    class _FakeBus:
        def publish(self, event: object) -> None:
            assert isinstance(event, SendMessageRequest)
            published_requests.append(event)

    bridge = EventBridge()
    bridge.event_bus = _FakeBus()
    bridge.set_config_session(SimpleNamespace(_skill_manager=skill_manager))

    for skill_name in bundled_names:
        assert bridge.run_slash_command(f"/{skill_name}") is None
        assert published_requests[-1].text == f"/{skill_name}"

        skill_entry = skill_manager.get_skill(skill_name)
        assert skill_entry is not None
        for alias_name in skill_entry.aliases:
            assert bridge.run_slash_command(f"/{alias_name}") is None
            assert published_requests[-1].text == f"/{skill_name}"

    assert bridge.run_slash_command("/caveman lite") is None
    assert published_requests[-1].text == "/caveman lite"

    for reset_command in ("/normal", "/stop"):
        assert bridge.run_slash_command(reset_command) is None
        assert published_requests[-1].text == reset_command

    assert bridge.run_slash_command("/does-not-exist") == "Unknown command: /does-not-exist"
