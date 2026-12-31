"""Browser→server interactivity: WS inbound commands, REST /api/chat, and bridged event types."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from dendrophis.events.bus import EventBus
from dendrophis.events.types import (
    AppendApprovalEvent,
    AppendProposalEvent,
    AuthFailedEvent,
    CancelStreamingRequest,
    CompactRequest,
    ConfigReloadedEvent,
    EditApprovalEvent,
    EditProposalEvent,
    HintEvent,
    ModelSwitchRequest,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    PythonExecApprovalEvent,
    PythonExecProposalEvent,
    SendMessageRequest,
    SessionLoadRequest,
    SessionResetRequest,
    ToolCall,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
    WriteApprovalEvent,
    WriteProposalEvent,
)
from dendrophis.web.bridge import EventBridge
from dendrophis.web.server import create_app

pytestmark = [
        pytest.mark.subsystem_events,
    pytest.mark.subsystem_web,
]


class _RecordingWS:
    """Minimal websocket stand-in recording send_text payloads."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_text(self, message: str) -> None:
        self.sent.append(message)


class _RequestRecorder:
    """Subscribes to request events and records what the bridge publishes."""

    def __init__(self, event_bus: EventBus) -> None:
        self.published: list[object] = []
        self._subscriptions = [
            event_bus.subscribe(event_type, self.published.append)
            for event_type in (
                SendMessageRequest,
                CancelStreamingRequest,
                CompactRequest,
                SessionResetRequest,
                ModelSwitchRequest,
                SessionLoadRequest,
            )
        ]

    def close(self) -> None:
        for subscription in self._subscriptions:
            subscription.unsubscribe()


def _bridge_with_bus() -> tuple[EventBridge, EventBus, _RequestRecorder]:
    event_bus = EventBus(max_workers=2)
    event_bus.set_event_loop(asyncio.get_running_loop())
    bridge = EventBridge(history_size=50)
    bridge.attach_event_bus(event_bus)
    return bridge, event_bus, _RequestRecorder(event_bus)


def _wire_types(client: _RecordingWS) -> list[str]:
    return [json.loads(raw_message)["type"] for raw_message in client.sent]


# --- WS inbound command routing -------------------------------------------------


@pytest.mark.tier1
async def test_ws_chat_message_publishes_send_request() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, json.dumps({"type": "chat", "text": "hello world"}))
    await asyncio.sleep(0.05)

    assert any(
        isinstance(request, SendMessageRequest) and request.text == "hello world" for request in recorder.published
    )
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_ws_plain_text_is_treated_as_chat() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, "plain chat text")
    await asyncio.sleep(0.05)

    assert any(
        isinstance(request, SendMessageRequest) and request.text == "plain chat text" for request in recorder.published
    )
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier1
async def test_ws_ping_still_returns_pong() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, "ping")
    await asyncio.sleep(0.02)
    assert client.sent == ["pong"]

    await bridge.handle_client_message(client, json.dumps({"type": "ping"}))
    await asyncio.sleep(0.02)
    assert client.sent[-1] == "pong"
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_ws_slash_command_dispatches_compact_and_model() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, json.dumps({"type": "command", "text": "/compact"}))
    await bridge.handle_client_message(client, json.dumps({"type": "command", "text": "/model gpt-9"}))
    await asyncio.sleep(0.05)

    assert any(isinstance(request, CompactRequest) for request in recorder.published)
    assert any(
        isinstance(request, ModelSwitchRequest) and request.model_id == "gpt-9" for request in recorder.published
    )
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_ws_unknown_slash_command_returns_error_to_client() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, json.dumps({"type": "command", "text": "/bogus"}))
    await asyncio.sleep(0.02)

    assert _wire_types(client) == ["ERROR"]
    assert "Unknown command" in json.loads(client.sent[0])["payload"]["message"]
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_ws_interrupt_publishes_cancel_streaming() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, json.dumps({"type": "interrupt"}))
    await asyncio.sleep(0.05)

    assert any(isinstance(request, CancelStreamingRequest) for request in recorder.published)
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_ws_clear_screen_wipes_history_and_broadcasts() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)
    bridge.broadcast("THOUGHT_LOG", {"text": "stale", "level": "info"})
    assert bridge._history

    await bridge.handle_client_message(client, json.dumps({"type": "clear"}))
    await asyncio.sleep(0.02)

    assert "SCREEN_CLEAR" in _wire_types(client)
    # Only the SCREEN_CLEAR marker itself remains in history after the wipe.
    assert [entry["type"] for entry in bridge._history] == ["SCREEN_CLEAR"]
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_ws_session_switch_publishes_load_request() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, json.dumps({"type": "session_switch", "path": "/tmp/other.json"}))
    await asyncio.sleep(0.05)

    assert any(
        isinstance(request, SessionLoadRequest) and request.path == "/tmp/other.json" for request in recorder.published
    )
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_ws_unknown_message_type_returns_error() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    await bridge.handle_client_message(client, json.dumps({"type": "nonsense"}))
    await asyncio.sleep(0.02)

    assert _wire_types(client) == ["ERROR"]
    event_bus.shutdown(wait=False)
    recorder.close()


# --- REST /api/chat fallback ----------------------------------------------------


@pytest.mark.tier1
async def test_rest_chat_endpoint_accepts_message_and_command() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    app = create_app(bridge)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http_client:
        response = await http_client.post("/api/chat", json={"text": "via rest"})
        assert response.status_code == 200
        assert response.json() == {"status": "accepted", "kind": "chat"}

        response = await http_client.post("/api/chat", json={"text": "/compact"})
        assert response.status_code == 200
        assert response.json() == {"status": "accepted", "kind": "command"}

        response = await http_client.post("/api/chat", json={"text": "   "})
        assert response.status_code == 400

        response = await http_client.post("/api/chat", json={"text": "/nope"})
        assert response.status_code == 400

    await asyncio.sleep(0.05)
    assert any(isinstance(request, SendMessageRequest) and request.text == "via rest" for request in recorder.published)
    assert any(isinstance(request, CompactRequest) for request in recorder.published)
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_rest_chat_without_event_bus_returns_503() -> None:
    bridge = EventBridge()
    app = create_app(bridge)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http_client:
        response = await http_client.post("/api/chat", json={"text": "orphan"})
        assert response.status_code == 503


# --- Bridged event types ---------------------------------------------------------


@pytest.mark.parametrize(
    ("event", "expected_type", "expected_payload"),
    [
        (HintEvent(text="Try /compact"), "HINT", {"text": "Try /compact", "icon": "💡"}),
        (ConfigReloadedEvent(external=True), "CONFIG_RELOADED", {"external": True}),
        (AuthFailedEvent(url="https://api.example.com"), "AUTH_FAILED", {"url": "https://api.example.com"}),
        (
            ToolCallDeltaEvent(index=0, arguments_delta='{"path"'),
            "TOOL_CALL_DELTA",
            {"index": 0, "delta": '{"path"'},
        ),
        (
            ToolCallDoneEvent(tool_call=ToolCall(index=0, id="call-1", name="read", arguments='{"path": "x"}')),
            "TOOL_CALL_DONE",
            {"index": 0, "id": "call-1", "name": "read", "arguments": '{"path": "x"}'},
        ),
        (
            ToolConfirmationRequestEvent(request_id="r1", tool_name="bash", arguments="rm x", reason="destructive"),
            "APPROVAL",
            {"kind": "tool_confirmation", "phase": "request", "request_id": "r1", "tool_name": "bash"},
        ),
        (
            ToolConfirmationResponseEvent(request_id="r1", approved=True),
            "APPROVAL",
            {"kind": "tool_confirmation", "phase": "approved", "request_id": "r1"},
        ),
        (
            ToolConfirmationCancelledEvent(request_id="r1", reason="timeout"),
            "APPROVAL",
            {"kind": "tool_confirmation", "phase": "cancelled", "request_id": "r1"},
        ),
        (
            EditProposalEvent(request_id="e1", file_path="a.py", diff="-x", new_content="y"),
            "APPROVAL",
            {"kind": "edit", "phase": "proposal", "request_id": "e1", "file_path": "a.py"},
        ),
        (EditApprovalEvent(request_id="e1", approved=False), "APPROVAL", {"kind": "edit", "phase": "rejected"}),
        (
            WriteProposalEvent(request_id="w1", file_path="b.py", content="data"),
            "APPROVAL",
            {"kind": "write", "phase": "proposal", "request_id": "w1"},
        ),
        (WriteApprovalEvent(request_id="w1", approved=True), "APPROVAL", {"kind": "write", "phase": "approved"}),
        (
            AppendProposalEvent(request_id="a1", file_path="c.py", content="more"),
            "APPROVAL",
            {"kind": "append", "phase": "proposal", "request_id": "a1"},
        ),
        (AppendApprovalEvent(request_id="a1", approved=True), "APPROVAL", {"kind": "append", "phase": "approved"}),
        (
            PythonExecProposalEvent(request_id="p1", code="print(1)"),
            "APPROVAL",
            {"kind": "python_exec", "phase": "proposal", "request_id": "p1"},
        ),
        (
            PythonExecApprovalEvent(request_id="p1", approved=True),
            "APPROVAL",
            {"kind": "python_exec", "phase": "approved"},
        ),
        (
            MultipleChoiceRequestEvent(request_id="m1", question="Pick", options=["a", "b"]),
            "APPROVAL",
            {"kind": "multiple_choice", "phase": "request", "request_id": "m1", "options": ["a", "b"]},
        ),
        (
            MultipleChoiceResponseEvent(request_id="m1", selected_option="a"),
            "APPROVAL",
            {"kind": "multiple_choice", "phase": "answered", "selected_option": "a"},
        ),
    ],
)
@pytest.mark.tier1
async def test_bridge_forwards_event_types_to_wire(event, expected_type: str, expected_payload: dict) -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    event_bus.publish(event)
    await asyncio.sleep(0.05)

    matching = [
        json.loads(raw_message)
        for raw_message in client.sent
        if json.loads(raw_message)["type"] == expected_type
        and all(json.loads(raw_message)["payload"].get(key) == value for key, value in expected_payload.items())
    ]
    assert matching, f"expected {expected_type} with {expected_payload} in {client.sent}"
    event_bus.shutdown(wait=False)
    recorder.close()


@pytest.mark.tier2
async def test_auth_failed_also_logs_thought() -> None:
    bridge, event_bus, recorder = _bridge_with_bus()
    client = _RecordingWS()
    bridge.register_client(client)

    event_bus.publish(AuthFailedEvent(url="https://api.example.com"))
    await asyncio.sleep(0.05)

    thought_logs = [
        json.loads(raw_message) for raw_message in client.sent if json.loads(raw_message)["type"] == "THOUGHT_LOG"
    ]
    assert any("Authentication failed" in entry["payload"]["text"] for entry in thought_logs)
    event_bus.shutdown(wait=False)
    recorder.close()
