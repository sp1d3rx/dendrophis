"""Tests for LLMClient error handling and empty completion handling."""

from __future__ import annotations

import pytest

try:
    import respx
except ImportError:
    respx = None

pytestmark = [
    pytest.mark.skipif(respx is None, reason="respx is required for mock http client error tests"),
        pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
]

from dendrophis.config.schema import LLMConfig
from dendrophis.events import ErrorEvent
from dendrophis.llm.client import LLMClient


@pytest.mark.anyio
@pytest.mark.tier1
async def test_client_handles_openai_error_payload() -> None:
    """Test that LLMClient extracts standard OpenAI error messages on non-200 status codes."""
    config = LLMConfig(base_url="https://api.example.com/v1", api_key="test-key")
    client = LLMClient(config=config)

    error_response_payload = {
        "error": {
            "message": "Invalid API key or token expired",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    }

    # Mock the HTTP POST request to return a 400 Bad Request with the error payload
    with respx.mock:
        respx.post("https://api.example.com/v1/chat/completions").respond(
            status_code=400,
            json=error_response_payload,
        )

        events = [event async for event in client.stream_chat(messages=[{"role": "user", "content": "Hello"}])]

        assert len(events) == 1
        error_event = events[0]
        assert isinstance(error_event, ErrorEvent)
        assert "HTTP 400" in error_event.message
        assert "Invalid API key or token expired" in error_event.message


@pytest.mark.anyio
@pytest.mark.tier2
async def test_client_handles_generic_detail_error_payload() -> None:
    """Test that LLMClient extracts detail fields from error responses."""
    config = LLMConfig(base_url="https://api.example.com/v1", api_key="test-key")
    client = LLMClient(config=config)

    error_response_payload = {"detail": "Missing mandatory parameter 'messages'"}

    with respx.mock:
        respx.post("https://api.example.com/v1/chat/completions").respond(
            status_code=422,
            json=error_response_payload,
        )

        events = [event async for event in client.stream_chat(messages=[{"role": "user", "content": "Hello"}])]

        assert len(events) == 1
        error_event = events[0]
        assert isinstance(error_event, ErrorEvent)
        assert "HTTP 422" in error_event.message
        assert "Missing mandatory parameter 'messages'" in error_event.message


@pytest.mark.anyio
@pytest.mark.tier2
async def test_client_handles_raw_text_error_response() -> None:
    """Test that LLMClient falls back to raw response text when json parsing fails."""
    config = LLMConfig(base_url="https://api.example.com/v1", api_key="test-key")
    client = LLMClient(config=config)

    with respx.mock:
        respx.post("https://api.example.com/v1/chat/completions").respond(
            status_code=500,
            content=b"Internal Server Error: Database offline",
        )

        events = [event async for event in client.stream_chat(messages=[{"role": "user", "content": "Hello"}])]

        assert len(events) == 1
        error_event = events[0]
        assert isinstance(error_event, ErrorEvent)
        assert "HTTP 500" in error_event.message
        assert "Database offline" in error_event.message


@pytest.mark.anyio
@pytest.mark.tier1
async def test_client_prevents_silent_empty_completion() -> None:
    """Test that LLMClient yields an ErrorEvent when the completion stream returns absolutely nothing."""
    config = LLMConfig(base_url="https://api.example.com/v1", api_key="test-key")
    client = LLMClient(config=config)

    # Return HTTP 200 but yield an empty stream (only close or no data)
    empty_sse_stream = b""

    with respx.mock:
        respx.post("https://api.example.com/v1/chat/completions").respond(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=empty_sse_stream,
        )

        events = [event async for event in client.stream_chat(messages=[{"role": "user", "content": "Hello"}])]

        assert len(events) == 1
        error_event = events[0]
        assert isinstance(error_event, ErrorEvent)
        assert "Server returned an empty response" in error_event.message


@pytest.mark.anyio
@pytest.mark.tier2
async def test_client_flushes_buffered_tool_call_and_pending_text_on_eof() -> None:
    """SSE streams that close without finish_reason or [DONE] must flush buffered tool calls and pending text."""
    import json

    from dendrophis.events import TurnResult

    config = LLMConfig(base_url="https://api.example.com/v1", api_key="test-key")
    client = LLMClient(config=config)

    sse_payload = (
        "data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_eof",
                                    "function": {"name": "read", "arguments": '{"path": "a.py"}'},
                                }
                            ]
                        }
                    }
                ]
            }
        )
        + "\n\n"
    ).encode("utf-8")

    with respx.mock:
        respx.post("https://api.example.com/v1/chat/completions").respond(
            status_code=200,
            headers={"Content-Type": "text/event-stream"},
            content=sse_payload,
        )

        events = [event async for event in client.stream_chat(messages=[{"role": "user", "content": "Hello"}])]

    turn_results = [event for event in events if isinstance(event, TurnResult)]
    assert len(turn_results) == 1
    assert len(turn_results[0].tool_calls) == 1
    assert turn_results[0].tool_calls[0].name == "read"
    assert turn_results[0].tool_calls[0].arguments == '{"path": "a.py"}'


@pytest.mark.tier2
def test_coalesce_consecutive_messages_does_not_mutate_caller_tool_calls() -> None:
    """Coalescing consecutive assistant turns must not mutate the input messages' tool_calls lists."""
    config = LLMConfig(base_url="https://api.example.com/v1", api_key="test-key")
    client = LLMClient(config=config)

    first_calls = [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.py"}'}}]
    second_calls = [{"id": "call_2", "type": "function", "function": {"name": "read", "arguments": '{"path": "b.py"}'}}]
    input_messages = [
        {"role": "assistant", "content": "one", "tool_calls": first_calls},
        {"role": "assistant", "content": "two", "tool_calls": second_calls},
    ]

    coalesced = client._coalesce_consecutive_messages(input_messages)
    assert len(coalesced) == 1
    assert len(coalesced[0]["tool_calls"]) == 2
    assert len(first_calls) == 1


@pytest.mark.tier2
def test_build_payload_responses_api_with_xml_tools_injects_into_input() -> None:
    """OpenRouter Responses API with tool_mode='xml' must inject tools into input, not a stray messages key."""
    config = LLMConfig(
        base_url="https://openrouter.ai/api/v1",
        api_key="test-key",
        model="openai/gpt-4o",
        tool_mode="xml",
        use_responses_api=True,
    )
    client = LLMClient(config=config)
    provider_context = client._make_provider_context()
    tools = [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {}}}]

    payload = client._build_payload(
        provider_context,
        [{"role": "system", "content": "Sys"}, {"role": "user", "content": "Hi"}],
        tools,
        enable_cache_control=False,
        tool_choice="auto",
    )

    assert "messages" not in payload
    assert "input" in payload
    assert "<tools>" in payload["input"][0]["content"][0]["text"]


@pytest.mark.tier2
def test_deepinfra_xml_tool_mode_does_not_leave_orphaned_tool_messages() -> None:
    """When use_xml_tools strips tool_calls on DeepInfra, paired role='tool' messages must not be left orphaned."""
    config = LLMConfig(
        base_url="https://api.deepinfra.com/v1/openai",
        api_key="test-key",
        model="mistralai/Mistral-7B-Instruct-v0.2",
        tool_mode="xml",
    )
    client = LLMClient(config=config)
    provider_context = client._make_provider_context()
    messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Read file"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read", "content": "contents"},
        {"role": "assistant", "content": "Done"},
    ]

    sanitized = client._sanitize_messages(
        messages,
        is_local=provider_context.is_local,
        is_direct_anthropic=provider_context.is_direct_anthropic,
        is_openrouter=provider_context.is_openrouter,
        is_deepinfra=provider_context.is_deepinfra,
        use_responses_api=provider_context.use_responses_api,
        use_xml_tools=provider_context.use_xml_tools,
    )

    assert all(message.get("role") != "tool" for message in sanitized)
    assert [message["role"] for message in sanitized] == ["system", "user", "assistant"]
