"""Ring-2 regression tests for MemoryStore lifecycle and SSE stream parser edge cases (#7, #16)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from httpx_sse import ServerSentEvent

from dendrophis.events import DoneEvent, ReasoningDeltaEvent, TextDeltaEvent, ToolCallStartEvent
from dendrophis.llm.stream import _flush_parsing_buffers, flush_stream_eof, parse_sse_event
from dendrophis.llm.tag_parser import _run_tag_state_machine
from dendrophis.memory.memory import MemoryStore

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_memory,
]


def test_memory_store_embedder_replacement_and_synchronized_reopen(tmp_path: Path) -> None:
    """Replacing embedder closes the old one; close() clears open connections and allows safe reopen."""
    first_embedder = MagicMock()
    second_embedder = MagicMock()
    store = MemoryStore(db_path=tmp_path / "memory.db", embedder=first_embedder)

    # Replacing embedder closes the prior embedder.
    store.embedder = second_embedder
    first_embedder.close.assert_called_once()
    second_embedder.close.assert_not_called()

    # close() clears tracked connections and bumps generation so reopen gets a fresh connection.
    previous_conn = store._get_thread_connection()
    previous_gen = store._conn_generation
    store.close()
    second_embedder.close.assert_called_once()
    assert len(store._open_connections) == 0
    assert store._conn_generation == previous_gen + 1

    reopened_conn = store._get_thread_connection()
    assert reopened_conn is not previous_conn
    assert reopened_conn in store._open_connections
    store.close()


def test_stream_flush_resets_thinking_mode_and_eof_handles_empty_tool_mode() -> None:
    """Flushing resets mode='thinking' to 'text'; EOF emits DoneEvent for empty tool_calling/recovering."""
    events: list[object] = []
    state = {"mode": "thinking", "buffer": "", "pending": "partial thought"}
    _flush_parsing_buffers(state, {}, events)
    assert state["mode"] == "text"
    assert any(isinstance(item, ReasoningDeltaEvent) and item.delta == "partial thought" for item in events)

    eof_tool_events, _, _ = flush_stream_eof({}, {"mode": "tool_calling", "buffer": "", "pending": ""})
    assert [type(item) for item in eof_tool_events] == [DoneEvent]
    assert eof_tool_events[0].finish_reason == "tool_calls"

    eof_split_events, _, _ = flush_stream_eof({}, {"mode": "text", "recovering_split_thought": True})
    assert [type(item) for item in eof_split_events] == [DoneEvent]
    assert eof_split_events[0].finish_reason == "stop"


def test_stream_whitespace_does_not_disarm_duplicate_reasoning_guard_and_silent_responses_api() -> None:
    """Whitespace text delta keeps reasoning_parts intact; silent response.* skips chat fallback."""
    # 1. Silent Responses API event must not fall through into choices parsing.
    silent_chunk = {
        "type": "response.created",
        "choices": [{"delta": {"content": "should not leak"}}],
    }
    silent_events, _, _ = parse_sse_event(
        ServerSentEvent(event="message", data=json.dumps(silent_chunk)),
        {},
        {"mode": "text", "buffer": "", "pending": ""},
    )
    assert silent_events == []

    # 2. Leading newline after reasoning must not disarm Guard 1 duplicate suppression.
    thought_text = "This is a long chain of reasoning text exceeding twenty chars."
    in_progress: dict = {}
    state: dict = {"mode": "text", "buffer": "", "pending": ""}

    reasoning_chunk = {"choices": [{"delta": {"reasoning_content": thought_text}}]}
    _, in_progress, state = parse_sse_event(
        ServerSentEvent(event="message", data=json.dumps(reasoning_chunk)),
        in_progress,
        state,
    )
    _, in_progress, state = parse_sse_event(
        ServerSentEvent(event="message", data=json.dumps({"choices": [{"delta": {"content": "\n"}}]})),
        in_progress,
        state,
    )
    assert "reasoning_parts" in state
    dup_events, _, _ = parse_sse_event(
        ServerSentEvent(event="message", data=json.dumps({"choices": [{"delta": {"content": thought_text}}]})),
        in_progress,
        state,
    )
    assert not any(isinstance(item, TextDeltaEvent) for item in dup_events)


def test_stream_tool_calls_flush_pending_and_exit_thinking_mode() -> None:
    """Structured tool_calls delta flushes pending text and clears inline_code/thinking mode."""
    state: dict = {
        "mode": "thinking",
        "buffer": "",
        "pending": "leftover",
        "inline_code": True,
        "expected_close": "</think>",
    }
    chunk = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "id": "tc-1", "function": {"name": "read", "arguments": "{}"}},
                    ]
                }
            }
        ]
    }
    events, _, updated_state = parse_sse_event(
        ServerSentEvent(event="message", data=json.dumps(chunk)),
        {},
        state,
    )
    assert any(isinstance(item, ReasoningDeltaEvent) and item.delta == "leftover" for item in events)
    assert any(isinstance(item, ToolCallStartEvent) and item.id == "tc-1" for item in events)
    assert updated_state["mode"] == "text"
    assert "inline_code" not in updated_state
    assert "expected_close" not in updated_state


def test_tag_parser_warns_on_unknown_mode(caplog: pytest.LogCaptureFixture) -> None:
    events: list[object] = []
    state = {"mode": "bogus", "buffer": "", "pending": ""}
    with caplog.at_level(logging.WARNING, logger="dendrophis.llm.tag_parser"):
        _run_tag_state_machine("hello", state, events)
    assert state["mode"] == "text"
    assert any("Unknown tag parser mode" in record.message for record in caplog.records)
