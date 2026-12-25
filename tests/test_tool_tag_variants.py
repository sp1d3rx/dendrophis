"""Recover tool calls from near-miss envelope tags the model occasionally emits.

Live oMLX sessions showed the model sometimes hallucinating envelope syntax as
plain text instead of the exact <tool_call>...</tool_call> format, e.g.:
  <tool_call> {"name": "read", ...} </tool_calls>   (plural close tag)
  <tool_use> {"name": "read", ...} </tool_use>
  <tool_result> {"name": "read", ...} </tool_result>
Those passed through as text -> finish=stop with zero tool calls -> the turn
ends with no action. The parser must treat these variants as envelope tags so
the JSON payload inside still resolves to a real tool call.
"""

from __future__ import annotations

import json

import pytest

from dendrophis.events import ToolCallDoneEvent
from dendrophis.llm.stream import parse_sse_event
from dendrophis.llm.tag_parser import parse_text_tool_calls

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
]


def make_sse(payload: str, event_id: str):
    from httpx_sse import ServerSentEvent

    return ServerSentEvent(event="message", data=payload, id=event_id)


HALLUCINATED = [
    '<tool_call> {"name": "read", "arguments": {"file_path": "pyproject.toml"}} </tool_calls>',
    '<tool_use> {"name": "read", "arguments": {"file_path": "configs/omlx.yaml"}} </tool_use>',
    '<tool_result> {"name": "read", "arguments": {"file_path": "dendrophis/config/loader.py"}} </tool_result>',
]


def test_batch_parse_recovers_variant_tags() -> None:
    for text in HALLUCINATED:
        calls = parse_text_tool_calls(text)
        assert len(calls) == 1, f"expected 1 call from {text!r}, got {calls}"
        assert calls[0].name == "read"
        assert json.loads(calls[0].arguments) == {"file_path": json.loads(calls[0].arguments)["file_path"]}


def test_streaming_parse_recovers_variant_tags() -> None:
    for text in HALLUCINATED:
        content_event = make_sse(json.dumps({"choices": [{"delta": {"content": text}}]}), "1")
        finish_event = make_sse(json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}), "2")

        in_progress: dict = {}
        state = None
        events, in_progress, state = parse_sse_event(content_event, in_progress, state)
        events2, in_progress, state = parse_sse_event(finish_event, in_progress, state)
        done = [e for e in (*events, *events2) if isinstance(e, ToolCallDoneEvent)]
        event_names = [type(e).__name__ for e in events + events2]
        assert len(done) == 1, f"expected 1 ToolCallDoneEvent from {text!r}, got {event_names}"
        assert done[0].tool_call.name == "read"


def test_proper_tags_still_work() -> None:
    text = "<tool_call><function=read><parameter=file_path>pyproject.toml</parameter></function></tool_call>"
    calls = parse_text_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "read"
    assert json.loads(calls[0].arguments) == {"file_path": "pyproject.toml"}
