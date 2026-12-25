"""Code fences (```) must suppress tag detection inside them, in both modes.

Live oMLX sessions showed the model ending its reasoning early when it quoted
a close tag inside a ```python fence in its thinking: the parser only treated
1-2 backtick runs as inline code, so a 3+ fence did not protect the tag scan.
Likewise, a <tool_call>-looking string inside a fenced code block in visible
text must not start tool-call parsing.
"""

from __future__ import annotations

import json

import pytest
from httpx_sse import ServerSentEvent

from dendrophis.events import ReasoningDeltaEvent, TextDeltaEvent, ToolCallDoneEvent
from dendrophis.llm.stream import parse_sse_event

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
]


def run_stream(text: str, chunk_size: int = 7):
    in_progress: dict = {}
    state = None
    events = []
    for i in range(0, len(text), chunk_size):
        ev = ServerSentEvent(
            event="message",
            data=json.dumps({"choices": [{"delta": {"content": text[i : i + chunk_size]}}]}),
            id=str(i),
        )
        evs, in_progress, state = parse_sse_event(ev, in_progress, state)
        events.extend(evs)
    done = ServerSentEvent(
        event="message",
        data=json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        id="done",
    )
    evs, in_progress, state = parse_sse_event(done, in_progress, state)
    events.extend(evs)
    return events


def channels(events):
    reasoning = "".join(e.delta for e in events if isinstance(e, ReasoningDeltaEvent))
    visible = "".join(e.delta for e in events if isinstance(e, TextDeltaEvent))
    return reasoning, visible


OPEN = "<|channel|>thought\n"
CLOSE = "<|channel|>"


def test_channel_pipe_tags_recognized() -> None:
    reasoning, visible = channels(run_stream(OPEN + "abc" + CLOSE + "def"))
    assert reasoning == "abc"
    assert visible == "def"


def test_fence_inside_thinking_does_not_end_reasoning() -> None:
    text = OPEN + "think\n```python\nprint('" + CLOSE + "')\n```\nmore thought\n" + CLOSE + "ANSWER"
    reasoning, visible = channels(run_stream(text))
    assert reasoning == "think\n```python\nprint('" + CLOSE + "')\n```\nmore thought\n"
    assert visible == "ANSWER"


def test_plain_thinking_still_closes() -> None:
    reasoning, visible = channels(run_stream(OPEN + "a\nb\n" + CLOSE + "ANSWER"))
    assert reasoning == "a\nb\n"
    assert visible == "ANSWER"


def test_inline_code_still_suppresses_close_tag() -> None:
    reasoning, visible = channels(run_stream(OPEN + "think `" + CLOSE + "` more\n" + CLOSE + "ANSWER"))
    assert reasoning == "think `" + CLOSE + "` more\n"
    assert visible == "ANSWER"


def test_fence_in_visible_text_does_not_start_tool_calling() -> None:
    text = 'Here is an example:\n```\n<tool_call> {"name": "read", "arguments": {}} </tool_call>\n```\ndone'
    events = run_stream(text)
    _, visible = channels(events)
    assert not any(isinstance(e, ToolCallDoneEvent) for e in events)
    assert visible == text


def test_unclosed_fence_flushes_as_single_channel() -> None:
    # An unclosed ``` swallows the rest (markdown semantics); at EOS the held
    # tail must still be flushed, not lost.
    text = OPEN + "think\n```python\nx = 1\nmore thought\n"
    events = run_stream(text)
    reasoning, visible = channels(events)
    assert "x = 1" in reasoning
    assert visible == ""
