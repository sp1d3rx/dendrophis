"""Recovery from oMLX's incomplete_tool_call stream failure.

oMLX (master) fails the whole stream with code=incomplete_tool_call when the
model's tool-call envelope is cut off at end of stream (usually max_tokens)
and no complete call was produced — the withheld tail is never recovered as
content. The raw stream therefore ends in ErrorEvent with no TurnResult.
ChatOrchestrator must not end the turn dead in that case: it should nudge the
model to retry (bounded), so the user doesn't have to type "continue".

Covered:
1. A single truncated-call error mid-turn is recovered: the loop appends a
   recovery user message and streams again instead of returning.
2. Persistent truncation is bounded (max 2 recoveries per turn), then the
   turn ends instead of looping forever.
3. _is_truncated_tool_call_error matches oMLX's error wordings (HTTP 500 body
   and SSE error chunk) and rejects unrelated errors.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dendrophis.config.schema import DendrophisConfig, LLMConfig
from dendrophis.events import ErrorEvent, ToolCall, TurnResult, WaitingForInputEvent
from dendrophis.session.chat import ChatOrchestrator, _is_truncated_tool_call_error

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_session,
]
OMLX_HTTP_500 = (
    "HTTP 500 from http://127.0.0.1:8000/v1/chat/completions - "
    "Model output contains an unrecoverable tool call. "
    "Previously delivered tool calls must not be executed again on retry."
)
OMLX_SSE_ERROR = "Model output contains an unrecoverable tool call. code=incomplete_tool_call"


class _Recorder:
    def __init__(self) -> None:
        self.events: list = []

    def publish(self, event) -> None:
        self.events.append(event)


class _FakeContext:
    def __init__(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": "sys"}]
        self.token_count = 100

    def append_user(self, text: str, images=None) -> None:
        self.messages.append({"role": "user", "content": text})

    def append_assistant(self, content, tool_calls=None, reasoning_content=None) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def append_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": tool_call_id, "name": name, "content": content})

    def get_messages_for_api(self) -> list[dict]:
        return list(self.messages)

    def get_turn_count(self) -> int:
        return 1

    def needs_compaction(self) -> bool:
        return False

    @property
    def token_pct(self) -> float:
        return 0.1


class _FakeExecutor:
    async def execute(self, tool_calls):
        return [SimpleNamespace(tool_call_id=call.id, name=call.name, content='{"ok": true}') for call in tool_calls]


class _TruncatingLLM:
    """Fails the first `error_rounds` calls with oMLX's incomplete_tool_call
    error, then yields one tool-call turn, then a final stop turn."""

    def __init__(self, error_rounds: int) -> None:
        self.error_rounds = error_rounds
        self.calls = 0

    async def stream_chat(self, messages, tools=None, enable_cache_control=False):
        self.calls += 1
        if self.calls <= self.error_rounds:
            yield ErrorEvent(message=OMLX_HTTP_500)
            return
        if self.calls == self.error_rounds + 1:
            yield TurnResult(
                text="",
                reasoning="",
                tool_calls=[ToolCall(index=0, id="call_1", name="read", arguments='{"path": "x"}')],
                finish_reason="tool_calls",
            )
        else:
            yield TurnResult(text="done", reasoning="", tool_calls=[], finish_reason="stop")


class _AlwaysTruncatingLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def stream_chat(self, messages, tools=None, enable_cache_control=False):
        self.calls += 1
        yield ErrorEvent(message=OMLX_SSE_ERROR)


def _config() -> DendrophisConfig:
    cfg = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
    cfg.caching.enabled = False
    return cfg


def _orchestrator(recorder: _Recorder, context: _FakeContext, llm) -> ChatOrchestrator:
    return ChatOrchestrator(
        context=context,
        llm=llm,
        stats=MagicMock(),
        config=_config(),
        event_bus=recorder,
        understanding_detector=None,
        tool_registry=None,
        tool_executor_session=_FakeExecutor(),
        skill_manager=None,
        compactor=None,
    )


@pytest.mark.anyio
async def test_truncated_tool_call_is_recovered_with_retry_nudge() -> None:
    """One incomplete_tool_call error must not end the turn: the orchestrator
    appends a recovery user message and streams again."""
    recorder = _Recorder()
    context = _FakeContext()
    llm = _TruncatingLLM(error_rounds=1)

    await _orchestrator(recorder, context, llm).send_message("go")

    # error round + recovery round (tool call) + final stop round
    assert llm.calls == 3, f"expected 3 stream calls (error, retry, stop), got {llm.calls}"
    recovery_messages = [m for m in context.messages if m["role"] == "user" and "cut off mid-stream" in m["content"]]
    assert len(recovery_messages) == 1, "expected exactly one recovery nudge appended to context"
    assert any(isinstance(e, WaitingForInputEvent) for e in recorder.events)


@pytest.mark.anyio
async def test_persistent_truncation_is_bounded() -> None:
    """If every stream fails with incomplete_tool_call, recovery is capped at
    max_truncation_recoveries (2) and the turn then ends."""
    recorder = _Recorder()
    context = _FakeContext()
    llm = _AlwaysTruncatingLLM()

    await _orchestrator(recorder, context, llm).send_message("go")

    assert llm.calls == 3, f"expected 1 initial + 2 recovery calls, got {llm.calls}"
    recovery_messages = [m for m in context.messages if m["role"] == "user" and "cut off mid-stream" in m["content"]]
    assert len(recovery_messages) == 2
    assert any(isinstance(e, WaitingForInputEvent) for e in recorder.events)


def test_is_truncated_tool_call_error_matching() -> None:
    assert _is_truncated_tool_call_error(OMLX_HTTP_500)
    assert _is_truncated_tool_call_error(OMLX_SSE_ERROR)
    assert _is_truncated_tool_call_error('{"error": {"message": "...", "code": "incomplete_tool_call"}}')
    assert not _is_truncated_tool_call_error("Request timed out")
    assert not _is_truncated_tool_call_error("HTTP 500 from http://x/v1/chat/completions - internal boom")
    assert not _is_truncated_tool_call_error("")
