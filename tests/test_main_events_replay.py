"""Behavior-pinning tests for MainScreenEventHandler replay + screen-push logic.

These pin the extracted helpers from the 2026-10-20 maintainability pass:
- _replay_context / _replay_assistant_message / _replay_tool_message / _message_text
- _push_screen_later (factory runs at push time, not schedule time)
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dendrophis.ui.screens.main_events import MainScreenEventHandler

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_ui,
]


class FakeDebug:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, line: str) -> None:
        self.lines.append(line)


class FakeChat:
    """Records every ChatView call made by the replay logic."""

    keep_window = 8
    max_scrollback = 200

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def add_user_message(self, content: str) -> None:
        self.calls.append(("user", content))

    def start_assistant_message(self, model_id: str = "", loading: bool = True) -> None:
        self.calls.append(("assistant_start", loading))

    def append_reasoning_delta(self, reasoning: str) -> None:
        self.calls.append(("reasoning", reasoning))

    def append_text_delta(self, text: str) -> None:
        self.calls.append(("text", text))

    def add_tool_status(
        self,
        tool_name: str,
        description: str,
        arguments: str,
        index: int,
        tool_call_id: str | None = None,
    ) -> None:
        self.calls.append(("tool_status", tool_name, arguments, index, tool_call_id))

    def finish_assistant_message(self) -> None:
        self.calls.append(("assistant_finish",))

    def remove_retry_status(self) -> None:
        self.calls.append(("retry_removed",))

    def add_tool_result(
        self,
        name: str,
        content: str,
        description: str,
        arguments: str,
        consecutive_failures: int,
        tool_call_id: str | None = None,
    ) -> None:
        self.calls.append(("tool_result", name, content, arguments, consecutive_failures, tool_call_id))

    def add_system_message(self, content: str) -> None:
        self.calls.append(("system", content))

    def add_tool_placeholder(self, index: int, tool_name: str, tool_call_id: str | None = None) -> None:
        self.calls.append(("tool_placeholder", index, tool_name, tool_call_id))

    def update_tool_call_progress(self, index: int, token_estimate: int) -> None:
        self.calls.append(("tool_progress", index, token_estimate))

    def update_tool_call_generating(self, index: int, elapsed_seconds: float) -> None:
        self.calls.append(("tool_generating", index, elapsed_seconds))

    def show_generating_status(self, silent_seconds: float) -> None:
        self.calls.append(("generating_shown", round(silent_seconds)))

    def hide_generating_status(self) -> None:
        self.calls.append(("generating_hidden",))

    def add_flattened_message(self, widget) -> None:
        self.calls.append(("flattened", widget))

    def snap_to_latest(self) -> None:
        self.calls.append(("snap_to_latest",))


def make_host(messages: list) -> MainScreenEventHandler:
    """Build a mixin instance without running __init__ (it's a mixin)."""
    host = MainScreenEventHandler.__new__(MainScreenEventHandler)
    host._session = SimpleNamespace(context=SimpleNamespace(messages=messages, transcript=messages))
    host._debug_widget = FakeDebug()
    return host


def test_replay_mixed_conversation_order_and_tool_matching() -> None:
    messages = [
        {"role": "system", "content": "you are dex"},
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": "let me check",
            "reasoning_content": "thinking...",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}},
                {"id": "call_2", "function": {"name": "read", "arguments": '{"path": "a.py"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "bash", "content": "file.txt"},
        {"role": "tool", "tool_call_id": "call_2", "name": "read", "content": "print(1)"},
    ]
    host = make_host(messages)
    chat = FakeChat()
    host._replay_context(chat)

    assert chat.calls == [
        ("system", "you are dex"),
        ("user", "hello"),
        ("assistant_start", False),
        ("reasoning", "thinking..."),
        ("text", "let me check"),
        ("tool_status", "bash", '{"cmd": "ls"}', 0, "call_1"),
        ("tool_status", "read", '{"path": "a.py"}', 1, "call_2"),
        ("assistant_finish",),
        ("tool_result", "bash", "file.txt", '{"cmd": "ls"}', 0, "call_1"),
        ("tool_result", "read", "print(1)", '{"path": "a.py"}', 0, "call_2"),
        ("snap_to_latest",),
    ]
    assert host._debug_widget.lines == []


def test_replay_prefers_transcript_over_working_set() -> None:
    """Scroll-back replays the full-fidelity transcript, not the pruned working set."""
    working_set = [{"role": "user", "content": "[TOOL:bash] stubbed working set"}]
    transcript = [{"role": "user", "content": "full original content"}]
    host = MainScreenEventHandler.__new__(MainScreenEventHandler)
    host._session = SimpleNamespace(context=SimpleNamespace(messages=working_set, transcript=transcript))
    host._debug_widget = FakeDebug()
    chat = FakeChat()

    host._replay_context(chat)

    assert chat.calls == [("user", "full original content"), ("snap_to_latest",)]


def test_replay_tool_result_without_pending_call_uses_empty_arguments() -> None:
    messages = [
        {"role": "tool", "tool_call_id": "call_orphan", "name": "bash", "content": "orphan result"},
    ]
    host = make_host(messages)
    chat = FakeChat()
    host._replay_context(chat)

    assert chat.calls == [("tool_result", "bash", "orphan result", "", 0, "call_orphan"), ("snap_to_latest",)]


def test_replay_tool_result_reads_raw_content_not_list_joined() -> None:
    # Tool results keep the raw content value (original behavior); only
    # user/assistant/system messages go through _message_text list-joining.
    messages = [
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": ["raw", "list"]},
    ]
    host = make_host(messages)
    chat = FakeChat()
    host._replay_context(chat)

    assert chat.calls == [("tool_result", "bash", ["raw", "list"], "", 0, "c1"), ("snap_to_latest",)]


def test_replay_malformed_message_is_logged_and_replay_continues() -> None:
    messages = [
        "garbage-not-a-dict",
        {"role": "user", "content": "still works"},
    ]
    host = make_host(messages)
    chat = FakeChat()
    host._replay_context(chat)

    assert ("user", "still works") in chat.calls
    assert any(line.startswith("MESSAGE REPLAY ERROR: AttributeError") for line in host._debug_widget.lines)
    assert any(line.startswith("TRACEBACK:") for line in host._debug_widget.lines)


def test_replay_flattens_messages_beyond_keep_window() -> None:
    """Inside the scrollback window but past the keep-window: flattened, not live."""
    messages = [{"role": "user", "content": f"msg {index}"} for index in range(11)]
    host = make_host(messages)
    chat = FakeChat()

    host._replay_context(chat)

    flattened = [call for call in chat.calls if call[0] == "flattened"]
    live = [call for call in chat.calls if call[0] == "user"]
    assert len(flattened) == 3
    assert [call[1] for call in live] == [f"msg {index}" for index in range(3, 11)]
    assert chat.calls[-1] == ("snap_to_latest",)


def test_replay_skips_messages_beyond_scrollback() -> None:
    """Older than the scrollback window: not mounted at all."""
    messages = [{"role": "user", "content": f"msg {index}"} for index in range(10)]
    host = make_host(messages)
    chat = FakeChat()
    chat.max_scrollback = 5

    host._replay_context(chat)

    assert [call[1] for call in chat.calls if call[0] == "user"] == [f"msg {index}" for index in range(5, 10)]
    assert not any(call[0] == "flattened" for call in chat.calls)


def test_replay_flattened_tool_result_matches_arguments_across_window() -> None:
    """Tool-call tracking spans the whole transcript, not just the live window."""
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "bash", "arguments": '{"cmd": "ls"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "file.txt"},
        {"role": "user", "content": "latest"},
    ]
    host = make_host(messages)
    chat = FakeChat()
    chat.keep_window = 1  # only the final user message stays live

    host._replay_context(chat)

    flattened = [call[1] for call in chat.calls if call[0] == "flattened"]
    assert len(flattened) == 2
    tool_widget = flattened[1]
    group = tool_widget.content
    plain_texts = [renderable.plain for renderable in group.renderables if hasattr(renderable, "plain")]
    assert any("ls" in text for text in plain_texts)
    assert any("file.txt" in text for text in plain_texts)


def test_message_text_variants() -> None:
    mt = MainScreenEventHandler._message_text
    assert mt({"content": "plain"}) == "plain"
    assert mt({"content": None}) == ""
    assert mt({}) == ""
    assert mt({"content": [{"text": "a"}, "junk", {"text": "b"}]}) == "a b"
    assert mt({"content": [{"text": "only"}]}) == "only"


class FakeApp:
    def __init__(self) -> None:
        self.pushed: list = []

    def push_screen(self, screen) -> None:
        self.pushed.append(screen)


class FakeScreen:
    pass


def test_push_screen_later_constructs_at_push_time_not_schedule_time() -> None:
    host = MainScreenEventHandler.__new__(MainScreenEventHandler)
    host.app = FakeApp()
    scheduled: list = []
    host.call_later = scheduled.append

    constructed: list = []

    def factory() -> FakeScreen:
        constructed.append(1)
        return FakeScreen()

    host._push_screen_later(factory)
    assert constructed == []  # NOT constructed at schedule time
    assert len(scheduled) == 1

    scheduled[0]()  # simulate the UI-thread callback
    assert constructed == [1]
    assert len(host.app.pushed) == 1
    assert isinstance(host.app.pushed[0], FakeScreen)


def test_dead_noop_handlers_removed() -> None:
    # _on_tool_call_delta used to be a dead no-op; it now drives the live
    # tool-call token progress display (see test_tool_call_delta_*).
    assert not hasattr(MainScreenEventHandler, "_on_tool_execution_finished")


def test_tool_call_delta_shows_live_token_count_and_resets_per_stream() -> None:
    from collections import deque

    from dendrophis.events import (
        StreamingStartedEvent,
        ToolCallDeltaEvent,
        ToolCallStartEvent,
    )
    from dendrophis.ui.widgets.chat_view import ChatView

    host = MainScreenEventHandler.__new__(MainScreenEventHandler)
    host._session = SimpleNamespace(config=SimpleNamespace(llm=SimpleNamespace(model="test-model")))
    host._debug_widget = FakeDebug()
    host._input_queue = deque()
    host._tool_call_stream_tokens = {}
    host._tool_call_started_at = {}
    host._tool_call_generating_timers = {}
    host._tool_call_saw_delta = set()
    host._last_stream_activity = 0.0
    host._silence_watchdog = None
    host.set_interval = lambda interval, callback: object()  # no-op timer
    fake_chat = FakeChat()

    class FakeInputBar:
        def set_streaming(self, _value: bool) -> None:  # no-op
            pass

    host.query = lambda _widget_type: []
    host.query_one = lambda widget_type: fake_chat if widget_type is ChatView else FakeInputBar()

    host._on_streaming_started(StreamingStartedEvent(user_message="write a file"))
    # Regression pin: streaming start must create the assistant bubble, else all
    # deltas/placeholders are dropped and the UI looks hung until tool-call done.
    assert ("assistant_start", True) in fake_chat.calls
    host._on_tool_call_start(ToolCallStartEvent(index=0, id="call_1", name="write_file"))

    host._on_tool_call_delta(ToolCallDeltaEvent(index=0, arguments_delta='{"path": "big.py", "content": "' + "x" * 400))
    progress_calls = [call for call in fake_chat.calls if call[0] == "tool_progress"]
    assert len(progress_calls) == 1
    assert progress_calls[0][1] == 0  # index forwarded
    first_count = progress_calls[0][2]
    assert first_count > 0

    # Further deltas accumulate upward.
    host._on_tool_call_delta(ToolCallDeltaEvent(index=0, arguments_delta='"}' + "y" * 400))
    progress_calls = [call for call in fake_chat.calls if call[0] == "tool_progress"]
    assert progress_calls[-1][2] > first_count

    # A new stream resets the per-index counters (indices restart at 0 each turn).
    host._on_streaming_started(StreamingStartedEvent(user_message="again"))
    host._on_tool_call_delta(ToolCallDeltaEvent(index=0, arguments_delta="hi"))
    progress_calls = [call for call in fake_chat.calls if call[0] == "tool_progress"]
    assert progress_calls[-1][2] < first_count


def test_all_screen_push_handlers_use_shared_helper() -> None:
    import inspect

    for name in (
        "_on_tool_confirmation_request",
        "_on_multiple_choice_request",
        "_on_edit_proposal",
        "_on_write_proposal",
        "_on_append_proposal",
        "_on_python_exec_proposal",
        "_on_primer_screen_request",
    ):
        source = inspect.getsource(getattr(MainScreenEventHandler, name))
        assert "_push_screen_later" in source, f"{name} does not use the shared helper"
        assert "call_later" not in source.replace("_push_screen_later", ""), f"{name} still calls call_later directly"
        assert "push_screen" not in source.replace("_push_screen_later", ""), f"{name} still pushes screens directly"


def test_compaction_events_rendered_as_inline_tool_calls() -> None:
    from dendrophis.events import (
        CompactionCompletedEvent,
        CompactionFailedEvent,
        CompactionStartedEvent,
    )
    from dendrophis.ui.widgets.chat.formatting import _format_tool_args

    host = make_host([])
    fake_chat = FakeChat()
    host.query_one = lambda _widget_type: fake_chat

    host._on_compaction_started(CompactionStartedEvent(original_token_count=112345, threshold=0.85))
    assert len(fake_chat.calls) == 1
    status_call = fake_chat.calls[0]
    assert status_call[0] == "tool_status"
    assert status_call[1] == "compact_context"
    compaction_call_id = status_call[4]
    assert compaction_call_id is not None
    assert compaction_call_id.startswith("compact_")
    assert "112,345 tokens" in _format_tool_args("compact_context", status_call[2])

    host._on_compaction_completed(
        CompactionCompletedEvent(
            previous_token_count=112345,
            new_token_count=42100,
            tokens_reclaimed=70245,
            summary="Compacted summary text",
        )
    )
    assert len(fake_chat.calls) == 2
    result_call = fake_chat.calls[1]
    assert result_call[0] == "tool_result"
    assert result_call[1] == "compact_context"
    assert result_call[2] == "Compacted summary text"
    assert result_call[4] == 0
    assert result_call[5] == compaction_call_id
    formatted_result = _format_tool_args("compact_context", result_call[3], result_call[2])
    assert "112,345 → 42,100" in formatted_result
    assert "-70,245 reclaimed" in formatted_result

    host._on_compaction_started(CompactionStartedEvent(original_token_count=50000, threshold=0.85))
    second_call_id = fake_chat.calls[2][4]
    host._on_compaction_failed(CompactionFailedEvent(reason="No messages to compact"))
    failed_call = fake_chat.calls[3]
    assert failed_call[0] == "tool_result"
    assert failed_call[1] == "compact_context"
    assert failed_call[2] == "No messages to compact"
    assert failed_call[4] == 1
    assert failed_call[5] == second_call_id
    assert "No messages to compact" in _format_tool_args("compact_context", failed_call[3])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_assistant_message_progress_relabel_uses_stored_tool_name() -> None:
    from dendrophis.ui.widgets.chat_view import AssistantMessage

    class FakeStatus:
        def __init__(self) -> None:
            self.text = ""

        def update(self, text: str) -> None:
            self.text = text

    bubble = AssistantMessage.__new__(AssistantMessage)
    bubble._finalized = False
    bubble._tool_status_by_index = {0: FakeStatus()}
    bubble._tool_names_by_index = {0: "write_file"}

    bubble.update_tool_call_progress(0, 1234)
    assert "write_file" in bubble._tool_status_by_index[0].text
    assert "1,234" in bubble._tool_status_by_index[0].text

    # Generating fallback label
    bubble.update_tool_call_generating(0, 12.0)
    assert "write_file" in bubble._tool_status_by_index[0].text
    assert "generating (12s)" in bubble._tool_status_by_index[0].text

    # Unknown index or finalized bubble: no-op, no crash.
    bubble.update_tool_call_progress(99, 10)
    bubble._finalized = True
    bubble.update_tool_call_progress(0, 99)
    assert "99" not in bubble._tool_status_by_index[0].text


def test_tool_call_start_starts_generating_timer_and_delta_cancels_it() -> None:
    """oMLX-style single-chunk tool calls: timer ticks elapsed time; first delta cancels it."""
    from dendrophis.events import ToolCallDeltaEvent, ToolCallStartEvent
    from dendrophis.ui.widgets.chat_view import ChatView

    host = MainScreenEventHandler.__new__(MainScreenEventHandler)
    host._session = SimpleNamespace(config=SimpleNamespace(llm=SimpleNamespace(model="test-model")))
    host._debug_widget = FakeDebug()
    host._tool_call_stream_tokens = {}
    host._tool_call_started_at = {}
    host._tool_call_generating_timers = {}
    host._tool_call_saw_delta = set()
    host._last_stream_activity = 0.0
    host._silence_watchdog = None

    stopped: list = []

    class FakeTimer:
        def stop(self) -> None:
            stopped.append(1)

    host.set_interval = lambda interval, callback: FakeTimer()
    fake_chat = FakeChat()
    host.query_one = lambda widget_type: fake_chat if widget_type is ChatView else None

    host._on_tool_call_start(ToolCallStartEvent(index=0, id="call_1", name="write"))
    assert 0 in host._tool_call_generating_timers
    assert 0 in host._tool_call_started_at

    # First delta cancels the elapsed timer and switches to token count.
    host._on_tool_call_delta(ToolCallDeltaEvent(index=0, arguments_delta='{"a": 1}'))
    assert stopped == [1]
    assert 0 not in host._tool_call_generating_timers
    assert 0 in host._tool_call_saw_delta
    progress_calls = [call for call in fake_chat.calls if call[0] == "tool_progress"]
    assert len(progress_calls) > 0
    assert progress_calls[-1][2] > 0


def test_generating_timer_tick_emits_elapsed_and_done_stops_it() -> None:
    from dendrophis.events import ToolCall, ToolCallDoneEvent, ToolCallStartEvent
    from dendrophis.ui.widgets.chat_view import ChatView

    host = MainScreenEventHandler.__new__(MainScreenEventHandler)
    host._session = SimpleNamespace(config=SimpleNamespace(llm=SimpleNamespace(model="test-model")))
    host._debug_widget = FakeDebug()
    host._tool_call_stream_tokens = {}
    host._tool_call_started_at = {}
    host._tool_call_generating_timers = {}
    host._tool_call_saw_delta = set()
    host._last_stream_activity = 0.0
    host._silence_watchdog = None

    tick_callbacks: list = []
    stopped: list = []

    class FakeTimer:
        def stop(self) -> None:
            stopped.append(1)

    def capture_interval(_interval, callback):
        tick_callbacks.append(callback)
        return FakeTimer()

    host.set_interval = capture_interval
    fake_chat = FakeChat()
    host.query_one = lambda widget_type: fake_chat if widget_type is ChatView else None

    host._on_tool_call_start(ToolCallStartEvent(index=2, id="call_x", name="bash"))
    assert tick_callbacks, "no timer scheduled"

    # Simulate a tick: no delta seen yet -> elapsed-time label.
    tick_callbacks[0]()
    generating_calls = [call for call in fake_chat.calls if call[0] == "tool_generating"]
    assert len(generating_calls) > 0
    assert generating_calls[-1][1] == 2

    # Done event stops the timer and clears tracking.
    host._on_tool_call_done(ToolCallDoneEvent(tool_call=ToolCall(index=2, id="call_x", name="bash")))
    assert stopped == [1]
    assert 2 not in host._tool_call_generating_timers


def test_silence_watchdog_shows_generating_after_threshold_and_hides_on_activity() -> None:
    """Provider-buffered tool calls: no deltas during generation, watchdog ticks."""
    import time
    from collections import deque

    from dendrophis.events import (
        StreamingFinishedEvent,
        StreamingStartedEvent,
        TextDeltaEvent,
    )
    from dendrophis.ui.widgets.chat_view import ChatView

    host = MainScreenEventHandler.__new__(MainScreenEventHandler)
    host._session = SimpleNamespace(config=SimpleNamespace(llm=SimpleNamespace(model="test-model")))
    host._debug_widget = FakeDebug()
    host._input_queue = deque()
    host._tool_call_stream_tokens = {}
    host._tool_call_started_at = {}
    host._tool_call_generating_timers = {}
    host._tool_call_saw_delta = set()
    host._last_stream_activity = 0.0
    host._silence_watchdog = None

    tick_callbacks: list = []
    stopped: list = []

    class FakeTimer:
        def stop(self) -> None:
            stopped.append(1)

    def capture_interval(_interval, callback):
        tick_callbacks.append(callback)
        return FakeTimer()

    host.set_interval = capture_interval
    fake_chat = FakeChat()

    class FakeInputBar:
        def set_streaming(self, _value: bool) -> None:  # no-op
            pass

    host.query = lambda _widget_type: []
    host.query_one = lambda widget_type: fake_chat if widget_type is ChatView else FakeInputBar()

    host._on_streaming_started(StreamingStartedEvent(user_message="write a file"))
    assert host._silence_watchdog is not None
    assert tick_callbacks, "no watchdog scheduled"

    # Recent activity: watchdog hides the indicator.
    host._last_stream_activity = time.monotonic()
    tick_callbacks[0]()
    assert ("generating_hidden",) in fake_chat.calls

    # Long silence (provider buffering the whole tool call): show ticking indicator.
    host._last_stream_activity = time.monotonic() - 5.0
    tick_callbacks[0]()
    shown = [call for call in fake_chat.calls if call[0] == "generating_shown"]
    assert len(shown) > 0
    assert shown[-1][1] >= 4

    # A delta arrives: activity resets, next tick hides the indicator.
    host._on_text_delta(TextDeltaEvent(delta="hi"))
    assert host._last_stream_activity > time.monotonic() - 1.0
    tick_callbacks[0]()
    assert ("generating_hidden",) in fake_chat.calls[-1:]

    # Stream finish: watchdog stopped and indicator hidden.
    host._on_streaming_finished(StreamingFinishedEvent())
    assert stopped == [1]
    assert host._silence_watchdog is None
