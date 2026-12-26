"""Ring-2 regression tests for TUI and ANSI state machines (#20-#23, #25-#26)."""

from __future__ import annotations

import asyncio
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from textual.app import App

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import (
    EventBus,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    StreamingFinishedEvent,
    StreamingStartedEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
)
from dendrophis.ui.ansi.app import AnsiApp, _StreamMode, _StreamState
from dendrophis.ui.ansi.styles import RESET
from dendrophis.ui.screens.main import MainScreen
from dendrophis.ui.screens.tool_confirmation import ToolConfirmationScreen
from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat_view import ChatView, FollowPrompt
from dendrophis.ui.widgets.input_bar import InputBar

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_ui,
]


class _StubContext:
    def __init__(self) -> None:
        self.token_count = 0
        self.token_pct = 0.0
        self.messages: list[dict[str, Any]] = []
        self.transcript: list[dict[str, Any]] = []

    def get_turn_count(self) -> int:
        return 0

    def append_file(self, path: str, content: str) -> None:
        pass


class _StubSession:
    def __init__(self) -> None:
        self.config = DendrophisConfig()
        self.config.ui.sidebar.panels = []
        self.config.caching.pr_enabled = False
        self.context = _StubContext()
        self._skill_manager = None
        self.models: list[Any] = []
        self.models_are_fallback = False
        self.session_id = "12345678abcdef00"
        self.cancelled = False
        self.gate = asyncio.Event()
        self.started_calls: list[str] = []

    def load_project_primer(self) -> None:
        return None

    def cancel_streaming(self) -> None:
        self.cancelled = True

    async def send_message(self, text: str) -> None:
        self.started_calls.append(text)
        await self.gate.wait()


class _MainHarness(App[None]):
    def __init__(self, session: _StubSession, event_bus: EventBus) -> None:
        super().__init__()
        self._stub_session = session
        self._event_bus = event_bus
        self.main_screen: MainScreen | None = None

    def debug_log(self, message: str) -> None:
        pass

    def on_mount(self) -> None:
        self.main_screen = MainScreen(self._stub_session, self._event_bus)
        self.push_screen(self.main_screen)


class _BareApp(App[None]):
    pass


def _make_config_loader(tmp_path: Path) -> ConfigLoader:
    config_file = tmp_path / "dendrophis.yaml"
    memory_db = tmp_path / "memory.db"
    config_file.write_text(
        f'llm:\n  base_url: "http://127.0.0.1:9/v1"\n  api_key: "test-key"\n  model: "test-ansi-model"\n'
        f'ui:\n  mode: ansi\ncaching:\n  enabled: false\n  pr_enabled: false\nmemory_db: "{memory_db}"\n',
        encoding="utf-8",
    )
    return ConfigLoader.load(config_path=str(config_file))


@pytest.fixture(autouse=True)
def _suppress_startup_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(MainScreen, "_show_startup_hint", lambda self: None)


# --- #20: MainScreen streaming lifecycle, watchdog & tool timers ---------------


@pytest.mark.asyncio
async def test_rapid_submit_queues_before_streaming_started_event() -> None:
    """_process_input latches _streaming immediately so rapid second submit queues."""
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = _StubSession()
    harness = _MainHarness(session, event_bus)

    try:
        async with harness.run_test() as pilot:
            await pilot.pause()
            screen = harness.main_screen
            assert screen is not None

            screen.on_input_bar_submitted(InputBar.Submitted(text="first", file_paths=[]))
            assert screen._streaming is True
            assert screen._stream_state == "launching"

            screen.on_input_bar_submitted(InputBar.Submitted(text="second", file_paths=[]))
            assert len(screen._input_queue) == 1
            assert screen._input_queue[0].text == "second"

            event_bus.publish(StreamingFinishedEvent())
            await pilot.pause()
            assert screen._stream_worker is not None  # dispatched queued "second"
            session.gate.set()
            await pilot.pause()
    finally:
        session.gate.set()
        event_bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_parallel_tool_timers_and_streaming_finished_clears_worker() -> None:
    """Delta on tool 0 does not silence tool 1's timer; duplicate index stops prior timer."""
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    session = _StubSession()
    harness = _MainHarness(session, event_bus)

    try:
        async with harness.run_test() as pilot:
            await pilot.pause()
            screen = harness.main_screen
            assert screen is not None

            event_bus.publish(StreamingStartedEvent(user_message="go"))
            event_bus.publish(ToolCallStartEvent(index=0, id="c0", name="read"))
            event_bus.publish(ToolCallStartEvent(index=1, id="c1", name="bash"))
            await pilot.pause()

            first_timer_for_index_1 = screen._tool_call_generating_timers[1]
            # Replace index 1 timer: prior timer must be stopped.
            screen._start_tool_call_generating_timer(1)
            assert screen._tool_call_generating_timers[1] is not first_timer_for_index_1

            # Delta arrives only for index 0; index 1 must still tick.
            event_bus.publish(ToolCallDeltaEvent(index=0, arguments_delta='{"path": "a.py"}'))
            await pilot.pause()
            assert 0 not in screen._tool_call_generating_timers
            assert 1 in screen._tool_call_generating_timers
            assert 1 not in screen._tool_call_saw_delta

            screen._stream_worker = SimpleNamespace(is_finished=True, cancel=lambda: None)
            event_bus.publish(StreamingFinishedEvent())
            await pilot.pause()
            assert screen._streaming is False
            assert screen._stream_worker is None
            assert screen._tool_call_generating_timers == {}
    finally:
        event_bus.shutdown(wait=False)


# --- #21: Textual confirmation modal double-submit & buried cancellation -------


@pytest.mark.asyncio
async def test_confirmation_modal_blocks_double_submit_and_buried_cancel() -> None:
    """Double-submit emits only once; cancelling a buried modal blocks stale submit and dismisses on resume."""
    event_bus = EventBus()
    event_bus.set_event_loop(asyncio.get_running_loop())
    responses: list[ToolConfirmationResponseEvent] = []
    event_bus.subscribe(ToolConfirmationResponseEvent, responses.append)
    session = _StubSession()
    harness = _MainHarness(session, event_bus)

    try:
        async with harness.run_test() as pilot:
            await pilot.pause()
            screen = harness.main_screen
            assert screen is not None

            modal = ToolConfirmationScreen("req-double", "bash", '{"command": "ls"}', event_bus, reason="test")
            await harness.push_screen(modal)
            await pilot.pause()

            # Double-reject must emit only a single response.
            modal.action_dismiss_reject()
            modal.action_dismiss_reject()
            await pilot.pause()
            assert len(responses) == 1
            assert responses[0].approved is False

            # Buried modal cancelled via EventBus must ignore later submit and dismiss on resume.
            buried = ToolConfirmationScreen("req-buried", "bash", '{"command": "pwd"}', event_bus, reason="test")
            await harness.push_screen(buried)
            top_modal = ToolConfirmationScreen("req-top", "read", '{"file_path": "x"}', event_bus, reason="test")
            await harness.push_screen(top_modal)
            await pilot.pause()

            event_bus.publish(ToolConfirmationCancelledEvent(request_id="req-buried"))
            await pilot.pause()
            assert buried._responded is True
            buried.action_dismiss_reject()
            await pilot.pause()
            assert len(responses) == 1  # no stale publish

            # Interrupt dismisses open top confirmation and clears cancelled IDs.
            screen._cancelled_request_ids().append("stale-id")
            screen.action_interrupt()
            await pilot.pause()
            assert not isinstance(harness.screen, ToolConfirmationScreen)
            assert len(screen._cancelled_request_ids()) == 0
    finally:
        event_bus.shutdown(wait=False)


# --- #22: ChatView bounded sticky checks & turn-end respect --------------------


def test_chat_view_sticky_checks_bounded_and_turn_end_respects_scroll_away() -> None:
    """_follow_scroll_end caps sticky re-checks; _force_follow does not yank scrolled-away users."""

    class _MockChat(ChatView):
        def __init__(self) -> None:
            super().__init__()
            self.scroll_calls: list[bool] = []
            self.scheduled = 0

        def _at_bottom(self) -> bool:
            return False

        def scroll_end(self, animate: bool = True, *args, **kwargs) -> None:  # type: ignore[override]
            self.scroll_calls.append(animate)

        def _schedule_follow_check(self) -> None:
            self.scheduled += 1

    chat = _MockChat()
    for _ in range(20):
        chat._follow_scroll_end(force=False)
    assert chat.scheduled == chat._MAX_CONSECUTIVE_STICKY_CHECKS

    # Turn-end force follow must not yank a reader who scrolled away.
    chat.scroll_calls.clear()
    chat.on_mouse_scroll_up(None)  # type: ignore[arg-type]
    assert chat.follow_state == "scrolled_away_clean"
    chat._force_follow()
    assert chat.scroll_calls == []


def test_chat_view_reuses_pending_child_banner_after_clear() -> None:
    """If an old FollowPrompt is still in children after clear(), reuse it instead of duplicating."""

    class _PendingPrompt(FollowPrompt):
        @property
        def is_mounted(self) -> bool:
            return False

    class _BannerChat(ChatView):
        def __init__(self, pending_child: FollowPrompt) -> None:
            super().__init__()
            self._fake_children = [pending_child]
            self.mount_calls = 0

        @property
        def children(self):  # type: ignore[override]
            return self._fake_children

        def _at_bottom(self) -> bool:
            return False

        def mount(self, widget, *args, **kwargs) -> None:  # type: ignore[override]
            self.mount_calls += 1

    existing = _PendingPrompt()
    chat = _BannerChat(existing)
    chat.on_mouse_scroll_up(None)  # type: ignore[arg-type]
    chat._new_output_while_away = True
    chat._follow_scroll_end()
    assert chat._follow_prompt is existing
    assert chat.mount_calls == 0


# --- #23: AssistantMessage streaming tag/code parser & finalize ----------------


class _RecordingBubble(AssistantMessage):
    def __init__(self) -> None:
        super().__init__(model_id="test", loading=False)
        self.reasoning_chunks: list[str] = []
        self.text_chunks: list[str] = []
        self.removed = False

    def _route_reasoning(self, text: str) -> None:
        self.reasoning_chunks.append(text)
        self._has_reasoning = True

    def _route_text(self, text: str) -> None:
        self.text_chunks.append(text)
        self._all_parts.append(text)

    def remove(self) -> None:  # type: ignore[override]
        self.removed = True

    def remove_loading(self) -> None:
        pass

    def hide_generating(self) -> None:
        pass


def test_assistant_message_backticks_inside_think_and_split_fence() -> None:
    """Backticks inside <think> stay in reasoning; split ``` enters fence mode."""
    bubble = _RecordingBubble()
    bubble._process_delta("<think>check `foo` and ```py\nx=1\n```</think>visible")
    assert "".join(bubble.reasoning_chunks) == "check `foo` and ```py\nx=1\n```"
    assert "".join(bubble.text_chunks) == "visible"

    split_bubble = _RecordingBubble()
    split_bubble._process_delta("before ``")
    split_bubble._process_delta("`python\nprint(1)\n``")
    split_bubble._process_delta("`\nafter")
    assert split_bubble._code_state is None
    assert "".join(split_bubble.text_chunks) == "before ```python\nprint(1)\n```\nafter"


def test_assistant_message_unclosed_backtick_resets_at_newline_and_tool_prose_preserved() -> None:
    """Unclosed inline backtick resets at newline; unclosed prose <tool_call> is kept."""
    bubble = _RecordingBubble()
    bubble._process_delta("oops `unclosed\n<think>thought</think>done")
    assert "".join(bubble.reasoning_chunks) == "thought"
    assert "".join(bubble.text_chunks) == "oops `unclosed\ndone"

    prose_bubble = _RecordingBubble()
    prose_bubble._process_delta("Example <tool_call> mention in prose.")
    prose_bubble.finalize()
    assert "".join(prose_bubble.text_chunks) == "Example <tool_call> mention in prose."

    json_bubble = _RecordingBubble()
    json_bubble._process_delta('Working.<tool_call>{"name": "read", "arguments": {')
    json_bubble.finalize()
    assert "".join(json_bubble.text_chunks) == "Working."

    tool_only = _RecordingBubble()
    tool_only._tool_status_by_index[0] = SimpleNamespace()  # type: ignore[assignment]
    tool_only.finalize()
    assert tool_only.removed is False


# --- #25 & #26: AnsiApp stream resets, deferred reasoning, tools & choices -----


def test_ansi_stream_state_begin_turn_resets_all_fields() -> None:
    state = _StreamState(
        mode=_StreamMode.TEXT,
        had_activity_before_text=True,
        thought_started_at=12.5,
        thought_preview_chars="abc",
        last_thought_update_at=13.0,
        pending_reasoning_newlines=2,
        deferred_midline_reasoning=["late"],
    )
    state.begin_turn()
    assert state.mode is _StreamMode.IDLE
    assert state.had_activity_before_text is False
    assert state.thought_started_at == 0.0
    assert state.thought_preview_chars == ""
    assert state.last_thought_update_at == 0.0
    assert state.pending_reasoning_newlines == 0
    assert state.deferred_midline_reasoning == []


def test_ansi_close_stream_block_resets_sgr_after_deferred_reasoning(tmp_path: Path) -> None:
    loader = _make_config_loader(tmp_path)
    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
        show_thoughts=True,
    )
    try:
        ansi_app._stream_state.mode = _StreamMode.TEXT
        ansi_app._stream_state.deferred_midline_reasoning.append("deferred thought")
        ansi_app._close_active_stream_block()
        assert ansi_app._stream_state.mode is _StreamMode.IDLE
        assert output_buffer.getvalue().rstrip("\n").endswith(RESET)
    finally:
        ansi_app._events.unsubscribe_all()
        ansi_app._event_bus.shutdown(wait=False)


def test_ansi_failed_tool_execution_finished_clears_in_flight_tool(tmp_path: Path) -> None:
    loader = _make_config_loader(tmp_path)
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=io.StringIO(),
        history_path=tmp_path / "ansi_history",
    )
    try:
        ansi_app._on_tool_execution_started(
            ToolExecutionStartedEvent(tool_name="bash", arguments='{"command": "false"}', tool_call_id="tc-1")
        )
        assert len(ansi_app._in_flight_tools) == 1
        ansi_app._on_tool_execution_finished(
            ToolExecutionFinishedEvent(tool_name="bash", success=False, tool_call_id="tc-1", duration_seconds=0.1)
        )
        assert ansi_app._in_flight_tools == []
    finally:
        ansi_app._events.unsubscribe_all()
        ansi_app._event_bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_ansi_sigint_pending_resets_on_non_empty_command(tmp_path: Path) -> None:
    loader = _make_config_loader(tmp_path)
    inputs = iter(["/help", "/quit"])
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: next(inputs),
        output_stream=io.StringIO(),
        history_path=tmp_path / "ansi_history",
    )
    ansi_app._sigint_pending = True
    try:
        await ansi_app._repl_loop()
        assert ansi_app._sigint_pending is False
    finally:
        await ansi_app._shutdown()


@pytest.mark.asyncio
async def test_ansi_multiple_choice_escape_cancels_and_honors_mid_prompt_cancel(tmp_path: Path) -> None:
    loader = _make_config_loader(tmp_path)
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "1",
        output_stream=io.StringIO(),
        history_path=tmp_path / "ansi_history",
    )
    bus = ansi_app._event_bus
    bus.set_event_loop(asyncio.get_running_loop())
    responses: list[MultipleChoiceResponseEvent] = []
    bus.subscribe(MultipleChoiceResponseEvent, responses.append)

    try:
        # Escape on TTY arrow menu must return None without falling back to read_line.
        ansi_app._reader.supports_choice_menu = lambda: True  # type: ignore[method-assign]
        ansi_app._reader.read_choice = AsyncMock(return_value=None)  # type: ignore[method-assign]
        ansi_app._reader.read_line = AsyncMock(side_effect=AssertionError("must not fall through to read_line"))  # type: ignore[method-assign]

        await ansi_app._on_multiple_choice_request(
            MultipleChoiceRequestEvent(request_id="mc-esc", question="Pick", options=["a", "b"])
        )
        await asyncio.sleep(0)
        assert len(responses) == 1
        assert responses[0].selected_option is None

        # Cancellation arriving mid-prompt must suppress publishing.
        async def _cancel_mid_prompt(_prompt: str, _options: list[str]) -> str:
            ansi_app._on_tool_confirmation_cancelled(ToolConfirmationCancelledEvent(request_id="mc-cancel"))
            return "a"

        ansi_app._reader.read_choice = AsyncMock(side_effect=_cancel_mid_prompt)  # type: ignore[method-assign]
        await ansi_app._on_multiple_choice_request(
            MultipleChoiceRequestEvent(request_id="mc-cancel", question="Pick", options=["a", "b"])
        )
        await asyncio.sleep(0)
        assert len(responses) == 1
        assert "mc-cancel" not in ansi_app._cancelled_confirmation_ids
    finally:
        await ansi_app._shutdown()
