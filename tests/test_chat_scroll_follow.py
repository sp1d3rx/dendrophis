"""Tests for ChatView scroll-follow behavior during streaming.

Regression: streaming deltas forced scroll_end, yanking the user back to the
bottom while they scrolled up. When content grows while the user reads
scrollback, a FollowPrompt banner is mounted at the end instead, and clicking
it (or sending a new message) jumps back to the latest output.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.message_widgets import ThoughtBubble
from dendrophis.ui.widgets.chat_view import ChatView, FollowPrompt

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]


class _FakePrompt(FollowPrompt):
    """FollowPrompt stub usable without a Textual runtime."""

    def __init__(self) -> None:
        super().__init__()
        self._fake_mounted = False

    @property
    def is_mounted(self) -> bool:
        return self._fake_mounted

    def remove(self) -> None:
        self._fake_mounted = False


class _FakeThoughtBubble(ThoughtBubble):
    """ThoughtBubble stub usable without a Textual runtime."""

    _last_posted = None

    def __init__(self) -> None:
        super().__init__()
        self._fake_mounted = False

    @property
    def is_mounted(self) -> bool:
        return self._fake_mounted

    def _flush_thought(self) -> None:
        pass

    def _update_display_state(self) -> None:
        pass

    def post_message(self, message) -> None:  # type: ignore[override]
        self._last_posted = message


class _FakeChat(ChatView):
    """ChatView with no Textual runtime; records scroll calls and banner mounts.

    Mounting is faked so the real _follow_scroll_end gating and banner
    logic run under test.
    """

    def __init__(self, at_bottom: bool = False, user_scrolled_away: bool = False) -> None:
        super().__init__()
        self._at_bottom_flag = at_bottom
        self.scroll_calls: list[bool] = []
        self.mounted_prompt: FollowPrompt | None = None
        self.follow_checks_scheduled = 0
        if user_scrolled_away:
            # Mirror the real intent path so the sticky latch clears too.
            self.on_mouse_scroll_up(None)  # type: ignore[arg-type]

    def _make_follow_prompt(self) -> FollowPrompt:
        return _FakePrompt()

    def scroll_end(self, animate: bool = True, *args, **kwargs) -> None:  # type: ignore[override]
        self.scroll_calls.append(animate)

    def mount(self, widget, *args, **kwargs) -> None:  # type: ignore[override]
        if isinstance(widget, _FakePrompt):
            widget._fake_mounted = True
        self.mounted_prompt = widget

    def _at_bottom(self) -> bool:
        return self._at_bottom_flag

    def _schedule_follow_check(self) -> None:
        self.follow_checks_scheduled += 1


def test_at_bottom_slack_logic():
    """Follow gating: offset + viewport >= virtual_height - slack."""

    def at_bottom(offset: int, viewport: int, content: int, slack: int = 3) -> bool:
        return offset + viewport >= content - slack

    assert at_bottom(10, 20, 30)  # exactly at bottom
    assert at_bottom(8, 20, 30)  # within slack
    assert not at_bottom(4, 20, 30)  # well above


def test_streaming_scroll_skipped_when_scrolled_up():
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")  # arms the throttled timer
    assert chat.scroll_calls == []  # _do_scroll has not fired yet

    chat._do_scroll()
    assert chat.scroll_calls == []  # not at bottom -> no actual scroll


def test_banner_mounted_when_content_grows_while_scrolled_up():
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")
    chat._do_scroll()
    assert isinstance(chat.mounted_prompt, _FakePrompt)  # banner at end of scrollback

    # Repeated deltas reuse the single mounted banner.
    first_prompt = chat.mounted_prompt
    chat.append_text_delta(" world")
    chat._do_scroll()
    assert chat.mounted_prompt is first_prompt


def test_banner_hidden_when_following_at_bottom():
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")
    chat._do_scroll()
    assert chat.mounted_prompt is not None

    chat._at_bottom_flag = True  # user scrolled back down
    chat.append_text_delta(" world")
    chat._do_scroll()
    assert chat.scroll_calls == [False]  # follows again
    assert chat._follow_prompt is None  # banner gone


def test_streaming_scroll_follows_when_at_bottom():
    chat = _FakeChat(at_bottom=True)
    chat.append_text_delta("hello")
    chat._do_scroll()
    assert chat.scroll_calls == [False]


def test_user_message_forces_scroll_back():
    """Sending a new message jumps to the bottom even while scrolled up."""
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.add_user_message("new question")
    assert chat.scroll_calls == [False]  # not gated: forced past scrollback


def test_tool_result_follows_gate():
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.add_tool_result(tool_name="read", content="file body")
    assert chat.scroll_calls == []  # gated: no scroll while scrolled up


def test_jump_to_latest_handler():
    """Banner click hides the banner and scrolls to the bottom."""
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")
    chat._do_scroll()
    assert chat.mounted_prompt is not None

    stopped = False

    class _Event:
        @staticmethod
        def stop() -> None:
            nonlocal stopped
            stopped = True

    prompt = chat._follow_prompt
    if prompt is not None:
        prompt.post_message = lambda message: None  # type: ignore[method-assign]
    chat.on_follow_prompt_jump_to_latest(_Event())  # type: ignore[arg-type]
    assert chat.scroll_calls == [False]
    assert chat._follow_prompt is None
    assert stopped


def test_snap_to_latest_hides_banner_and_scrolls():
    """snap_to_latest (banner click / input focus) hides the banner and follows."""
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")
    chat._do_scroll()
    assert chat.mounted_prompt is not None

    chat.snap_to_latest()
    assert chat._follow_prompt is None
    assert chat.scroll_calls == [False]


def test_snap_to_latest_without_banner():
    """snap_to_latest is safe when no banner is showing."""
    chat = _FakeChat(at_bottom=True)
    chat.snap_to_latest()
    assert chat.scroll_calls == []


def test_banner_never_doubled_when_reference_pending_mount():
    """Regression for DuplicateIdsError crash.

    Textual's mount() returns before the widget's is_mounted flag flips, so
    a burst of follow checks within one message batch used to build a second
    FollowPrompt and crash the app on the duplicate 'follow-prompt' ID. The
    reuse guard is now reference identity, not is_mounted.
    """
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")  # output while away arms the banner
    # Two follow checks in one batch, before either mount has registered.
    chat._follow_scroll_end()
    chat._follow_scroll_end()
    assert chat.mounted_prompt is not None
    assert chat._follow_prompt is chat.mounted_prompt  # same object reused


def test_banner_absent_without_output_while_away():
    """Follow checks alone must never mount the banner.

    The banner claims "new output"; with no tokens or messages arriving since
    the user became unsticky, any number of follow checks must stay silent.
    """
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat._do_scroll()
    chat._follow_scroll_end()
    chat._follow_scroll_end()
    assert chat.mounted_prompt is None
    assert chat._follow_prompt is None


def test_only_non_reasoning_tokens_arm_the_banner():
    """Reasoning tokens never arm the banner; text tokens do."""
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_reasoning_delta("thinking hard")  # no bubble: no-op, must not arm
    assert chat._new_output_while_away is False
    chat._do_scroll()
    assert chat.mounted_prompt is None

    chat.append_text_delta("the answer")  # arms even without a bubble
    assert chat._new_output_while_away is True
    chat._do_scroll()
    assert isinstance(chat.mounted_prompt, _FakePrompt)


def test_thought_completed_re_follows_during_stream():
    """Collapsing a thought bubble must not flash the follow banner.

    Collapse shrinks virtual_size; a bottom-pinned streaming chat would
    otherwise read the new geometry as scrolled-away. The handler hides the
    banner and schedules a post-layout re-follow instead.
    """
    chat = _FakeChat(at_bottom=False)
    chat._active_bubble = object()  # stands in for a streaming AssistantMessage

    chat.on_assistant_message_thought_completed(AssistantMessage.ThoughtCompleted())

    assert chat._follow_prompt is None
    assert chat.follow_checks_scheduled == 1  # post-layout re-follow scheduled


def test_thought_completed_respects_user_scroll_away():
    """A user who deliberately scrolled up keeps the banner."""

    class _StubBubble:
        def append_delta(self, delta: str) -> None:
            pass

    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat._active_bubble = _StubBubble()
    chat._new_output_while_away = True  # output arrived while away (arming tested elsewhere)
    chat._do_scroll()  # not at bottom -> banner mounts
    assert chat.mounted_prompt is not None

    chat.on_assistant_message_thought_completed(AssistantMessage.ThoughtCompleted())

    assert chat.mounted_prompt is not None  # banner untouched


def test_thought_bubble_collapse_posts_completed_message():
    """ThoughtBubble.collapse posts ThoughtCompleted when collapsing."""
    bubble = _FakeThoughtBubble()
    bubble._collapsed = False
    bubble.collapse()
    assert bubble._collapsed is True
    assert isinstance(bubble._last_posted, ThoughtBubble.ThoughtCompleted)

    # Re-collapsing an already-collapsed bubble posts nothing.
    bubble._last_posted = None
    bubble.collapse()
    assert bubble._last_posted is None


def _key_event(key_name: str) -> SimpleNamespace:
    return SimpleNamespace(key=key_name)


def test_manual_scroll_to_bottom_rearms_sticky():
    """Wheel-down / page-down / down-arrow at the bottom re-arms sticky."""
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")  # output while away arms the banner
    chat._do_scroll()  # banner mounts while scrolled away
    assert chat.mounted_prompt is not None

    # Not at bottom yet: scroll-down alone must not re-arm.
    chat.on_mouse_scroll_down(None)  # type: ignore[arg-type]
    assert chat._user_scrolled_away is True

    # User scrolls to the bottom: sticky turns back on, banner disappears.
    chat._at_bottom_flag = True
    chat.on_mouse_scroll_down(None)  # type: ignore[arg-type]
    assert chat._user_scrolled_away is False
    assert chat._follow_prompt is None

    # Same for keys.
    chat._user_scrolled_away = True
    chat._is_following = False
    chat.on_key(_key_event("pagedown"))
    assert chat._user_scrolled_away is False
    chat._user_scrolled_away = True
    chat._is_following = False
    chat.on_key(_key_event("end"))
    assert chat._user_scrolled_away is False
    chat._user_scrolled_away = True
    chat._is_following = False
    chat.on_key(_key_event("down"))
    assert chat._user_scrolled_away is False


def test_scroll_away_keys_and_wheel_still_mark_intent():
    chat = _FakeChat(at_bottom=True)
    chat.on_mouse_scroll_up(None)  # type: ignore[arg-type]
    assert chat._user_scrolled_away is True
    assert chat._is_following is False
    for key_name in ("pageup", "home", "up"):
        chat._user_scrolled_away = False
        chat._is_following = True
        chat.on_key(_key_event(key_name))
        assert chat._user_scrolled_away is True, key_name
        assert chat._is_following is False, key_name


def test_scroll_down_key_mid_view_does_not_rearm():
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.on_key(_key_event("down"))  # one line down, still far from bottom
    assert chat._user_scrolled_away is True


def test_sticky_latch_suppresses_banner_during_layout_dip():
    """Transient geometry dips must not pop the follow banner.

    While sticky (the user never scrolled away), a check that lands between
    a widget shrinking and the next layout pass reads 'not at bottom'. The
    latch keeps the view pinned and schedules a re-check instead of mounting
    the banner for a layout artifact.
    """
    chat = _FakeChat(at_bottom=False)  # sticky by default, geometry dipped
    assert chat._is_following is True

    chat._do_scroll()

    assert chat.mounted_prompt is None  # banner suppressed
    assert chat.scroll_calls == [False]  # stayed pinned
    assert chat.follow_checks_scheduled == 1  # re-check after layout


def test_sticky_latch_cleared_only_by_explicit_intent():
    chat = _FakeChat(at_bottom=True)
    chat.on_mouse_scroll_up(None)  # type: ignore[arg-type]
    assert chat._is_following is False

    # Forced jump (new message / turn end) re-latches.
    chat.add_user_message("next")
    assert chat._is_following is True

    # Scrolled away again, then re-armed at the bottom.
    chat.on_mouse_scroll_up(None)  # type: ignore[arg-type]
    assert chat._is_following is False
    chat._at_bottom_flag = True
    chat.on_mouse_scroll_down(None)  # type: ignore[arg-type]
    assert chat._is_following is True


def test_latched_sticky_banner_test_follows_real_user_path():
    """Sanity: the latch does not break the genuine scroll-away banner."""
    chat = _FakeChat(at_bottom=False, user_scrolled_away=True)
    chat.append_text_delta("hello")  # output while away arms the banner
    chat._do_scroll()
    assert isinstance(chat.mounted_prompt, _FakePrompt)
