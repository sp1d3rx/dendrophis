"""ChatView — scrollable streaming message log.

Container widget that owns the message deque, streaming scroll-follow
gating, and the jump-to-latest banner. The widget classes it mounts live
in the dendrophis.ui.widgets.chat package; this module re-exports them so
existing imports keep working."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

from textual.containers import VerticalScroll
from textual.message import Message

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.formatting import _escape_markup_value, _format_tool_args
from dendrophis.ui.widgets.chat.message_widgets import (
    AssistantLabel,
    CopyCodeButton,
    CustomMarkdown,
    FollowPrompt,
    InlineToolStatus,
    LoadingIndicator,
    ThoughtBubble,
    UserMessage,
)
from dendrophis.ui.widgets.chat.streaming_tags import (
    _ALL_CLOSE_TAGS,
    _ALL_KNOWN_TAGS,
    _ALL_OPEN_TAGS,
    _CLOSE_TAGS,
    _OPEN_TAGS,
    _TAG_CONFIG,
    _THINK_TAG_PAIRS,
    _TOOL_TAG_PAIRS,
    _find_earliest_tag,
)
from dendrophis.ui.widgets.chat.system_widgets import ErrorMessage, HintBanner, SystemMessage
from dendrophis.ui.widgets.chat.text_cleaning import (
    _CODE_SPAN_RE,
    _LATEX_SHORTHAND_REPLACEMENTS,
    _clean_latex_shorthand,
)
from dendrophis.ui.widgets.chat.tool_result_widgets import RetryStatus, ToolResultMessage

__all__ = [
    "_ALL_CLOSE_TAGS",
    "_ALL_KNOWN_TAGS",
    "_ALL_OPEN_TAGS",
    "_CLOSE_TAGS",
    "_CODE_SPAN_RE",
    "_LATEX_SHORTHAND_REPLACEMENTS",
    "_OPEN_TAGS",
    "_TAG_CONFIG",
    "_THINK_TAG_PAIRS",
    "_TOOL_TAG_PAIRS",
    "AssistantLabel",
    "AssistantMessage",
    "ChatView",
    "CopyCodeButton",
    "CustomMarkdown",
    "ErrorMessage",
    "FollowPrompt",
    "HintBanner",
    "InlineToolStatus",
    "LoadingIndicator",
    "RetryStatus",
    "SystemMessage",
    "ThoughtBubble",
    "ToolResultMessage",
    "UserMessage",
    "_clean_latex_shorthand",
    "_escape_markup_value",
    "_find_earliest_tag",
    "_format_tool_args",
]

if TYPE_CHECKING:
    from textual.widgets import Static as TextualStatic


class ChatView(VerticalScroll):
    """Scrollable message log that streams assistant responses in real time.

    Maintains a deque of message widgets with a configurable max length.
    Oldest messages are evicted when the limit is reached.
    """

    class StreamingStarted(Message):
        pass

    class StreamingFinished(Message):
        pass

    MAX_SCROLLBACK = 100  # Maximum number of message widgets to keep

    def __init__(self, max_scrollback: int = MAX_SCROLLBACK) -> None:
        super().__init__()
        self._active_bubble: AssistantMessage | None = None
        self._retry_status: RetryStatus | None = None
        self._max_scrollback = max_scrollback
        # Deque of all mounted message widgets (excluding loading/retry/status)
        # Note: Do NOT use maxlen here, as we need to manually .remove() widgets from DOM
        self._message_widgets: deque[TextualStatic] = deque()
        self._scroll_pending = False
        # Banner shown when content grows while the user reads scrollback.
        self._follow_prompt: FollowPrompt | None = None
        # Set when the user scrolls away from the bottom; cleared only when
        # they return to the bottom (banner click, input focus, or scroll).
        self._user_scrolled_away = False
        # Sticky-mode latch: while True the user is pinned to the bottom and
        # a transient geometry dip (a widget collapsing, layout mid-refresh)
        # must NOT pop the follow banner. Only explicit user scroll-up (or a
        # forced jump) clears it. The banner is therefore reserved for real
        # scroll-away, never for in-flight layout churn.
        self._is_following = True

    def _throttled_scroll_end(self) -> None:
        """Throttled scroll_end to prevent UI lag during high-speed streaming."""
        if not self._scroll_pending:
            self._scroll_pending = True
            self.set_timer(0.1, self._do_scroll)

    def _do_scroll(self) -> None:
        """Perform the actual scroll and reset pending flag."""
        self._scroll_pending = False
        self._follow_scroll_end()

    def on_resize(self) -> None:
        """Layout changed (widget grew/shrank, terminal resized): re-evaluate follow."""
        self._schedule_follow_check()

    def on_assistant_message_content_revealed(self) -> None:
        """Waiting/generating indicator just appeared inside a bubble."""
        self._follow_if_streaming()

    def on_thought_bubble_content_revealed(self) -> None:
        """Thought bubble just became visible: keep following if we were."""
        self._follow_if_streaming()

    def on_assistant_message_thought_completed(self, event: AssistantMessage.ThoughtCompleted) -> None:
        """Thought bubble collapsed to one header line.

        Collapsing shrinks the chat's virtual_size; if the user was pinned
        to the bottom that now reads as scrolled-away and a stale
        'not at bottom' banner would appear. Re-follow to the new bottom so
        sticky mode survives the thought finishing.
        """
        if self._active_bubble is not None and not self._user_scrolled_away:
            self._is_following = True
            self._hide_follow_prompt()
            self._schedule_follow_check()

    def _follow_if_streaming(self) -> None:
        """Follow newly revealed content, but only while a turn is streaming.

        Reveal events fire when layout has not yet grown virtual_size, so
        the _at_bottom() check would read stale geometry and wrongly bail
        out. During streaming the user is expected to be following, so we
        scroll directly; the post-layout _do_scroll check then verifies.
        An explicit user scroll-away suppresses this until they return to
        the bottom — revealing content must never yank them back.
        """
        if self._active_bubble is not None and not self._user_scrolled_away:
            self._is_following = True
            self._hide_follow_prompt()
            self.scroll_end(animate=False)
        self._schedule_follow_check()

    def on_mouse_scroll_up(self, event) -> None:
        """Wheel scroll up is explicit user intent: stop following."""
        self._user_scrolled_away = True
        self._is_following = False

    def on_mouse_scroll_down(self, event) -> None:
        """Wheel scroll down: resume sticky once the view reaches the bottom.

        The 3-line _at_bottom slack covers wheel ticks that land just short
        of the true end.
        """
        self._rearm_follow_at_bottom()

    def on_key(self, event) -> None:
        """Keyboard scroll keys: up/pageup/home are intent away; pagedown/end
        re-arm sticky when the view is (or moves to) the bottom.

        Up/down arrows are deliberately absent: arrow-key focus navigation
        inside the focused InputBar must never toggle scroll-follow state.
        """
        if event.key in ("pageup", "home", "up"):
            self._user_scrolled_away = True
            self._is_following = False
        elif event.key in ("pagedown", "end", "down"):
            self._rearm_follow_at_bottom()

    def _rearm_follow_at_bottom(self) -> None:
        """Explicit scroll-down: if we've reached the bottom, resume sticky."""
        if self._at_bottom():
            self._user_scrolled_away = False
            self._is_following = True
            self._hide_follow_prompt()

    def _schedule_follow_check(self) -> None:
        """Defer one follow check until after layout settles.

        Mounting or revealing widgets (thought bubble, waiting indicator)
        changes virtual_size only after layout; checking immediately would
        read stale geometry and wrongly conclude we are no longer at the
        bottom. call_after_refresh runs once the pending refresh (and its
        layout pass) has completed.
        """
        self.call_after_refresh(self._do_scroll)

    def _at_bottom(self) -> bool:
        """True when the viewport shows the last content line (no slack).

        A few lines of slack are tolerated so minor layout shifts while the
        user is reading near the bottom do not disable auto-follow.
        """
        slack_lines = 3
        return self.scroll_offset.y + self.size.height >= self.virtual_size.height - slack_lines

    def _follow_scroll_end(self, force: bool = False) -> None:
        """scroll_end, but only while the user is at (or near) the bottom.

        Streaming must not fight the user's scrollback: once they scroll up,
        auto-follow stops until they return to the bottom. New user actions
        (sending a message) and turn end pass ``force=True`` to jump back.
        """
        if force:
            self._user_scrolled_away = False
            self._is_following = True
            self._hide_follow_prompt()
            self.scroll_end(animate=False)
            return
        if self._at_bottom():
            self._user_scrolled_away = False
            self._is_following = True
            self._hide_follow_prompt()
            self.scroll_end(animate=False)
            return
        if self._is_following:
            # Sticky latch still set: the viewport is not at the bottom only
            # because of transient layout churn (a widget collapsing, a
            # refresh mid-flight). Stay pinned and re-check after layout
            # instead of flashing the banner for a geometry artifact.
            self.scroll_end(animate=False)
            self._schedule_follow_check()
            return
        # While the user reads scrollback, keep a "jump to latest" banner
        # visible instead of silently growing content below the viewport.
        # Reuse the single mounted banner; build a fresh one only when we
        # have no reference or the reference is stale (removed without the
        # cache being cleared, e.g. removal racing an async teardown) —
        # mounting a second banner would collide on the 'follow-prompt' ID
        # and Textual aborts the app (DuplicateIdsError).
        if self._follow_prompt is not None and self._follow_prompt.is_mounted:
            return
        self._follow_prompt = self._make_follow_prompt()
        self.mount(self._follow_prompt)

    def _make_follow_prompt(self) -> FollowPrompt:
        """Build the jump-to-latest banner (overridable for tests)."""
        return FollowPrompt()

    def on_follow_prompt_jump_to_latest(self, event: FollowPrompt.JumpToLatest) -> None:
        """Banner clicked: snap back to the bottom and resume auto-follow."""
        event.stop()
        self.snap_to_latest()

    def snap_to_latest(self) -> None:
        """Hide the follow banner and jump to the bottom, resuming auto-follow.

        Called when the banner is clicked or the user focuses the input line.
        """
        self._user_scrolled_away = False
        self._is_following = True
        if self._follow_prompt is not None:
            self._hide_follow_prompt()
        if not self._at_bottom():
            self.scroll_end(animate=False)

    def _hide_follow_prompt(self) -> None:
        if self._follow_prompt is not None:
            prompt_to_hide = self._follow_prompt
            self._follow_prompt = None
            prompt_to_hide.remove()

    def _evict_if_needed(self) -> None:
        """Remove oldest messages if we've exceeded the scrollback limit."""
        while len(self._message_widgets) >= self._max_scrollback:
            oldest = self._message_widgets.popleft()
            oldest.remove()

    def add_user_message(self, text: str) -> None:
        self._evict_if_needed()
        message_widget = UserMessage(text)
        self.mount(message_widget)
        self._message_widgets.append(message_widget)
        self._follow_scroll_end(force=True)

    def start_assistant_message(self, model_id: str = "", loading: bool = True) -> None:
        self.remove_retry_status()
        self._evict_if_needed()
        bubble = AssistantMessage(model_id=model_id, loading=loading)
        self._active_bubble = bubble
        self.mount(bubble)
        self._message_widgets.append(bubble)
        self.post_message(self.StreamingStarted())

    def append_text_delta(self, delta: str) -> None:
        if self._active_bubble is not None:
            self._active_bubble.append_delta(delta)
            self._throttled_scroll_end()

    def append_reasoning_delta(self, delta: str) -> None:
        if self._active_bubble is not None:
            self._active_bubble.append_reasoning(delta)
            self._throttled_scroll_end()

    def append_reasoning(self, delta: str) -> None:
        self.append_reasoning_delta(delta)

    def finish_assistant_message(self) -> None:
        if self._active_bubble is not None:
            self._active_bubble.finalize()
            self._active_bubble = None
        self.post_message(self.StreamingFinished())
        self.set_timer(0.1, lambda: self._follow_scroll_end(force=True))

    def add_system_message(self, text: str) -> None:
        self._evict_if_needed()
        message_widget = SystemMessage(text)
        self.mount(message_widget)
        self._message_widgets.append(message_widget)
        self._follow_scroll_end(force=True)

    def add_hint(self, text: str, icon: str = "💡") -> None:
        """Mount a small dismissible hint banner at the bottom of the chat."""
        self._evict_if_needed()
        banner = HintBanner(text, icon)
        self.mount(banner)
        self._follow_scroll_end(force=True)

    def add_tool_result(
        self,
        tool_name: str,
        content: str,
        description: str = "",
        arguments: str = "",
        consecutive_failures: int = 0,
        tool_call_id: str | None = None,
    ) -> None:
        """Add a tool result. If streaming, inject inline inside the active bubble."""
        if self._active_bubble:
            self._active_bubble.add_inline_result(
                tool_name, content, description, arguments, consecutive_failures, tool_call_id
            )
            self._throttled_scroll_end()
            return
        # Fallback: no active bubble — mount as a standalone sibling
        self._evict_if_needed()
        message_widget = ToolResultMessage(tool_name, content, description, arguments, consecutive_failures)
        self.mount(message_widget)
        self._message_widgets.append(message_widget)
        self._follow_scroll_end()

    def add_tool_placeholder(self, index: int, tool_name: str, tool_call_id: str | None = None) -> None:
        """Add a placeholder status line for a streaming tool call."""
        if self._active_bubble:
            self._active_bubble.add_tool_placeholder(index, tool_name, tool_call_id)
            self._throttled_scroll_end()

    def update_tool_call_progress(self, index: int, token_estimate: int) -> None:
        """Show live token-count progress for a tool call whose args are still streaming."""
        if self._active_bubble:
            self._active_bubble.update_tool_call_progress(index, token_estimate)

    def update_tool_call_generating(self, index: int, elapsed_seconds: float) -> None:
        """Show elapsed-time progress for a tool call whose args are still streaming."""
        if self._active_bubble:
            self._active_bubble.update_tool_call_generating(index, elapsed_seconds)

    def show_generating_status(self, silent_seconds: float) -> None:
        """Show a ticking 'generating (Ns)' line in the active bubble."""
        if self._active_bubble:
            self._active_bubble.show_generating(silent_seconds)

    def hide_generating_status(self) -> None:
        """Remove the 'generating (Ns)' line from the active bubble."""
        if self._active_bubble:
            self._active_bubble.hide_generating()

    def add_tool_status(
        self,
        tool_name: str,
        description: str = "",
        arguments: str = "",
        index: int = -1,
        tool_call_id: str | None = None,
    ) -> None:
        """Add or update a tool-status line. If streaming, inject inline inside the active bubble."""
        if self._active_bubble:
            self._active_bubble.add_inline_status(tool_name, description, arguments, index, tool_call_id)
            self._throttled_scroll_end()
            return
        # Fallback: no active bubble — mount as a standalone sibling
        self._evict_if_needed()
        display_args = _format_tool_args(tool_name, arguments)
        label = f"Calling tool: {tool_name}{display_args}"
        if description:
            label += f" ({description})"
        message_widget = SystemMessage(label)
        self.mount(message_widget)
        self._message_widgets.append(message_widget)
        self._follow_scroll_end()

    def show_retry_status(self, message: str, delay: float) -> None:
        self.remove_retry_status()
        if self._active_bubble:
            self._active_bubble.remove_loading()
        self._retry_status = RetryStatus(message, delay)
        self.mount(self._retry_status)
        self._follow_scroll_end()

    def remove_retry_status(self) -> None:
        if self._retry_status:
            self._retry_status.remove()
            self._retry_status = None

    def add_error(self, message: str) -> None:
        self.remove_retry_status()
        if self._active_bubble:
            self._active_bubble.finalize()
            self._active_bubble = None
        self._evict_if_needed()
        message_widget = ErrorMessage(message)
        self.mount(message_widget)
        self._message_widgets.append(message_widget)
        self._follow_scroll_end(force=True)

    def clear(self) -> None:
        self.remove_children()
        self._active_bubble = None
        self._retry_status = None
        self._follow_prompt = None
        self._message_widgets.clear()
