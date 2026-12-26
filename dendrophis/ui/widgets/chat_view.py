"""ChatView — scrollable streaming message log.

Container widget that owns the message deque, streaming scroll-follow
gating, and the jump-to-latest banner. The widget classes it mounts live
in the dendrophis.ui.widgets.chat package; this module re-exports the
public ones so existing imports keep working."""

from __future__ import annotations

import contextlib
import logging
from collections import deque
from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING

from textual.containers import VerticalScroll
from textual.message import Message

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.flattened_history import KEEP_WINDOW, FlattenedMessage, FrozenHistory, flatten_widget
from dendrophis.ui.widgets.chat.formatting import _format_tool_args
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
from dendrophis.ui.widgets.chat.system_widgets import ErrorMessage, HintBanner, SystemMessage
from dendrophis.ui.widgets.chat.tool_result_widgets import RetryStatus, ToolResultMessage

__all__ = [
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
]

if TYPE_CHECKING:
    from textual.timer import Timer
    from textual.widget import Widget

logger = logging.getLogger(__name__)


class _FollowState(StrEnum):
    FOLLOWING = "following"
    SCROLLED_AWAY_CLEAN = "scrolled_away_clean"
    SCROLLED_AWAY_NEW_OUTPUT = "scrolled_away_new_output"


class ChatView(VerticalScroll):
    """Scrollable message log that streams assistant responses in real time.

    Maintains a deque of message widgets with a configurable max length.
    Oldest messages are evicted when the limit is reached.
    """

    class StreamingStarted(Message):
        pass

    class StreamingFinished(Message):
        pass

    MAX_SCROLLBACK = 200  # Maximum number of message widgets to keep
    SCROLL_THROTTLE_SECONDS = 0.1  # Throttle for scroll_end during high-speed streaming
    BOTTOM_SLACK_LINES = 3  # Slack tolerated when deciding the view is "at bottom"
    _MAX_CONSECUTIVE_STICKY_CHECKS = 5

    def __init__(self, max_scrollback: int = MAX_SCROLLBACK) -> None:
        super().__init__()
        self._active_bubble: AssistantMessage | None = None
        self._retry_status: RetryStatus | None = None
        self._frozen_history: FrozenHistory | None = None
        self._max_scrollback = max_scrollback
        # Deque of all tracked message entries (FlattenedMessage records + live widgets)
        # Note: Do NOT use maxlen before explicit .remove() eviction runs
        self._message_widgets: deque[Widget | FlattenedMessage] = deque()
        self._scroll_pending = False
        # Coalesces post-layout follow checks: while a check is queued, further
        # requests are dropped so a burst of deltas/reveals produces exactly one
        # scroll after the next layout pass instead of a storm of out-of-phase
        # scrolls that each read stale geometry.
        self._follow_check_pending = False
        # Banner shown when content grows while the user reads scrollback.
        self._follow_prompt: FollowPrompt | None = None
        # Set when output actually arrives while the user is scrolled away;
        # the jump-to-latest banner may only claim "new output" when this is
        # set. Cleared whenever following resumes (see _hide_follow_prompt).
        self._new_output_while_away = False
        # Set when the user scrolls away from the bottom; cleared only when
        # they return to the bottom (banner click, input focus, or scroll).
        self._user_scrolled_away = False
        # Sticky-mode latch: while True the user is pinned to the bottom and
        # a transient geometry dip (a widget collapsing, layout mid-refresh)
        # must NOT pop the follow banner. Only explicit user scroll-up (or a
        # forced jump) clears it. The banner is therefore reserved for real
        # scroll-away, never for in-flight layout churn.
        self._is_following = True
        # Timers owned by this view; cancelled on turn teardown and clear()
        # so a stale callback never fires against a new turn or empty log.
        self._throttle_timer: Timer | None = None
        self._force_follow_timer: Timer | None = None
        self._consecutive_sticky_checks = 0

    @property
    def follow_state(self) -> _FollowState:
        """Derived explicit follow state over the scroll-tracking latches."""
        if not self._user_scrolled_away and self._is_following:
            return _FollowState.FOLLOWING
        if self._new_output_while_away:
            return _FollowState.SCROLLED_AWAY_NEW_OUTPUT
        return _FollowState.SCROLLED_AWAY_CLEAN

    def _throttled_scroll_end(self) -> None:
        """Throttled follow request during high-speed streaming.

        The timer only debounces delta-driven requests to one per throttle
        window; the actual scroll is deferred to a post-layout check so it
        reads fresh geometry and lands on the true bottom (an immediate scroll
        here would read the pre-growth virtual_size and leave the view behind
        the growing bubble — the flicker this replaces).
        """
        if not self._scroll_pending:
            self._scroll_pending = True
            self._throttle_timer = self.set_timer(self.SCROLL_THROTTLE_SECONDS, self._on_throttled_scroll)

    def _on_throttled_scroll(self) -> None:
        """Throttle window elapsed: request one coalesced post-layout follow."""
        self._throttle_timer = None
        self._scroll_pending = False
        self._schedule_follow_check()

    def _do_scroll(self) -> None:
        """Perform the actual scroll and reset pending flag."""
        self._scroll_pending = False
        self._follow_scroll_end()

    def _on_active_bubble(self, operation: Callable[[AssistantMessage], None], *, scroll: bool = True) -> bool:
        """Run operation on the active bubble while a turn is streaming.

        Returns True when a bubble exists and the operation ran. With
        scroll=True the view is also kept followed, for operations that
        grow the log.
        """
        if self._active_bubble is None:
            return False
        operation(self._active_bubble)
        if scroll:
            self._throttled_scroll_end()
        return True

    def on_resize(self) -> None:
        """Layout changed (widget grew/shrank, terminal resized): re-evaluate follow."""
        self._consecutive_sticky_checks = 0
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
            self._consecutive_sticky_checks = 0
            self._is_following = True
            self._hide_follow_prompt()
            self._schedule_follow_check()

    def _follow_if_streaming(self) -> None:
        """Follow newly revealed content, but only while a turn is streaming.

        Reveal events fire when layout has not yet grown virtual_size, so the
        scroll is deferred to a post-layout check that reads fresh geometry —
        scrolling immediately here would read the pre-growth virtual_size and
        leave the view behind the revealed widget. An explicit user scroll-away
        suppresses this until they return to the bottom — revealing content
        must never yank them back.
        """
        if self._active_bubble is not None and not self._user_scrolled_away:
            self._is_following = True
            self._hide_follow_prompt()
        self._schedule_follow_check()

    def on_mouse_scroll_up(self, event) -> None:
        """Wheel scroll up is explicit user intent: stop following."""
        self._user_scrolled_away = True
        self._is_following = False

    def on_mouse_scroll_down(self, event) -> None:
        """Wheel scroll down: resume sticky once the view reaches the bottom.

        The BOTTOM_SLACK_LINES tolerance in _at_bottom covers wheel ticks
        that land just short of the true end.
        """
        self._rearm_follow_at_bottom()
        if self._user_scrolled_away and self.is_mounted:
            self.call_after_refresh(self._rearm_follow_at_bottom)

    def on_key(self, event) -> None:
        """Keyboard scroll keys: up/pageup/home are intent away; pagedown/end
        re-arm sticky when the view is (or moves to) the bottom.

        Up/down arrows are handled here as well: up marks the view
        scrolled-away (stopping auto-follow), and down re-arms sticky once
        the view reaches the bottom.
        """
        if event.key in ("pageup", "home", "up"):
            self._user_scrolled_away = True
            self._is_following = False
        elif event.key in ("pagedown", "end", "down"):
            self._rearm_follow_at_bottom()
            if self._user_scrolled_away and self.is_mounted:
                self.call_after_refresh(self._rearm_follow_at_bottom)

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

        Requests are coalesced: while a check is queued, further calls are
        dropped. A burst of deltas/reveals therefore produces exactly one
        post-layout scroll instead of a stack of redundant ones, each of which
        would repaint the viewport and fight the content growth (flicker).
        """
        if self._follow_check_pending:
            return
        self._follow_check_pending = True
        self.call_after_refresh(self._run_follow_check)

    def _run_follow_check(self) -> None:
        """Run the coalesced post-layout follow check."""
        self._follow_check_pending = False
        self._do_scroll()

    def _at_bottom(self) -> bool:
        """True when the viewport is within BOTTOM_SLACK_LINES of the last content line.

        The slack keeps auto-follow stable against minor layout shifts while
        the user reads near the bottom.
        """
        return self.scroll_offset.y + self.size.height >= self.virtual_size.height - self.BOTTOM_SLACK_LINES

    def _follow_scroll_end(self, force: bool = False) -> None:
        """scroll_end, but only while the user is at (or near) the bottom.

        Streaming must not fight the user's scrollback: once they scroll up,
        auto-follow stops until they return to the bottom. New user actions
        (sending a message) and turn end pass ``force=True`` to jump back.
        """
        if force or self._at_bottom():
            self._consecutive_sticky_checks = 0
            self._user_scrolled_away = False
            self._is_following = True
            self._hide_follow_prompt()
            self.scroll_end(animate=False)
        elif self._is_following:
            # Sticky latch still set: the viewport is not at the bottom only
            # because of transient layout churn (a widget collapsing, a
            # refresh mid-flight). Stay pinned and re-check after layout
            # (bounded to avoid spinning forever if geometry stays stale).
            self.scroll_end(animate=False)
            if self._consecutive_sticky_checks < self._MAX_CONSECUTIVE_STICKY_CHECKS:
                self._consecutive_sticky_checks += 1
                self._schedule_follow_check()
        elif self._new_output_while_away and (self._follow_prompt is None or not self._follow_prompt.is_mounted):
            # Only claim "new output" when output actually arrived while the
            # user was scrolled away — a follow-check triggered by layout
            # churn (resize, a stale timer) must not flash the
            # banner on its own. Reuse any already-mounted banner (including
            # one still awaiting async removal after clear()) so mounting a
            # second banner never collides on the 'follow-prompt' ID.
            existing_prompt = next(
                (child for child in getattr(self, "children", ()) if isinstance(child, FollowPrompt)),
                None,
            )
            if existing_prompt is not None:
                self._follow_prompt = existing_prompt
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

        Called when the banner is clicked, the user focuses the input line, or
        session replay finishes mounting messages.
        """
        self._consecutive_sticky_checks = 0
        self._user_scrolled_away = False
        self._is_following = True
        if self._follow_prompt is not None:
            self._hide_follow_prompt()
        if not self._at_bottom():
            self.scroll_end(animate=False)
        self._schedule_follow_check()

    def _hide_follow_prompt(self) -> None:
        # Every caller resumes following (bottom reached, banner clicked,
        # forced follow), so any pending "new output" claim is resolved.
        self._new_output_while_away = False
        if self._follow_prompt is not None:
            prompt_to_hide = self._follow_prompt
            self._follow_prompt = None
            # The prompt may already be gone (removed without the cache being
            # cleared, e.g. removal racing an async teardown); removing an
            # unmounted widget raises, so only remove when still mounted.
            if prompt_to_hide.is_mounted:
                prompt_to_hide.remove()

    def _ensure_frozen_history(self) -> FrozenHistory:
        """Return the single virtualized FrozenHistory slab, mounting it at index 0 on first use."""
        if self._frozen_history is None or not self._frozen_history.is_attached:
            frozen_history = FrozenHistory()
            self._frozen_history = frozen_history
            if self.children:
                self.mount(frozen_history, before=0)
            else:
                self.mount(frozen_history)
        return self._frozen_history

    def _flatten_old_messages(self) -> None:
        """Flatten messages beyond the keep-window into the single FrozenHistory slab.

        Keeps the newest KEEP_WINDOW messages fully interactive; older ones are
        converted once into lightweight FlattenedMessage records rendered by
        one line-virtualized FrozenHistory widget. Runs incrementally in O(1)
        when older entries are already flattened.
        """
        total_tracked = len(self._message_widgets)
        if total_tracked <= KEEP_WINDOW:
            return

        flatten_boundary = total_tracked - KEEP_WINDOW
        first_unflattened = flatten_boundary
        while first_unflattened > 0 and not isinstance(self._message_widgets[first_unflattened - 1], FlattenedMessage):
            first_unflattened -= 1
        if first_unflattened >= flatten_boundary:
            return

        dropped_indices: list[int] = []
        for slot_index in range(first_unflattened, flatten_boundary):
            candidate = self._message_widgets[slot_index]
            if isinstance(candidate, FlattenedMessage):
                continue
            if not getattr(candidate, "is_attached", True):
                logger.debug("Flatten skipped: widget already detached from DOM")
                dropped_indices.append(slot_index)
                continue
            try:
                flattened_entry = flatten_widget(candidate)
            except TypeError:
                logger.debug("Skipping flatten for unsupported widget %s", type(candidate).__name__)
                continue

            self._ensure_frozen_history().append_entry(flattened_entry)
            # Cancel only workers owned by the retiring widget (never app.workers.cancel_all(),
            # which is app-wide in Textual and would cancel MainScreen's active stream worker).
            candidate_workers = getattr(candidate, "workers", None)
            if candidate_workers is not None:
                with contextlib.suppress(Exception):
                    candidate_workers.cancel_node(candidate)
            with contextlib.suppress(Exception):
                candidate.remove()
            self._message_widgets[slot_index] = flattened_entry

        if dropped_indices:
            dropped_set = set(dropped_indices)
            surviving_entries = [
                entry for entry_index, entry in enumerate(self._message_widgets) if entry_index not in dropped_set
            ]
            current_maxlen = self._message_widgets.maxlen
            self._message_widgets = deque(surviving_entries, maxlen=current_maxlen)

    @property
    def keep_window(self) -> int:
        """Newest N messages kept as live interactive widgets."""
        return KEEP_WINDOW

    @property
    def max_scrollback(self) -> int:
        """Maximum number of message widgets tracked (live + flattened)."""
        return self._max_scrollback

    def apply_max_scrollback(self, limit: int) -> None:
        """Adopt a new scrollback cap at runtime (config hot-apply).

        Lowering the limit evicts the oldest widgets immediately; raising it
        takes effect on the next eviction pass. deque maxlen is immutable, so
        the tracking deque is rebuilt to carry the new cap.
        """
        limit = max(1, int(limit))
        if limit == self._max_scrollback:
            return
        self._max_scrollback = limit
        excess_count = len(self._message_widgets) - limit
        if excess_count > 0:
            for oldest_widget in list(self._message_widgets)[:excess_count]:
                with contextlib.suppress(Exception):
                    oldest_widget.remove()
            self._message_widgets = deque(list(self._message_widgets)[-limit:], maxlen=limit)
        else:
            self._message_widgets = deque(self._message_widgets, maxlen=limit)

    def add_flattened_message(self, widget: FlattenedMessage) -> None:
        """Append a pre-flattened history message to FrozenHistory (session-replay fast path).

        No per-message follow-scroll: the replay caller snaps to the bottom
        once the whole window is mounted.
        """
        self._evict_oldest_past_cap(incoming_count=1)
        self._ensure_frozen_history().append_entry(widget)
        self._message_widgets.append(widget)

    def _evict_oldest_past_cap(self, incoming_count: int = 1) -> None:
        """Hard-drop the oldest tracked entries so appending ``incoming_count`` stays within cap."""
        target_len = max(0, self._max_scrollback - incoming_count)
        while len(self._message_widgets) > target_len:
            oldest = self._message_widgets.popleft()
            with contextlib.suppress(Exception):
                oldest.remove()

    def _evict_if_needed(self) -> None:
        """Flatten old messages, then hard-drop the oldest past the scrollback cap."""
        self._flatten_old_messages()
        self._evict_oldest_past_cap(incoming_count=1)

    def _mount_message(self, widget: Widget, *, force: bool) -> None:
        """Evict if needed, mount, track in the deque, flatten aged-out item, and follow."""
        self._evict_oldest_past_cap(incoming_count=1)
        self.mount(widget)
        self._message_widgets.append(widget)
        # Flatten once after appending so the keep-window counts the incoming message.
        self._flatten_old_messages()
        if self._user_scrolled_away:
            self._new_output_while_away = True
        self._follow_scroll_end(force=force)
        if force or self._is_following:
            self._schedule_follow_check()

    def add_user_message(self, text: str) -> None:
        self._mount_message(UserMessage(text), force=True)

    def start_assistant_message(self, model_id: str = "", loading: bool = True) -> None:
        self.remove_retry_status()
        # A new turn invalidates any pending turn-end force-follow from the
        # previous turn; letting it fire would force-scroll the new bubble.
        self._cancel_force_follow_timer()
        self._evict_oldest_past_cap(incoming_count=1)
        bubble = AssistantMessage(model_id=model_id, loading=loading)
        self._active_bubble = bubble
        self.mount(bubble)
        self._message_widgets.append(bubble)
        self._flatten_old_messages()
        self.post_message(self.StreamingStarted())
        if self._is_following and not self._user_scrolled_away:
            self._schedule_follow_check()

    def append_text_delta(self, delta: str) -> None:
        self._consecutive_sticky_checks = 0
        if self._user_scrolled_away:
            # Non-reasoning tokens arrived after the user became unsticky:
            # the jump-to-latest banner may claim "new output".
            self._new_output_while_away = True
        self._on_active_bubble(lambda bubble: bubble.append_delta(delta))

    def append_reasoning_delta(self, delta: str) -> None:
        self._consecutive_sticky_checks = 0
        # Reasoning tokens never raise the jump-to-latest banner.
        self._on_active_bubble(lambda bubble: bubble.append_reasoning(delta))

    def finish_assistant_message(self) -> None:
        if self._active_bubble is not None:
            self._active_bubble.finalize()
            self._active_bubble = None
        self.post_message(self.StreamingFinished())
        # Replace any pending force-follow timer: a stale one would fire
        # against the next turn's first message and force-scroll it.
        self._cancel_force_follow_timer()
        self._force_follow_timer = self.set_timer(self.SCROLL_THROTTLE_SECONDS, self._force_follow)

    def _force_follow(self) -> None:
        """Follow to the bottom when a turn ends, unless the user scrolled away."""
        self._force_follow_timer = None
        if self._user_scrolled_away:
            self._follow_scroll_end(force=False)
            return
        self._follow_scroll_end(force=True)

    def _cancel_force_follow_timer(self) -> None:
        """Stop a pending turn-end force-follow timer, if any."""
        if self._force_follow_timer is not None:
            self._force_follow_timer.stop()
            self._force_follow_timer = None

    def _cancel_pending_timers(self) -> None:
        """Stop every timer this view owns (throttle + force-follow).

        remove_children() does not touch timers, so clear() must cancel them
        itself or a stale callback fires against the emptied log.
        """
        if self._throttle_timer is not None:
            self._throttle_timer.stop()
            self._throttle_timer = None
        self._cancel_force_follow_timer()

    def add_system_message(self, text: str) -> None:
        self._mount_message(SystemMessage(text), force=True)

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
        if self._user_scrolled_away:
            # A tool result is new readable output below the viewport.
            self._new_output_while_away = True
        if self._active_bubble:
            self._active_bubble.add_inline_result(
                tool_name, content, description, arguments, consecutive_failures, tool_call_id
            )
            self._throttled_scroll_end()
            return
        # Fallback: no active bubble — mount as a standalone sibling
        self._mount_message(
            ToolResultMessage(tool_name, content, description, arguments, consecutive_failures), force=False
        )

    def add_tool_placeholder(self, index: int, tool_name: str, tool_call_id: str | None = None) -> None:
        """Add a placeholder status line for a streaming tool call."""
        self._on_active_bubble(lambda bubble: bubble.add_tool_placeholder(index, tool_name, tool_call_id))

    def update_tool_call_progress(self, index: int, token_estimate: int) -> None:
        """Show live token-count progress for a tool call whose args are still streaming."""
        self._on_active_bubble(lambda bubble: bubble.update_tool_call_progress(index, token_estimate), scroll=False)

    def update_tool_call_generating(self, index: int, elapsed_seconds: float) -> None:
        """Show elapsed-time progress for a tool call whose args are still streaming."""
        self._on_active_bubble(lambda bubble: bubble.update_tool_call_generating(index, elapsed_seconds), scroll=False)

    def show_generating_status(self, silent_seconds: float) -> None:
        """Show a ticking 'generating (Ns)' line in the active bubble."""
        self._on_active_bubble(lambda bubble: bubble.show_generating(silent_seconds), scroll=False)

    def hide_generating_status(self) -> None:
        """Remove the 'generating (Ns)' line from the active bubble."""
        self._on_active_bubble(lambda bubble: bubble.hide_generating(), scroll=False)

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
        display_args = _format_tool_args(tool_name, arguments)
        label = f"Calling tool: {tool_name}{display_args}"
        if description:
            label += f" ({description})"
        self._mount_message(SystemMessage(label), force=False)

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
        self._mount_message(ErrorMessage(message), force=True)

    def clear(self) -> None:
        # Cancel owned timers before emptying the log: remove_children()
        # leaves them running, and a stale throttle/force-follow callback
        # would otherwise fire against the fresh (empty) chat.
        self._cancel_pending_timers()
        if self._frozen_history is not None:
            self._frozen_history.clear_entries()
            self._frozen_history = None
        self.remove_children()
        self._active_bubble = None
        self._retry_status = None
        self._follow_prompt = None
        self._new_output_while_away = False
        self._message_widgets.clear()
        # Fresh log: re-arm follow so new content is tracked from the bottom.
        self._scroll_pending = False
        self._follow_check_pending = False
        self._consecutive_sticky_checks = 0
        self._user_scrolled_away = False
        self._is_following = True
