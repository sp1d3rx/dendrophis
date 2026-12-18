"""ChatView — scrollable streaming message log.

Container widget that owns the message deque, streaming scroll-follow
gating, and the jump-to-latest banner. The widget classes it mounts live
in the dendrophis.ui.widgets.chat package; this module re-exports the
public ones so existing imports keep working."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.message import Message

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.collapsed_history import (
    KEEP_WINDOW,
    CollapsedHistoryLine,
    collapse_message,
)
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
    from textual.widget import Widget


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
    SCROLL_THROTTLE_SECONDS = 0.1  # Throttle for scroll_end during high-speed streaming
    BOTTOM_SLACK_LINES = 3  # Slack tolerated when deciding the view is "at bottom"

    def __init__(self, max_scrollback: int = MAX_SCROLLBACK) -> None:
        super().__init__()
        self._active_bubble: AssistantMessage | None = None
        self._retry_status: RetryStatus | None = None
        self._max_scrollback = max_scrollback
        # Deque of all mounted message widgets (excluding loading/retry/status)
        # Note: Do NOT use maxlen here, as we need to manually .remove() widgets from DOM
        self._message_widgets: deque[Widget] = deque()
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
        # Guard against queueing multiple deferred expand passes while one is
        # already pending (rapid scroll events would otherwise stack callbacks).
        self._expand_pending = False
        # Same de-dup latch for the scroll-down re-collapse pass.
        self._recollapse_pending = False
        # Pre-hydration scroll position; the expand pass measures above-viewport
        # growth synchronously and compensates in the same callback.
        self._anchor_scroll_before = 0.0

    def _throttled_scroll_end(self) -> None:
        """Throttled scroll_end to prevent UI lag during high-speed streaming."""
        if not self._scroll_pending:
            self._scroll_pending = True
            self.set_timer(self.SCROLL_THROTTLE_SECONDS, self._do_scroll)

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

        The BOTTOM_SLACK_LINES tolerance in _at_bottom covers wheel ticks
        that land just short of the true end.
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
            self._user_scrolled_away = False
            self._is_following = True
            self._hide_follow_prompt()
            self.scroll_end(animate=False)
        elif self._is_following:
            # Sticky latch still set: the viewport is not at the bottom only
            # because of transient layout churn (a widget collapsing, a
            # refresh mid-flight). Stay pinned and re-check after layout
            # instead of flashing the banner for a geometry artifact.
            self.scroll_end(animate=False)
            self._schedule_follow_check()
        elif self._follow_prompt is None or not self._follow_prompt.is_mounted:
            # While the user reads scrollback, keep a "jump to latest" banner
            # visible instead of silently growing content below the viewport.
            # Reuse the single mounted banner; build a fresh one only when
            # the reference is stale (removed without the cache being cleared,
            # e.g. removal racing an async teardown) — mounting a second
            # banner would collide on the 'follow-prompt' ID and Textual
            # aborts the app (DuplicateIdsError).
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

    def _collapse_old_messages(self) -> None:
        """Collapse messages beyond the keep-window into single summary lines.

        Keeps the newest KEEP_WINDOW messages fully rendered; older ones are
        replaced in place by a CollapsedHistoryLine so the mounted widget count
        stays bounded regardless of session length (the source of long-session
        lag: every mounted child gets its own layout pass and MessagePump task).
        The tracking deque is rebuilt so it references the live collapsed lines,
        not the removed full widgets.
        """
        messages = list(self._message_widgets)
        if len(messages) <= KEEP_WINDOW:
            return

        collapse_count = len(messages) - KEEP_WINDOW
        collapsed_prefix: list[Widget] = []
        for widget in messages[:collapse_count]:
            if isinstance(widget, CollapsedHistoryLine):
                collapsed_prefix.append(widget)
                continue
            # Retain the source widget (detached) so scrolling up can re-expand.
            collapsed_line = collapse_message(widget)
            # Mount the summary line immediately before the old widget, then
            # remove the old one — preserves scroll order (no Widget.replace in
            # Textual 8.x).
            self.mount(collapsed_line, before=widget)
            widget.remove()
            collapsed_prefix.append(collapsed_line)

        self._message_widgets = deque(
            [*collapsed_prefix, *messages[collapse_count:]],
            maxlen=self._max_scrollback,
        )

    def watch_scroll_y(self, previous_y: float, current_y: float) -> None:
        """Expand collapsed messages as the user scrolls up into them.

        Textual calls this whenever the scroll position changes. When the
        viewport moves upward past a collapsed summary line, re-mount that
        message's retained source widget in place of the line so the user can
        read it in full. Guarded against streaming and re-entrancy: expansion
        mutates the widget tree, which fires layout/refresh that would
        otherwise recurse. Deferred via call_after_refresh so geometry (and the
        removal of any mounted source) has settled before we measure.

        MUST delegate to the base watcher first: Widget.watch_scroll_y moves
        the vertical scrollbar and triggers _refresh_scroll — overriding it
        without super() freezes the scrollbar in place.
        """
        super().watch_scroll_y(previous_y, current_y)
        if current_y > previous_y:
            # Scrolling down: once back at the bottom, re-collapse any history
            # the user expanded earlier so widget count stays bounded.
            self._schedule_recollapse_at_bottom()
            return
        if current_y == previous_y:
            return
        if self._is_following or self._active_bubble is not None:
            # Pinned to the bottom or mid-stream: never expand underfoot.
            return
        if self._expand_pending:
            return  # a deferred expansion is already queued
        self._expand_pending = True
        self.call_after_refresh(self._run_deferred_expand)

    def _run_deferred_expand(self) -> None:
        self._expand_pending = False
        if self._is_following or self._active_bubble is not None:
            return
        # Anchor the viewport across the mutation: expanding swaps 1-row
        # summaries for multi-row messages. Only growth ABOVE the viewport top
        # shifts the content the user is reading; growth below the fold should
        # leave their position untouched (they stay near the bottom of what
        # has hydrated, with the newly revealed content waiting below).
        # The expand pass measures each expanded widget's real height
        # synchronously (get_content_height — no layout pass needed) and the
        # scroll correction is applied IN THIS SAME CALLBACK, so there is no
        # intermediate frame showing the uncorrected position (the old
        # measure-after-layout approach produced a visible half-second hitch).
        self._anchor_scroll_before = self.scroll_offset.y
        growth_above = self._expand_collapsed_in_view()
        if growth_above <= 0:
            return
        self.scroll_to(y=self._anchor_scroll_before + growth_above, animate=False)

    def _measure_widget_height(self, widget: Widget) -> int:
        """Synchronous content height of a freshly mounted widget.

        widget.size is layout-cached and reads 0 until the next layout pass,
        which is too late for scroll anchoring. get_content_height renders the
        widget and computes its height directly; margins are added because the
        container layout spaces children by margin-box height.
        """
        try:
            # Mirror Textual's own auto-height layout call (widget.py: _arrange):
            # container is the viewport minus the widget's margins, width is the
            # content width. get_content_height already returns the margin-box
            # height (verified: settled region.height matches it exactly), so do
            # NOT add margins again — that double-counts and corrupts the
            # deque walk's above/below-viewport classification.
            margins = widget.styles.margin
            horizontal_margin = margins.left + margins.right
            return widget.get_content_height(
                container=Size(self.size.width - horizontal_margin, self.size.height),
                viewport=self.size,
                width=self.size.width - horizontal_margin,
            )
        except Exception:
            return 0

    def _schedule_recollapse_at_bottom(self) -> None:
        """Queue a re-collapse pass once the viewport is back at the bottom.

        Only fires when something beyond the keep window was actually expanded
        (otherwise every downward scroll event would rebuild the tree for
        nothing) and when not mid-stream. Re-collapsing mid-history would
        shrink content above the viewport and clamp the scroll position into
        a jump; at the bottom the follow logic keeps the view pinned, so the
        shrink is invisible.
        """
        if self._active_bubble is not None or self._recollapse_pending:
            return
        if not self._at_bottom():
            return
        messages = list(self._message_widgets)
        if len(messages) <= KEEP_WINDOW:
            return
        # Nothing to reclaim unless an expanded source sits beyond the window.
        if all(isinstance(widget, CollapsedHistoryLine) for widget in messages[:-KEEP_WINDOW]):
            return
        self._recollapse_pending = True
        self.call_after_refresh(self._run_deferred_recollapse)

    def _run_deferred_recollapse(self) -> None:
        self._recollapse_pending = False
        if self._active_bubble is not None or not self._at_bottom():
            return  # streaming resumed or user scrolled away while queued
        self._collapse_old_messages()
        # Collapsing shrinks the content above the viewport, so the scroll
        # position gets clamped — which fires watch_scroll_y with a decreasing
        # y and would immediately re-expand what we just collapsed. Re-arm
        # follow-at-bottom (the user genuinely is at the bottom; _is_following
        # suppresses that clamp-induced expansion pass) AND pin synchronously
        # in this same callback: rearming alone leaves the view parked at the
        # clamped position until some later follow event scrolls back down —
        # a visible jump-up-then-down two-stage mutation.
        self._rearm_follow_at_bottom()
        self.scroll_end(animate=False)

    def _expand_collapsed_in_view(self) -> list[Widget]:
        """Re-mount the source widget for collapsed lines the viewport has reached.

        Walks the tracking deque (the authoritative message list) and computes
        each entry's content-space position from measured heights rather than
        on-screen ``region``: per-child geometry is stale immediately after a
        scroll (and frozen under headless test), while the container's
        ``scroll_offset`` and each widget's ``size`` are stable. A collapsed
        line is expanded once the viewport's top edge has scrolled past its
        position. Each line is expanded at most once (``is_expanded`` latch),
        so repeated scroll events are cheap no-ops after the first reveal.

        Returns the source widgets that grew strictly ABOVE the viewport top —
        the only growth that shifts what the reader is looking at and so must
        be compensated in the scroll offset. Growth at or below the top (the
        line being hydrated, and everything further down) is left alone: the
        reader stays near the bottom of the hydrated region. Heights are
        measured synchronously per expansion (get_content_height) so the
        caller can correct the scroll position in the same callback — no
        intermediate frame at the uncorrected position.
        """
        visible_top = self.scroll_offset.y
        content_y = 0
        growth_above = 0
        for entry in list(self._message_widgets):
            if not isinstance(entry, CollapsedHistoryLine):
                content_y += self._content_row_height(entry)
                continue
            row_height = 1  # collapsed summary lines are always one row
            # Reveal the line once the viewport's top edge has reached or
            # scrolled past it (content_y <= visible_top), so scrolling all the
            # way to the top still expands the oldest collapsed message.
            if not entry.is_expanded and entry.source is not None and content_y <= visible_top:
                source = entry.source
                self._expand_line(entry)
                # A line at content_y < visible_top sits above the reader; its
                # growth pushes everything below it (including the viewport)
                # down and must be compensated. A line at content_y >= visible_top
                # is the one being hydrated: its growth lands below the reader.
                if content_y < visible_top and source is not None:
                    growth_above += max(0, self._measure_widget_height(source) - row_height)
            content_y += row_height
        return growth_above

    def _content_row_height(self, child: Widget) -> int:
        """Content-space height of a fully-mounted message widget.

        Must match the margin-box height layout actually reserves (content +
        vertical margins), not widget.size.height — Textual reports size as the
        content box only, so using it under-counts every message by its margins
        and corrupts the deque walk's above/below-viewport classification.
        Falls back to a single row for unmeasured widgets so the running offset
        never under-counts and expands the wrong line.
        """
        if not child.is_mounted:
            return 1
        measured = self._measure_widget_height(child)
        return measured if measured > 0 else 1

    def _expand_line(self, line: CollapsedHistoryLine) -> None:
        """Swap a collapsed summary line back for its retained source widget."""
        source = line.source
        if source is None:
            return
        line._expanded = True
        # Mount the retained source immediately before the summary line, then
        # drop the line — preserves scroll order (no Widget.replace in Textual 8.x).
        self.mount(source, before=line)
        line.remove()
        # Keep the tracking deque in sync: replace the line with its source.
        for index, tracked in enumerate(self._message_widgets):
            if tracked is line:
                self._message_widgets[index] = source
                break

    def _evict_if_needed(self) -> None:
        """Collapse old messages, then hard-drop the oldest past the scrollback cap."""
        self._collapse_old_messages()
        while len(self._message_widgets) >= self._max_scrollback:
            oldest = self._message_widgets.popleft()
            oldest.remove()

    def _mount_message(self, widget: Widget, *, force: bool) -> None:
        """Collapse/evict if needed, mount, track in the deque, and follow the bottom."""
        self._evict_if_needed()
        self.mount(widget)
        self._message_widgets.append(widget)
        # Collapse after appending so the keep-window counts the incoming message.
        self._collapse_old_messages()
        self._follow_scroll_end(force=force)

    def add_user_message(self, text: str) -> None:
        self._mount_message(UserMessage(text), force=True)

    def start_assistant_message(self, model_id: str = "", loading: bool = True) -> None:
        self.remove_retry_status()
        self._evict_if_needed()
        bubble = AssistantMessage(model_id=model_id, loading=loading)
        self._active_bubble = bubble
        self.mount(bubble)
        self._message_widgets.append(bubble)
        self.post_message(self.StreamingStarted())

    def append_text_delta(self, delta: str) -> None:
        self._on_active_bubble(lambda bubble: bubble.append_delta(delta))

    def append_reasoning_delta(self, delta: str) -> None:
        self._on_active_bubble(lambda bubble: bubble.append_reasoning(delta))

    def finish_assistant_message(self) -> None:
        if self._active_bubble is not None:
            self._active_bubble.finalize()
            self._active_bubble = None
        self.post_message(self.StreamingFinished())
        self.set_timer(self.SCROLL_THROTTLE_SECONDS, self._force_follow)

    def _force_follow(self) -> None:
        """Jump back to the bottom when a turn ends (timer callback)."""
        self._follow_scroll_end(force=True)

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
        self.remove_children()
        self._active_bubble = None
        self._retry_status = None
        self._follow_prompt = None
        self._message_widgets.clear()
        # Fresh log: re-arm follow so new content is tracked from the bottom.
        self._scroll_pending = False
        self._user_scrolled_away = False
        self._is_following = True
