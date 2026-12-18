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
        # Guard against queueing multiple deferred expand passes while one is
        # already pending (rapid scroll events would otherwise stack callbacks).
        self._expand_pending = False
        # Same de-dup latch for the scroll-down re-collapse pass.
        self._recollapse_pending = False
        # Scroll target of a pending anchor restore. The restore's own scroll
        # correction is an internal adjustment, not user intent: when it
        # applies, watch_scroll_y must not treat it as a scroll-down that
        # re-collapses history (which would snap the reader to the bottom).
        self._anchor_restore_target: float | None = None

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
        elif self._new_output_while_away and (self._follow_prompt is None or not self._follow_prompt.is_mounted):
            # Only claim "new output" when output actually arrived while the
            # user was scrolled away — a follow-check triggered by layout
            # churn (resize, hydration, a stale timer) must not flash the
            # banner on its own. Reuse the single mounted banner; build a
            # fresh one only when the reference is stale (removed without the
            # cache being cleared, e.g. removal racing an async teardown) —
            # mounting a second banner would collide on the 'follow-prompt'
            # ID and Textual aborts the app (DuplicateIdsError).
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
        # Every caller resumes following (bottom reached, banner clicked,
        # forced follow), so any pending "new output" claim is resolved.
        self._new_output_while_away = False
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
        # Consume any pending anchor-restore marker: the restore's own scroll
        # correction is an internal adjustment, not user intent, and must not
        # trigger the scroll-down re-collapse (which would snap the reader
        # back to the bottom mid-read).
        restore_target = self._anchor_restore_target
        self._anchor_restore_target = None
        is_anchor_restore = restore_target is not None and current_y == restore_target
        if current_y > previous_y:
            # Scrolling down: once back at the bottom, re-collapse any history
            # the user expanded earlier so widget count stays bounded.
            if not is_anchor_restore:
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
        top = self.scroll_offset.y
        zone = self._hydration_zone(top)
        if not zone:
            return
        # Anchor BELOW the hydration zone: the first widget this pass does not
        # remove, at or below the viewport top. All of the zone's growth —
        # including a summary straddling the top edge — is then compensated,
        # so the reader's content below stays on the same screen rows.
        # (Anchoring on a hydrating line itself would follow it to its source
        # and let the full message's growth push the reader's target down.)
        # virtual_region is scroll-independent and layout-settled here, so the
        # anchor and its row offset are exact.
        anchor = self._find_viewport_anchor(top, skip=set(zone))
        if anchor is None:
            return  # no stable widget to anchor on; retry on the next scroll
        widget, row_offset = anchor
        predicted = self._predict_restore_target(zone, widget, row_offset)
        scroll_before = self.scroll_offset.y
        for line in zone:
            self._expand_line(line)
        scroll_at_mutation = self.scroll_offset.y
        if predicted is not None:
            # Apply the predicted correction synchronously, in the same
            # callback as the mutation, so the frame that renders the mutation
            # already shows the corrected position — no displaced frame.
            # set_scroll bypasses the stale pre-mutation max_scroll_y clamp;
            # the watcher is invoked manually (set_scroll skips watchers) to
            # sync the scrollbar and consume the restore marker.
            self.set_scroll(None, predicted)
            applied = self.scroll_offset.y
            self._anchor_restore_target = applied
            self.watch_scroll_y(scroll_before, applied)
            scroll_at_mutation = applied
        # virtual_region is layout-cached, so the exact post-mutation geometry
        # is only measurable on the next frame: the restore fine-tunes there.
        self.call_after_refresh(lambda: self._anchor_after_expand(widget, row_offset, scroll_at_mutation))

    def _predict_restore_target(
        self, lines: list[CollapsedHistoryLine], anchor: Widget, row_offset: float
    ) -> float | None:
        """Predicted restore target, simulating the post-mutation vertical layout.

        Hydrated lines are replaced by their sources; a detached source retains
        its last arranged height in ``outer_size`` and its margins in styles,
        so the simulation is exact whenever the width and content have not
        changed since the source was last mounted. Returns None when any
        needed geometry is unknown — the caller then relies on the exact
        next-frame restore alone.

        Vertical layout (textual/layouts/vertical.py): content tops advance by
        each widget's height plus the collapsed margin max(bottom_i, top_{i+1}),
        starting at the first widget's top margin; a widget's margin-box top is
        its content top minus its own top margin. Only widgets up to the anchor
        are walked — growth below the anchor cannot move it. The pre-mutation
        anchor position is already encoded in ``row_offset``.
        """
        line_ids = {id(line) for line in lines}
        seq: list[tuple[float, float, float]] = []  # (height, margin_top, margin_bottom) post-mutation
        for entry in self._message_widgets:
            if id(entry) in line_ids:
                source = entry.source
                assert source is not None
                height = source.outer_size.height
                if height <= 0:
                    return None  # source never laid out; height unknown
                margin = source.styles.margin
            else:
                region = entry.virtual_region
                if region.height == 0:
                    return None
                height = region.height
                margin = entry.styles.margin
            seq.append((height, margin.top, margin.bottom))
            if entry is anchor:
                break
        else:
            return None  # anchor not in the deque; nothing to simulate
        content_top = seq[0][1]
        for i in range(len(seq) - 1):
            height, _top, bottom = seq[i]
            content_top += height + max(bottom, seq[i + 1][1])
        _height, margin_top, _bottom = seq[-1]
        return content_top - margin_top + row_offset

    def _anchor_after_expand(self, anchor: Widget, row_offset: float, scroll_at_mutation: float) -> None:
        """Fine-tune the restore with exact post-layout geometry.

        Runs one frame after the expand pass, when the post-mutation layout
        has been composed and virtual_region reflects it. If the synchronous
        prediction in the expand pass was exact this is a no-op; otherwise it
        corrects the residual. A scroll the user made since the mutation is
        composed on top of the compensation (added to the target) rather than
        cancelling it — skipping would leave the growth uncompensated and
        displace the reader's content toward older rows.
        """
        if anchor.parent is None:
            return  # torn down unexpectedly; nothing safe to measure
        region = anchor.virtual_region_with_margin
        if region.height == 0:
            return  # no settled geometry; nothing reliable to measure
        user_delta = self.scroll_offset.y - scroll_at_mutation
        target = region.y + row_offset + user_delta
        if round(target) == round(self.scroll_offset.y):
            return  # prediction was exact; nothing to correct
        self._anchor_restore_target = target
        self.scroll_to(y=target, animate=False, immediate=True)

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

    def _hydration_zone(self, top: float) -> list[CollapsedHistoryLine]:
        """Collapsed lines at or above the viewport top that a pass would hydrate.

        A line hydrates once the viewport's top edge has reached or scrolled
        past its position, so scrolling all the way to the top still expands
        the oldest collapsed message. Positions come from each line's own
        virtual_region — exact content-space geometry — not a running height
        total, which drifted by every widget's margins and wrapped summary
        rows and so expanded the wrong lines.
        """
        zone: list[CollapsedHistoryLine] = []
        for entry in self._message_widgets:
            if not isinstance(entry, CollapsedHistoryLine):
                continue
            if entry.is_expanded or entry.source is None or entry.parent is None:
                continue
            region = entry.virtual_region
            if region.height == 0:
                continue  # no settled geometry yet; a later pass will retry
            if region.y <= top:
                zone.append(entry)
        return zone

    def _find_viewport_anchor(self, top: float, skip: set[Widget]) -> tuple[Widget, float] | None:
        """First widget below the hydration zone to anchor the viewport on.

        The anchor is the first widget (in content order) that this pass does
        not remove and whose margin box extends below the viewport's top row,
        plus the row offset of the top edge within its margin box (negative
        when the anchor's top sits below the viewport top). Anchoring below
        the zone keeps the reader's content on the same screen rows across
        hydration. Positions come from virtual_region_with_margin — exact,
        scroll-independent geometry once layout has settled.
        """
        for entry in self._message_widgets:
            if entry in skip or entry.parent is None:
                continue
            region = entry.virtual_region_with_margin
            if region.height == 0:
                continue
            if region.y + region.height > top:
                return entry, top - region.y
        return None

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
        if self._user_scrolled_away:
            self._new_output_while_away = True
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
        if self._user_scrolled_away:
            # Non-reasoning tokens arrived after the user became unsticky:
            # the jump-to-latest banner may claim "new output".
            self._new_output_while_away = True
        self._on_active_bubble(lambda bubble: bubble.append_delta(delta))

    def append_reasoning_delta(self, delta: str) -> None:
        # Reasoning tokens never raise the jump-to-latest banner.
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
        self.remove_children()
        self._active_bubble = None
        self._retry_status = None
        self._follow_prompt = None
        self._new_output_while_away = False
        self._message_widgets.clear()
        # Fresh log: re-arm follow so new content is tracked from the bottom.
        self._scroll_pending = False
        self._user_scrolled_away = False
        self._is_following = True
