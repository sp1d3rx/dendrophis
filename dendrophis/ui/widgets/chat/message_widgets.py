"""Leaf widgets rendered inside the chat log."""

from __future__ import annotations

import time
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.message import Message
from textual.widgets import Markdown, Static


class UserMessage(Static):
    """Chat bubble displaying a user's message as a single leaf widget."""

    DEFAULT_CSS = """
    UserMessage {
        height: auto;
        margin: 1 0;
        padding: 0 1;
        color: $accent;
    }
    """

    def __init__(self, text: str) -> None:
        super().__init__(Text.assemble(("👤 You\n", "bold"), (text,)), markup=False)
        self._text = text


class FollowPrompt(Static):
    """Jump-to-latest banner: click to snap back to the newest output.

    Docked to the bottom of the ChatView viewport so it stays visible while
    the user reads scrollback and new content grows below it.
    """

    DEFAULT_CSS = """
    FollowPrompt {
        dock: bottom;
        height: 1;
        width: 100%;
        background: $accent;
        color: $text;
        text-align: center;
        text-style: bold;
    }
    FollowPrompt:hover {
        background: $primary;
    }
    """

    class JumpToLatest(Message):
        """Ask the parent ChatView to scroll back to the bottom."""

    def __init__(self) -> None:
        super().__init__("\u2193 new output \u2014 click to follow \u2193", id="follow-prompt")

    def on_click(self) -> None:
        self.post_message(self.JumpToLatest())


class LoadingIndicator(Static):
    """Subtle pulsing loading indicator with TTFT timer."""

    DEFAULT_CSS = """
    LoadingIndicator {
        height: 1;
        color: $primary;
        margin-top: 0;
        padding-left: 1;
    }
    """

    def on_mount(self) -> None:
        self._frames = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        self._index = 0
        self._start_time = time.monotonic()
        self.set_interval(0.1, self._update_frame)

    def _update_frame(self) -> None:
        elapsed = time.monotonic() - self._start_time
        frame = self._frames[self._index]
        self.update(f"{frame} waiting... {elapsed:.1f}s", layout=False)
        self._index = (self._index + 1) % len(self._frames)


class AssistantLabel(Static):
    """Clickable label above an assistant bubble; click copies the response."""

    DEFAULT_CSS = """
    AssistantLabel {
        text-style: bold;
        color: $primary;
        width: auto;
        padding: 0 1;
    }
    AssistantLabel:hover {
        background: $accent;
        color: $text;
    }
    """

    def on_click(self) -> None:
        parent = self.parent
        if hasattr(parent, "_clean_text") and parent._clean_text:
            self.app.copy_to_clipboard(parent._clean_text.strip())
            self.app.notify("Copied response to clipboard!", severity="information", timeout=2)


class ThoughtBubble(VerticalScroll):
    """Collapsible area for reasoning/thought tokens.

    Mounts its scrollable header/body child widgets only while streaming or
    expanded. When collapsed (the steady state for historical turns), the
    bubble renders its single-line expand header directly with zero child
    widgets so tool-heavy turns do not keep dozens of idle MessagePump tasks.
    """

    DEFAULT_CSS = """
    ThoughtBubble {
        background: $panel;
        border-left: solid $accent;
        color: $accent;
        margin: 1 2;
        width: 100%;
        height: auto;
        max-height: 6;
        scrollbar-gutter: stable;
        scrollbar-size-vertical: 1;
        display: none;
    }
    #thought-header {
        color: $accent;
        width: 100%;
        height: 1;
    }
    #thought-text {
        color: $text-muted;
        width: 100%;
        height: auto;
        margin-top: 1;
    }
    """

    _STREAMING_TAIL_CHARS = 2048

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._total_chars = 0
        self._collapsed = False
        self._streaming = False
        self._full_text_synced = False
        self._flush_pending = False
        self._flush_timer: Any = None
        # Last header markup displayed, so unchanged flushes skip repaints.
        self._header_text = "🧠 [bold]Thought[/bold]"
        self._header_widget: Static | None = None
        self._body_widget: Static | None = None
        # Coalesces the post-layout bottom-scroll correction: body.update()
        # leaves virtual_size stale until the next layout pass, so an immediate
        # scroll_end lands above the true bottom and the newest line sits below
        # the fold until the following flush corrects it (the flicker). The
        # correction scroll is deferred to after layout, where geometry is
        # fresh; this flag keeps a burst of flushes from stacking corrections.
        self._bottom_scroll_pending = False
        # Rendered line count at the last flush. The stale-geometry deficit only
        # appears when the line count changes between flushes, so the deferred
        # correction is scheduled only then — steady-state flushes (fixed tail
        # window) keep the single immediate scroll and skip the extra repaint.
        self._last_rendered_lines = 0

    def render(self) -> Text:
        """Render the collapsed 1-line header directly when no child widgets are mounted."""
        return Text.from_markup(self._header_text)

    def _ensure_children(self, *, initial_body: str = "") -> tuple[Static, Static]:
        """Lazily mount the scrollable header and body widgets when expanded or streaming."""
        if self._header_widget is not None and self._body_widget is not None:
            return self._header_widget, self._body_widget
        header_widget = Static(self._header_text, id="thought-header", markup=True)
        body_widget = Static(initial_body, id="thought-text", markup=False)
        self._header_widget = header_widget
        self._body_widget = body_widget
        self.mount(header_widget, body_widget)
        return header_widget, body_widget

    def _release_children(self) -> None:
        """Remove header/body child widgets while collapsed to reclaim MessagePump tasks."""
        header_widget = self._header_widget
        body_widget = self._body_widget
        self._header_widget = None
        self._body_widget = None
        if header_widget is not None:
            header_widget.remove()
        if body_widget is not None:
            body_widget.remove()

    def _set_header(self, markup: str) -> None:
        """Update the fixed 1-row header only when its text actually changed."""
        if markup == self._header_text:
            return
        self._header_text = markup
        if self._header_widget is not None:
            self._header_widget.update(markup, layout=False)
        elif self.is_mounted:
            self.refresh(layout=False)

    def _schedule_bottom_scroll(self, rendered_lines: int) -> None:
        """Pin the viewport to the newest line, correcting after layout.

        ``body.update()`` swaps the renderable but leaves ``virtual_size``
        stale until the next layout pass, so scrolling immediately lands above
        the true bottom by however many lines the text just grew — the newest
        reasoning then sits below the fold until the next flush pulls it back,
        which reads as flicker while the bubble lengthens. An immediate
        ``scroll_end`` is kept as a best effort; when the rendered line count
        changed (the only case that makes the stale geometry wrong), a
        coalesced correction runs after the layout pass where geometry is fresh.
        Steady-state flushes with an unchanged line count skip the correction.
        """
        self.scroll_end(animate=False)
        if rendered_lines == self._last_rendered_lines:
            return
        self._last_rendered_lines = rendered_lines
        if not self._bottom_scroll_pending:
            self._bottom_scroll_pending = True
            self.call_after_refresh(self._correct_bottom_scroll)

    def _correct_bottom_scroll(self) -> None:
        """Post-layout correction: scroll to the now-accurate bottom."""
        self._bottom_scroll_pending = False
        self.scroll_end(animate=False)

    def compose(self) -> ComposeResult:
        # Children are mounted lazily only while streaming or expanded.
        return
        yield  # pragma: no cover - keeps generator signature for ComposeResult

    def on_mount(self) -> None:
        # is_mounted is still False while on_mount runs — Textual sets the
        # flag only after the Mount event finishes dispatching — so the
        # is_mounted-guarded flush and display update must be deferred until
        # the mount completes. Without this, a bubble that received its text
        # before mounting (session replay appends everything synchronously,
        # and finalize() collapses the bubble before it mounts) stays blank
        # forever: the body widget never receives the reasoning text.
        self.call_after_refresh(self._flush_thought)
        self.call_after_refresh(self._update_display_state)

    class ContentRevealed(Message):
        """Posted when the bubble becomes visible, so parents re-evaluate follow."""

    class ThoughtCompleted(Message):
        """Posted when the bubble collapses after thinking finishes.

        Collapsing shrinks virtual_size; a bottom-pinned chat would otherwise
        read the new geometry as scrolled-away and flash the follow banner.
        """

    def _recent_tail_text(self) -> str:
        """Return only the trailing slice needed while streaming in a 6-line viewport."""
        if self._total_chars <= self._STREAMING_TAIL_CHARS:
            return "".join(self._parts)
        tail_chunks: list[str] = []
        collected_chars = 0
        for part in reversed(self._parts):
            tail_chunks.append(part)
            collected_chars += len(part)
            if collected_chars >= self._STREAMING_TAIL_CHARS:
                break
        tail_chunks.reverse()
        return "".join(tail_chunks)[-self._STREAMING_TAIL_CHARS :]

    def _cancel_flush_timer(self) -> None:
        if self._flush_timer is not None:
            self._flush_timer.stop()
            self._flush_timer = None
        self._flush_pending = False

    def on_unmount(self) -> None:
        self._cancel_flush_timer()

    def _flush_thought(self) -> None:
        self._flush_timer = None
        self._flush_pending = False
        if not self.is_mounted or not self._parts:
            return
        if self._streaming and not self._collapsed:
            rendered_text = self._recent_tail_text()
            self._full_text_synced = self._total_chars <= self._STREAMING_TAIL_CHARS
        else:
            rendered_text = "".join(self._parts)
            self._full_text_synced = True
        if not rendered_text.strip():
            return
        was_hidden = self.styles.display != "block"
        self.styles.display = "block"
        if not self._collapsed:
            if self._streaming:
                self._set_header("🧠 [bold]Thinking...[/bold]")
            else:
                self._set_header("🧠 [bold]Thought[/bold] [dim](click to collapse)[/dim]")
            had_children = self._body_widget is not None
            _header_widget, body_widget = self._ensure_children(initial_body=rendered_text)
            body_widget.styles.display = "block"
            if had_children:
                body_widget.update(rendered_text)
            if self.virtual_size.height > 6:
                self.styles.height = 6
            else:
                self.styles.height = "auto"
            self._schedule_bottom_scroll(rendered_text.count("\n") + 1)
        else:
            self._set_header("🧠 [bold]Thought[/bold] [dim](click to expand)[/dim]")
            self._release_children()
            self.styles.height = 1
        if was_hidden:
            # Authoritative reveal notice: posted only once the body content
            # is rendered, so the chat's post-layout follow check sees the
            # bubble's real height instead of the empty pre-flush stub.
            self.post_message(self.ContentRevealed())

    def append_text(self, text: str) -> None:
        self._parts.append(text)
        self._total_chars += len(text)
        self._full_text_synced = False
        if not text.strip() and len(self._parts) == 1:
            return

        was_hidden = self.styles.display != "block"
        self.styles.display = "block"
        self._collapsed = False
        self._streaming = True

        if not self.is_mounted:
            return

        if was_hidden:
            # First reveal of this bubble's turn: announce immediately so the
            # chat keeps following during the pre-flush window (display:block
            # already occupies layout). The throttled flush announces again
            # after growing the real content — that second announcement is
            # the authoritative post-growth follow check.
            self.post_message(self.ContentRevealed())

        if not self._flush_pending:
            self._flush_pending = True
            self._flush_timer = self.set_timer(0.10, self._flush_thought)

    def collapse(self) -> None:
        """Collapse the thought bubble after thinking finishes.

        The collapse is a synchronous style change that may shrink the chat's
        virtual_size before any layout pass runs. The completion notice is
        therefore posted unconditionally (the ChatView handler gates on
        streaming state and user scroll intent); an is_mounted check here
        would silently drop it whenever collapse races the bubble's initial
        mount.
        """
        self._streaming = False
        self._cancel_flush_timer()
        was_expanded = not self._collapsed
        self._collapsed = True
        self._flush_thought()
        self._update_display_state()
        if was_expanded:
            # Bubble up so the chat can re-follow the shrunken content.
            self.post_message(self.ThoughtCompleted())

    def on_click(self) -> None:
        """Toggle collapsed/expanded state on click."""
        self._streaming = False
        self._cancel_flush_timer()
        self._collapsed = not self._collapsed
        self._update_display_state()

    def _update_display_state(self) -> None:
        """Update display heights, child widgets, and text based on collapsed state."""
        if not self.is_mounted:
            return
        if self._collapsed:
            self._release_children()
            self.styles.height = 1
            self._set_header("🧠 [bold]Thought[/bold] [dim](click to expand)[/dim]")
        else:
            self._set_header("🧠 [bold]Thought[/bold] [dim](click to collapse)[/dim]")
            had_children = self._body_widget is not None
            full_text = "".join(self._parts) if self._parts else ""
            _header_widget, body_widget = self._ensure_children(initial_body=full_text)
            body_widget.styles.display = "block"
            if had_children and not self._full_text_synced and self._parts:
                body_widget.update(full_text)
            self._full_text_synced = True
            if self.virtual_size.height > 6:
                self.styles.height = 6
            else:
                self.styles.height = "auto"


class CopyCodeButton(Static):
    """Slim button that sits flush on top of a code block."""

    DEFAULT_CSS = """
    CopyCodeButton {
        width: 100%;
        height: 1;
        background: $panel-lighten-1;
        color: $text-muted;
        text-align: right;
        padding: 0 1;
        margin-top: 1;
        margin-bottom: 0;
    }
    CopyCodeButton:hover {
        background: $accent;
        color: $background;
        text-style: bold;
    }
    """

    def __init__(self, code: str) -> None:
        super().__init__("📋 copy")
        self._code = code

    def on_click(self) -> None:
        self.app.copy_to_clipboard(self._code.strip())
        self.app.notify("Code block copied to clipboard", severity="information", timeout=2)


class CustomMarkdown(Markdown):
    """Markdown subclass — keeps open_links off so custom links don't open a browser."""

    DEFAULT_CSS = """
    CustomMarkdown MarkdownFence {
        margin-top: 0;
    }
    """

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("open_links", False)
        super().__init__(*args, **kwargs)


class InlineToolStatus(Static):
    """Compact 1-line tool-call status rendered inline inside an assistant bubble."""

    DEFAULT_CSS = """
    InlineToolStatus {
        height: 1;
        color: $text-muted;
        text-style: italic;
        padding: 0 1;
        margin: 0;
    }
    """

    def update(self, content: Any = "", *, layout: bool = False) -> None:
        """Re-label in place without triggering full-screen layout reflow by default."""
        super().update(content, layout=layout)
