"""AssistantMessage — the streaming assistant bubble.

Accumulates text/reasoning deltas, splits think/tool tags into sub-widgets,
and renders markdown segments with inline tool status lines.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress

from rich.markdown import Markdown as RichMarkdown
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import Static
from textual.widgets.markdown import MarkdownFence

from dendrophis.ui.widgets.chat.formatting import _escape_markup_value, _format_tool_args
from dendrophis.ui.widgets.chat.message_widgets import (
    AssistantLabel,
    CopyCodeButton,
    CustomMarkdown,
    InlineToolStatus,
    LoadingIndicator,
    ThoughtBubble,
)
from dendrophis.ui.widgets.chat.streaming_tags import (
    _ALL_KNOWN_TAGS,
    _ALL_OPEN_TAGS,
    _CLOSE_TAGS,
    _OPEN_TAGS,
    _TAG_CONFIG,
    _find_earliest_tag,
)
from dendrophis.ui.widgets.chat.text_cleaning import _clean_latex_shorthand
from dendrophis.ui.widgets.chat.tool_result_widgets import ToolResultMessage


class AssistantMessage(Vertical):
    """Streaming assistant response bubble with markdown rendering.

    Text segments are separated by inline tool-call widgets so that the full
    conversation flow (text → tool → result → text) is visible without
    scrolling away from the response.
    """

    class ContentRevealed(Message):
        """Posted when previously hidden content becomes visible.

        ChatView listens so scroll-follow is re-evaluated after layout
        settles — otherwise a growing thought bubble or waiting indicator
        can silently break auto-follow.
        """

    DEFAULT_CSS = """
    AssistantMessage {
        margin: 1 0 0 0;
        padding: 0 1;
        height: auto;
    }
    AssistantMessage CustomMarkdown {
        height: auto;
        margin-top: 0;
        padding: 0;
    }
    AssistantMessage ToolResultMessage {
        margin: 0 0 0 1;
        border-left: solid $panel-darken-2;
    }
    AssistantMessage InlineToolStatus {
        margin-top: 1;
    }
    """

    def __init__(self, model_id: str = "", loading: bool = True) -> None:
        super().__init__()
        # Segments render through a plain Static holding a Rich Markdown
        # renderable while streaming (cheap sync updates; the Rich render cost
        # lands on one paint per flush instead of a full widget-tree rebuild).
        # finalize() swaps each segment for a full CustomMarkdown tree so the
        # finished message keeps copy buttons and link handling.
        self._markdown: Static | CustomMarkdown = Static("")
        # All markdown segments (one per text chunk between tool calls)
        self._markdown_segments: list[Static | CustomMarkdown] = [self._markdown]
        # Text across ALL segments (used for copy-all)
        self._all_parts: list[str] = []
        # Text for the CURRENT segment only
        self._clean_parts: list[str] = []
        # Character count of the current segment, for the adaptive render throttle
        self._clean_char_count = 0
        self._clean_text = ""
        self._model_id = model_id
        self._has_reasoning = False
        self._loading = LoadingIndicator() if loading else None
        self._thought_bubble = ThoughtBubble()
        self._active_thought_bubble: ThoughtBubble = self._thought_bubble
        self._text_since_last_thought: bool = False  # True once text arrives after a thought
        self._in_think_tag: bool = False  # True while inside a think block
        self._pending_buf: str = ""  # chars buffered while detecting a tag boundary
        self._code_state: str | None = None  # None, '`', or '```' - tracks if we're in code
        self._token_count = 0
        self._render_pending: bool = False
        self._last_render_time: float = 0
        # "generating (Ns)" line shown while the provider is silent mid-stream
        self._generating_status: InlineToolStatus | None = None
        self._last_status_widget: InlineToolStatus | None = None
        # Maps tool call index → placeholder status widget, for updating once args arrive
        self._tool_status_by_index: dict[int, InlineToolStatus] = {}
        # Maps tool call index → tool name, so streaming progress re-labels keep the name
        self._tool_names_by_index: dict[int, str] = {}
        # Maps tool call ID → placeholder status widget, for placing results inline under tool calls
        self._tool_status_by_id: dict[str, InlineToolStatus] = {}
        self._mounted: bool = False
        self._finalized: bool = False

    def compose(self) -> ComposeResult:
        label_text = "🤖 Dendrophis"
        if self._model_id:
            # Shorten common model names
            model_short = self._model_id.split("/")[-1]
            label_text += f" [dim]({_escape_markup_value(model_short)})[/dim]"
        yield AssistantLabel(label_text)
        if self._loading:
            yield self._loading
        yield self._thought_bubble
        yield self._markdown

    def remove_loading(self) -> None:
        if self._loading:
            self._loading.remove()
            self._loading = None

    def show_generating(self, silent_seconds: float) -> None:
        """Show a ticking 'generating (Ns)' line while the provider is silent.

        Some providers (e.g. oMLX) buffer an entire tool call and emit it in
        one burst after generation completes, so no deltas arrive during the
        generation window. Without this the last streamed text just freezes
        and the UI looks hung.
        """
        if self._finalized:
            return
        was_hidden = self._generating_status is None
        if was_hidden:
            self._generating_status = InlineToolStatus("")
            self.mount(self._generating_status)
        self._generating_status.update(f"⋯ generating [dim]({silent_seconds:.0f}s)[/dim]")
        if was_hidden:
            # New visible content: let the chat re-evaluate scroll-follow.
            self.post_message(self.ContentRevealed())

    def hide_generating(self) -> None:
        if self._generating_status is not None:
            self._generating_status.remove()
            self._generating_status = None

    # ── Text rendering ────────────────────────────────────────────────────────

    def _render_clean(self) -> None:
        """Render accumulated text for the current segment to markdown.

        Synchronous: Static.update just swaps the renderable, so there is no
        in-flight worker for the next flush to cancel (the old exclusive
        worker group let 50ms flushes cancel each other mid-render on long
        responses, freezing the display until the stream paused). The Rich
        render cost lands on the single paint that follows the update.
        """
        current_text = _clean_latex_shorthand("".join(self._clean_parts))
        if current_text and isinstance(self._markdown, Static):
            self._markdown.update(RichMarkdown(current_text))
            self.post_message(self.ContentRevealed())

    def _schedule_render(self) -> None:
        """Schedule a render, throttled adaptively to the segment size.

        A Rich render costs roughly 30-120ms depending on segment size, so
        the interval grows with the accumulated text: a fixed 50ms throttle
        saturates the frame budget once a segment grows past a few KB.
        """
        if not self._render_pending:
            self._render_pending = True
            interval = min(0.05 + 0.02 * (self._clean_char_count / 1024), 1.5)
            self.set_timer(interval, self._do_throttled_render)

    def _do_throttled_render(self) -> None:
        """Perform the actual render, but skip if finalize() already ran."""
        self._render_pending = False
        if not self._finalized:
            self._render_clean()

    def append_delta(self, delta: str) -> None:
        """Route an incoming text delta through the think-tag state machine."""
        self.remove_loading()
        self._process_delta(delta)

    def _process_delta(self, delta: str) -> None:
        """State machine: splits delta into reasoning and response text.

        Handles tags that arrive split across multiple streaming chunks by
        buffering the tail of each chunk when it's a prefix of a known tag.
        Supports both <think> … </think> (DeepSeek) and
        <|channel>thought\n…<channel|> (Gemma 4).

        Also strips synthesized <tool_call> tags (from local models) from display.
        Backtick-aware: tags inside `code` or ```code``` blocks are treated as text.
        """
        text = self._pending_buf + delta
        self._pending_buf = ""

        # State: None, '`' (in inline code), or '```' (in code block)
        code_state = getattr(self, "_code_state", None)

        char_index = 0
        while char_index < len(text):
            # Always check think-tag state before scanning for backticks so code
            # inside <think>...</think> never leaks into visible prose.
            if self._in_think_tag:
                remaining_think = text[char_index:]
                close_pos, close_tag = _find_earliest_tag(remaining_think, _CLOSE_TAGS)
                if close_tag:
                    if close_pos:
                        self._route_reasoning(remaining_think[:close_pos])
                    self._in_think_tag = False
                    char_index += close_pos + len(close_tag)
                    continue
                buffered = self._try_buffer_partial(remaining_think, _CLOSE_TAGS, self._route_reasoning)
                if not buffered:
                    self._route_reasoning(remaining_think)
                break

            if code_state is None:
                remaining_slice = text[char_index:]
                inline_bt = text.find("`", char_index)
                tag_pos, matched_open_tag = _find_earliest_tag(remaining_slice, _ALL_OPEN_TAGS)
                tag_abs_pos = char_index + tag_pos if matched_open_tag else len(text)

                if matched_open_tag and (inline_bt == -1 or tag_abs_pos < inline_bt):
                    if tag_pos > 0:
                        self._process_normal_text(remaining_slice[:tag_pos])
                        if self._pending_buf:
                            self._pending_buf += remaining_slice[tag_pos:]
                            break
                    if matched_open_tag in _OPEN_TAGS:
                        self._in_think_tag = True
                        char_index = tag_abs_pos + len(matched_open_tag)
                        continue
                    associated_close_tag = ""
                    for open_tag, close_tag, _ in _TAG_CONFIG:
                        if open_tag == matched_open_tag:
                            associated_close_tag = close_tag
                            break
                    tool_end_pos = text.find(associated_close_tag, tag_abs_pos + len(matched_open_tag))
                    if tool_end_pos != -1:
                        char_index = tool_end_pos + len(associated_close_tag)
                        continue
                    self._pending_buf = text[tag_abs_pos:]
                    break

                if inline_bt == -1:
                    self._process_normal_text(remaining_slice)
                    break

                if inline_bt > char_index:
                    self._process_normal_text(text[char_index:inline_bt])
                    if self._pending_buf:
                        self._pending_buf += text[inline_bt:]
                        break

                tick_run = 0
                while inline_bt + tick_run < len(text) and text[inline_bt + tick_run] == "`":
                    tick_run += 1
                # Buffer trailing 1-2 backticks so a split ``` fence across chunks
                # does not mistakenly enter inline-code state.
                if inline_bt + tick_run == len(text) and tick_run < 3:
                    self._pending_buf = text[inline_bt:]
                    break

                if tick_run >= 3:
                    code_state = "```"
                    self._route_text("```")
                    char_index = inline_bt + 3
                else:
                    code_state = "`"
                    self._route_text("`")
                    char_index = inline_bt + 1

            elif code_state == "`":
                close_bt = text.find("`", char_index)
                newline_pos = text.find("\n", char_index)
                if newline_pos != -1 and (close_bt == -1 or newline_pos < close_bt):
                    # Unclosed inline backtick resets on newline so tag parsing recovers.
                    self._route_text(text[char_index : newline_pos + 1])
                    code_state = None
                    char_index = newline_pos + 1
                elif close_bt != -1:
                    self._route_text(text[char_index : close_bt + 1])
                    code_state = None
                    char_index = close_bt + 1
                else:
                    self._route_text(text[char_index:])
                    break

            elif code_state == "```":
                close_bt = text.find("```", char_index)
                if close_bt != -1:
                    self._route_text(text[char_index : close_bt + 3])
                    code_state = None
                    char_index = close_bt + 3
                else:
                    trailing_ticks = 0
                    while trailing_ticks < len(text) - char_index and text[len(text) - 1 - trailing_ticks] == "`":
                        trailing_ticks += 1
                    if 0 < trailing_ticks < 3:
                        split_at = len(text) - trailing_ticks
                        if split_at > char_index:
                            self._route_text(text[char_index:split_at])
                        self._pending_buf = text[split_at:]
                    else:
                        self._route_text(text[char_index:])
                    break

        self._code_state = code_state

    def _process_text_segment(self, text: str, code_state: str | None) -> None:
        """Process a segment of text that is outside code blocks.
        Handles think tags and tool_call tags."""
        if not text:
            return

        # If we're in a think tag, look for close tags
        if self._in_think_tag:
            self._process_think_text(text)
        else:
            self._process_normal_text(text)

    def _process_think_text(self, text: str) -> None:
        """Process text while inside a think tag, looking for close tags."""
        remaining = text
        while remaining:
            best_pos, best_tag = _find_earliest_tag(remaining, _CLOSE_TAGS)

            if best_tag:
                if best_pos:
                    self._route_reasoning(remaining[:best_pos])
                self._in_think_tag = False
                remaining = remaining[best_pos + len(best_tag) :]
            else:
                # Check for partial close tag at end
                buffered = self._try_buffer_partial(remaining, _CLOSE_TAGS, self._route_reasoning)
                if not buffered:
                    self._route_reasoning(remaining)
                return

    def _process_normal_text(self, text: str) -> None:
        """Process normal text, looking for think tags and tool_call tags."""
        remaining = text
        # Strip leading "thought" artifact (common with Gemma models) at the start of the response
        if not self._all_parts and not self._has_reasoning:
            lower_remaining = remaining.lower()
            if "thought".startswith(lower_remaining) and len(lower_remaining) < 7:
                self._pending_buf = remaining
                return
            if lower_remaining.startswith("thought"):
                length_to_strip = 7
                while length_to_strip < len(remaining) and remaining[length_to_strip].isspace():
                    length_to_strip += 1
                remaining = remaining[length_to_strip:]

        while remaining:
            # Find earliest think tag or tool_call tag
            think_pos, think_tag = _find_earliest_tag(remaining, _OPEN_TAGS)
            tool_pos, tool_tag = _find_earliest_tag(remaining, _ALL_OPEN_TAGS)

            # Determine which tag comes first
            best_position = len(remaining)
            best_tag = ""
            tag_type = ""
            associated_close_tag = ""

            if think_tag and think_pos < best_position:
                best_position = think_pos
                best_tag = think_tag
                tag_type = "think"

            if tool_tag and tool_pos < best_position:
                best_position = tool_pos
                best_tag = tool_tag
                tag_type = "tool"
                # Look up the close tag for this tool tag
                for open_tag, close_tag, _ in _TAG_CONFIG:
                    if open_tag == tool_tag:
                        associated_close_tag = close_tag
                        break

            if not best_tag:
                # No tags found, emit all as text
                buffered = self._try_buffer_partial(remaining, _ALL_OPEN_TAGS, self._route_text)
                if not buffered:
                    self._route_text(remaining)
                return

            # Emit text before tag
            if best_position:
                self._route_text(remaining[:best_position])

            if tag_type == "think":
                self._in_think_tag = True
                remaining = remaining[best_position + len(best_tag) :]
                # Process remaining text (may contain close tag)
                if remaining:
                    self._process_think_text(remaining)
                return

            # tool_call handling
            tool_end_position = remaining.find(associated_close_tag, best_position)
            if tool_end_position != -1:
                remaining = remaining[tool_end_position + len(associated_close_tag) :]
            else:
                self._pending_buf = remaining[best_position:]
                return

    def _try_buffer_partial(
        self,
        text: str,
        tags: list[str],
        emit_fn: Callable[[str], None],
    ) -> bool:
        """If *text* ends with a prefix of any tag, buffer that prefix and
        emit the rest via *emit_fn*. Returns True if buffering occurred."""
        for tag in tags:
            max_prefix = min(len(tag) - 1, len(text))
            for prefix_len in range(max_prefix, 0, -1):
                if text.endswith(tag[:prefix_len]):
                    if len(text) > prefix_len:
                        emit_fn(text[:-prefix_len])
                    self._pending_buf = text[-prefix_len:]
                    return True
        return False

    def _route_text(self, text: str) -> None:
        """Append text to the current visible markdown segment."""
        if not text:
            return
        if self._has_reasoning and self._active_thought_bubble and not self._active_thought_bubble._collapsed:
            self._active_thought_bubble.collapse()
        self._text_since_last_thought = True
        self._clean_parts.append(text)
        self._all_parts.append(text)
        self._clean_char_count += len(text)
        self._token_count += 1
        self._schedule_render()

    def _route_reasoning(self, text: str) -> None:
        """Append text to the active thought bubble.

        If text was already output since the last thought, mount a fresh bubble
        so each thought block gets its own collapsible rather than merging all
        reasoning into a single one.
        """
        if not text:
            return
        if not text.strip() and not self._has_reasoning:
            return
        if self._text_since_last_thought:
            # Freeze current markdown and create new segment for post-thought text
            self._freeze_current_segment()
            new_bubble = ThoughtBubble()
            new_md = Static("")
            self._markdown_segments.append(new_md)
            self._markdown = new_md
            # Mount thought bubble then new markdown, both after current content
            self.mount(new_bubble, new_md)
            self._active_thought_bubble = new_bubble
            self._text_since_last_thought = False
        self._has_reasoning = True
        self._active_thought_bubble.append_text(text)

    def append_reasoning(self, delta: str) -> None:
        """Public API: route reasoning_content field (DeepInfra) to thought bubble."""
        self.remove_loading()
        self._route_reasoning(delta)

    # ── Inline tool widgets ───────────────────────────────────────────────────

    def _freeze_current_segment(self) -> None:
        """Flush pending text into the active markdown and reset the part buffer."""
        self._render_clean()
        self._clean_parts = []
        self._clean_char_count = 0

    def add_tool_placeholder(self, index: int, tool_name: str, tool_call_id: str | None = None) -> None:
        """Mount a placeholder status line for a tool call that is still streaming arguments."""
        self.remove_loading()
        if self._has_reasoning and self._active_thought_bubble and not self._active_thought_bubble._collapsed:
            self._active_thought_bubble.collapse()
        self._text_since_last_thought = True
        self._freeze_current_segment()

        status = InlineToolStatus(f"⚙ {tool_name} [dim]…[/dim]")
        self._tool_status_by_index[index] = status
        self._tool_names_by_index[index] = tool_name
        if tool_call_id:
            self._tool_status_by_id[tool_call_id] = status
        self._last_status_widget = status

        new_md = Static("")
        self._markdown_segments.append(new_md)
        self._markdown = new_md

        self.mount(status, new_md)
        # Newly visible status line: let the chat keep following the stream.
        self.post_message(self.ContentRevealed())

    def update_tool_call_progress(self, index: int, token_estimate: int) -> None:
        """Re-label a streaming tool placeholder with a live token count.

        While the model generates a tool call's arguments the placeholder
        would otherwise sit static for the whole generation window — tens of
        seconds for large payloads — and look hung. The running token estimate
        proves the stream is alive. Once execution starts, ``add_inline_status``
        replaces it with the real argument summary.
        """
        status = self._tool_status_by_index.get(index)
        if status is None or self._finalized:
            return
        tool_name = self._tool_names_by_index.get(index, "")
        status.update(f"⚙ {tool_name} … [dim]{token_estimate:,} tok[/dim]")

    def update_tool_call_generating(self, index: int, elapsed_seconds: float) -> None:
        """Re-label a streaming tool placeholder with an elapsed-time indicator.

        Fallback for providers (e.g. oMLX) that buffer the whole tool-call
        payload into one SSE chunk: no incremental deltas means no token count
        to tick, so show wall-clock generation time instead. Same lifecycle as
        ``update_tool_call_progress``.
        """
        status = self._tool_status_by_index.get(index)
        if status is None or self._finalized:
            return
        tool_name = self._tool_names_by_index.get(index, "")
        status.update(f"⚙ {tool_name} … [dim]generating ({elapsed_seconds:.0f}s)[/dim]")

    def add_inline_status(
        self, tool_name: str, description: str, arguments: str, index: int = -1, tool_call_id: str | None = None
    ) -> None:
        """Update an existing placeholder (by index or ID) or mount a new status line."""
        self.remove_loading()
        if self._has_reasoning and self._active_thought_bubble and not self._active_thought_bubble._collapsed:
            self._active_thought_bubble.collapse()
        self._text_since_last_thought = True

        display_args = _format_tool_args(tool_name, arguments)
        label = f"⚙ {tool_name}{display_args}"
        if description:
            label += f" — {description}"

        # Update the placeholder created by add_tool_placeholder if we have one
        existing = None
        if index >= 0:
            existing = self._tool_status_by_index.pop(index, None)
        if existing is None and tool_call_id:
            existing = self._tool_status_by_id.get(tool_call_id)

        if existing is not None:
            existing.update(label)
            if tool_call_id:
                self._tool_status_by_id[tool_call_id] = existing
            self._last_status_widget = existing
            return

        # No placeholder — create the widget now (e.g. execution started without prior streaming)
        self._freeze_current_segment()
        status = InlineToolStatus(label)
        if tool_call_id:
            self._tool_status_by_id[tool_call_id] = status
        self._last_status_widget = status

        new_md = Static("")
        self._markdown_segments.append(new_md)
        self._markdown = new_md

        self.mount(status, new_md)
        # Newly visible status line: let the chat keep following the stream.
        self.post_message(self.ContentRevealed())

    def add_inline_result(
        self,
        tool_name: str,
        content: str,
        description: str,
        arguments: str,
        consecutive_failures: int,
        tool_call_id: str | None = None,
    ) -> None:
        """Mount a tool-result widget inline directly below the corresponding tool call status if found."""
        self._last_status_widget = None  # Prevent further updates to the previous status
        msg = ToolResultMessage(tool_name, content, description, arguments, consecutive_failures)

        existing_status = self._tool_status_by_id.pop(tool_call_id, None) if tool_call_id else None
        if existing_status is not None and existing_status.parent is not None:
            self.mount(msg, after=existing_status)
        elif self._markdown.parent is not None:
            self.mount(msg, before=self._markdown)
        else:
            self.mount(msg)
        # Newly visible result block: let the chat keep following the stream.
        self.post_message(self.ContentRevealed())

    def on_mount(self) -> None:
        """Ensure markdown content and copy buttons are rendered when mounted."""
        self._mounted = True
        if self._finalized:
            self._schedule_finalized_render()
        elif self._clean_parts:
            self._schedule_render()

    def _schedule_finalized_render(self) -> None:
        remaining_text = _clean_latex_shorthand("".join(self._clean_parts)).strip()

        async def _update_and_inject() -> None:
            # Wait for pending segment mounts to settle so the swap anchors
            # exist (replay and streaming call start/deltas/finish
            # synchronously, so segment mounts can still be in flight here).
            for _wait_step in range(50):
                if not any(
                    isinstance(segment, Static) and segment.parent is None for segment in self._markdown_segments
                ):
                    break
                if not self.is_attached:
                    return  # bubble detached mid-finalize (e.g. flattened); nothing to swap
                await asyncio.sleep(0.01)

            # Swap streaming segment Statics for full Markdown widgets so the
            # finished message keeps copy buttons and link handling. Streaming
            # renders through cheap Rich renderables; the widget tree is built
            # once here, at turn end.
            swapped_current = False
            for index, segment in enumerate(self._markdown_segments):
                if not isinstance(segment, Static):
                    continue
                if segment.parent is None:
                    if segment is self._markdown and remaining_text and self.is_attached:
                        markdown_widget = CustomMarkdown(remaining_text)
                        await self.mount(markdown_widget)
                        self._markdown_segments[index] = markdown_widget
                        self._markdown = markdown_widget
                        swapped_current = True
                    continue
                if segment is self._markdown:
                    source = remaining_text
                    swapped_current = True
                else:
                    content = segment.content
                    if isinstance(content, RichMarkdown):
                        source = content.markup
                    elif isinstance(content, str):
                        source = content
                    else:
                        source = ""
                markdown_widget = CustomMarkdown(source)
                await self.mount(markdown_widget, before=segment)
                self._markdown_segments[index] = markdown_widget
                if segment is self._markdown:
                    self._markdown = markdown_widget
                await segment.remove()
                if markdown_widget.source != source:
                    await markdown_widget.update(source)
            if remaining_text and not swapped_current and isinstance(self._markdown, CustomMarkdown):
                await self._markdown.update(remaining_text)
            # Inject copy buttons into every markdown segment
            for markdown_widget in self._markdown_segments:
                for child_widget in list(markdown_widget.walk_children()):
                    if isinstance(child_widget, MarkdownFence) and child_widget.code:
                        parent_widget = child_widget.parent
                        if parent_widget is not None:
                            sibling_widgets = list(parent_widget.children)
                            if child_widget in sibling_widgets:
                                fence_index = sibling_widgets.index(child_widget)
                                if fence_index > 0 and isinstance(sibling_widgets[fence_index - 1], CopyCodeButton):
                                    continue
                            with suppress(Exception):
                                await parent_widget.mount(CopyCodeButton(child_widget.code), before=child_widget)
            # Final render can grow the bubble after any follow check ran.
            self.post_message(self.ContentRevealed())

        self.run_worker(_update_and_inject(), group="md_finalize", exclusive=True)

    # ── Finalise ──────────────────────────────────────────────────────────────

    class ThoughtCompleted(Message):
        """Re-export of ThoughtBubble.ThoughtCompleted so ChatView can @listen
        without importing the leaf-widget module."""

    def finalize(self) -> None:
        """Render final markdown and inject copy buttons above each code fence.

        Also flushes any buffered think-tag text (_pending_buf) so it isn't
        silently dropped if the stream ended mid-tag (e.g. on error).
        """
        self._finalized = True
        self.remove_loading()
        self.hide_generating()

        was_thinking = self._in_think_tag
        # Explicitly end thinking state without injecting a literal closing tag into display
        if self._in_think_tag:
            self._in_think_tag = False

        # Flush any buffered partial tag text before finalizing
        if self._pending_buf:
            pending_text = self._pending_buf
            self._pending_buf = ""
            if pending_text.startswith("<tool_call>") or pending_text.startswith("<tool_call|>"):
                tag_length = len("<tool_call|>") if pending_text.startswith("<tool_call|>") else len("<tool_call>")
                tool_body = pending_text[tag_length:].lstrip()
                # Suppress only truncated JSON tool-call payloads; preserve plain prose mentions.
                if not tool_body.startswith("{"):
                    self._route_text(pending_text)
            else:
                is_known_tag_prefix = any(known_tag.startswith(pending_text) for known_tag in _ALL_KNOWN_TAGS)
                if not is_known_tag_prefix:
                    if was_thinking:
                        self._route_reasoning(pending_text)
                    else:
                        self._route_text(pending_text)

        # Collapse the active thought bubble if thinking has finished
        if self._active_thought_bubble and not self._active_thought_bubble._collapsed:
            self._active_thought_bubble.collapse()

        has_tools_or_status = bool(
            self._tool_status_by_index or self._tool_status_by_id or self._last_status_widget
        ) or any(isinstance(child, (InlineToolStatus, ToolResultMessage)) for child in self.children)
        if not self._all_parts and not self._has_reasoning and not has_tools_or_status:
            self.remove()
            return

        # Full text across all segments (for copy-all via AssistantLabel)
        self._clean_text = _clean_latex_shorthand("".join(self._all_parts)).strip()
        if self._mounted:
            self._schedule_finalized_render()
