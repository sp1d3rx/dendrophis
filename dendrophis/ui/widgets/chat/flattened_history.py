"""Flattened history rendering and line-virtualized FrozenHistory slab for ChatView.

Messages that age out of ChatView's live keep-window are converted into
lightweight FlattenedMessage records (not mounted DOM widgets) and rendered
inside a single line-virtualized FrozenHistory widget at the top of ChatView.
This keeps mounted widget and MessagePump task counts constant regardless of
scrollback depth while preserving full scrollback content and text selection.

Two extraction paths share one set of renderers:

- ``flatten_widget`` — live age-out; reads the retiring widget's fields.
- ``flatten_message`` — session replay; reads a transcript message dict
  (tool results matched to their call arguments by the caller).
"""

from __future__ import annotations

import bisect
from typing import TYPE_CHECKING, Any, ClassVar

from rich.console import Console, Group
from rich.markdown import Heading as RichHeading
from rich.markdown import HorizontalRule as RichHorizontalRule
from rich.markdown import Markdown as RichMarkdown
from rich.segment import Segment
from rich.text import Text
from textual.content import Content
from textual.strip import Strip
from textual.style import Style
from textual.visual import RenderOptions
from textual.widget import Widget

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.formatting import _escape_markup_value, _format_tool_args
from dendrophis.ui.widgets.chat.message_widgets import InlineToolStatus, ThoughtBubble, UserMessage
from dendrophis.ui.widgets.chat.system_widgets import ErrorMessage, SystemMessage
from dendrophis.ui.widgets.chat.tool_result_widgets import (
    ProcessedToolResult,
    ToolResultMessage,
    process_tool_result,
)

if TYPE_CHECKING:
    from textual.geometry import Size

# Messages within this many of the newest are kept fully interactive.
KEEP_WINDOW = 8


def _extract_pure_text(renderable: Any) -> Text | None:
    """Return a single Rich Text when renderable contains only Text items (no Markdown)."""
    if isinstance(renderable, Text):
        return renderable
    if isinstance(renderable, Group) and all(isinstance(child, Text) for child in renderable.renderables):
        if not renderable.renderables:
            return Text("")
        if len(renderable.renderables) == 1:
            return renderable.renderables[0]
        return Text("\n").join(renderable.renderables)
    return None


_PREBAKE_WIDTH = 5000
_PREBAKE_RULE_TEXT = "─" * 30


class _UnpaddedHeading(RichHeading):
    """Left-aligned heading variant so wide pre-baking does not center-pad H1 text."""

    def __rich_console__(self, console: Console, options: Any):
        del console, options
        heading_text = self.text.copy()
        heading_text.justify = "left"
        yield heading_text


class _CompactHorizontalRule(RichHorizontalRule):
    """Fixed-width divider rule so wide pre-baking does not emit 5,000-char lines."""

    def __rich_console__(self, console: Console, options: Any):
        del console, options
        yield Text(_PREBAKE_RULE_TEXT, style="dim")


class _PrebakeMarkdown(RichMarkdown):
    """RichMarkdown variant safe to render once at wide width for fast Content re-wrapping."""

    elements: ClassVar[dict[str, type[Any]]] = {
        **RichMarkdown.elements,
        "heading_open": _UnpaddedHeading,
        "hr": _CompactHorizontalRule,
    }


def _rewrite_for_prebake(renderable: Any) -> Any:
    """Swap RichMarkdown nodes for _PrebakeMarkdown without mutating stored entry.content."""
    if isinstance(renderable, RichMarkdown) and not isinstance(renderable, _PrebakeMarkdown):
        return _PrebakeMarkdown(renderable.markup)
    if isinstance(renderable, Group):
        return Group(*[_rewrite_for_prebake(child) for child in renderable.renderables])
    return renderable


def _bake_renderable_to_content(renderable: Any, console: Console) -> Content:
    """Render Rich renderables (including Markdown + Pygments) once into re-wrappable Content."""
    pure_text = _extract_pure_text(renderable)
    if pure_text is not None:
        return Content.from_rich_text(pure_text, console=console)

    prebake_renderable = _rewrite_for_prebake(renderable)
    bake_options = console.options.update(highlight=False, width=_PREBAKE_WIDTH, height=None)
    raw_lines = Segment.split_lines(console.render(prebake_renderable, bake_options))
    text_lines: list[Text] = []
    for line_segments in raw_lines:
        trimmed_segments = list(line_segments)
        while trimmed_segments and not trimmed_segments[-1].text.strip():
            trimmed_segments.pop()
        if trimmed_segments:
            final_segment = trimmed_segments[-1]
            stripped_tail = final_segment.text.rstrip(" ")
            if stripped_tail != final_segment.text:
                trimmed_segments[-1] = Segment(stripped_tail, final_segment.style, final_segment.control)
        line_text = Text()
        for segment in trimmed_segments:
            if segment.text:
                line_text.append(segment.text, style=segment.style)
        text_lines.append(line_text)

    combined_text = Text("\n").join(text_lines) if text_lines else Text("")
    return Content.from_rich_text(combined_text, console=console)


class FlattenedMessage:
    """Lightweight read-only history entry rendered inside FrozenHistory (zero DOM task)."""

    __slots__ = (
        "_baked_content",
        "_heights_by_width",
        "_owner",
        "_strips_by_width",
        "content",
    )

    def __init__(self, content: Any) -> None:
        self.content = content
        self._baked_content: Content | None = None
        self._heights_by_width: dict[int, int] = {}
        # Bounded 2-width cache populated only for visible viewport entries.
        self._strips_by_width: dict[int, tuple[Strip, ...]] = {}
        self._owner: FrozenHistory | None = None

    def invalidate_cache(self) -> None:
        """Drop width-dependent caches (e.g. on theme change)."""
        self._strips_by_width.clear()
        self._heights_by_width.clear()
        self._baked_content = None

    def remove(self) -> None:
        """Evict this entry from its owning FrozenHistory slab, if attached."""
        if self._owner is not None:
            self._owner.remove_entry(self)

    def _ensure_baked(self, console: Console) -> Content:
        if self._baked_content is None:
            self._baked_content = _bake_renderable_to_content(self.content, console)
        return self._baked_content

    def measure_height(
        self,
        console: Console,
        render_options: RenderOptions,
        content_width: int,
    ) -> int:
        """Return total wrapped row height (including 1-row top spacer) without allocating Strips."""
        cached_height = self._heights_by_width.get(content_width)
        if cached_height is not None:
            return cached_height
        baked_content = self._ensure_baked(console)
        total_height = 1 + baked_content.get_height(render_options.rules, content_width)
        if len(self._heights_by_width) >= 2:
            oldest_width = next(iter(self._heights_by_width))
            self._heights_by_width.pop(oldest_width, None)
        self._heights_by_width[content_width] = total_height
        return total_height

    def render_at_width(
        self,
        console: Console,
        visual_style: Style,
        render_options: RenderOptions,
        content_width: int,
        *,
        has_selection: bool = False,
    ) -> tuple[Strip, ...]:
        """Render and cache strips for this message at ``content_width`` (including 1-row top spacer)."""
        if not has_selection:
            cached = self._strips_by_width.get(content_width)
            if cached is not None:
                return cached

        blank_spacer = Strip.blank(content_width, visual_style.rich_style)
        baked_content = self._ensure_baked(console)
        body_strips = baked_content.render_strips(content_width, None, visual_style, render_options)

        rendered_strips = (blank_spacer, *body_strips)
        if not has_selection:
            if len(self._strips_by_width) >= 2:
                oldest_width = next(iter(self._strips_by_width))
                self._strips_by_width.pop(oldest_width, None)
            self._strips_by_width[content_width] = rendered_strips
            self._heights_by_width[content_width] = len(rendered_strips)
        return rendered_strips


class FrozenHistory(Widget):
    """Single line-virtualized widget rendering all retired FlattenedMessage entries."""

    ALLOW_SELECT = True

    DEFAULT_CSS = """
    FrozenHistory {
        width: 100%;
        height: auto;
        padding: 0 1;
        margin: 0 0 1 0;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        self._entries: list[FlattenedMessage] = []
        self._end_offsets: list[int] = []
        self._base_offset: int = 0
        self._layout_width: int = -1
        self.styles.display = "none"

    def _build_render_options(self, *, include_selection: bool = False) -> RenderOptions:
        selection = self.text_selection if include_selection else None
        selection_style = (
            Style.from_styles(self.screen.get_component_styles("screen--selection")) if selection is not None else None
        )
        return RenderOptions(self._get_style, self.styles, selection, selection_style)

    def append_entry(self, entry: FlattenedMessage) -> None:
        """Append a retired FlattenedMessage to the virtualized slab in O(1)."""
        entry._owner = self
        self._entries.append(entry)
        if self._layout_width > 0 and self.is_mounted:
            entry_height = entry.measure_height(
                self.app.console,
                self._build_render_options(),
                self._layout_width,
            )
            previous_end = self._end_offsets[-1] if self._end_offsets else self._base_offset
            self._end_offsets.append(previous_end + entry_height)
        else:
            self._layout_width = -1

        if self.styles.display != "block":
            self.styles.display = "block"
        if self.is_mounted:
            self._styles_cache.clear()
            self.refresh(layout=True)

    def remove_entry(self, entry: FlattenedMessage) -> None:
        """Remove an evicted FlattenedMessage (O(1) for oldest-first FIFO eviction)."""
        entry._owner = None
        if self._entries and self._entries[0] is entry:
            self._entries.pop(0)
            if self._end_offsets:
                self._base_offset = self._end_offsets.pop(0)
        elif entry in self._entries:
            entry_index = self._entries.index(entry)
            self._entries.pop(entry_index)
            self._layout_width = -1

        if not self._entries:
            self._end_offsets.clear()
            self._base_offset = 0
            self._layout_width = -1
            self.styles.display = "none"

        if self.is_mounted:
            self._styles_cache.clear()
            self.refresh(layout=True)

    def clear_entries(self) -> None:
        """Clear all flattened history entries."""
        for entry in self._entries:
            entry._owner = None
        self._entries.clear()
        self._end_offsets.clear()
        self._base_offset = 0
        self._layout_width = -1
        self.styles.display = "none"
        if self.is_mounted:
            self._styles_cache.clear()
            self.refresh(layout=True)

    def _ensure_layout(self, content_width: int) -> int:
        if not self._entries or content_width <= 0:
            return 0
        if self._layout_width == content_width and len(self._end_offsets) == len(self._entries):
            return self._end_offsets[-1] - self._base_offset

        console = self.app.console
        render_options = self._build_render_options()
        running_total = 0
        rebuilt_offsets: list[int] = []
        for entry in self._entries:
            running_total += entry.measure_height(console, render_options, content_width)
            rebuilt_offsets.append(running_total)
        self._base_offset = 0
        self._end_offsets = rebuilt_offsets
        self._layout_width = content_width
        return running_total

    def get_content_height(self, container: Size, viewport: Size, width: int) -> int:
        """Return total virtual line height in O(1) when width is unchanged."""
        del container, viewport
        return self._ensure_layout(width)

    def render_line(self, line_offset: int) -> Strip:
        """Render a single visible virtual line via O(log N) binary search."""
        content_width = (
            self._layout_width
            if self._layout_width > 0
            else (self.content_region.size.width or max(0, self.size.width - self.styles.gutter.width))
        )
        rich_background = self.visual_style.rich_style
        if not self._entries or content_width <= 0 or line_offset < 0:
            return Strip.blank(max(0, content_width), rich_background)

        total_height = self._ensure_layout(content_width)
        if line_offset >= total_height:
            return Strip.blank(content_width, rich_background)

        target_offset = self._base_offset + line_offset
        entry_index = bisect.bisect_right(self._end_offsets, target_offset)
        if entry_index >= len(self._entries):
            return Strip.blank(content_width, rich_background)

        entry_start = self._end_offsets[entry_index - 1] if entry_index > 0 else self._base_offset
        local_line_index = target_offset - entry_start
        has_active_selection = self.text_selection is not None
        entry_strips = self._entries[entry_index].render_at_width(
            self.app.console,
            self.visual_style,
            self._build_render_options(include_selection=has_active_selection),
            content_width,
            has_selection=has_active_selection,
        )
        if 0 <= local_line_index < len(entry_strips):
            return entry_strips[local_line_index]
        return Strip.blank(content_width, rich_background)

    def notify_style_update(self) -> None:
        """Invalidate cached strips when theme or stylesheet changes."""
        for entry in self._entries:
            entry.invalidate_cache()
        self._layout_width = -1
        super().notify_style_update()


def _content_text(message: dict[str, Any]) -> str:
    """Extract displayable text from a message dict (handles list content parts)."""
    raw_content = message.get("content", "")
    if isinstance(raw_content, list):
        return " ".join(part.get("text", "") for part in raw_content if isinstance(part, dict))
    return raw_content or ""


def _reasoning_text(reasoning: str) -> Text:
    return Text.assemble(("🧠 Thought\n", "bold"), (reasoning, "dim italic"))


def _tool_result_group(
    tool_name: str,
    arguments: str,
    description: str,
    content: str,
    processed: ProcessedToolResult,
    *,
    show_output: bool = True,
) -> Group:
    """Header + optional output, mirroring ToolResultMessage's visibility rules."""
    display_args = _format_tool_args(tool_name, arguments, content)
    exit_str = ""
    if isinstance(processed.parsed_bash, dict):
        returncode = processed.parsed_bash.get("returncode", 0)
        exit_str = " [green](exit: 0)[/green]" if returncode == 0 else f" [red](exit: {returncode})[/red]"
    label = f"{tool_name}{display_args}{exit_str}"
    if description:
        label += f" ({_escape_markup_value(description)})"
    header_style = "red" if processed.is_error else "green"
    header = Text.from_markup(f"[{header_style}]●[/{header_style}] {label}")
    renderables: list[Any] = [header]
    if show_output and processed.full_output_content:
        renderables.append(Text(processed.full_output_content))
    return Group(*renderables)


def _should_show_tool_result_output(result_widget: ToolResultMessage) -> bool:
    """Match ToolResultMessage visibility: always show bash output, hide collapsed JSON blobs."""
    if result_widget._tool_name == "bash":
        return True
    return bool(result_widget._expanded or (result_widget._is_error and result_widget._show_detail))


def _assistant_group_from_widget(widget: AssistantMessage) -> Group:
    """Flatten a bubble from its durable fields.

    Emitted in a fixed order (label, reasoning, body, tool statuses, inline
    tool results) rather than walked from the child tree: child order is not
    visual order, and markdown segment sources may not have flushed yet. This
    matches the fidelity of the dict path — neither source retains
    text/reasoning interleaving within a turn.
    """
    renderables: list[Any] = []
    if widget._model_id:
        renderables.append(Text(f"🤖 {widget._model_id.split('/')[-1]}", style="dim"))

    reasoning_parts = [
        joined
        for child in widget.children
        if isinstance(child, ThoughtBubble)
        for joined in ["".join(child._parts).strip()]
        if joined
    ]
    if reasoning_parts:
        renderables.append(_reasoning_text("\n\n".join(reasoning_parts)))

    # _clean_text is set on finalize; fall back to the raw parts for a bubble
    # flattened mid-stream.
    body = widget._clean_text or "".join(widget._all_parts)
    if body.strip():
        renderables.append(RichMarkdown(body))

    status_widgets = [
        child
        for child in widget.children
        if isinstance(child, InlineToolStatus) and child is not widget._generating_status
    ]
    renderables.extend(Text(str(status.render()), style="dim italic") for status in status_widgets)

    tool_results = [child for child in widget.children if isinstance(child, ToolResultMessage)]
    tool_results.sort(key=lambda child: child.virtual_region.y)
    for result in tool_results:
        processed = ProcessedToolResult(result._full_output_content, result._is_error, result._parsed_bash)
        renderables.append(
            _tool_result_group(
                result._tool_name,
                result._arguments,
                result._description,
                result._content,
                processed,
                show_output=_should_show_tool_result_output(result),
            )
        )

    if not renderables:
        renderables.append(Text("(empty message)", style="dim"))
    return Group(*renderables)


def flatten_widget(widget: Any) -> FlattenedMessage:
    """Flatten a retiring live widget into a full-content read-only record."""
    if isinstance(widget, UserMessage):
        return FlattenedMessage(Text.assemble(("👤 You\n", "bold"), (widget._text,)))
    if isinstance(widget, ErrorMessage):
        return FlattenedMessage(Text.assemble(("⚠ Error\n", "bold red"), (widget._text,)))
    if isinstance(widget, SystemMessage):
        # Read the durable text, not str(render()): render() returns a Content
        # whose str() drops markup tags and control characters.
        return FlattenedMessage(Text(f"⚙ {widget._text}", style="dim italic"))
    if isinstance(widget, ToolResultMessage):
        processed = ProcessedToolResult(widget._full_output_content, widget._is_error, widget._parsed_bash)
        return FlattenedMessage(
            _tool_result_group(
                widget._tool_name,
                widget._arguments,
                widget._description,
                widget._content,
                processed,
                show_output=_should_show_tool_result_output(widget),
            )
        )
    if isinstance(widget, AssistantMessage):
        return FlattenedMessage(_assistant_group_from_widget(widget))
    raise TypeError(f"Cannot flatten widget of type {type(widget).__name__}")


def flatten_message(message: dict[str, Any], tool_arguments: str = "") -> FlattenedMessage | None:
    """Flatten a transcript message dict (session-replay fast path).

    ``tool_arguments`` is the matched tool-call arguments for tool-result
    messages, used for the header snippet. Returns None for roles with no
    displayable content.
    """
    role = message.get("role", "unknown")
    if role == "user":
        return FlattenedMessage(Text.assemble(("👤 You\n", "bold"), (_content_text(message),)))
    if role == "system":
        content = _content_text(message)
        if not content.strip():
            return None
        return FlattenedMessage(Text(f"⚙ {content}", style="dim italic"))
    if role == "assistant":
        renderables: list[Any] = []
        reasoning = message.get("reasoning_content") or ""
        if isinstance(reasoning, str) and reasoning.strip():
            renderables.append(_reasoning_text(reasoning))
        body = _content_text(message)
        if body.strip():
            renderables.append(RichMarkdown(body))
        for call in message.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            function_info = call.get("function") or {}
            name = function_info.get("name") or "tool"
            arguments = str(function_info.get("arguments") or "")
            renderables.append(Text(f"⚙ {name}{_format_tool_args(name, arguments)}", style="dim italic"))
        if not renderables:
            return None
        return FlattenedMessage(Group(*renderables))
    if role == "tool":
        name = message.get("name") or "tool"
        content = _content_text(message)
        processed = process_tool_result(name, content)
        show_output = name == "bash" or processed.is_error
        return FlattenedMessage(
            _tool_result_group(name, tool_arguments, "", content, processed, show_output=show_output)
        )
    return None
