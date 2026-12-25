"""Flattened history rendering for ChatView.

Messages that age out of ChatView's live keep-window are replaced by a single
read-only Static holding their FULL content, rendered once. Old messages never
change, so unlike the old collapse-to-summary + hydrate-on-scroll machinery
there is no re-layout on scroll, no scroll anchoring, and no flicker — and
scroll-back shows the actual message content rather than a one-line summary.

Two extraction paths share one set of renderers:

- ``flatten_widget`` — live age-out; reads the retiring widget's fields.
- ``flatten_message`` — session replay; reads a transcript message dict
  (tool results matched to their call arguments by the caller).
"""

from __future__ import annotations

from typing import Any

from rich.console import Group
from rich.markdown import Markdown as RichMarkdown
from rich.text import Text
from textual.widgets import Static

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.formatting import _escape_markup_value, _format_tool_args
from dendrophis.ui.widgets.chat.message_widgets import InlineToolStatus, ThoughtBubble, UserMessage
from dendrophis.ui.widgets.chat.system_widgets import ErrorMessage, SystemMessage
from dendrophis.ui.widgets.chat.tool_result_widgets import (
    ProcessedToolResult,
    ToolResultMessage,
    process_tool_result,
)

# Messages within this many of the newest are kept fully interactive.
KEEP_WINDOW = 8


class FlattenedMessage(Static):
    """Read-only full-content rendering of a message past the live window."""

    DEFAULT_CSS = """
    FlattenedMessage {
        height: auto;
        margin: 1 0;
        padding: 0 1;
    }
    """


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
    """Flatten a retiring live widget into a full-content read-only static."""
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
