"""Collapsed-history rendering for ChatView.

Long conversations mount hundreds of child widgets (each with its own Textual
MessagePump task), and every layout pass reconciles all of them — the source
of sluggishness in very long sessions. Rather than evicting old messages
outright, ChatView collapses them beyond a keep-window into a single dim
summary line per message. Scrolling up past the newest messages re-expands
the most recently collapsed entry so the user can read it in full.
"""

from __future__ import annotations

from textual.widgets import Static

from dendrophis.ui.widgets.chat.assistant_message import AssistantMessage
from dendrophis.ui.widgets.chat.message_widgets import UserMessage
from dendrophis.ui.widgets.chat.system_widgets import ErrorMessage, SystemMessage
from dendrophis.ui.widgets.chat.tool_result_widgets import ToolResultMessage

# A message widget that can be collapsed and later re-expanded.
SourceWidget = UserMessage | AssistantMessage | SystemMessage | ErrorMessage | ToolResultMessage

# Messages within this many of the newest are kept fully rendered.
KEEP_WINDOW = 8

# How many leading characters of a collapsed summary before truncation.
SUMMARY_MAX_CHARS = 80


class CollapsedHistoryLine(Static):
    """One-line dim summary standing in for a collapsed message.

    Retains a detached reference to the source widget it replaced so the
    message can be re-expanded in place when the user scrolls up to it. The
    source is never mounted while collapsed, so it costs nothing in layout or
    MessagePump tasks — only the one-line summary is live.
    """

    DEFAULT_CSS = """
    CollapsedHistoryLine {
        height: auto;
        margin: 0;
        padding: 0 1;
        color: $text-muted;
        text-style: dim;
    }
    """

    # Set in __init__ before any access; declared here for clarity.
    source: SourceWidget | None
    _expanded: bool = False

    def __init__(self, summary_text: str, source: SourceWidget | None = None) -> None:
        super().__init__(summary_text, markup=False)
        self.source = source

    @property
    def is_expanded(self) -> bool:
        """True once the source widget has been re-mounted in this line's place."""
        return self._expanded


def collapse_message(widget: SourceWidget) -> CollapsedHistoryLine:
    """Build a collapsed summary line for a message widget, retaining its source."""
    return CollapsedHistoryLine(_summarize(widget), source=widget)


def _summarize_user_message(widget: UserMessage) -> str:
    return f"👤 You: {_clip(widget._text)}"


def _summarize_assistant_message(widget: AssistantMessage) -> str:
    # Finalized bubbles store durable text in _clean_text; _clean_parts is only a
    # transient render buffer (cleared on each markdown flush), so prefer the
    # finalized field and fall back to parts for a still-streaming bubble.
    body_text = getattr(widget, "_clean_text", "") or "".join(getattr(widget, "_clean_parts", []) or [])
    if body_text.strip():
        return f"🤖 Assistant: {_clip(body_text)}"
    model_label = widget._model_id.split("/")[-1] if widget._model_id else "assistant"
    return f"🤖 {model_label}: (message)"


def _summarize_system_message(widget: SystemMessage | ErrorMessage) -> str:
    return f"⚙ {_clip(str(widget.render()))}"


def _strip_markup(markup_text: str) -> str:
    """Render Rich markup to plain text (CollapsedHistoryLine is markup=False)."""
    from rich.markup import render

    return render(markup_text).plain


def _summarize_tool_result(widget: ToolResultMessage) -> str:
    # Mirror the full widget's label: tool name plus a compact argument snippet,
    # so collapsed history reads "🔧 read README.md" rather than a bare "🔧 read".
    # _format_tool_args returns Rich markup; strip it because the collapsed line
    # renders as plain text (otherwise [cyan] tags leak literally).
    from dendrophis.ui.widgets.chat.formatting import _format_tool_args

    tool_name = getattr(widget, "_tool_name", "") or "tool"
    arguments = getattr(widget, "_arguments", "") or ""
    result_content = getattr(widget, "_content", "") or ""
    arg_snippet = _strip_markup(_format_tool_args(tool_name, arguments, result_content)).strip()
    if arg_snippet:
        return f"🔧 {tool_name}{arg_snippet}"
    return f"🔧 {tool_name}"


def _summarize(widget) -> str:
    """Build a one-line summary for any mounted message widget."""
    if isinstance(widget, UserMessage):
        return _summarize_user_message(widget)
    if isinstance(widget, AssistantMessage):
        return _summarize_assistant_message(widget)
    if isinstance(widget, (SystemMessage, ErrorMessage)):
        return _summarize_system_message(widget)
    if isinstance(widget, ToolResultMessage):
        return _summarize_tool_result(widget)
    return "(message)"


def _clip(text: str) -> str:
    single_line = " ".join(text.split())
    if len(single_line) <= SUMMARY_MAX_CHARS:
        return single_line
    return single_line[:SUMMARY_MAX_CHARS].rstrip() + "…"
