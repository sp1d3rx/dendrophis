"""LaTeX-shorthand and dash cleanup for streamed prose."""

from __future__ import annotations

import re

_CODE_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")

_SIMPLE_LATEX_MAP: dict[str, str] = {
    "rightarrow": "→",
    "to": "→",
    "Rightarrow": "⇒",
    "leftarrow": "←",
    "Leftarrow": "⇐",
    "leftrightarrow": "↔",
    "Leftrightarrow": "⇔",
    "times": "\u00d7",
    "dots": "...",
    "quad": "  ",
    "qquad": "    ",
}

_SIMPLE_LATEX_RE = re.compile(
    r"\$?\s*\\(leftrightarrow|Leftrightarrow|rightarrow|Rightarrow|leftarrow|Leftarrow|qquad|quad|times|dots|to)\s*\$?"
)
_TEXT_MACRO_RE = re.compile(r"\\text\{([^}]*)\}")
_XRIGHTARROW_RE = re.compile(r"\\xrightarrow(?:\[([^\]]*)\])?\{([^}]*)\}")


def _replace_simple_latex(match: re.Match[str]) -> str:
    return _SIMPLE_LATEX_MAP[match.group(1)]


def _replace_xrightarrow(match: re.Match[str]) -> str:
    if match.group(1):
        return f" → ({match.group(2)} / {match.group(1)}) "
    if match.group(2):
        return f" → ({match.group(2)}) "
    return " → "


def _clean_latex_shorthand(text: str) -> str:
    """Replace common LaTeX symbols and non-standard dashes outside code blocks/spans."""
    if not text:
        return text
    if "\\" not in text and "$" not in text and "\u2014" not in text and "\u2013" not in text:
        return text

    segments = _CODE_SPAN_RE.split(text)
    for segment_index in range(0, len(segments), 2):
        prose_segment = segments[segment_index]
        if not prose_segment:
            continue
        if "\\" in prose_segment:
            prose_segment = _SIMPLE_LATEX_RE.sub(_replace_simple_latex, prose_segment)
            if "\\text{" in prose_segment:
                prose_segment = _TEXT_MACRO_RE.sub(r"\1", prose_segment)
            if "\\xrightarrow" in prose_segment:
                prose_segment = _XRIGHTARROW_RE.sub(_replace_xrightarrow, prose_segment)
        if "$$" in prose_segment:
            prose_segment = prose_segment.replace("$$", "")
        if "\u2014" in prose_segment:
            prose_segment = prose_segment.replace("\u2014", "-")
        if "\u2013" in prose_segment:
            prose_segment = prose_segment.replace("\u2013", "-")
        segments[segment_index] = prose_segment
    return "".join(segments)
