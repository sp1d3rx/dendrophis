"""LaTeX-shorthand and dash cleanup for streamed prose."""

from __future__ import annotations

import re
from collections.abc import Callable

_CODE_SPAN_RE = re.compile(r"(```[\s\S]*?```|`[^`\n]+`)")
_LATEX_SHORTHAND_REPLACEMENTS: tuple[tuple[str, str | Callable[[re.Match[str]], str]], ...] = (
    (r"\$?\s*\\rightarrow\s*\$?", "→"),
    (r"\$?\s*\\to\s*\$?", "→"),
    (r"\$?\s*\\Rightarrow\s*\$?", "⇒"),
    (r"\$?\s*\\leftarrow\s*\$?", "←"),
    (r"\$?\s*\\Leftarrow\s*\$?", "⇐"),
    (r"\$?\s*\\leftrightarrow\s*\$?", "↔"),
    (r"\$?\s*\\Leftrightarrow\s*\$?", "⇔"),
    (r"\$?\s*\\times\s*\$?", "\u00d7"),
    (r"\$?\s*\\dots\s*\$?", "..."),
    (r"\$?\s*\\quad\s*\$?", "  "),
    (r"\$?\s*\\qquad\s*\$?", "    "),
    (r"\\text\{([^}]*)\}", r"\1"),
    (
        r"\\xrightarrow(?:\[([^\]]*)\])?\{([^}]*)\}",
        lambda match: (
            f" → ({match.group(2)} / {match.group(1)}) "
            if match.group(1)
            else (f" → ({match.group(2)}) " if match.group(2) else " → ")
        ),
    ),
    (r"\$\$", ""),
    ("\u2014", "-"),
    ("\u2013", "-"),
)


def _clean_latex_shorthand(text: str) -> str:
    """Replace common LaTeX symbols and non-standard dashes outside code blocks/spans."""
    if not text:
        return text
    segments = _CODE_SPAN_RE.split(text)
    for segment_index in range(0, len(segments), 2):
        prose_segment = segments[segment_index]
        if not prose_segment:
            continue
        for pattern, replacement in _LATEX_SHORTHAND_REPLACEMENTS:
            prose_segment = re.sub(pattern, replacement, prose_segment)
        segments[segment_index] = prose_segment
    return "".join(segments)
