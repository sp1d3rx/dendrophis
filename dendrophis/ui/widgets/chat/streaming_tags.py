"""Think/tool tag configuration and boundary detection for streaming text."""

from __future__ import annotations

# Tag configuration — order matters: longer/more-specific first.
# Each entry is (open_tag, close_tag, tag_type).
_TAG_CONFIG: list[tuple[str, str, str]] = [
    ("<|channel|>thought\n", "<|channel|>", "think"),  # Gemma 4 variant
    ("<|channel|>thought", "<|channel|>", "think"),  # Gemma 4 variant
    ("<|channel>thought\n", "<channel|>", "think"),  # Gemma 4
    ("<|channel>thought", "<channel|>", "think"),  # Gemma 4
    ("<think>", "</think>", "think"),  # DeepSeek / generic
    ("<thought>", "</thought>", "think"),  # Generic thought tag
    ("<tool_call>", "</tool_call>", "tool"),
    ("<tool_call|>", "</tool_call|>", "tool"),
]
_THINK_TAG_PAIRS: list[tuple[str, str]] = [
    (open_tag, close_tag) for open_tag, close_tag, tag_type in _TAG_CONFIG if tag_type == "think"
]
_TOOL_TAG_PAIRS: list[tuple[str, str]] = [
    (open_tag, close_tag) for open_tag, close_tag, tag_type in _TAG_CONFIG if tag_type == "tool"
]
_OPEN_TAGS = [pair[0] for pair in _THINK_TAG_PAIRS]
_CLOSE_TAGS = [pair[1] for pair in _THINK_TAG_PAIRS]
_ALL_OPEN_TAGS = [open_tag for open_tag, _, _ in _TAG_CONFIG]
_ALL_CLOSE_TAGS = [close_tag for _, close_tag, _ in _TAG_CONFIG]
_ALL_KNOWN_TAGS = _ALL_OPEN_TAGS + _ALL_CLOSE_TAGS


def _find_earliest_tag(text: str, tags: list[str]) -> tuple[int, str]:
    """Find the earliest occurrence of any tag in text. Returns (position, tag) or (len(text), "")."""
    best_pos, best_tag = len(text), ""
    for tag in tags:
        pos = text.find(tag)
        if 0 <= pos < best_pos:
            best_pos, best_tag = pos, tag
    return best_pos, best_tag
