"""Backtick-aware streaming filter for the ANSI frontend.

Splits raw model output into prose and reasoning by tracking inline
think/tool tags, holding back partial tag matches across chunk boundaries.
"""

from __future__ import annotations

from dendrophis.llm.tag_parser import _decode_tool_call_payload

_THINK_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<|channel|>thought\n", "<|channel|>"),
    ("<|channel|>thought", "<|channel|>"),
    ("<|channel>thought\n", "<channel|>"),
    ("<|channel>thought", "<channel|>"),
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<reflection>", "</reflection>"),
    ("<reasoning>", "</reasoning>"),
)
_THINK_CLOSE_BY_OPEN: dict[str, str] = dict(_THINK_TAG_PAIRS)
_TOOL_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<tool_call|>", "</tool_call|>"),
)
_ALL_TAG_TOKENS: tuple[str, ...] = tuple(
    tag_text for pair in (*_THINK_TAG_PAIRS, *_TOOL_TAG_PAIRS) for tag_text in pair
)


def _looks_like_tool_payload(raw_body: str) -> bool:
    """Return True if ``raw_body`` inside ``<tool_call>`` is structured XML/JSON rather than prose."""
    stripped_body = raw_body.lstrip()
    if not stripped_body:
        return True
    if _decode_tool_call_payload(stripped_body) is not None:
        return True
    return stripped_body.startswith(("{", "<function="))


class _StreamTagFilter:
    """Backtick-aware streaming filter splitting inline think/tool tags without dropping prose."""

    def __init__(self) -> None:
        self._expected_think_close: str | None = None
        self.code_fence: str | None = None  # None | "`" | "```"
        self.pending: str = ""

    @property
    def in_think(self) -> bool:
        return self._expected_think_close is not None

    def reset(self) -> None:
        self._expected_think_close = None
        self.code_fence = None
        self.pending = ""

    def feed(self, delta: str) -> list[tuple[str, str]]:
        """Return ordered ``(kind, text)`` chunks where kind is ``'text'`` or ``'reasoning'``."""
        buffer_text = self.pending + delta
        self.pending = ""
        emitted: list[tuple[str, str]] = []

        while buffer_text:
            if self._expected_think_close is not None:
                expected_close_tags = [self._expected_think_close]
                close_pos, close_tag = self._earliest(buffer_text, expected_close_tags)
                if close_tag:
                    if close_pos > 0:
                        emitted.append(("reasoning", buffer_text[:close_pos]))
                    self._expected_think_close = None
                    buffer_text = buffer_text[close_pos + len(close_tag) :]
                    continue
                partial_len = self._trailing_prefix_len(buffer_text, expected_close_tags)
                if partial_len:
                    if len(buffer_text) > partial_len:
                        emitted.append(("reasoning", buffer_text[:-partial_len]))
                    self.pending = buffer_text[-partial_len:]
                else:
                    emitted.append(("reasoning", buffer_text))
                break

            if self.code_fence == "```":
                close_fence_pos = buffer_text.find("```")
                if close_fence_pos != -1:
                    emitted.append(("text", buffer_text[: close_fence_pos + 3]))
                    self.code_fence = None
                    buffer_text = buffer_text[close_fence_pos + 3 :]
                    continue
                trailing_ticks = 2 if buffer_text.endswith("``") else (1 if buffer_text.endswith("`") else 0)
                if trailing_ticks:
                    if len(buffer_text) > trailing_ticks:
                        emitted.append(("text", buffer_text[:-trailing_ticks]))
                    self.pending = buffer_text[-trailing_ticks:]
                else:
                    emitted.append(("text", buffer_text))
                break

            if self.code_fence == "`":
                close_tick_pos = buffer_text.find("`")
                newline_pos = buffer_text.find("\n")
                # Inline code spans do not cross newlines; reset on either closing ` or \n
                end_candidates = [pos for pos in (close_tick_pos, newline_pos) if pos != -1]
                if end_candidates:
                    end_pos = min(end_candidates)
                    emitted.append(("text", buffer_text[: end_pos + 1]))
                    self.code_fence = None
                    buffer_text = buffer_text[end_pos + 1 :]
                    continue
                emitted.append(("text", buffer_text))
                break

            backtick_pos = buffer_text.find("`")
            think_pos, think_open = self._earliest(buffer_text, [pair[0] for pair in _THINK_TAG_PAIRS])
            tool_pos, tool_open = self._earliest(buffer_text, [pair[0] for pair in _TOOL_TAG_PAIRS])

            earliest_tag_pos = min(
                think_pos if think_open else len(buffer_text),
                tool_pos if tool_open else len(buffer_text),
            )

            if backtick_pos != -1 and backtick_pos < earliest_tag_pos:
                if backtick_pos > 0:
                    emitted.append(("text", buffer_text[:backtick_pos]))
                tail_from_tick = buffer_text[backtick_pos:]
                if tail_from_tick in ("`", "``"):
                    self.pending = tail_from_tick
                    break
                if tail_from_tick.startswith("```"):
                    self.code_fence = "```"
                    emitted.append(("text", "```"))
                    buffer_text = tail_from_tick[3:]
                else:
                    self.code_fence = "`"
                    emitted.append(("text", "`"))
                    buffer_text = tail_from_tick[1:]
                continue

            if not think_open and not tool_open:
                open_tags = [pair[0] for pair in (*_THINK_TAG_PAIRS, *_TOOL_TAG_PAIRS)]
                partial_len = self._trailing_prefix_len(buffer_text, open_tags)
                if partial_len:
                    if len(buffer_text) > partial_len:
                        emitted.append(("text", buffer_text[:-partial_len]))
                    self.pending = buffer_text[-partial_len:]
                else:
                    emitted.append(("text", buffer_text))
                break

            if think_open and (not tool_open or think_pos <= tool_pos):
                if think_pos > 0:
                    emitted.append(("text", buffer_text[:think_pos]))
                self._expected_think_close = _THINK_CLOSE_BY_OPEN[think_open]
                buffer_text = buffer_text[think_pos + len(think_open) :]
                continue

            if tool_pos > 0:
                emitted.append(("text", buffer_text[:tool_pos]))
            matching_close = next(close_t for open_t, close_t in _TOOL_TAG_PAIRS if open_t == tool_open)
            close_index = buffer_text.find(matching_close, tool_pos + len(tool_open))
            if close_index == -1:
                after_open = buffer_text[tool_pos + len(tool_open) :]
                stripped_after = after_open.lstrip()
                if stripped_after and stripped_after[0] not in ("{", "[", "<", "`"):
                    emitted.append(("text", tool_open))
                    buffer_text = after_open
                    continue
                self.pending = buffer_text[tool_pos:]
                break
            inner_payload = buffer_text[tool_pos + len(tool_open) : close_index]
            if not _looks_like_tool_payload(inner_payload):
                emitted.append(("text", buffer_text[tool_pos : close_index + len(matching_close)]))
            buffer_text = buffer_text[close_index + len(matching_close) :]

        return emitted

    def flush(self) -> list[tuple[str, str]]:
        """Flush trailing text at end of stream without dropping non-payload prose."""
        emitted: list[tuple[str, str]] = []
        if self.pending:
            matched_tool_open = next(
                (open_t for open_t, _ in _TOOL_TAG_PAIRS if self.pending.startswith(open_t)),
                "",
            )
            if matched_tool_open:
                trailing_body = self.pending[len(matched_tool_open) :]
                if not _looks_like_tool_payload(trailing_body):
                    emitted.append(("text", self.pending))
            else:
                is_incomplete_tag_prefix = len(self.pending) >= 2 and any(
                    known_tag.startswith(self.pending) for known_tag in _ALL_TAG_TOKENS
                )
                if not is_incomplete_tag_prefix:
                    kind = "reasoning" if self.in_think else "text"
                    emitted.append((kind, self.pending))
        self.reset()
        return emitted

    @staticmethod
    def _earliest(haystack: str, needles: list[str]) -> tuple[int, str]:
        best_index = len(haystack)
        best_needle = ""
        for needle in needles:
            found_index = haystack.find(needle)
            if 0 <= found_index < best_index:
                best_index = found_index
                best_needle = needle
        return best_index, best_needle

    @staticmethod
    def _trailing_prefix_len(text: str, tags: list[str]) -> int:
        best_len = 0
        for tag_text in tags:
            max_check = min(len(tag_text) - 1, len(text))
            for length in range(max_check, best_len, -1):
                if text.endswith(tag_text[:length]):
                    best_len = length
                    break
        return best_len
