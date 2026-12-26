"""Tag state machine and embedded tool-call parsing for LLM text output.

This module owns the *text-side* of LLM output interpretation. It is split out
from :mod:`dendrophis.llm.stream` (which owns the *SSE-chunk* side) so each
module has a single job:

* :mod:`~dendrophis.llm.stream` turns raw SSE chunks into stream events and
  drives this module's state machine as text deltas arrive.
* This module turns the accumulated text into structured tool calls, handling
  the provider-specific ``<think>`` / ``<tool_call>`` tags, thinking blocks, and
  the XML/JSON payload formats that local/MLC servers embed in the text stream.

Two entry points are used by the rest of the codebase:

* :func:`_run_tag_state_machine` — incremental, called per text delta. It walks
  the text through the ``text`` / ``thinking`` / ``tool_calling`` modes and
  emits events as tags are recognised.
* :func:`parse_text_tool_calls` — batch, called on the finished text of a
  completion that reported ``finish_reason='tool_calls'`` but populated the text
  stream instead of the structured ``delta.tool_calls`` field.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from dendrophis.events import (
    ReasoningDeltaEvent,
    StreamEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
    ToolCallStartEvent,
    ToolCallStreamingEvent,
)

logger = logging.getLogger(__name__)

# Model "thinking" blocks that must never be executed as tool calls.
# An unclosed opener swallows the rest of the text on purpose: anything after a
# dangling opener is treated as thought, not as a tool call.
_THINKING_BLOCK = re.compile(
    r"<think>.*?(?:</think>|$)"
    r"|<thought>.*?(?:</thought>|$)"
    r"|<reflection>.*?(?:</reflection>|$)"
    r"|<reasoning>.*?(?:</reasoning>|$)"
    r"|<\|channel\|>thought\n?.*?(?:<\|channel\|>|$)"
    r"|<\|channel>thought\n?.*?(?:<channel\|>|$)",
    re.DOTALL,
)

# Opening fence of a ```json block (fallback tool-call format).
_JSON_FENCE = re.compile(r"```(?:json)?\s*")
_FUNCTION_XML_RE = re.compile(r"<function=([^>]+)>(.*)</function>", re.DOTALL)
_PARAMETER_XML_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL)
_TEXT_TOOL_CALL_RE = re.compile(
    r"(?:<\|?tool_call\|?>|<\|tool_call_start\|?>|\[TOOL_CALLS\]|<tool_use>|<tool_result>)"
    r"(.*?)"
    r"(?:<\|?/?tool_calls?\|?>|<\|tool_call_end\|?>|\[/TOOL_CALLS\]|</tool_use>|</tool_result>|$)",
    re.DOTALL,
)


# ---------------------------------------------------------------------------
# Tag tables
# ---------------------------------------------------------------------------

THINK_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<|channel|>thought\n", "<|channel|>"),
    ("<|channel|>thought", "<|channel|>"),
    ("<|channel>thought\n", "<channel|>"),
    ("<|channel>thought", "<channel|>"),
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<reflection>", "</reflection>"),
    ("<reasoning>", "</reasoning>"),
)

THINK_START_TAGS = tuple(open_tag for open_tag, _ in THINK_TAG_PAIRS)

THOUGHT_CLOSE_TAGS = (
    "<|channel|>",
    "</think>",
    "</thought>",
    "<channel|>",
    "</reflection>",
    "</reasoning>",
)

_THINK_CLOSE_BY_OPEN: dict[str, tuple[str, ...]] = {open_tag: (close_tag,) for open_tag, close_tag in THINK_TAG_PAIRS}

TOOL_START_TAGS = (
    "<tool_call>",
    "<tool_call|>",
    "<|tool_call>",
    "<|tool_call_start|>",
    "[TOOL_CALLS]",
    # Near-miss variants the model occasionally emits as plain text.
    "<tool_use>",
    "<tool_result>",
)

TOOL_CLOSE_TAGS = (
    # Longer variants first: "</tool_call>" is a prefix of "</tool_calls>".
    "</tool_calls>",
    "</tool_use>",
    "</tool_result>",
    "</tool_call>",
    "</tool_call|>",
    "<tool_call|>",
    "<|tool_call_end|>",
    "[/TOOL_CALLS]",
)

_ALL_START_TAGS = THINK_START_TAGS + TOOL_START_TAGS
_MAX_START_TAG_LEN = max(len(tag_item) for tag_item in _ALL_START_TAGS)
_MAX_THOUGHT_CLOSE_LEN = max(len(tag_item) for tag_item in THOUGHT_CLOSE_TAGS)
_ALL_TOOL_TRANSITION_TAGS = TOOL_CLOSE_TAGS + TOOL_START_TAGS + THINK_START_TAGS
_MAX_TOOL_TRANSITION_LEN = max(len(tag_item) for tag_item in _ALL_TOOL_TRANSITION_TAGS)


# ---------------------------------------------------------------------------
# Payload decoding (shared by the streaming and batch paths)
# ---------------------------------------------------------------------------


def _parse_function_xml(raw_text: str) -> tuple[str, dict[str, Any]] | None:
    """Parse <function=name><parameter=p>v</parameter>...</function> into (name, args)."""
    function_match = _FUNCTION_XML_RE.match(raw_text.strip())
    if not function_match:
        return None
    function_name = function_match.group(1).strip()
    tool_arguments: dict[str, Any] = {}
    for parameter_match in _PARAMETER_XML_RE.finditer(function_match.group(2)):
        argument_key = parameter_match.group(1).strip()
        argument_value = parameter_match.group(2).strip()
        try:
            tool_arguments[argument_key] = json.loads(argument_value)
        except json.JSONDecodeError:
            tool_arguments[argument_key] = argument_value
    return function_name, tool_arguments


def _tool_arguments_from_payload(decoded_payload: dict[str, Any]) -> str:
    """Serialize the arguments from a decoded JSON tool-call payload."""
    arguments = decoded_payload.get("arguments")
    if arguments is None:
        arguments = {key: value for key, value in decoded_payload.items() if key != "name"}
    return json.dumps(arguments) if isinstance(arguments, dict) else str(arguments)


def _decode_tool_call_payload(payload: str) -> tuple[str | None, str] | None:
    """Decode a raw tool-call payload into ``(name, serialized_arguments)``."""
    parsed_function = _parse_function_xml(payload)
    if parsed_function:
        tool_name, tool_arguments = parsed_function
        return tool_name, json.dumps(tool_arguments)

    try:
        decoded_payload = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(decoded_payload, dict):
        return None
    return decoded_payload.get("name"), _tool_arguments_from_payload(decoded_payload)


def _emit_tool_call_events(call_content: str) -> list[StreamEvent]:
    """Parse tool call content (XML or JSON) and return the sequence of events."""
    events: list[StreamEvent] = []
    tool_call_index = 999
    tool_call_id = f"call_{uuid.uuid4().hex[:8]}"

    decoded = _decode_tool_call_payload(call_content)
    if decoded is None:
        events.append(TextDeltaEvent(delta=f"<tool_call>{call_content}"))
        return events

    tool_name, serialized_arguments = decoded
    if tool_name is None:
        tool_name = "unknown"
    events.append(ToolCallStartEvent(index=tool_call_index, id=tool_call_id, name=tool_name))
    events.append(ToolCallDeltaEvent(index=tool_call_index, arguments_delta=serialized_arguments))
    events.append(
        ToolCallDoneEvent(
            tool_call=ToolCall(index=tool_call_index, id=tool_call_id, name=tool_name, arguments=serialized_arguments)
        )
    )
    return events


# ---------------------------------------------------------------------------
# Tag state machine (incremental, driven per text delta by stream.py)
# ---------------------------------------------------------------------------


def _find_first_backtick_run(text: str) -> tuple[int, int]:
    """Return ``(index, run_length)`` of the earliest backtick sequence in ``text``, or ``(-1, 0)``."""
    tick_index = text.find("`")
    if tick_index == -1:
        return -1, 0
    end_index = tick_index
    while end_index < len(text) and text[end_index] == "`":
        end_index += 1
    return tick_index, end_index - tick_index


def _find_matching_backtick_run(text: str, target_len: int) -> int:
    """Return start index of the first exact ``target_len`` backtick run in ``text``, or ``-1``."""
    search_pos = 0
    text_len = len(text)
    while search_pos < text_len:
        found_pos = text.find("`", search_pos)
        if found_pos == -1:
            return -1
        run_end = found_pos
        while run_end < text_len and text[run_end] == "`":
            run_end += 1
        if run_end - found_pos == target_len:
            return found_pos
        search_pos = run_end
    return -1


def _consume_inline_code(
    remaining_content: str,
    parsing_state: dict[str, Any],
    events: list[StreamEvent],
) -> str:
    """Emit literal content inside a backtick span until the matching closer.

    Runs of 1-2 backticks are single-line inline code and end at the next
    newline; runs of 3+ are code fences and may span multiple lines, so the
    closer is searched across the whole remaining content (never at a newline).
    """
    opener = str(parsing_state.get("inline_code") or "`")
    opener_len = len(opener)
    event_cls = ReasoningDeltaEvent if parsing_state["mode"] == "thinking" else TextDeltaEvent

    if opener_len >= 3:
        close_tick = _find_matching_backtick_run(remaining_content, opener_len)
        if close_tick != -1:
            end_offset = close_tick + opener_len
            events.append(event_cls(delta=remaining_content[:end_offset]))
            parsing_state.pop("inline_code", None)
            return remaining_content[end_offset:]
        # No closer yet: stream the fence body, holding a trailing backtick run
        # that could still grow into the closing fence.
        trailing_ticks = len(remaining_content) - len(remaining_content.rstrip("`"))
        if trailing_ticks > 0:
            if len(remaining_content) > trailing_ticks:
                events.append(event_cls(delta=remaining_content[:-trailing_ticks]))
            parsing_state["pending"] = remaining_content[-trailing_ticks:]
            return ""
        events.append(event_cls(delta=remaining_content))
        return ""

    newline_pos = remaining_content.find("\n")
    search_slice = remaining_content[:newline_pos] if newline_pos != -1 else remaining_content
    close_tick = _find_matching_backtick_run(search_slice, opener_len)

    if close_tick != -1:
        end_offset = close_tick + opener_len
        events.append(event_cls(delta=remaining_content[:end_offset]))
        parsing_state.pop("inline_code", None)
        return remaining_content[end_offset:]

    if newline_pos != -1:
        events.append(event_cls(delta=remaining_content[: newline_pos + 1]))
        parsing_state.pop("inline_code", None)
        return remaining_content[newline_pos + 1 :]

    # Hold trailing backticks shorter than opener_len across chunk boundaries
    trailing_ticks = len(remaining_content) - len(remaining_content.rstrip("`"))
    if 0 < trailing_ticks < opener_len:
        if len(remaining_content) > trailing_ticks:
            events.append(event_cls(delta=remaining_content[:-trailing_ticks]))
        parsing_state["pending"] = remaining_content[-trailing_ticks:]
        return ""

    events.append(event_cls(delta=remaining_content))
    return ""


def _append_tool_buffer(parsing_state: dict[str, Any], fragment: str) -> None:
    """Append a chunk fragment to the O(1) list-backed tool-call buffer."""
    if not fragment:
        return
    buffer_parts: list[str] | None = parsing_state.get("buffer_parts")
    if buffer_parts is None:
        existing_buffer = parsing_state.get("buffer", "")
        buffer_parts = [existing_buffer, fragment] if existing_buffer else [fragment]
        parsing_state["buffer"] = ""
        parsing_state["buffer_parts"] = buffer_parts
    else:
        buffer_parts.append(fragment)


def _pop_tool_buffer(parsing_state: dict[str, Any], tail_fragment: str = "") -> str:
    """Join and clear any accumulated tool-call buffer fragments."""
    buffer_parts: list[str] | None = parsing_state.pop("buffer_parts", None)
    existing_buffer = parsing_state.get("buffer", "")
    parsing_state["buffer"] = ""
    if buffer_parts is None:
        return existing_buffer + tail_fragment
    if existing_buffer:
        buffer_parts.insert(0, existing_buffer)
    if tail_fragment:
        buffer_parts.append(tail_fragment)
    return "".join(buffer_parts)


def _find_partial_tag_suffix(
    remaining_content: str,
    max_tag_len: int,
    candidate_tags: tuple[str, ...],
    lead_chars: tuple[str, ...],
) -> int:
    """Return start index of the longest trailing partial tag prefix, or -1 if none."""
    content_len = len(remaining_content)
    window_start = max(0, content_len - (max_tag_len - 1))
    best_start = -1
    for lead_char in lead_chars:
        search_pos = remaining_content.find(lead_char, window_start)
        while search_pos != -1:
            if best_start == -1 or search_pos < best_start:
                candidate_suffix = remaining_content[search_pos:]
                if any(target_tag.startswith(candidate_suffix) for target_tag in candidate_tags):
                    best_start = search_pos
                    break
            search_pos = remaining_content.find(lead_char, search_pos + 1)
    return best_start


def _scan_text_mode(
    remaining_content: str,
    parsing_state: dict[str, Any],
    events: list[StreamEvent],
) -> str:
    """Scan text mode for tag starts (ignoring tags inside inline `` `code` ``). Returns unconsumed content."""
    if parsing_state.get("inline_code"):
        return _consume_inline_code(remaining_content, parsing_state, events)

    has_angle = "<" in remaining_content
    has_bracket = "[" in remaining_content
    has_tick = "`" in remaining_content
    if not has_angle and not has_bracket and not has_tick:
        events.append(TextDeltaEvent(delta=remaining_content))
        return ""

    mode_indices: list[tuple[int, str, int, str]] = []
    if has_angle:
        for think_tag in THINK_START_TAGS:
            think_index = remaining_content.find(think_tag)
            if think_index != -1:
                mode_indices.append((think_index, "thinking", len(think_tag), think_tag))
        for tool_tag in TOOL_START_TAGS:
            if tool_tag[0] == "<":
                tool_index = remaining_content.find(tool_tag)
                if tool_index != -1:
                    mode_indices.append((tool_index, "tool_calling", len(tool_tag), tool_tag))

    if has_bracket:
        bracket_index = remaining_content.find("[TOOL_CALLS]")
        if bracket_index != -1:
            mode_indices.append((bracket_index, "tool_calling", len("[TOOL_CALLS]"), "[TOOL_CALLS]"))

    earliest_tag_index = (
        min(mode_indices, key=lambda mode_pair: (mode_pair[0], -mode_pair[2]))[0]
        if mode_indices
        else len(remaining_content)
    )

    if has_tick:
        tick_pos, tick_len = _find_first_backtick_run(remaining_content)
        if 0 <= tick_pos < earliest_tag_index:
            if tick_pos + tick_len == len(remaining_content):
                if tick_pos > 0:
                    events.append(TextDeltaEvent(delta=remaining_content[:tick_pos]))
                parsing_state["pending"] = remaining_content[tick_pos:]
                return ""
            events.append(TextDeltaEvent(delta=remaining_content[: tick_pos + tick_len]))
            parsing_state["inline_code"] = "`" * tick_len
            return remaining_content[tick_pos + tick_len :]

    if mode_indices:
        # Select earliest opening tag; break ties in favor of longer match (e.g. "<|channel>thought\n")
        first_index, next_mode, tag_length, matched_tag = min(
            mode_indices,
            key=lambda mode_pair: (mode_pair[0], -mode_pair[2]),
        )
        if first_index > 0:
            events.append(TextDeltaEvent(delta=remaining_content[:first_index]))

        if next_mode == "tool_calling":
            events.append(ToolCallStreamingEvent())
        elif next_mode == "thinking":
            parsing_state["expected_close"] = _THINK_CLOSE_BY_OPEN.get(matched_tag, THOUGHT_CLOSE_TAGS)

        parsing_state["mode"] = next_mode
        return remaining_content[first_index + tag_length :]

    # No complete opening tag found; check for a partial opening tag suffix at the end of remaining_content.
    if has_angle or has_bracket:
        prefix_index = _find_partial_tag_suffix(remaining_content, _MAX_START_TAG_LEN, _ALL_START_TAGS, ("<", "["))
        if prefix_index != -1:
            if prefix_index > 0:
                events.append(TextDeltaEvent(delta=remaining_content[:prefix_index]))
            parsing_state["pending"] = remaining_content[prefix_index:]
            return ""

    events.append(TextDeltaEvent(delta=remaining_content))
    return ""


def _scan_thinking_mode(
    remaining_content: str,
    parsing_state: dict[str, Any],
    events: list[StreamEvent],
) -> str:
    """Scan thinking mode for matching close tag (ignoring inline `` `code` ``). Returns unconsumed content."""
    if parsing_state.get("inline_code"):
        return _consume_inline_code(remaining_content, parsing_state, events)

    has_angle = "<" in remaining_content
    has_tick = "`" in remaining_content
    if not has_angle and not has_tick:
        events.append(ReasoningDeltaEvent(delta=remaining_content))
        return ""

    valid_close_tags: tuple[str, ...] = parsing_state.get("expected_close") or THOUGHT_CLOSE_TAGS

    found_end_indices: list[tuple[int, int]] = []
    if has_angle:
        for close_tag in valid_close_tags:
            tag_index = remaining_content.find(close_tag)
            if tag_index != -1:
                found_end_indices.append((tag_index, len(close_tag)))

    earliest_close_index = (
        min(found_end_indices, key=lambda tag_pair: tag_pair[0])[0] if found_end_indices else len(remaining_content)
    )

    if has_tick:
        tick_pos, tick_len = _find_first_backtick_run(remaining_content)
        if 0 <= tick_pos < earliest_close_index:
            if tick_pos + tick_len == len(remaining_content):
                if tick_pos > 0:
                    events.append(ReasoningDeltaEvent(delta=remaining_content[:tick_pos]))
                parsing_state["pending"] = remaining_content[tick_pos:]
                return ""
            events.append(ReasoningDeltaEvent(delta=remaining_content[: tick_pos + tick_len]))
            parsing_state["inline_code"] = "`" * tick_len
            return remaining_content[tick_pos + tick_len :]

    if found_end_indices:
        first_index, tag_length = min(found_end_indices, key=lambda tag_pair: tag_pair[0])
        if first_index > 0:
            events.append(ReasoningDeltaEvent(delta=remaining_content[:first_index]))
        parsing_state["mode"] = "text"
        parsing_state.pop("expected_close", None)
        return remaining_content[first_index + tag_length :]

    if has_angle:
        prefix_index = _find_partial_tag_suffix(remaining_content, _MAX_THOUGHT_CLOSE_LEN, valid_close_tags, ("<",))
        if prefix_index != -1:
            if prefix_index > 0:
                events.append(ReasoningDeltaEvent(delta=remaining_content[:prefix_index]))
            parsing_state["pending"] = remaining_content[prefix_index:]
            return ""

    events.append(ReasoningDeltaEvent(delta=remaining_content))
    return ""


def _scan_tool_calling_mode(
    remaining_content: str,
    parsing_state: dict[str, Any],
    events: list[StreamEvent],
) -> str:
    """Scan tool_calling mode for tag ends. Returns unconsumed content."""
    has_angle = "<" in remaining_content
    has_bracket = "[" in remaining_content
    if not has_angle and not has_bracket:
        _append_tool_buffer(parsing_state, remaining_content)
        return ""

    interesting_indices: list[tuple[int, str, int]] = []
    if has_angle:
        for close_tag in TOOL_CLOSE_TAGS:
            if close_tag[0] == "<":
                close_index = remaining_content.find(close_tag)
                if close_index != -1:
                    interesting_indices.append((close_index, "end", len(close_tag)))
        for next_tool_tag in TOOL_START_TAGS:
            if next_tool_tag[0] == "<":
                next_tool_index = remaining_content.find(next_tool_tag)
                if next_tool_index != -1:
                    interesting_indices.append((next_tool_index, "transition", 0))
        for next_think_tag in THINK_START_TAGS:
            next_think_index = remaining_content.find(next_think_tag)
            if next_think_index != -1:
                interesting_indices.append((next_think_index, "transition", 0))

    if has_bracket:
        close_bracket_index = remaining_content.find("[/TOOL_CALLS]")
        if close_bracket_index != -1:
            interesting_indices.append((close_bracket_index, "end", len("[/TOOL_CALLS]")))
        start_bracket_index = remaining_content.find("[TOOL_CALLS]")
        if start_bracket_index != -1:
            interesting_indices.append((start_bracket_index, "transition", 0))

    if not interesting_indices:
        prefix_index = _find_partial_tag_suffix(
            remaining_content, _MAX_TOOL_TRANSITION_LEN, _ALL_TOOL_TRANSITION_TAGS, ("<", "[")
        )
        if prefix_index != -1:
            if prefix_index > 0:
                _append_tool_buffer(parsing_state, remaining_content[:prefix_index])
            parsing_state["pending"] = remaining_content[prefix_index:]
            return ""

        _append_tool_buffer(parsing_state, remaining_content)
        return ""

    first_index, transition_kind, tag_length = min(interesting_indices, key=lambda item_pair: item_pair[0])
    call_payload = _pop_tool_buffer(parsing_state, remaining_content[:first_index])
    events.extend(_emit_tool_call_events(call_payload))
    parsing_state["mode"] = "text"

    if transition_kind == "end":
        return remaining_content[first_index + tag_length :]
    return remaining_content[first_index:]


def _run_tag_state_machine(
    remaining_content: str,
    parsing_state: dict[str, Any],
    events: list[StreamEvent],
) -> str:
    """Run the tag state machine until all content is consumed."""
    while remaining_content:
        if parsing_state["mode"] == "text":
            remaining_content = _scan_text_mode(remaining_content, parsing_state, events)
        elif parsing_state["mode"] == "thinking":
            remaining_content = _scan_thinking_mode(remaining_content, parsing_state, events)
        elif parsing_state["mode"] == "tool_calling":
            remaining_content = _scan_tool_calling_mode(remaining_content, parsing_state, events)
        else:
            logger.warning("Unknown tag parser mode %r; resetting to 'text'", parsing_state.get("mode"))
            parsing_state["mode"] = "text"
    return remaining_content


# ---------------------------------------------------------------------------
# Batch parsing (finished text -> ToolCall list)
# ---------------------------------------------------------------------------


def _extract_balanced_json(text: str, start: int) -> str | None:
    """Return the balanced JSON object starting at text[start] (which must be '{')."""
    depth = 0
    in_string = False
    escaped = False
    for char_index in range(start, len(text)):
        char = text[char_index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : char_index + 1]
    return None


def parse_text_tool_calls(raw_text: str) -> list[ToolCall]:
    """Parse tool calls embedded in LLM text output (local/MLC servers)."""
    cleaned_text = _THINKING_BLOCK.sub("", raw_text)
    results: list[ToolCall] = []

    for regex_match in _TEXT_TOOL_CALL_RE.finditer(cleaned_text):
        matched_content = regex_match.group(1).strip()
        raw_tool_call_id = f"call_{uuid.uuid4().hex[:8]}"

        decoded = _decode_tool_call_payload(matched_content)
        if decoded is None:
            continue
        tool_name, serialized_arguments = decoded
        if tool_name is None:
            continue
        results.append(
            ToolCall(
                index=len(results),
                id=raw_tool_call_id,
                name=tool_name,
                arguments=serialized_arguments,
            )
        )

    if not results:
        search_from = 0
        while True:
            fence_match = _JSON_FENCE.search(cleaned_text, search_from)
            if fence_match is None:
                break
            brace_start = cleaned_text.find("{", fence_match.end())
            if brace_start == -1:
                break
            candidate = _extract_balanced_json(cleaned_text, brace_start)
            if candidate is not None:
                try:
                    decoded_payload = json.loads(candidate)
                except json.JSONDecodeError:
                    decoded_payload = None
                if isinstance(decoded_payload, dict):
                    tool_name = decoded_payload.get("name")
                    arguments = decoded_payload.get("arguments")
                    if tool_name and arguments is not None:
                        raw_tool_call_id = f"call_{uuid.uuid4().hex[:8]}"
                        results.append(
                            ToolCall(
                                index=len(results),
                                id=raw_tool_call_id,
                                name=tool_name,
                                arguments=json.dumps(arguments) if isinstance(arguments, dict) else str(arguments),
                            )
                        )
                        search_from = brace_start + len(candidate)
                        continue
            search_from = fence_match.end()

    return results
