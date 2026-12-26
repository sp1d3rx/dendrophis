"""SSE chunk parsing for LLM streaming responses.

This module owns the *SSE-chunk* side of LLM output interpretation. It turns
raw :class:`httpx_sse.ServerSentEvent` chunks into stream events (text,
reasoning, tool-call, usage, done, error). The *text-side* work — recognising
provider ``<think>`` / ``<tool_call>`` tags, thinking blocks, and decoding the
XML/JSON tool-call payloads embedded in the text stream — lives in
:mod:`dendrophis.llm.tag_parser`, which this module drives as text deltas
arrive and re-exports for callers that parse finished text directly.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

from httpx_sse import EventSource, ServerSentEvent

from dendrophis.events import (
    DoneEvent,
    ErrorEvent,
    ReasoningDeltaEvent,
    StreamEvent,
    TextDeltaEvent,
    ToolCall,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
    ToolCallStartEvent,
    ToolCallStreamingEvent,
    UsageEvent,
)
from dendrophis.llm.tag_parser import (
    _MAX_THOUGHT_CLOSE_LEN,
    THOUGHT_CLOSE_TAGS,
    _emit_tool_call_events,
    _find_partial_tag_suffix,
    _pop_tool_buffer,
    _run_tag_state_machine,
    parse_text_tool_calls,
)

__all__ = [
    "flush_stream_eof",
    "iter_sse_events",
    "parse_sse_event",
    "parse_text_tool_calls",
]


def _extract_delta_text(delta: dict[str, Any]) -> str | None:
    """Return text content from a delta dict, or None if absent."""
    if not isinstance(delta, dict):
        return None

    text_content = delta.get("content")
    if isinstance(text_content, str):
        return text_content if text_content else None

    if isinstance(text_content, (int, float)):
        return str(text_content)

    if isinstance(text_content, list):
        text_parts = []
        for content_element in text_content:
            if isinstance(content_element, dict):
                text = content_element.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif isinstance(content_element, str):
                text_parts.append(content_element)
        return " ".join(text_parts) if text_parts else None

    return None


def _extract_delta_reasoning(delta: dict[str, Any]) -> str | None:
    """Return reasoning content from a delta dict, checking provider-specific keys."""
    if not isinstance(delta, dict):
        return None

    reasoning_keys = ("reasoning_content", "reasoning", "thought", "thought_content")
    for reasoning_key in reasoning_keys:
        reasoning_content = delta.get(reasoning_key)
        if isinstance(reasoning_content, str):
            return reasoning_content if (reasoning_content and reasoning_content != "None") else None

        if isinstance(reasoning_content, (int, float)):
            return str(reasoning_content)

        if isinstance(reasoning_content, list):
            text_parts = []
            for content_element in reasoning_content:
                if isinstance(content_element, str):
                    text_parts.append(content_element)
                elif isinstance(content_element, dict):
                    text = content_element.get("text")
                    if isinstance(text, str):
                        text_parts.append(text)
            return " ".join(text_parts) if text_parts else None
    return None


def _extract_cached_tokens(usage: dict[str, Any], tokens_details: dict[str, Any]) -> int:
    """Return discounted cache-read token count from a usage dict across provider formats."""
    cached = tokens_details.get("cached_tokens")
    if isinstance(cached, int):
        return cached
    cache_read = usage.get("cache_read_input_tokens")
    if isinstance(cache_read, int):
        return cache_read
    return 0


def _extract_tool_call_chunk(
    tool_call_chunk: dict[str, Any],
) -> tuple[int, str | None, str | None, str]:
    """Extract (index, id, name, args_delta) from a raw tool-call chunk dict."""
    if not isinstance(tool_call_chunk, dict):
        return 0, None, None, ""

    try:
        tool_call_index = int(tool_call_chunk.get("index", 0))
    except (ValueError, TypeError):
        tool_call_index = 0

    tool_call_id = tool_call_chunk.get("id")

    function_details = tool_call_chunk.get("function", {})
    if not isinstance(function_details, dict):
        function_details = {}

    tool_name = function_details.get("name")
    arguments_delta = function_details.get("arguments", "")
    if not isinstance(arguments_delta, str):
        arguments_delta = (
            json.dumps(arguments_delta) if isinstance(arguments_delta, (dict, list)) else str(arguments_delta)
        )

    # LMStudio/Qwen3 bug: sometimes puts the full JSON payload into function.name
    if tool_name and not arguments_delta and "{" in tool_name:
        json_start = tool_name.find("{")
        candidate_name = tool_name[:json_start].strip()
        candidate_args = tool_name[json_start:]
        try:
            parsed_arguments = json.loads(candidate_args)
            if isinstance(parsed_arguments, dict):
                arguments = parsed_arguments.get("arguments")
                if arguments is None:
                    arguments = {key: value for key, value in parsed_arguments.items() if key != "name"}
                arguments_delta = json.dumps(arguments) if isinstance(arguments, dict) else str(arguments)
                tool_name = parsed_arguments.get("name") or candidate_name or tool_name
        except (json.JSONDecodeError, ValueError):
            pass

    return tool_call_index, tool_call_id, tool_name, arguments_delta


def _extract_stream_error(chunk: dict[str, Any]) -> list[StreamEvent] | None:
    """Return [ErrorEvent] if chunk is a provider error payload, else None."""
    if not chunk.get("choices") and (chunk.get("error") or chunk.get("error_type")):
        raw_error = chunk.get("error")
        if isinstance(raw_error, str) and raw_error:
            error_message = raw_error
        elif isinstance(raw_error, dict):
            error_message = raw_error.get("message") or chunk.get("error_message") or str(chunk)
        else:
            error_message = chunk.get("error_message") or str(chunk)
        return [ErrorEvent(message=str(error_message))]
    return None


def _append_call_argument_delta(
    parsing_state: dict[str, Any],
    call_index: int,
    arguments_delta: str,
) -> None:
    """Buffer tool-call argument chunks in a list to avoid O(N^2) string concatenation."""
    if not arguments_delta:
        return
    parts_map: dict[int, list[str]] | None = parsing_state.get("call_arg_parts")
    if parts_map is None:
        parts_map = {call_index: [arguments_delta]}
        parsing_state["call_arg_parts"] = parts_map
        return
    parts = parts_map.get(call_index)
    if parts is None:
        parts_map[call_index] = [arguments_delta]
    else:
        parts.append(arguments_delta)


def _finalize_call_arguments(
    parsing_state: dict[str, Any],
    call_index: int,
    tool_call: ToolCall,
) -> ToolCall:
    """Materialize any buffered argument fragments onto ``tool_call.arguments`` once."""
    parts_map: dict[int, list[str]] | None = parsing_state.get("call_arg_parts")
    if parts_map is not None:
        parts = parts_map.pop(call_index, None)
        if parts:
            if tool_call.arguments:
                tool_call.arguments = tool_call.arguments + "".join(parts)
            else:
                tool_call.arguments = "".join(parts)
        if not parts_map:
            parsing_state.pop("call_arg_parts", None)
    return tool_call


def _parse_responses_api_chunk(
    chunk: dict[str, Any],
    in_progress_calls: dict[int, ToolCall],
    events: list[StreamEvent],
    parsing_state: dict[str, Any],
) -> tuple[list[StreamEvent], dict[int, ToolCall], dict[str, Any]]:
    """Handle OpenRouter Responses API SSE events (type starts with 'response.')."""
    event_type = chunk.get("type", "")
    if not isinstance(event_type, str) or not event_type.startswith("response."):
        return events, in_progress_calls, parsing_state

    updated_calls = dict(in_progress_calls)

    if event_type in ("response.output_text.delta", "response.refusal.delta"):
        text_delta = chunk.get("delta", "")
        if text_delta:
            events.append(TextDeltaEvent(delta=text_delta))
    elif event_type in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
        reasoning_delta = chunk.get("delta", "")
        if reasoning_delta:
            events.append(ReasoningDeltaEvent(delta=reasoning_delta))
    elif event_type == "response.output_item.added":
        output_item = chunk.get("item") or {}
        if isinstance(output_item, dict) and output_item.get("type") == "function_call":
            output_index = chunk.get("output_index", 0)
            call_id = output_item.get("call_id") or output_item.get("id", f"call_{output_index}")
            tool_name = output_item.get("name", "")
            updated_calls[output_index] = ToolCall(index=output_index, id=call_id, name=tool_name, arguments="")
            parsing_state["responses_had_tool_calls"] = True
            events.append(ToolCallStreamingEvent())
            events.append(ToolCallStartEvent(index=output_index, id=call_id, name=tool_name))
    elif event_type == "response.function_call_arguments.delta":
        output_index = chunk.get("output_index", 0)
        text_delta = chunk.get("delta", "")
        if output_index in updated_calls and text_delta:
            _append_call_argument_delta(parsing_state, output_index, text_delta)
        if text_delta:
            events.append(ToolCallDeltaEvent(index=output_index, arguments_delta=text_delta))
    elif event_type == "response.output_item.done":
        output_item = chunk.get("item") or {}
        if isinstance(output_item, dict) and output_item.get("type") == "function_call":
            output_index = chunk.get("output_index", 0)
            parsing_state["responses_had_tool_calls"] = True
            item_arguments = output_item.get("arguments")
            if output_index in updated_calls:
                tool_call = _finalize_call_arguments(parsing_state, output_index, updated_calls.pop(output_index))
                if isinstance(item_arguments, str) and (item_arguments or not tool_call.arguments):
                    tool_call.arguments = item_arguments
                events.append(ToolCallDoneEvent(tool_call=tool_call))
            elif output_item.get("name"):
                call_id = output_item.get("call_id") or output_item.get("id", f"call_{output_index}")
                tool_name = str(output_item.get("name", ""))
                tool_arguments = item_arguments if isinstance(item_arguments, str) else ""
                tool_call = ToolCall(index=output_index, id=call_id, name=tool_name, arguments=tool_arguments)
                events.append(ToolCallStreamingEvent())
                events.append(ToolCallStartEvent(index=output_index, id=call_id, name=tool_name))
                events.append(ToolCallDoneEvent(tool_call=tool_call))
    elif event_type == "response.completed":
        response_details = chunk.get("response") or {}
        for call_index, tool_call in updated_calls.items():
            events.append(ToolCallDoneEvent(tool_call=_finalize_call_arguments(parsing_state, call_index, tool_call)))
        updated_calls = {}
        usage_details = response_details.get("usage") or {}
        if usage_details:
            events.append(
                UsageEvent(
                    prompt_tokens=usage_details.get("input_tokens", 0),
                    completion_tokens=usage_details.get("output_tokens", 0),
                    cached_tokens=_extract_cached_tokens(
                        usage_details, usage_details.get("input_tokens_details") or {}
                    ),
                )
            )
        outputs = response_details.get("output") or []
        had_tool_calls = bool(parsing_state.pop("responses_had_tool_calls", False)) or any(
            isinstance(output_item, dict) and output_item.get("type") == "function_call" for output_item in outputs
        )
        events.append(DoneEvent(finish_reason="tool_calls" if had_tool_calls else "stop"))
    elif event_type == "response.incomplete":
        response_details = chunk.get("response") or {}
        for call_index, tool_call in updated_calls.items():
            events.append(ToolCallDoneEvent(tool_call=_finalize_call_arguments(parsing_state, call_index, tool_call)))
        updated_calls = {}
        parsing_state.pop("responses_had_tool_calls", None)
        usage_details = response_details.get("usage") or {}
        if usage_details:
            events.append(
                UsageEvent(
                    prompt_tokens=usage_details.get("input_tokens", 0),
                    completion_tokens=usage_details.get("output_tokens", 0),
                    cached_tokens=_extract_cached_tokens(
                        usage_details, usage_details.get("input_tokens_details") or {}
                    ),
                )
            )
        incomplete_details = response_details.get("incomplete_details") or {}
        incomplete_reason = incomplete_details.get("reason") if isinstance(incomplete_details, dict) else None
        finish_reason = "length" if incomplete_reason == "max_output_tokens" else "stop"
        events.append(DoneEvent(finish_reason=finish_reason))
    elif event_type == "response.failed":
        response_details = chunk.get("response") or {}
        updated_calls = {}
        parsing_state.pop("call_arg_parts", None)
        parsing_state.pop("responses_had_tool_calls", None)
        raw_error = response_details.get("error") if isinstance(response_details, dict) else None
        if isinstance(raw_error, dict):
            error_message = raw_error.get("message") or str(raw_error)
        elif isinstance(raw_error, str) and raw_error:
            error_message = raw_error
        else:
            error_message = "Responses API request failed"
        events.append(ErrorEvent(message=str(error_message)))
    return events, updated_calls, parsing_state


_FINISH_REASON_MAP: dict[str, str] = {
    "stop": "stop",
    "eos": "stop",
    "end_turn": "stop",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "length": "length",
    "max_tokens": "length",
}


def _update_inline_backtick_depth(current_depth: int, delta_text: str) -> int:
    """Track unclosed single-line inline backtick depth (``1`` or ``2``) across ``reasoning_content`` deltas."""
    if "`" not in delta_text:
        return 0 if "\n" in delta_text else current_depth
    index = 0
    length = len(delta_text)
    while index < length:
        character = delta_text[index]
        if character == "\n":
            current_depth = 0
            index += 1
            continue
        if character == "`":
            run_end = index
            while run_end < length and delta_text[run_end] == "`":
                run_end += 1
            run_len = run_end - index
            if run_len < 3:
                if current_depth == 0:
                    current_depth = run_len
                elif current_depth == run_len:
                    current_depth = 0
            index = run_end
            continue
        index += 1
    return current_depth


def _consume_recovered_split_thought(
    text_delta: str,
    parsing_state: dict[str, Any],
    events: list[StreamEvent],
) -> str:
    """Route ``delta.content`` back to ``ReasoningDeltaEvent`` after a server prematurely split on `` `</think>` ``.

    Exits back to normal text mode when either an explicit close tag or the ``\\n\\n\\n``
    boundary left by ``\\n<skipped </think>>\\n\\n`` arrives, returning any post-thought text.
    """
    combined = parsing_state.get("split_thought_tail", "") + text_delta
    parsing_state.pop("split_thought_tail", None)

    boundaries: list[tuple[int, int]] = []
    triple_nl = combined.find("\n\n\n")
    if triple_nl != -1:
        end_nl = triple_nl + 3
        while end_nl < len(combined) and combined[end_nl] == "\n":
            end_nl += 1
        boundaries.append((triple_nl, end_nl - triple_nl))

    for close_tag in THOUGHT_CLOSE_TAGS:
        tag_pos = combined.find(close_tag)
        if tag_pos != -1:
            boundaries.append((tag_pos, len(close_tag)))

    if boundaries:
        boundary_pos, boundary_len = min(boundaries, key=lambda pair: pair[0])
        if boundary_pos > 0:
            events.append(ReasoningDeltaEvent(delta=combined[:boundary_pos]))
        parsing_state.pop("recovering_split_thought", None)
        return combined[boundary_pos + boundary_len :]

    # Hold a trailing partial close tag (e.g. "</thi" before "nk>") across chunk boundaries
    if "<" in combined:
        partial_tag_index = _find_partial_tag_suffix(combined, _MAX_THOUGHT_CLOSE_LEN, THOUGHT_CLOSE_TAGS, ("<",))
        if partial_tag_index != -1:
            if partial_tag_index > 0:
                events.append(ReasoningDeltaEvent(delta=combined[:partial_tag_index]))
            parsing_state["split_thought_tail"] = combined[partial_tag_index:]
            return ""

    # Hold trailing 1-2 newlines across chunk boundaries in case \n\n\n splits across SSE events
    trailing_newlines = len(combined) - len(combined.rstrip("\n"))
    if 0 < trailing_newlines < 3:
        if len(combined) > trailing_newlines:
            events.append(ReasoningDeltaEvent(delta=combined[:-trailing_newlines]))
        parsing_state["split_thought_tail"] = combined[-trailing_newlines:]
        return ""

    if combined:
        events.append(ReasoningDeltaEvent(delta=combined))
    return ""


def _flush_parsing_buffers(
    parsing_state: dict[str, Any],
    updated_calls: dict[int, ToolCall],
    events: list[StreamEvent],
) -> dict[int, ToolCall]:
    """Flush any pending tag fragments or in-progress tool calls at stream end."""
    if parsing_state.get("split_thought_tail"):
        events.append(ReasoningDeltaEvent(delta=parsing_state["split_thought_tail"]))

    if parsing_state["mode"] == "tool_calling" and (parsing_state.get("buffer_parts") or parsing_state.get("buffer")):
        buffered_payload = _pop_tool_buffer(parsing_state)
        events.extend(_emit_tool_call_events(buffered_payload))
        parsing_state["mode"] = "text"

    if parsing_state.get("pending"):
        if parsing_state.get("mode") == "thinking":
            events.append(ReasoningDeltaEvent(delta=parsing_state["pending"]))
        else:
            events.append(TextDeltaEvent(delta=parsing_state["pending"]))
        parsing_state["pending"] = ""

    if parsing_state.get("mode") == "thinking":
        parsing_state["mode"] = "text"

    if updated_calls:
        for call_index, tool_call in updated_calls.items():
            events.append(ToolCallDoneEvent(tool_call=_finalize_call_arguments(parsing_state, call_index, tool_call)))
        updated_calls = {}

    for transient_key in (
        "inline_code",
        "expected_close",
        "reasoning_open_ticks",
        "reasoning_parts",
        "reasoning_len",
        "buffer_parts",
        "call_arg_parts",
        "had_visible_text",
        "recovering_split_thought",
        "split_thought_tail",
        "responses_had_tool_calls",
    ):
        parsing_state.pop(transient_key, None)

    return updated_calls


def flush_stream_eof(
    in_progress_calls: dict[int, ToolCall],
    parsing_state: dict[str, Any],
) -> tuple[list[StreamEvent], dict[int, ToolCall], dict[str, Any]]:
    """Flush any buffered text, XML tool calls, or in-progress calls at stream EOF."""
    if not (
        in_progress_calls
        or parsing_state.get("buffer")
        or parsing_state.get("buffer_parts")
        or parsing_state.get("pending")
        or parsing_state.get("split_thought_tail")
        or parsing_state.get("mode") == "tool_calling"
        or parsing_state.get("recovering_split_thought")
    ):
        return [], in_progress_calls, parsing_state

    done_events: list[StreamEvent] = []
    had_calls = bool(in_progress_calls or parsing_state.get("mode") == "tool_calling")
    remaining_calls = _flush_parsing_buffers(parsing_state, dict(in_progress_calls), done_events)
    done_events.append(DoneEvent(finish_reason="tool_calls" if had_calls else "stop"))
    return done_events, remaining_calls, parsing_state


def _handle_finish_reason(
    finish_reason: str | None,
    parsing_state: dict[str, Any],
    in_progress_calls: dict[int, ToolCall],
    events: list[StreamEvent],
) -> tuple[list[StreamEvent], dict[int, ToolCall], dict[str, Any]]:
    """Handle stream completion: flush buffers, emit DoneEvent."""
    if finish_reason not in _FINISH_REASON_MAP:
        return events, in_progress_calls, parsing_state

    normalized_reason = _FINISH_REASON_MAP[finish_reason]
    updated_calls = _flush_parsing_buffers(parsing_state, dict(in_progress_calls), events)
    events.append(DoneEvent(finish_reason=normalized_reason))
    return events, updated_calls, parsing_state


def _extract_usage(chunk: dict[str, Any]) -> list[StreamEvent]:
    """Return [UsageEvent] if chunk contains usage data, else []."""
    usage = chunk.get("usage")
    if usage:
        prompt_tokens_details = usage.get("prompt_tokens_details") or {}
        return [
            UsageEvent(
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                cached_tokens=_extract_cached_tokens(usage, prompt_tokens_details),
            )
        ]
    return []


def parse_sse_event(
    sse_event: ServerSentEvent,
    in_progress_calls: dict[int, ToolCall],
    parsing_state: dict[str, Any] | None = None,
) -> tuple[list[StreamEvent], dict[int, ToolCall], dict[str, Any]]:
    """Parse an httpx-sse ServerSentEvent, return events and updated in-progress map."""
    if parsing_state is None:
        parsing_state = {"mode": "text", "buffer": "", "pending": ""}

    if sse_event.event == "ping":
        return [], in_progress_calls, parsing_state

    raw_payload = sse_event.data
    if raw_payload == "[DONE]":
        return flush_stream_eof(in_progress_calls, parsing_state)

    try:
        chunk = json.loads(raw_payload)
    except json.JSONDecodeError:
        return [], in_progress_calls, parsing_state

    if not isinstance(chunk, dict):
        return [], in_progress_calls, parsing_state

    error_events = _extract_stream_error(chunk)
    if error_events is not None:
        return error_events, in_progress_calls, parsing_state

    events: list[StreamEvent] = []
    chunk_type = chunk.get("type", "")
    is_responses_api_event = isinstance(chunk_type, str) and chunk_type.startswith("response.")
    events, updated_calls, parsing_state = _parse_responses_api_chunk(chunk, in_progress_calls, events, parsing_state)
    if is_responses_api_event:
        return events, updated_calls, parsing_state

    raw_choices = chunk.get("choices")
    choices = raw_choices if isinstance(raw_choices, list) else []
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        raw_delta = choice.get("delta")
        delta = raw_delta if isinstance(raw_delta, dict) else {}
        finish_reason = choice.get("finish_reason")

        reasoning_delta = _extract_delta_reasoning(delta)
        if reasoning_delta:
            if "reasoning_parts" in parsing_state or not parsing_state.get("had_visible_text"):
                open_ticks = _update_inline_backtick_depth(
                    parsing_state.get("reasoning_open_ticks", 0),
                    reasoning_delta,
                )
                if open_ticks > 0:
                    parsing_state["reasoning_open_ticks"] = open_ticks
                else:
                    parsing_state.pop("reasoning_open_ticks", None)
                reasoning_parts: list[str] | None = parsing_state.get("reasoning_parts")
                if reasoning_parts is None:
                    parsing_state["reasoning_parts"] = [reasoning_delta]
                    parsing_state["reasoning_len"] = len(reasoning_delta)
                else:
                    reasoning_parts.append(reasoning_delta)
                    parsing_state["reasoning_len"] += len(reasoning_delta)
            events.append(ReasoningDeltaEvent(delta=reasoning_delta))

        text_delta = _extract_delta_text(delta)
        if text_delta:
            is_visible_chunk = bool(text_delta.strip())
            if is_visible_chunk:
                prior_reasoning_parts: list[str] | None = parsing_state.pop("reasoning_parts", None)
                prior_reasoning_len: int = parsing_state.pop("reasoning_len", 0)
                open_reasoning_ticks = parsing_state.pop("reasoning_open_ticks", 0)
            else:
                prior_reasoning_parts = None
                prior_reasoning_len = 0
                open_reasoning_ticks = 0

            # Guard 1: oMLX dumps accumulated reasoning_content verbatim into content if EOS hits before </think>
            if prior_reasoning_parts and prior_reasoning_len >= 20:
                prior_reasoning = "".join(prior_reasoning_parts)
                if text_delta.strip() == prior_reasoning.strip():
                    text_delta = ""

            # Guard 2: Server-side reasoning parser split prematurely on literal `</think>` inside inline backticks
            if text_delta and open_reasoning_ticks > 0:
                events.append(ReasoningDeltaEvent(delta="</think>"))
                parsing_state["recovering_split_thought"] = True

            if text_delta and parsing_state.get("recovering_split_thought"):
                text_delta = _consume_recovered_split_thought(text_delta, parsing_state, events)

            if text_delta:
                if is_visible_chunk and prior_reasoning_parts:
                    parsing_state["had_visible_text"] = True
                remaining_content = parsing_state.get("pending", "") + text_delta
                parsing_state["pending"] = ""
                _run_tag_state_machine(remaining_content, parsing_state, events)

        tool_call_deltas = delta.get("tool_calls")
        if tool_call_deltas:
            if parsing_state.get("pending"):
                pending_text = parsing_state["pending"]
                parsing_state["pending"] = ""
                if parsing_state.get("mode") == "thinking":
                    events.append(ReasoningDeltaEvent(delta=pending_text))
                else:
                    events.append(TextDeltaEvent(delta=pending_text))
            parsing_state.pop("inline_code", None)
            if parsing_state.get("mode") == "thinking":
                parsing_state["mode"] = "text"
                parsing_state.pop("expected_close", None)
            if updated_calls is in_progress_calls:
                updated_calls = dict(in_progress_calls)
            for tool_call_item in tool_call_deltas:
                if parsing_state.get("split_thought_tail"):
                    events.append(ReasoningDeltaEvent(delta=parsing_state.pop("split_thought_tail")))
                parsing_state.pop("recovering_split_thought", None)
                tool_call_index, tool_call_id, tool_name, arguments_delta = _extract_tool_call_chunk(tool_call_item)
                if tool_call_index not in updated_calls:
                    final_tool_call_id = tool_call_id if tool_call_id else f"call_{tool_call_index}"
                    updated_calls[tool_call_index] = ToolCall(
                        index=tool_call_index, id=final_tool_call_id, name=tool_name or ""
                    )
                    events.append(ToolCallStreamingEvent())
                    events.append(
                        ToolCallStartEvent(index=tool_call_index, id=final_tool_call_id, name=tool_name or "")
                    )
                else:
                    existing_call = updated_calls[tool_call_index]
                    if tool_name and not existing_call.name:
                        existing_call.name = tool_name
                    if tool_call_id and existing_call.id == f"call_{tool_call_index}":
                        existing_call.id = tool_call_id

                if arguments_delta:
                    _append_call_argument_delta(parsing_state, tool_call_index, arguments_delta)
                    events.append(ToolCallDeltaEvent(index=tool_call_index, arguments_delta=arguments_delta))

        events, updated_calls, parsing_state = _handle_finish_reason(
            finish_reason, parsing_state, updated_calls, events
        )

    events.extend(_extract_usage(chunk))

    return events, updated_calls, parsing_state


def iter_sse_events(event_source: Any) -> Iterator[StreamEvent]:
    """Generator wrapping an httpx response via httpx_sse EventSource for synchronous streaming."""
    in_progress_calls: dict[int, ToolCall] = {}
    parsing_state = {"mode": "text", "buffer": "", "pending": ""}
    for sse_event in EventSource(event_source).iter_sse():
        events, in_progress_calls, parsing_state = parse_sse_event(sse_event, in_progress_calls, parsing_state)
        yield from events
    eof_events, in_progress_calls, parsing_state = flush_stream_eof(in_progress_calls, parsing_state)
    yield from eof_events
