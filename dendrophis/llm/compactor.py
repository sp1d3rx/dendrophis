"""Context compaction — summarizes old messages when context fills up."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

from dendrophis.context.tokenizer import count_messages_tokens
from dendrophis.events import (
    CompactionCompletedEvent,
    CompactionFailedEvent,
    CompactionStartedEvent,
    ErrorEvent,
    TextDeltaEvent,
    get_event_bus,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dendrophis.context.manager import ContextManager
    from dendrophis.llm.client import LLMClient


SUMMARY_PROMPT = (
    "Summarize the following conversation history into a compact working state for long-horizon "
    "iterative problem solving (propose -> measure -> reflect -> revise).\n"
    "The history may contain a '[PRIOR CONTEXT SUMMARY]' block from an earlier compaction: treat it as "
    "the current working state and MERGE the newer material into it — update changed values, drop "
    "resolved items, and keep every section below.\n"
    "Preserve all high-signal state needed to continue productive iteration without regression.\n"
    "Output EXACTLY this template — keep every '##' header, fill each section with '-' bullets "
    "(write 'none' when a section is empty), and add no other sections:\n\n"
    "## Objective & Constraints\n"
    "- task goals, acceptance/verification criteria, and active constraints\n\n"
    "## Working State & Edits\n"
    "- inspected/modified file paths, architectural decisions, and key code invariants\n\n"
    "## Verifiable Feedback & Metrics\n"
    "- exact test pass/fail counts, validation/benchmark scores, timings, return codes, and error "
    "diagnostics — explicitly record the baseline and best result achieved so far (and which state produced it)\n\n"
    "## Attempted Hypotheses & Dead-Ends\n"
    "- approaches that failed, timed out, or regressed metrics, along with the concrete reason each failed "
    "so it is not repeated\n\n"
    "## Open Issues & Next Plan\n"
    "- unresolved constraints, unverified claims, and concrete next refinement steps\n"
    "Omit: raw unchanged file dumps, repetitive boilerplate logs, redundant confirmations, "
    "and any meta-commentary about producing the summary.\n"
    "Be concise: aim for under 1000 words and never include raw file contents.\n"
    "Do not start with phrases like 'Here is a summary', 'Let me extract', or 'The conversation involved'.\n"
    "Output only the completed template. No preamble or apologies.\n\n"
    "--- CONVERSATION HISTORY ---\n{history}\n--- END HISTORY ---"
)

TAIL_TURNS = 6  # max tail messages kept raw (TAIL_TURNS * 2)
MIN_TAIL_MESSAGES = 4  # floor for the tail when the history is long enough
TAIL_TOKEN_BUDGET_PCT = 0.05  # tail token budget as a fraction of context_limit
TAIL_MIN_TOKENS = 4_000  # floor for the tail token budget on small context limits
TAIL_MSG_MAX_CHARS = 12_000  # per-message size cap inside the kept tail
MAX_COMPACTION_ROUNDS = 3  # re-summarize with a smaller tail if still over threshold
SUMMARY_MAX_CHARS = 16_000  # hard cap on the generated summary itself
PINNED_OBJECTIVE_MAX_TOKENS = 4_000  # never compact away a first user message smaller than this
TOOL_HEAD_CHARS = 400
TOOL_TAIL_CHARS = 800
# Deterministic pruning pass (runs before LLM compaction)
PRUNE_RECENT_MESSAGES = 16  # newest messages kept fully intact by pruning
PRUNE_THRESHOLD_PCT = 0.70  # token usage at which the pruning pass kicks in


def _truncate_head_tail(raw_text: str, head_chars: int = TOOL_HEAD_CHARS, tail_chars: int = TOOL_TAIL_CHARS) -> str:
    """Keep both the start and end of tool output so trailing metrics and tracebacks survive."""
    max_chars = head_chars + tail_chars
    if len(raw_text) <= max_chars:
        return raw_text
    return f"{raw_text[:head_chars]}\n... [middle truncated] ...\n{raw_text[-tail_chars:]}"


def _pinned_start(messages: list[dict[str, Any]]) -> int:
    """First compactable index, skipping the original user message when it is small.

    The first user message is the session's objective; pinning it outside the
    compactable window keeps it verbatim in context across every compaction
    instead of relying on the summary to carry it.
    """
    start = next(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") != "system"
        ),
        0,
    )
    first_user = next(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        None,
    )
    if (
        first_user is not None
        and first_user == start
        and count_messages_tokens([messages[first_user]]) <= PINNED_OBJECTIVE_MAX_TOKENS
    ):
        return max(start, first_user + 1)
    return start


def _choose_tail_end(
    messages: list[dict[str, Any]],
    start: int,
    context_limit: int,
    budget_pct: float,
    min_msgs: int,
) -> int:
    """Pick the raw tail boundary by token budget, not just message count.

    Keeps at least `min_msgs` and at most `TAIL_TURNS * 2` trailing messages,
    stopping early once the tail exceeds the token budget — a handful of huge
    tool results must not pin most of the context in place.
    """
    span = len(messages) - start
    max_msgs = TAIL_TURNS * 2
    if span <= max_msgs:
        max_msgs = max(2, span - 2)
    min_msgs = min(min_msgs, max_msgs)
    budget = max(TAIL_MIN_TOKENS, int(context_limit * budget_pct))
    end = len(messages)
    tail_tokens = 0
    count = 0
    while end > start:
        message_tokens = count_messages_tokens([messages[end - 1]])
        if count >= max_msgs:
            break
        if count >= min_msgs and tail_tokens + message_tokens > budget:
            break
        end -= 1
        tail_tokens += message_tokens
        count += 1
    return end


def _shrink_oversized_strings(node: Any, max_chars: int, head: int, tail: int) -> tuple[Any, bool]:
    """Recursively truncate any string longer than max_chars.

    Tool results can nest large payloads (e.g. execute_code's local_variables
    holding a whole file), so a fixed set of top-level keys is not enough.
    Returns (shrunk_node, changed).
    """
    if isinstance(node, str):
        if len(node) > max_chars:
            return _truncate_head_tail(node, head, tail), True
        return node, False
    if isinstance(node, dict):
        changed = False
        shrunk_dict = {}
        for key, value in node.items():
            shrunk_value, value_changed = _shrink_oversized_strings(value, max_chars, head, tail)
            shrunk_dict[key] = shrunk_value
            changed = changed or value_changed
        return shrunk_dict, changed
    if isinstance(node, list):
        changed = False
        shrunk_list = []
        for item in node:
            shrunk_item, item_changed = _shrink_oversized_strings(item, max_chars, head, tail)
            shrunk_list.append(shrunk_item)
            changed = changed or item_changed
        return shrunk_list, changed
    return node, False


def _shrink_tool_content(raw_content: str, max_chars: int) -> str:
    """Shrink a tool result in place, keeping JSON structure when parseable."""
    if len(raw_content) <= max_chars:
        return raw_content
    head = max_chars // 3
    tail = max_chars - head
    try:
        parsed_payload = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError):
        return _truncate_head_tail(raw_content, head, tail)
    shrunk, changed = _shrink_oversized_strings(parsed_payload, max_chars, head, tail)
    if changed:
        return json.dumps(shrunk)
    return _truncate_head_tail(raw_content, head, tail)


def _shrink_tail_messages(messages: list[dict[str, Any]], end: int) -> None:
    """Truncate oversized messages in the kept tail so the tail fits its budget.

    Mutates message dicts in place; the next recalculate_tokens() picks up the
    smaller sizes. Tool-result stubs are tiny and pass through untouched.
    """
    for message in messages[end:]:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            content = message.get("content")
            if isinstance(content, str) and len(content) > TAIL_MSG_MAX_CHARS:
                message["content"] = _shrink_tool_content(content, TAIL_MSG_MAX_CHARS)
            continue
        content = message.get("content")
        head = TAIL_MSG_MAX_CHARS // 3
        tail = TAIL_MSG_MAX_CHARS - head
        if isinstance(content, str) and len(content) > TAIL_MSG_MAX_CHARS:
            message["content"] = _truncate_head_tail(content, head, tail)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    block_text = block.get("text")
                    if isinstance(block_text, str) and len(block_text) > TAIL_MSG_MAX_CHARS:
                        block["text"] = _truncate_head_tail(block_text, head, tail)
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call_item in tool_calls:
                function_info = call_item.get("function") if isinstance(call_item, dict) else None
                if not isinstance(function_info, dict):
                    continue
                arguments = function_info.get("arguments")
                if isinstance(arguments, str) and len(arguments) > TAIL_MSG_MAX_CHARS:
                    # Keep valid JSON so strict providers still accept the tool_calls block.
                    function_info["arguments"] = json.dumps(
                        {
                            "truncated_arguments": True,
                            "original_chars": len(arguments),
                            "preview": arguments[:2000],
                        }
                    )


def _format_assistant_tool_calls(tool_calls: Any) -> str:
    """Render a compact summary of tool calls attached to an assistant message."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    call_summaries: list[str] = []
    for call_item in tool_calls:
        if not isinstance(call_item, dict):
            continue
        function_info = call_item.get("function")
        if not isinstance(function_info, dict):
            continue
        function_name = function_info.get("name") or "unknown"
        raw_arguments = str(function_info.get("arguments") or "")
        if len(raw_arguments) > 200:
            raw_arguments = raw_arguments[:200] + "..."
        call_summaries.append(f"{function_name}({raw_arguments})")
    if not call_summaries:
        return ""
    return "Tool calls: " + "; ".join(call_summaries)


def _format_tool_message(message_dict: dict[str, Any], raw_content: str) -> str | None:
    """Format a tool result compactly, keeping verifiable outcomes while omitting raw file dumps."""
    tool_name = message_dict.get("name")
    if not isinstance(tool_name, str) or not tool_name:
        tool_name = "tool"

    stripped_content = raw_content.strip()
    if not stripped_content:
        return None

    try:
        parsed_payload = json.loads(stripped_content)
    except (json.JSONDecodeError, TypeError):
        return f"[TOOL:{tool_name}]\n{_truncate_head_tail(stripped_content)}"

    if not isinstance(parsed_payload, dict):
        return f"[TOOL:{tool_name}]\n{_truncate_head_tail(stripped_content)}"

    status_value = parsed_payload.get("status")
    if status_value in ("unchanged_since_last_read", "missing_tool_result"):
        return None

    if "error" in parsed_payload:
        error_text = _truncate_head_tail(str(parsed_payload["error"]))
        return f"[TOOL:{tool_name} ERROR]\n{error_text}"

    if tool_name in {"read", "read_file"} and (parsed_payload.get("type") == "file" or "content" in parsed_payload):
        read_path = parsed_payload.get("path") or parsed_payload.get("file")
        return f"[TOOL:{tool_name}] path={read_path}" if read_path else None

    if tool_name == "glob" and isinstance(parsed_payload.get("files"), list):
        file_count = parsed_payload.get("count", len(parsed_payload["files"]))
        return f"[TOOL:glob] count={file_count}"

    if tool_name == "list_dir" and "entries" in parsed_payload:
        dir_path = parsed_payload.get("path", "")
        entry_count = len(parsed_payload["entries"]) if isinstance(parsed_payload["entries"], list) else 0
        return f"[TOOL:list_dir] path={dir_path} count={entry_count}"

    if "returncode" in parsed_payload or "stdout" in parsed_payload or "stderr" in parsed_payload:
        outcome_lines: list[str] = []
        if "returncode" in parsed_payload:
            outcome_lines.append(f"returncode={parsed_payload['returncode']}")
        elif "success" in parsed_payload:
            outcome_lines.append(f"success={parsed_payload['success']}")
        stdout_text = str(parsed_payload.get("stdout") or "").strip()
        stderr_text = str(parsed_payload.get("stderr") or "").strip()
        if stdout_text:
            outcome_lines.append(f"stdout:\n{_truncate_head_tail(stdout_text)}")
        if stderr_text:
            outcome_lines.append(f"stderr:\n{_truncate_head_tail(stderr_text)}")
        return f"[TOOL:{tool_name}]\n" + "\n".join(outcome_lines)

    return f"[TOOL:{tool_name}]\n{_truncate_head_tail(stripped_content)}"


def _messages_to_text(messages: list[dict[str, Any]], max_chars: int | None = None) -> str:
    """Serialise a list of OpenAI-format messages to a plain-text transcript.

    When `max_chars` is given, the oldest blocks are dropped first (with an
    omission marker) so the summarizer request itself always fits the context
    window; the messages are still compacted away regardless.
    """
    transcript_lines: list[str] = []
    for message_item in messages:
        if not isinstance(message_item, dict):
            continue

        role_name = message_item.get("role", "unknown")
        if not isinstance(role_name, str):
            role_name = "unknown"

        if role_name == "system":
            continue

        raw_content = message_item.get("content")
        if raw_content is None:
            content_text = ""
        elif isinstance(raw_content, list):
            content_parts = []
            for block in raw_content:
                if isinstance(block, dict):
                    block_text = block.get("text", "")
                    if isinstance(block_text, str):
                        content_parts.append(block_text)
                elif isinstance(block, str):
                    content_parts.append(block)
            content_text = " ".join(content_parts)
        elif not isinstance(raw_content, str):
            content_text = str(raw_content)
        else:
            content_text = raw_content

        if role_name == "tool":
            formatted_tool = _format_tool_message(message_item, content_text)
            if formatted_tool:
                transcript_lines.append(formatted_tool)
            continue

        if len(content_text) > 10000:
            content_text = content_text[:10000] + "... [truncated]"

        if role_name == "assistant":
            if content_text.startswith("[Context summary"):
                transcript_lines.append(f"[PRIOR CONTEXT SUMMARY]\n{content_text}")
                continue
            calls_summary = _format_assistant_tool_calls(message_item.get("tool_calls"))
            if calls_summary:
                content_text = f"{content_text}\n{calls_summary}".strip() if content_text else calls_summary

        transcript_lines.append(f"[{role_name.upper()}]\n{content_text}")

    if max_chars is not None:
        total = sum(len(line) for line in transcript_lines) + 2 * max(len(transcript_lines) - 1, 0)
        dropped = 0
        while transcript_lines and total > max_chars:
            total -= len(transcript_lines[0]) + 2
            dropped += 1
            transcript_lines.pop(0)
        if dropped:
            marker = f"[{dropped} earlier message(s) omitted from this summary input — covered by the prior summary]"
            transcript_lines.insert(0, marker)

    return "\n\n".join(transcript_lines)


def _find_safe_compaction_end(messages: list[dict[str, Any]], start: int, target_end: int) -> int:
    """Snap `target_end` back to a clean turn boundary (`user` preferred, `assistant` fallback).

    Never cuts between an `assistant` tool-call message and its `tool` result messages.
    """
    end = min(target_end, len(messages))
    # 1. Prefer snapping to a `user` message boundary
    user_boundary = end
    while user_boundary > start:
        if user_boundary < len(messages):
            msg = messages[user_boundary]
            if isinstance(msg, dict) and msg.get("role") == "user":
                return user_boundary
        user_boundary -= 1

    # 2. Single-turn agentic loop fallback: snap to an `assistant` message boundary (> start + 1)
    # so the initial `user` prompt stays in `compactable` (summarized) or at `start`, and the
    # kept tail begins cleanly on an `assistant` step rather than mid-tool-results.
    assistant_boundary = end
    while assistant_boundary > start + 1:
        if assistant_boundary < len(messages):
            msg = messages[assistant_boundary]
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return assistant_boundary
        assistant_boundary -= 1

    return start


async def _summarize(llm: LLMClient, history_text: str, event_bus: Any = None) -> str:
    """Run the summary LLM call and return the summary text, raising on failure."""
    del event_bus  # compact() owns emitting the single terminal compaction event.
    summary_prompt = SUMMARY_PROMPT.format(history=history_text)
    summary_messages = [{"role": "user", "content": summary_prompt}]

    summary_parts: list[str] = []
    async for event in llm.stream_chat(summary_messages, tools=None):
        if isinstance(event, TextDeltaEvent):
            summary_parts.append(event.delta)
        elif isinstance(event, ErrorEvent):
            raise RuntimeError(f"LLM error during compaction: {event.message}")

    summary = "".join(summary_parts).strip()
    if not summary:
        raise RuntimeError(
            f"Compaction summary was empty — model returned no content ({len(history_text)} chars of history)"
        )
    if len(summary) > SUMMARY_MAX_CHARS:
        head = SUMMARY_MAX_CHARS // 2
        summary = _truncate_head_tail(summary, head, SUMMARY_MAX_CHARS - head)
    return summary


async def compact(context: ContextManager, llm: LLMClient, enable_caching: bool = False) -> dict[str, Any]:
    """Summarize the compactable window in-place.

    Runs up to MAX_COMPACTION_ROUNDS passes: each pass summarizes everything
    except a token-bounded tail, and if the context is still at the threshold
    the next pass uses a smaller tail (merging with the prior summary) so a
    single compaction lands well below the limit instead of barely under it.
    """
    event_bus = get_event_bus()
    original_token_count = context.token_count
    threshold = int(context._config.llm.compaction_threshold * context.context_limit)
    history_cap = max(100_000, int(context.context_limit * 1.5))

    if event_bus:
        event_bus.publish(
            CompactionStartedEvent(
                original_token_count=original_token_count,
                threshold=threshold,
            )
        )

    budget_pct = TAIL_TOKEN_BUDGET_PCT
    min_msgs = MIN_TAIL_MESSAGES
    total_compacted = 0
    kept_recent = 0
    summary = ""
    compacted_any = False

    try:
        for _round in range(MAX_COMPACTION_ROUNDS):
            messages = context.messages
            start = _pinned_start(messages)
            raw_end = _choose_tail_end(messages, start, context.context_limit, budget_pct, min_msgs)
            end = _find_safe_compaction_end(messages, start, raw_end)
            compactable = messages[start:end] if end > start else []
            if not compactable:
                break

            history_text = _messages_to_text(compactable, max_chars=history_cap)
            summary = await _summarize(llm, history_text, event_bus)

            # Mutate the kept tail only after the fallible LLM summary succeeds.
            _shrink_tail_messages(messages, end)
            summary_message: dict[str, Any] = {
                "role": "assistant",
                "content": f"[Context summary — earlier conversation compacted]\n\n{summary}",
            }
            if enable_caching and context._config.caching.tier3_on_compaction:
                summary_message["cache_control"] = {"type": "ephemeral"}

            context.messages = [*messages[:start], summary_message, *messages[end:]]
            context.recalculate_tokens()
            context.clear_read_hashes()
            total_compacted += len(compactable)
            kept_recent = len(context.messages) - start - 1
            compacted_any = True

            if not context.needs_compaction():
                break
            # Still over threshold: the tail itself is too big, so shrink it further
            # on the next pass and merge the new summary with the prior one.
            budget_pct /= 2
            min_msgs = max(2, min_msgs - 2)
    except asyncio.CancelledError:
        if event_bus:
            if compacted_any:
                tokens_reclaimed = max(0, original_token_count - context.token_count)
                event_bus.publish(
                    CompactionCompletedEvent(
                        previous_token_count=original_token_count,
                        new_token_count=context.token_count,
                        tokens_reclaimed=tokens_reclaimed,
                        summary=summary,
                    )
                )
            else:
                event_bus.publish(CompactionFailedEvent(reason="Compaction cancelled"))
        raise
    except Exception as compaction_error:
        if compacted_any:
            logger.warning("Compaction follow-up round failed after earlier commit: %s", compaction_error)
            if event_bus:
                tokens_reclaimed = max(0, original_token_count - context.token_count)
                event_bus.publish(
                    CompactionCompletedEvent(
                        previous_token_count=original_token_count,
                        new_token_count=context.token_count,
                        tokens_reclaimed=tokens_reclaimed,
                        summary=summary,
                    )
                )
        elif event_bus:
            event_bus.publish(CompactionFailedEvent(reason=str(compaction_error)))
        raise

    if not compacted_any:
        reason = "No messages to compact"
        if event_bus:
            event_bus.publish(CompactionFailedEvent(reason=reason))
        return {"compacted": False, "reason": reason}

    tokens_reclaimed = max(0, original_token_count - context.token_count)
    if event_bus:
        event_bus.publish(
            CompactionCompletedEvent(
                previous_token_count=original_token_count,
                new_token_count=context.token_count,
                tokens_reclaimed=tokens_reclaimed,
                summary=summary,
            )
        )

    return {
        "compacted": True,
        "messages_compacted": total_compacted,
        "summary": summary,
        "kept_recent": kept_recent,
    }


def _prune_tool_stub(message_dict: dict[str, Any], raw_content: str) -> tuple[str, str | None]:
    """Build a one-line stub for an old tool result, keeping the verifiable outcome.

    Returns (stub_text, read_path) where read_path is set for file reads so the
    caller can invalidate the read-dedup hash (a re-read must return full content,
    not 'unchanged_since_last_read', once the original has been pruned away).
    """
    tool_name = message_dict.get("name")
    if not isinstance(tool_name, str) or not tool_name:
        tool_name = "tool"
    stripped = raw_content.strip()
    if not stripped:
        return f"[TOOL:{tool_name}] (empty result — pruned)", None
    if stripped.startswith("[TOOL:"):
        return raw_content, None  # already a pruning stub — idempotent
    if stripped.startswith(('{"status": "unchanged_since_last_read"', '{"status": "missing_tool_result"')):
        return raw_content, None  # already tiny read-dedup or missing-result stub

    def _fallback() -> tuple[str, str | None]:
        first_line = stripped.splitlines()[0][:200] if stripped else ""
        return f"[TOOL:{tool_name}] {first_line} ... [{len(stripped)} chars pruned]", None

    try:
        payload = json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        return _fallback()
    if not isinstance(payload, dict):
        return _fallback()

    if payload.get("status") in ("unchanged_since_last_read", "missing_tool_result"):
        return raw_content, None  # already tiny

    if "error" in payload:
        error_line = str(payload["error"]).splitlines()[0][:300]
        return f"[TOOL:{tool_name} ERROR] {error_line} (details pruned)", None

    if tool_name in ("read", "read_file") and (payload.get("type") == "file" or "content" in payload):
        path = payload.get("path") or payload.get("file") or "?"
        total_lines = payload.get("total_lines", "?")
        return f"[TOOL:{tool_name}] path={path} ({total_lines} lines pruned — re-read to view)", str(path)

    if tool_name == "glob" and isinstance(payload.get("files"), list):
        count = payload.get("count", len(payload["files"]))
        return f"[TOOL:glob] count={count} (file list pruned)", None

    if tool_name == "list_dir" and "entries" in payload:
        entries = payload["entries"] if isinstance(payload["entries"], list) else []
        return f"[TOOL:list_dir] path={payload.get('path', '?')} count={len(entries)} (entries pruned)", None

    if "returncode" in payload or "stdout" in payload or "stderr" in payload:
        outcome: list[str] = []
        if "returncode" in payload:
            outcome.append(f"returncode={payload['returncode']}")
        elif "success" in payload:
            outcome.append(f"success={payload['success']}")
        stdout_len = len(str(payload.get("stdout") or ""))
        stderr_len = len(str(payload.get("stderr") or ""))
        if stdout_len:
            outcome.append(f"stdout {stdout_len} chars pruned")
        if stderr_len:
            outcome.append(f"stderr {stderr_len} chars pruned")
        return f"[TOOL:{tool_name}] " + ", ".join(outcome), None

    return _fallback()


def prune(context: ContextManager) -> dict[str, Any]:
    """Deterministic token-recovery pass, run before LLM compaction.

    Strips reasoning traces and collapses tool outputs older than the recent
    window (last PRUNE_RECENT_MESSAGES) to one-line stubs. Idempotent: messages
    already pruned are left alone, so repeated calls reclaim 0 tokens.

    Token accounting is adjusted incrementally from the mutated messages only.
    A full-context recount measured ~21us/KB and previously ran on every
    turn-loop iteration above the prune threshold — even when the pass was a
    no-op — costing ~9ms per tool-call iteration at a 128k context limit.
    """
    messages = context.messages
    start = _pinned_start(messages)
    boundary = max(start, len(messages) - PRUNE_RECENT_MESSAGES)
    scan_start = start
    previous_watermark = getattr(context, "_last_pruned_index", 0)
    previous_anchor = getattr(context, "_last_pruned_anchor", None)
    if (
        start < previous_watermark <= boundary
        and previous_anchor is not None
        and messages[previous_watermark - 1] is previous_anchor
    ):
        scan_start = previous_watermark

    reasoning_stripped = 0
    tool_results_stubbed = 0
    tokens_reclaimed = 0
    pruned_read_paths: list[str] = []

    for message in messages[scan_start:boundary]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role == "assistant":
            if message.get("reasoning_content"):
                before_tokens = count_messages_tokens([message])
                message.pop("reasoning_content", None)
                tokens_reclaimed += before_tokens - count_messages_tokens([message])
                reasoning_stripped += 1
            continue
        if role == "tool":
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            stub, read_path = _prune_tool_stub(message, content)
            if stub != content:
                before_tokens = count_messages_tokens([message])
                message["content"] = stub
                tokens_reclaimed += before_tokens - count_messages_tokens([message])
                tool_results_stubbed += 1
                if read_path:
                    pruned_read_paths.append(read_path)

    if boundary > start:
        context._last_pruned_index = boundary
        context._last_pruned_anchor = messages[boundary - 1] if isinstance(messages[boundary - 1], dict) else None
    else:
        context._last_pruned_index = 0
        context._last_pruned_anchor = None

    if pruned_read_paths or tool_results_stubbed:
        context.invalidate_pruned_reads(pruned_read_paths)
    if tokens_reclaimed:
        context.token_count = max(0, context.token_count - tokens_reclaimed)
    return {
        "reasoning_stripped": reasoning_stripped,
        "tool_results_stubbed": tool_results_stubbed,
        "tokens_reclaimed": max(0, tokens_reclaimed),
    }
