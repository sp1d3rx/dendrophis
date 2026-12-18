"""Post-turn memory usefulness verdict prompts and parsing.

After a turn ends, one cheap non-streaming completion grades each surfaced
memory as useful/noise/harmful. Verdicts are appended to the surface log as a
second record type - data collection only, no score changes yet.
"""

from __future__ import annotations

import re

_VERDICT_VALUES = ("useful", "noise", "harmful")
_VERDICT_REASON_LIMIT = 200


def _build_verdict_prompt(user_text: str, surfaced_memories: list[tuple[str, str]]) -> str:
    """Build the small judge prompt: the turn's request plus each surfaced memory.

    The judge is a fresh stateless call, so it must see both what the user asked
    for and what each memory claimed - not just bare ids.
    """
    request_preview = user_text[:300]
    memory_lines = "\n".join(
        f"- ID {memory_id}: {summary or '(no summary)'}" for memory_id, summary in surfaced_memories
    )
    return (
        "You are grading whether memories surfaced to a coding agent during the last turn "
        "were actually useful for that turn's work.\n"
        f"\nUser request this turn: {request_preview}\n"
        f"\nMemories surfaced this turn:\n{memory_lines}\n"
        "\nFor each memory choose exactly one verdict: "
        "'useful' (it helped or plausibly guided the work), "
        "'noise' (irrelevant but harmless), 'harmful' (misled or wasted effort).\n"
        "Reply with exactly one line per memory and nothing else, in this format:\n"
        "<memory ID> <useful|noise|harmful> - <one-line reason>"
    )


def _parse_memory_verdicts(raw_text: str, surfaced_memories: list[tuple[str, str]]) -> dict[str, tuple[str, str]]:
    """Map each surfaced memory id to (verdict, reason).

    Lenient by design: the model may mangle ids or add prose, so each surfaced id
    (full or 8-char prefix) is matched against response lines, and the earliest
    verdict keyword in that line wins (reason text mentioning another keyword
    does not steal the verdict). Any id with no matching line or no valid keyword
    yields 'unknown' rather than an error.
    """
    verdicts: dict[str, tuple[str, str]] = {}
    lines = [line.strip().lower() for line in (raw_text or "").splitlines() if line.strip()]
    for memory_id, _summary in surfaced_memories:
        short_id = memory_id[:8]
        matched_line = next(
            (line for line in lines if memory_id.lower() in line or short_id.lower() in line),
            None,
        )
        if matched_line is None:
            verdicts[memory_id] = ("unknown", "no line in response mentions this memory id")
            continue
        earliest: tuple[int, str] | None = None
        for candidate in _VERDICT_VALUES:
            keyword_match = re.search(rf"\b{candidate}\b", matched_line)
            if keyword_match is not None and (earliest is None or keyword_match.start() < earliest[0]):
                earliest = (keyword_match.start(), candidate)
        if earliest is None:
            verdicts[memory_id] = ("unknown", "response line has no valid verdict keyword")
            continue
        verdict_value = earliest[1]
        reason_match = re.search(rf"\b{re.escape(verdict_value)}\b\s*[-:]?\s*(.*)", matched_line)
        reason = reason_match.group(1).strip()[:_VERDICT_REASON_LIMIT] if reason_match else ""
        verdicts[memory_id] = (verdict_value, reason)
    return verdicts
