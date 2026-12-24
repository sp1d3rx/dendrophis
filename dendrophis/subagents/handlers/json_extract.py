"""Repairing JSON extraction for LLM output.

Scout (and any future handler) parses LLM responses that are *almost* JSON:
trailing commas, single-quoted keys, code fences, surrounding prose, or output
truncated mid-stream. This module wraps `json-repair` behind a strict
`dict | None` contract so callers never see partial repairs of non-object
values and never have to handle parse exceptions.
"""

from __future__ import annotations

import json
import logging

from json_repair import loads as repair_loads

logger = logging.getLogger(__name__)


def extract_json_dict(text: str) -> dict | None:
    """Extract a JSON object from LLM output, repairing common malformations.

    Handles valid JSON, code-fenced JSON, JSON embedded in prose, trailing
    commas, single-quoted keys and values, unquoted keys, and truncated
    output (open strings and brackets are closed).

    Returns the parsed dict, or None when the text holds no JSON object:
    empty/whitespace-only input, plain prose, or a non-object JSON value
    (list, bare string, number) all yield None, preserving the historical
    `_extract_json` contract.
    """
    stripped = text.strip()
    if not stripped:
        return None

    # Fast path: already-valid JSON object — skip repair overhead.
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Repair path: json-repair closes truncated strings/braces, drops trailing
    # commas, and normalizes quotes. It never raises for malformed input; it
    # returns '' when nothing JSON-like is present.
    try:
        repaired = repair_loads(stripped)
    except Exception as repair_error:
        logger.debug("json-repair failed on LLM output: %s", repair_error)
        return None

    return repaired if isinstance(repaired, dict) else None
