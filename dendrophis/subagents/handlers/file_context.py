"""Shared helper for embedding referenced text files into read-only subagent prompts."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

_BINARY_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".xz",
    ".tar",
    ".woff",
    ".woff2",
    ".ttf",
    ".otf",
    ".mp3",
    ".mp4",
    ".wav",
    ".sqlite",
    ".db",
}


def _is_dev_path(path_obj: Path) -> bool:
    parts = path_obj.resolve().parts
    return any(part == "dev" and index > 0 and parts[index - 1] == "/" for index, part in enumerate(parts))


async def read_referenced_files(
    candidates: list[Any],
    *,
    max_chars_per_file: int = 8000,
    max_total_chars: int = 32000,
) -> str:
    """Read unique existing text files and format them as delimited prompt sections."""
    seen_paths: set[str] = set()
    sections: list[str] = []
    remaining_budget = max_total_chars

    for raw_entry in candidates:
        if not isinstance(raw_entry, str):
            continue
        cleaned_path = raw_entry.strip()
        if not cleaned_path or cleaned_path in seen_paths:
            continue
        seen_paths.add(cleaned_path)

        resolved_path = Path(cleaned_path)
        if _is_dev_path(resolved_path):
            sections.append(f"--- File: {cleaned_path} [Access to /dev blocked] ---")
            continue
        if not resolved_path.exists() or not resolved_path.is_file():
            continue
        if resolved_path.suffix.lower() in _BINARY_SUFFIXES:
            sections.append(f"--- File: {cleaned_path} [Binary file omitted] ---")
            continue
        if remaining_budget <= 0:
            sections.append(f"--- File: {cleaned_path} [Omitted: total file budget reached] ---")
            continue

        try:
            file_text = await asyncio.to_thread(resolved_path.read_text, encoding="utf-8", errors="replace")
        except Exception as read_error:
            sections.append(f"--- File: {cleaned_path} [Error reading: {read_error}] ---")
            continue

        allowed_chars = min(max_chars_per_file, remaining_budget)
        preview = file_text[:allowed_chars]
        if len(file_text) > allowed_chars:
            preview += f"\n... (+{len(file_text) - allowed_chars} more characters)"
        remaining_budget -= min(len(file_text), allowed_chars)
        sections.append(f"--- File: {cleaned_path} ---\n{preview}\n--- End {cleaned_path} ---")

    return "\n\n".join(sections)
