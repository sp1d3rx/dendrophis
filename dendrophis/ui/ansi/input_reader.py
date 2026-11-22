"""Readline-backed prompt reader with history, multi-line continuations, and completion."""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import Callable
from pathlib import Path

from dendrophis.ui.screens.main_autocomplete import _find_matching_files
from dendrophis.utils import ensure_secure_dir, ensure_secure_file

_AT_FILE_PATTERN = re.compile(r"@(\S+)")
_HISTORY_LIMIT = 1000

SLASH_COMMANDS: tuple[str, ...] = (
    "/help",
    "/hello",
    "/status",
    "/thoughts",
    "/model",
    "/sessions",
    "/memories",
    "/clear",
    "/fresh",
    "/compact",
    "/fork",
    "/export",
    "/save-primer",
    "/load-primer",
    "/track",
    "/untrack",
    "/set",
    "/normal",
    "/quit",
    "/exit",
)


def resolve_at_file_references(raw_text: str) -> list[Path]:
    """Return existing file paths referenced with ``@path`` syntax in ``raw_text``."""
    resolved_paths: list[Path] = []
    for match in _AT_FILE_PATTERN.finditer(raw_text):
        candidate_path = Path(match.group(1)).expanduser()
        if candidate_path.exists() and candidate_path.is_file():
            resolved_paths.append(candidate_path)
    return resolved_paths


class AnsiInputReader:
    """Interactive line reader with persistent history and ``/command`` + ``@file`` completion."""

    def __init__(
        self,
        skill_names_provider: Callable[[], list[str]] | None = None,
        input_fn: Callable[[str], str] | None = None,
        history_path: Path | None = None,
    ) -> None:
        self._skill_names_provider = skill_names_provider
        self._input_fn = input_fn or input
        self._history_path = history_path or (Path.home() / ".config" / "dendrophis" / "ansi_history")
        self._completion_matches: list[str] = []
        self._readline_module = None
        if input_fn is None:
            self._configure_readline()

    def _configure_readline(self) -> None:
        try:
            import readline as readline_mod
        except ImportError:
            return

        self._readline_module = readline_mod
        with contextlib.suppress(OSError):
            if self._history_path.exists():
                readline_mod.read_history_file(str(self._history_path))
        readline_mod.set_history_length(_HISTORY_LIMIT)
        readline_mod.set_completer_delims(" \t\n")
        readline_mod.set_completer(self._complete_token)

        doc_text = getattr(readline_mod, "__doc__", "") or ""
        if "libedit" in doc_text:
            readline_mod.parse_and_bind("bind ^I rl_complete")
        else:
            readline_mod.parse_and_bind("tab: complete")

    def save_history(self) -> None:
        """Persist readline history to disk with restricted permissions."""
        if self._readline_module is None:
            return
        with contextlib.suppress(OSError):
            ensure_secure_dir(self._history_path.parent)
            self._readline_module.write_history_file(str(self._history_path))
            ensure_secure_file(self._history_path)

    def _complete_token(self, text: str, state: int) -> str | None:
        if state == 0:
            line_buffer = self._readline_module.get_line_buffer() if self._readline_module else text
            stripped_buffer = line_buffer.lstrip()
            if text.startswith("/") or (stripped_buffer.startswith("/") and " " not in stripped_buffer):
                all_commands = list(SLASH_COMMANDS)
                if self._skill_names_provider is not None:
                    for skill_name in self._skill_names_provider():
                        slash_skill = f"/{skill_name}"
                        if slash_skill not in all_commands:
                            all_commands.append(slash_skill)
                self._completion_matches = [
                    command_item + " " for command_item in all_commands if command_item.startswith(text)
                ]
            elif text.startswith("@"):
                file_prefix = text[1:]
                matched_files = _find_matching_files(file_prefix, limit=20)
                self._completion_matches = [f"@{matched_path} " for matched_path in matched_files]
            else:
                self._completion_matches = []

        if state < len(self._completion_matches):
            return self._completion_matches[state]
        return None

    async def read_prompt(self, prompt_label: str) -> str:
        """Read a single or multi-line user prompt off the asyncio event loop.

        Supports:
        - Trailing ``\\`` on a line to continue onto the next line.
        - Starting with ``\"\"\"`` or ``'''`` to enter a multi-line block until matching delimiter.
        """
        first_line = await asyncio.to_thread(self._input_fn, prompt_label)

        stripped_first = first_line.strip()
        for fence_delimiter in ('"""', "'''"):
            if stripped_first.startswith(fence_delimiter):
                remainder = stripped_first[len(fence_delimiter) :]
                if remainder.endswith(fence_delimiter) and len(remainder) >= len(fence_delimiter):
                    return remainder[: -len(fence_delimiter)].strip()
                collected_lines = [first_line[first_line.find(fence_delimiter) + len(fence_delimiter) :]]
                while True:
                    next_line = await asyncio.to_thread(self._input_fn, "... ")
                    if next_line.rstrip().endswith(fence_delimiter):
                        closing_part = next_line.rstrip()[: -len(fence_delimiter)]
                        if closing_part:
                            collected_lines.append(closing_part)
                        break
                    collected_lines.append(next_line)
                return "\n".join(collected_lines).strip()

        collected_lines = []
        current_line = first_line
        while current_line.endswith("\\"):
            collected_lines.append(current_line[:-1])
            current_line = await asyncio.to_thread(self._input_fn, "... ")
        collected_lines.append(current_line)
        return "\n".join(collected_lines)

    async def read_line(self, prompt_label: str) -> str:
        """Read a single raw answer line (used for confirmation prompts)."""
        return await asyncio.to_thread(self._input_fn, prompt_label)
