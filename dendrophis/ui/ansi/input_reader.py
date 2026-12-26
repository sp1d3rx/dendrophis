"""Readline-backed prompt reader with history, multi-line continuations, and completion.

Completion behavior:
- ``/`` and ``@`` tokens complete (slash commands + skills, file paths).
- Matches are returned bare so repeated Tab cycles/lists all options; a
  unique completion gets a trailing space appended automatically.
- ``ghost_suffix`` / ``accept_ghost()`` expose the single best completion for
  an inline hint. NOTE: stock readline on macOS is libedit, which has no
  per-keystroke hook and never fires the display-matches hook, so a live
  grey hint needs an app-driven line editor (see ANSI REPL input path).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import functools
import re
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from dendrophis.ui.ansi.line_editor import LineEditor
from dendrophis.ui.common import find_matching_files
from dendrophis.utils import ensure_secure_dir, ensure_secure_file

_AT_FILE_PATTERN = re.compile(r"@(\S+)")
_HISTORY_LIMIT = 1000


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
        commands_provider: Callable[[], list[str]] | None = None,
        skill_names_provider: Callable[[], list[str]] | None = None,
        exclude_patterns_provider: Callable[[], list[str]] | None = None,
        input_fn: Callable[[str], str] | None = None,
        history_path: Path | None = None,
    ) -> None:
        self._commands_provider = commands_provider
        self._skill_names_provider = skill_names_provider
        self._exclude_patterns_provider = exclude_patterns_provider
        self._input_fn = input_fn or input
        self._history_path = history_path or (Path.home() / ".config" / "dendrophis" / "ansi_history")
        self._completion_matches: list[str] = []
        self._readline_module = None
        self._ghost_suffix = ""
        self._line_editor: LineEditor | None = None
        self._read_lock = threading.Lock()
        self._active_read_future: concurrent.futures.Future[str] | None = None
        if input_fn is None and not self._use_line_editor():
            self._configure_readline()

    def _use_line_editor(self) -> bool:
        """True when the cbreak line editor should own input (TTY stdin)."""
        return bool(getattr(sys.stdin, "isatty", lambda: False)())

    def _ensure_line_editor(self) -> LineEditor | None:
        if self._line_editor is None:
            self._line_editor = LineEditor(
                commands_provider=self._commands_provider,
                skill_names_provider=self._skill_names_provider,
                exclude_patterns_provider=self._exclude_patterns_provider,
                history_path=self._history_path,
                output_stream=sys.stdout,
            )
        return self._line_editor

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
        readline_mod.set_pre_input_hook(self._reset_completion_state)

        doc_text = getattr(readline_mod, "__doc__", "") or ""
        if "libedit" in doc_text:
            readline_mod.parse_and_bind("bind ^I rl_complete")
        else:
            readline_mod.parse_and_bind("tab: complete")

    def _reset_completion_state(self) -> None:
        """Called by readline before each new input line."""
        self._completion_matches = []
        self._ghost_suffix = ""

    def abort(self) -> None:
        """Abort an in-flight line read (restores terminal state on TTYs).

        Used by the double-Ctrl+C exit path so the app can leave a blocked
        prompt without waiting for Enter.
        """
        if self._active_read_future is not None and not self._active_read_future.done():
            self._active_read_future.cancel()
        if self._line_editor is not None:
            self._line_editor.abort()

    def _spawn_line_read(self, prompt_label: str) -> concurrent.futures.Future[str]:
        """Run the blocking line read on a daemon thread.

        Daemon (not asyncio.to_thread) so an abandoned read — cancelled when
        the user double-Ctrl+C's out — can never block interpreter shutdown.
        The worker thread stays parked on stdin until it wakes; its late result
        is discarded because the future is already cancelled.
        """
        previous_future = self._active_read_future
        if previous_future is not None and not previous_future.done():
            previous_future.cancel()

        future: concurrent.futures.Future[str] = concurrent.futures.Future()
        self._active_read_future = future

        def _worker() -> None:
            try:
                with self._read_lock:
                    if future.cancelled():
                        return
                    line = self._read_one_line(prompt_label)
            except BaseException as read_error:
                if not future.cancelled():
                    future.set_exception(read_error)
                return
            finally:
                if self._active_read_future is future:
                    self._active_read_future = None
            if not future.cancelled():
                future.set_result(line)

        threading.Thread(target=_worker, daemon=True, name="ansi-line-read").start()
        return future

    async def _read_line_async(self, prompt_label: str) -> str:
        return await asyncio.wrap_future(self._spawn_line_read(prompt_label))

    def save_history(self) -> None:
        """Persist history to disk with restricted permissions."""
        if self._line_editor is not None:
            self._line_editor.save_history()
            return
        if self._readline_module is None:
            return
        with contextlib.suppress(OSError):
            ensure_secure_dir(self._history_path.parent)
            self._readline_module.write_history_file(str(self._history_path))
            ensure_secure_file(self._history_path)

    def _all_completions(self) -> list[str]:
        all_commands = list(self._commands_provider()) if self._commands_provider is not None else []
        if self._skill_names_provider is not None:
            for skill_name in self._skill_names_provider():
                slash_skill = f"/{skill_name}"
                if slash_skill not in all_commands:
                    all_commands.append(slash_skill)
        return all_commands

    def _complete_token(self, text: str, state: int) -> str | None:
        if state == 0:
            line_buffer = self._readline_module.get_line_buffer() if self._readline_module else text
            stripped_buffer = line_buffer.lstrip()
            if text.startswith("/") or (stripped_buffer.startswith("/") and " " not in stripped_buffer):
                self._completion_matches = [
                    command_item for command_item in self._all_completions() if command_item.startswith(text)
                ]
            elif text.startswith("@"):
                file_prefix = text[1:]
                exclude_patterns = self._exclude_patterns_provider() if self._exclude_patterns_provider else []
                matched_files = find_matching_files(file_prefix, limit=20, exclude_patterns=exclude_patterns)
                self._completion_matches = [f"@{matched_path}" for matched_path in matched_files]
            else:
                self._completion_matches = []

            self._ghost_suffix = ""
            if len(self._completion_matches) == 1:
                unique_match = self._completion_matches[0]
                if unique_match.startswith(text) and len(unique_match) > len(text):
                    self._ghost_suffix = unique_match[len(text) :]

        if state < len(self._completion_matches):
            match = self._completion_matches[state]
            # Unique completions get a trailing space so the line is ready for Enter.
            if state == 0 and len(self._completion_matches) == 1 and not match.endswith(" "):
                return match + " "
            return match
        return None

    @property
    def ghost_suffix(self) -> str:
        """Suffix of the unique inline completion hint (empty when none)."""
        return self._ghost_suffix

    def accept_ghost(self) -> str | None:
        """Insert the ghost suffix into the readline line buffer.

        Returns the accepted suffix, or None when no hint is active.
        """
        if self._readline_module is None or not self._ghost_suffix:
            return None
        accepted_suffix = self._ghost_suffix
        self._readline_module.insert_text(accepted_suffix)
        self._readline_module.redisplay()
        self._ghost_suffix = ""
        return accepted_suffix

    def _record_prompt_history(self, prompt_text: str) -> None:
        cleaned_prompt = prompt_text.strip()
        if cleaned_prompt and self._line_editor is not None:
            self._line_editor.add_history(cleaned_prompt)

    async def read_prompt(self, prompt_label: str) -> str:
        """Read a single or multi-line user prompt off the asyncio event loop.

        Supports:
        - Trailing ``\\`` on a line to continue onto the next line.
        - Starting with ``\"\"\"`` or ``'''`` to enter a multi-line block until matching delimiter.
        """
        first_line = await self._read_line_async(prompt_label)

        stripped_first = first_line.strip()
        for fence_delimiter in ('"""', "'''"):
            if stripped_first.startswith(fence_delimiter):
                remainder = stripped_first[len(fence_delimiter) :]
                if remainder.endswith(fence_delimiter) and len(remainder) >= len(fence_delimiter):
                    completed_prompt = remainder[: -len(fence_delimiter)].strip()
                    self._record_prompt_history(completed_prompt)
                    return completed_prompt
                collected_lines = [first_line[first_line.find(fence_delimiter) + len(fence_delimiter) :]]
                while True:
                    try:
                        next_line = await self._read_line_async("... ")
                    except (KeyboardInterrupt, EOFError):
                        return ""
                    if next_line.rstrip().endswith(fence_delimiter):
                        closing_part = next_line.rstrip()[: -len(fence_delimiter)]
                        if closing_part:
                            collected_lines.append(closing_part)
                        break
                    collected_lines.append(next_line)
                completed_prompt = "\n".join(collected_lines).strip()
                self._record_prompt_history(completed_prompt)
                return completed_prompt

        collected_lines = []
        current_line = first_line
        while current_line.endswith("\\"):
            collected_lines.append(current_line[:-1])
            try:
                current_line = await self._read_line_async("... ")
            except (KeyboardInterrupt, EOFError):
                return ""
        collected_lines.append(current_line)
        completed_prompt = "\n".join(collected_lines)
        self._record_prompt_history(completed_prompt)
        return completed_prompt

    def _read_one_line(self, prompt_label: str) -> str:
        """Read one line: cbreak line editor on TTYs, else the injected/plain input."""
        if self._input_fn is not input:
            return self._input_fn(prompt_label)
        if self._use_line_editor():
            editor = self._ensure_line_editor()
            return editor.read_line(prompt_label)
        return self._input_fn(prompt_label)

    def supports_choice_menu(self) -> bool:
        """Return True when interactive arrow-key choice menus are supported."""
        return self._input_fn is input and self._use_line_editor()

    async def read_choice(
        self,
        prompt_label: str,
        choices: list[str],
        cancel_label: str | None = None,
    ) -> str | None:
        """Arrow-key choice menu on TTYs; returns None when unavailable/cancelled.

        Returns None for non-TTY stdin or Escape/Cancel so the caller can fall
        back to a plain numeric prompt.
        """
        if self._input_fn is not input or not self._use_line_editor():
            return None
        editor = self._ensure_line_editor()
        return await asyncio.get_running_loop().run_in_executor(
            None, functools.partial(editor.read_choice, prompt_label, choices, cancel_label)
        )

    async def read_line(self, prompt_label: str) -> str:
        """Read a single raw answer line (used for confirmation prompts)."""
        return await self._read_line_async(prompt_label)
