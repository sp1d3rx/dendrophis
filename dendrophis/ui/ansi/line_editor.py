"""Cbreak-mode line editor for the ANSI REPL (readline/libedit replacement).

Owns the raw input path so completion can be rich:
- Grey inline ghost hint of the unique completion while typing.
- Right arrow / End accepts the ghost hint.
- Tab completes the common prefix; a second Tab with no further typing lists
  all options in grey.
- Up/Down history navigation, Ctrl+A/E/K/U/W, left/right, Home/End,
  Backspace/Delete, Ctrl+L clears the line.
- ISIG stays on, so Ctrl+C still raises SIGINT and Ctrl+D still EOFs.

Falls back to stdlib input when stdin is not a TTY.
"""

from __future__ import annotations

import contextlib
import enum
import os
import re
import select
import sys
import termios
import threading
import tty
from collections.abc import Callable
from pathlib import Path

from dendrophis.ui.common import find_matching_files

_HISTORY_LIMIT = 1000
_GHOST_MIN_LENGTH = 2
_TOKEN_RE = re.compile(r"([@/]\S*)$")

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x01|\x02")
_CLEAR_LINE = "\r\x1b[2K"
_DIM = "\x1b[2m"
_RESET = "\x1b[0m"
_BOLD_TEXT = "\x1b[1m"


def _strip_ansi_markers(text: str) -> str:
    """Strip readline-style non-printing markers AND real CSI escape sequences
    (colors etc.) so ``len()`` yields the display column width of a prompt."""
    return _ANSI_ESCAPE_RE.sub("", text)


_MAX_CSI_LENGTH = 16


class _EscapeParserState(enum.Enum):
    """Explicit state machine for incremental ANSI escape-sequence decoding."""

    NORMAL = "normal"
    ESC_SEEN = "esc_seen"
    CSI = "csi"
    SS3 = "ss3"


class _EscapeSequenceParser:
    """Decode single bytes into keys or complete escape sequences without trapping.

    Terminals can deliver bytes of an arrow key across separate reads, so ESC
    waits for the next byte. Unlike the previous ad-hoc list parser, any
    unrecognized byte after ESC, any second ESC, Enter after ESC, or a
    malformed/overlong CSI immediately resets back to ``NORMAL``.
    """

    def __init__(self) -> None:
        self._state = _EscapeParserState.NORMAL
        self._buffer: list[str] = []

    @property
    def state(self) -> _EscapeParserState:
        return self._state

    def _reset(self) -> None:
        self._state = _EscapeParserState.NORMAL
        self._buffer.clear()

    def feed(self, char: str) -> tuple[str, str] | None:
        """Feed one decoded character; returns ``(kind, payload)`` or ``None`` if pending."""
        if self._state == _EscapeParserState.NORMAL:
            if char == "\x1b":
                self._state = _EscapeParserState.ESC_SEEN
                self._buffer = [char]
                return None
            return ("key", char)

        if self._state == _EscapeParserState.ESC_SEEN:
            if char == "[":
                self._state = _EscapeParserState.CSI
                self._buffer.append(char)
                return None
            if char == "O":
                self._state = _EscapeParserState.SS3
                self._buffer.append(char)
                return None
            self._reset()
            if char in ("\r", "\n", "\x1b"):
                return ("lone_esc", "\x1b")
            return ("ignored_esc", "\x1b" + char)

        if self._state == _EscapeParserState.SS3:
            sequence = "".join(self._buffer) + char
            self._reset()
            return ("sequence", sequence)

        # CSI state: parameter/intermediate bytes are 0x20..0x3F; final byte is 0x40..0x7E (excluding '[').
        char_code = ord(char)
        if 0x20 <= char_code <= 0x3F and len(self._buffer) < _MAX_CSI_LENGTH:
            self._buffer.append(char)
            return None
        if 0x40 <= char_code <= 0x7E and char != "[":
            sequence = "".join(self._buffer) + char
            self._reset()
            return ("sequence", sequence)
        partial_sequence = "".join(self._buffer)
        self._reset()
        if char in ("\r", "\n", "\x03", "\x04"):
            return ("key", char)
        return ("ignored_esc", partial_sequence + char)


class LineEditor:
    """Interactive line editor with completion hints and history."""

    def __init__(
        self,
        commands_provider: Callable[[], list[str]] | None = None,
        skill_names_provider: Callable[[], list[str]] | None = None,
        exclude_patterns_provider: Callable[[], list[str]] | None = None,
        history_path: Path | None = None,
        output_stream=None,
    ) -> None:
        self._commands_provider = commands_provider
        self._skill_names_provider = skill_names_provider
        self._exclude_patterns_provider = exclude_patterns_provider
        self._history_path = history_path or (Path.home() / ".config" / "dendrophis" / "ansi_history")
        self._output_stream = output_stream

        self._buffer: list[str] = []
        self._cursor = 0
        self._eof_seen = False
        self._prompt = ""
        self._history: list[str] = []
        self._history_index = 0  # len(history) == fresh line
        self._history_draft = ""
        self._matches: list[str] = []
        self._match_root = ""
        self._tab_count = 0
        self._last_tab_root = ""
        self._list_active = False
        self._termios_lock = threading.Lock()
        self._active_fd: int | None = None
        self._saved_termios = None
        self._load_history()

    # ── history persistence ─────────────────────────────────────────────────

    def _load_history(self) -> None:
        try:
            if self._history_path.exists():
                self._history = self._history_path.read_text(encoding="utf-8").splitlines()[-_HISTORY_LIMIT:]
        except OSError:
            self._history = []
        self._history_index = len(self._history)

    def save_history(self) -> None:
        if not self._history:
            return
        try:
            from dendrophis.utils import ensure_secure_dir, ensure_secure_file

            ensure_secure_dir(self._history_path.parent)
            self._history_path.write_text("\n".join(self._history[-_HISTORY_LIMIT:]) + "\n", encoding="utf-8")
            ensure_secure_file(self._history_path)
        except OSError:
            pass

    def add_history(self, line: str) -> None:
        if line and (not self._history or self._history[-1] != line):
            self._history.append(line)
            self._history = self._history[-_HISTORY_LIMIT:]
        self._history_index = len(self._history)
        self._history_draft = ""

    # ── completion ──────────────────────────────────────────────────────────

    def _all_completions(self) -> list[str]:
        all_commands = list(self._commands_provider()) if self._commands_provider is not None else []
        if self._skill_names_provider is not None:
            for skill_name in self._skill_names_provider():
                slash_skill = f"/{skill_name}"
                if slash_skill not in all_commands:
                    all_commands.append(slash_skill)
        return all_commands

    def _current_token(self) -> str:
        """The completion token under the cursor (readline word semantics)."""
        text = "".join(self._buffer[: self._cursor])
        match = _TOKEN_RE.search(text)
        return match.group(1) if match else ""

    def _refresh_matches(self) -> None:
        token = self._current_token()
        if token.startswith("/"):
            self._matches = [item for item in self._all_completions() if item.startswith(token)]
        elif token.startswith("@"):
            file_prefix = token[1:]
            exclude_patterns = self._exclude_patterns_provider() if self._exclude_patterns_provider else []
            matched_files = find_matching_files(file_prefix, limit=20, exclude_patterns=exclude_patterns)
            self._matches = [f"@{matched_path}" for matched_path in matched_files]
        else:
            self._matches = []
        self._match_root = token

    def _ghost_suffix(self) -> str:
        """Suffix of the unique completion hint (empty unless unambiguous)."""
        if not self._matches or len(self._matches) != 1:
            return ""
        completion = self._matches[0]
        token = self._match_root
        if not completion.startswith(token) or len(completion) <= len(token):
            return ""
        if len(completion) - len(token) < _GHOST_MIN_LENGTH:
            return ""
        return completion[len(token) :]

    # ── rendering ───────────────────────────────────────────────────────────

    def _write(self, text: str) -> None:
        stream = self._output_stream
        if stream is None:
            return
        stream.write(text)
        stream.flush()

    def _display_prompt(self) -> str:
        """Prompt for in-place repaints: leading newlines are emitted once by
        ``read_line`` and must never be re-emitted (a \\n per keystroke would
        scroll the whole screen up one line)."""
        return self._prompt.lstrip("\r\n")

    def _cursor_column_sequence(self) -> str:
        # After \r, CSI n C lands at 0-based column n: prompt display width + cursor.
        return f"\r\x1b[{len(_strip_ansi_markers(self._display_prompt())) + self._cursor}C"

    def _redraw(self) -> None:
        """Full repaint: prompt + buffer, with grey ghost hint and list line."""
        text = "".join(self._buffer)
        ghost = self._ghost_suffix()
        cursor_seq = self._cursor_column_sequence()
        output_parts = [f"{_CLEAR_LINE}{self._display_prompt()}{text}"]
        if ghost:
            output_parts.append(f"{_DIM}{ghost}{_RESET}")
        output_parts.append(cursor_seq)
        if self._list_active and self._matches:
            listed = "  ".join(self._matches)
            # Write the listing on the line below, clear everything from the
            # cursor onward (rest of the listing line + below), then move back
            # up onto the input line. Do NOT "\r" first: that would clear the
            # listing from col 0 and erase it.
            output_parts.append(f"\n{_DIM}{listed}{_RESET}\x1b[J\r\x1b[1A")
            output_parts.append(cursor_seq)
        self._write("".join(output_parts))

    def _erase_list_line(self) -> None:
        if self._list_active:
            self._write("\r\x1b[B\x1b[2K\x1b[1A\r")  # move below, clear, move back up
            self._list_active = False

    # ── editing operations ──────────────────────────────────────────────────

    def _insert(self, char: str) -> None:
        self._erase_list_line()
        self._buffer.insert(self._cursor, char)
        self._cursor += 1
        self._tab_count = 0
        self._refresh_matches()
        self._redraw()

    def _backspace(self) -> None:
        if self._cursor == 0:
            return
        self._erase_list_line()
        del self._buffer[self._cursor - 1]
        self._cursor -= 1
        self._tab_count = 0
        self._refresh_matches()
        self._redraw()

    def _delete(self) -> None:
        if self._cursor >= len(self._buffer):
            return
        self._erase_list_line()
        del self._buffer[self._cursor]
        self._tab_count = 0
        self._refresh_matches()
        self._redraw()

    def _move(self, delta: int) -> None:
        new_cursor = max(0, min(len(self._buffer), self._cursor + delta))
        if new_cursor != self._cursor:
            self._cursor = new_cursor
            self._tab_count = 0
            self._refresh_matches()
            self._redraw()

    def _kill_to_end(self) -> None:
        del self._buffer[self._cursor :]
        self._erase_list_line()
        self._tab_count = 0
        self._refresh_matches()
        self._redraw()

    def _kill_line(self) -> None:
        self._buffer.clear()
        self._cursor = 0
        self._erase_list_line()
        self._tab_count = 0
        self._refresh_matches()
        self._redraw()

    def _kill_word(self) -> None:
        end_cursor = self._cursor
        while self._cursor > 0 and self._buffer[self._cursor - 1] == " ":
            self._cursor -= 1
        while self._cursor > 0 and self._buffer[self._cursor - 1] not in " ":
            self._cursor -= 1
        del self._buffer[self._cursor : end_cursor]
        self._erase_list_line()
        self._tab_count = 0
        self._refresh_matches()
        self._redraw()

    def _history_move(self, delta: int) -> None:
        if not self._history:
            return
        new_index = max(0, min(len(self._history), self._history_index + delta))
        if new_index == self._history_index:
            return
        if new_index == len(self._history):
            line = self._history_draft
        else:
            if self._history_index == len(self._history):
                self._history_draft = "".join(self._buffer)
            line = self._history[new_index]
        self._history_index = new_index
        self._buffer = list(line)
        self._cursor = len(self._buffer)
        self._tab_count = 0
        self._erase_list_line()
        self._refresh_matches()
        self._redraw()

    # ── completion actions ──────────────────────────────────────────────────

    def _complete(self) -> None:
        """Tab: complete common prefix; second Tab lists all matches in grey."""
        self._refresh_matches()
        if not self._matches:
            self._write("\x07")  # bell
            return
        token = self._match_root
        if self._tab_count == 0 or self._last_tab_root != token:
            self._last_tab_root = token
            self._tab_count = 1
            common = self._matches[0]
            for match in self._matches[1:]:
                while not match.startswith(common):
                    common = common[:-1]
            if len(common) > len(token):
                insertion = list(common[len(token) :])
                self._buffer[self._cursor : self._cursor] = insertion
                self._cursor += len(insertion)
                self._erase_list_line()
                self._refresh_matches()
                self._redraw()
            else:
                self._list_matches()
            return
        # Second Tab with same root: list all options.
        self._tab_count += 1
        self._list_matches()

    def _list_matches(self) -> None:
        self._erase_list_line()
        self._list_active = True
        self._redraw()

    def _accept_ghost(self) -> bool:
        """Right arrow / End: insert the ghost suffix. Returns True if accepted."""
        ghost = self._ghost_suffix()
        if not ghost:
            return False
        self._erase_list_line()
        insertion = list(ghost)
        self._buffer[self._cursor : self._cursor] = insertion
        self._cursor += len(insertion)
        self._tab_count = 0
        self._refresh_matches()
        self._redraw()
        return True

    # ── key decoding ────────────────────────────────────────────────────────

    def _handle_key(self, char: str, sequence: str | None) -> bool:
        """Handle one decoded key. Returns False when the line is finished."""
        if char == "\r" or char == "\n":
            self._write("\n")
            return False
        if char == "\x04":  # Ctrl+D
            if not self._buffer:
                self._eof_seen = True
                self._write("\n")
                return False
            self._delete()
            return True
        if char == "\x7f" or char == "\b":  # Backspace
            self._backspace()
            return True
        if char == "\t":
            self._complete()
            return True
        if char == "\x01":  # Ctrl+A
            self._move(-len(self._buffer))
            return True
        if char == "\x05":  # Ctrl+E
            self._move(len(self._buffer))
            return True
        if char == "\x0b":  # Ctrl+K
            self._kill_to_end()
            return True
        if char == "\x15":  # Ctrl+U
            self._kill_line()
            return True
        if char == "\x17":  # Ctrl+W
            self._kill_word()
            return True
        if char == "\x0c":  # Ctrl+L
            self._write(_CLEAR_LINE)
            self._redraw()
            return True
        if sequence is not None:  # Escape sequence (with or without leading ESC)
            if not sequence.startswith("\x1b"):
                sequence = "\x1b" + sequence
            if sequence in ("\x1b[D", "\x1bOD"):  # Left
                self._move(-1)
            elif sequence in ("\x1b[C", "\x1bOC"):  # Right: accept ghost or move
                if not self._accept_ghost():
                    self._move(1)
            elif sequence == "\x1b[F":  # End: accept ghost or move to end
                if not self._accept_ghost():
                    self._move(len(self._buffer))
            elif sequence in ("\x1b[H", "\x1b[1~"):  # Home
                self._move(-len(self._buffer))
            elif sequence in ("\x1b[A", "\x1bOA"):  # Up
                self._history_move(-1)
            elif sequence in ("\x1b[B", "\x1bOB"):  # Down
                self._history_move(1)
            elif sequence == "\x1b[3~":  # Delete
                self._delete()
            # Unknown sequences are ignored.
            return True
        if char.isprintable() or char >= "\x80":
            self._insert(char)
            return True
        # Other control chars: ignore.
        return True

    # ── main loop ───────────────────────────────────────────────────────────

    def abort(self) -> None:
        """Restore the terminal when an in-flight read is abandoned (e.g. the
        double-Ctrl+C exit path cancels the read). The blocked worker thread
        will re-apply the same attributes idempotently if it ever wakes."""
        with self._termios_lock:
            active_fd = self._active_fd
            saved_termios = self._saved_termios
            self._active_fd = None
            self._saved_termios = None
        if active_fd is None or saved_termios is None:
            return
        with contextlib.suppress(termios.error):
            termios.tcsetattr(active_fd, termios.TCSADRAIN, saved_termios)

    @staticmethod
    def _wait_for_input(stdin, fd: int, timeout: float) -> bool:
        """Return True when stdin has a byte available within *timeout* seconds.

        Uses select() on the underlying file descriptor (falling back to a
        plain read when that is not possible, e.g. non-fd stdin in tests).
        """
        try:
            ready, _, _ = select.select([fd], [], [], timeout)
            return bool(ready)
        except (OSError, ValueError):
            # Fallback: block on a real read (no lone-ESC discrimination).
            return True

    @staticmethod
    def _read_key_byte(fd: int, stdin) -> str | None:
        """Read one keypress byte straight from the terminal device.

        Reading via the buffered ``sys.stdin`` TextIOWrapper is unsafe while
        ``select()`` gates the loop: a single ``read(1)`` can pull the whole
        available chunk (an entire arrow sequence, even the next keypress)
        into userspace, where select() on the fd can no longer see it. The
        menu would then act on keys one press late. ``os.read`` keeps the
        kernel the single source of truth; fall back to the file object only
        when the fd is unusable (e.g. test doubles).
        """
        try:
            raw = os.read(fd, 1)
        except OSError:
            return stdin.read(1)
        if not raw:
            return None
        first_byte = raw[0]
        if first_byte < 0x80:
            return raw.decode("ascii")
        if (first_byte & 0xE0) == 0xC0:
            expected_len = 2
        elif (first_byte & 0xF0) == 0xE0:
            expected_len = 3
        elif (first_byte & 0xF8) == 0xF0:
            expected_len = 4
        else:
            return raw.decode("utf-8", errors="replace")
        utf8_bytes = bytearray(raw)
        while len(utf8_bytes) < expected_len:
            try:
                continuation = os.read(fd, 1)
            except OSError:
                break
            if not continuation:
                break
            utf8_bytes.extend(continuation)
        return utf8_bytes.decode("utf-8", errors="replace")

    def read_choice(
        self,
        prompt: str,
        choices: list[str],
        cancel_label: str | None = None,
    ) -> str | None:
        """Interactive single-choice menu in cbreak mode.

        Up/Down (or j/k) move the highlight; Enter selects; a digit key jumps
        straight to that choice; Escape, 'q', or Ctrl+C cancels (returns
        None). Escape handling is unambiguous in both directions: once ESC is
        seen, following bytes are buffered until an escape sequence completes
        (arrows move; anything else is ignored), so arrow presses split
        across reads are never mistaken for a lone ESC. 'q' and Ctrl+C always
        cancel.
        The menu renders once, then repaints in place as the highlight moves.
        Returns None when cancelled or stdin is not a TTY (caller should fall
        back to a plain prompt).
        """
        stdin = sys.stdin
        if not stdin.isatty():
            return None

        entries = list(choices)
        if cancel_label is not None:
            entries.append(cancel_label)
        total = len(entries)
        highlighted = 0
        rendered_once = False

        def _menu_lines() -> list[str]:
            option_lines = []
            for entry_index, entry_text in enumerate(entries):
                if entry_index == highlighted:
                    option_lines.append(f"  {_DIM}\u276f{_RESET} {_BOLD_TEXT}{entry_text}{_RESET}")
                else:
                    option_lines.append(f"    {entry_text}")
            return [
                prompt.rstrip(),
                *option_lines,
                f"  {_DIM}(\u2191/\u2193 move \u00b7 Enter select \u00b7 Esc cancel){_RESET}",
            ]

        def _render() -> None:
            nonlocal rendered_once
            menu_lines = _menu_lines()
            if not rendered_once:
                parts = [_CLEAR_LINE, menu_lines[0], *(f"\n{line}" for line in menu_lines[1:-1])]
                parts.append(f"\n{menu_lines[-1]}\x1b[J")
                self._write("".join(parts))
                rendered_once = True
                return
            # Repaint in place: move up to the prompt line, then overwrite
            # each row (clearing stale tail text) so only the highlight moves.
            parts = [f"\x1b[{len(menu_lines) - 1}A"]
            for line in menu_lines[:-1]:
                parts.append(f"{_CLEAR_LINE}{line}\n")
            parts.append(f"{_CLEAR_LINE}{menu_lines[-1]}\x1b[J")
            self._write("".join(parts))

        fd = stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        with self._termios_lock:
            self._active_fd = fd
            self._saved_termios = old_attrs
        try:
            tty.setcbreak(fd)
            _render()
            parser = _EscapeSequenceParser()
            while True:
                if not self._wait_for_input(stdin, fd, timeout=0.3):
                    continue
                char = self._read_key_byte(fd, stdin)
                if not char:
                    self._write("\n")
                    return None
                parsed = parser.feed(char)
                if parsed is None:
                    continue
                event_kind, payload = parsed
                if event_kind == "lone_esc":
                    self._write("\n")
                    return None
                if event_kind == "ignored_esc":
                    continue
                if event_kind == "sequence":
                    if payload in ("\x1b[A", "\x1bOA", "\x1b[Z"):
                        highlighted = (highlighted - 1) % total
                        _render()
                    elif payload in ("\x1b[B", "\x1bOB"):
                        highlighted = (highlighted + 1) % total
                        _render()
                    continue
                if payload in ("\r", "\n"):
                    self._write("\n")
                    if highlighted == total - 1 and cancel_label is not None:
                        return None
                    return entries[highlighted]
                if payload in ("\x03", "\x04", "q", "Q"):
                    self._write("\n")
                    return None
                if payload.isdigit():
                    choice_number = int(payload)
                    if 1 <= choice_number <= total:
                        highlighted = choice_number - 1
                        _render()
                elif payload in ("j", "J"):
                    highlighted = (highlighted + 1) % total
                    _render()
                elif payload in ("k", "K"):
                    highlighted = (highlighted - 1) % total
                    _render()
                # Any other printable char: ignore.
        finally:
            with contextlib.suppress(termios.error):
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            with self._termios_lock:
                if self._active_fd == fd:
                    self._active_fd = None
                    self._saved_termios = None

    def read_line(self, prompt: str) -> str:
        """Read one line in cbreak mode. Returns the finished line (no newline)."""
        self._prompt = prompt
        self._buffer = []
        self._cursor = 0
        self._eof_seen = False
        self._tab_count = 0
        self._last_tab_root = ""
        self._list_active = False
        self._matches = []
        self._match_root = ""

        stdin = sys.stdin
        if not stdin.isatty():
            return input(prompt)

        fd = stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        with self._termios_lock:
            self._active_fd = fd
            self._saved_termios = old_attrs
        try:
            tty.setcbreak(fd)
            self._write(self._prompt)
            parser = _EscapeSequenceParser()
            while True:
                char = self._read_key_byte(fd, stdin)
                if not char:
                    self._write("\n")
                    if not self._buffer:
                        raise EOFError
                    return "".join(self._buffer)
                parsed = parser.feed(char)
                if parsed is None:
                    continue
                event_kind, payload = parsed
                if event_kind in ("lone_esc", "ignored_esc"):
                    continue
                if event_kind == "sequence":
                    if not self._handle_key(payload[-1], payload[1:]):
                        if self._eof_seen:
                            raise EOFError
                        return "".join(self._buffer)
                    continue
                if not self._handle_key(payload, None):
                    if self._eof_seen:
                        raise EOFError
                    return "".join(self._buffer)
        finally:
            with contextlib.suppress(termios.error):
                termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            with self._termios_lock:
                if self._active_fd == fd:
                    self._active_fd = None
                    self._saved_termios = None
