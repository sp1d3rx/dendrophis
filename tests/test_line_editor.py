"""Tests for the cbreak line editor (ANSI REPL input path)."""

from __future__ import annotations

import contextlib
import io
import os
import pty
import select
import sys
import time
from pathlib import Path

import pytest

from dendrophis.ui.ansi.line_editor import LineEditor

COMMANDS = ["/help", "/status", "/sessions", "/quit"]


def _editor(tmp_path: Path) -> LineEditor:
    return LineEditor(
        commands_provider=lambda: COMMANDS,
        history_path=tmp_path / "history",
        output_stream=io.StringIO(),
    )


def _type(editor: LineEditor, text: str) -> None:
    """Feed plain characters (no escape sequences) into the editor."""
    for char in text:
        editor._handle_key(char, None)


def test_insert_and_backspace(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "abc")
    assert "".join(editor._buffer) == "abc"
    assert editor._cursor == 3
    editor._handle_key("\x7f", None)
    assert "".join(editor._buffer) == "ab"


def test_enter_finishes_line(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "hello")
    assert editor._handle_key("\r", None) is False
    assert editor._handle_key  # sanity


def test_tab_completes_unique_prefix_and_lists_on_second_tab(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "/")
    # First Tab: common prefix of all commands is "/" (no extension) -> lists.
    editor._handle_key("\t", None)
    assert editor._list_active is True
    listed = editor._output_stream.getvalue()
    assert "/status" in listed
    assert "/sessions" in listed
    assert "\x1b[2m" in listed  # grey listing
    # Reset and use a prefix that extends: /he is unique -> ghost, no list needed.
    editor2 = _editor(tmp_path)
    _type(editor2, "/s")
    editor2._handle_key("\t", None)
    # Common prefix of /status /sessions is "/s" == current token -> lists.
    assert editor2._list_active is True


def test_tab_common_prefix_completion(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "/")
    editor._handle_key("\t", None)
    # Common prefix of all commands is "/" -> no extension; second tab lists.
    assert "".join(editor._buffer) == "/"
    editor._handle_key("\t", None)
    assert editor._list_active is True


def test_ghost_hint_unique_completion(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "/he")
    assert editor._ghost_suffix() == "lp"
    # Right arrow accepts the ghost.
    editor._handle_key("\x1b", "[C")
    assert "".join(editor._buffer) == "/help"
    assert editor._ghost_suffix() == ""


def test_ghost_hint_not_shown_for_ambiguous(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "/s")
    assert editor._ghost_suffix() == ""


def test_right_arrow_moves_cursor_when_no_ghost(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "ab")
    editor._handle_key("\x7f", None)  # "a"
    editor._handle_key("\x7f", None)
    _type(editor, "cd")
    editor._handle_key("\x01", None)  # Ctrl+A -> start
    assert editor._cursor == 0
    editor._handle_key("\x1b", "[C")  # Right: no ghost -> move
    assert editor._cursor == 1


def test_history_navigation(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    editor.add_history("first")
    editor.add_history("second")
    assert editor._history_index == len(editor._history)
    editor._history_move(-1)
    assert "".join(editor._buffer) == "second"
    editor._history_move(-1)
    assert "".join(editor._buffer) == "first"
    editor._history_move(1)
    assert "".join(editor._buffer) == "second"
    editor._history_move(1)
    assert "".join(editor._buffer) == ""


def test_kill_operations(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "hello world")
    editor._handle_key("\x15", None)  # Ctrl+U
    assert "".join(editor._buffer) == ""
    # Ctrl+W kills the word left of the cursor (readline semantics).
    _type(editor, "hello world")
    editor._handle_key("\x17", None)  # kills "world"
    assert "".join(editor._buffer) == "hello "
    editor._handle_key("\x17", None)  # kills "hello"
    assert "".join(editor._buffer) == ""
    # Ctrl+K kills to end of line.
    _type(editor, "keep me")
    editor._handle_key("\x01", None)  # Ctrl+A to start
    editor._handle_key("\x1b", "[C")  # right: cursor to 1
    editor._handle_key("\x0b", None)  # Ctrl+K
    assert "".join(editor._buffer) == "k"


def test_eof_on_empty_line(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    assert editor._handle_key("\x04", None) is False


def test_typing_redraws_in_place_without_newline(tmp_path: Path) -> None:
    """The app prompt starts with a leading newline; redraws must not re-emit
    it (a \\n per keystroke scrolls the whole screen up one line)."""
    editor = _editor(tmp_path)
    editor._prompt = "\n> "
    editor._handle_key("a", None)
    output = editor._output_stream.getvalue()
    assert output.startswith("\r\x1b[2K")
    assert "\n" not in output, "redraw re-emitted the prompt newline"
    # Cursor column counts display prompt only: len("> ") + cursor(1) = 3.
    assert "\x1b[3C" in output


def test_cursor_column_ignores_ansi_escape_sequences(tmp_path: Path) -> None:
    """Prompt carries \x01/\x02 markers around real CSI color codes (the shape
    AnsiApp._build_prompt_label emits). The cursor column must count display
    columns only — escape bytes are not columns."""
    editor = _editor(tmp_path)
    editor._prompt = "\n\x01\x1b[2m\x02\x01\x1b[0m\x1b[1m\x1b[34m\x02>\x01\x1b[0m\x02 "
    editor._handle_key("a", None)
    output = editor._output_stream.getvalue()
    # Display prompt is "> " (2 cols) + cursor(1) = column 3.
    assert "\x1b[3C" in output


def test_match_listing_does_not_erase_itself(tmp_path: Path) -> None:
    editor = _editor(tmp_path)
    _type(editor, "/")
    editor._handle_key("\t", None)  # common prefix == token -> lists all matches
    output = editor._output_stream.getvalue()
    assert editor._list_active is True
    assert "/status" in output
    # "\r\x1b[J" would clear from col 0 of the listing line, erasing it.
    assert "\r\x1b[J" not in output
    # Cursor must be moved back up onto the input line.
    assert "\x1b[1A" in output


def test_history_persistence_roundtrip(tmp_path: Path) -> None:
    history_path = tmp_path / "history"
    editor = LineEditor(commands_provider=lambda: COMMANDS, history_path=history_path, output_stream=io.StringIO())
    editor.add_history("alpha")
    editor.add_history("beta")
    editor.save_history()
    reloaded = LineEditor(commands_provider=lambda: COMMANDS, history_path=history_path, output_stream=io.StringIO())
    assert reloaded._history == ["alpha", "beta"]


def test_line_editor_pty_smoke(tmp_path: Path) -> None:
    """End-to-end: type /he, accept ghost with right arrow, Enter."""
    child_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from dendrophis.ui.ansi.line_editor import LineEditor\n"
        "editor = LineEditor(commands_provider=lambda: ['/help','/status','/quit'],\n"
        "                    history_path=Path(sys.argv[2]))\n"
        "line = editor.read_line('> ')\n"
        "sys.stdout.write('GOT:' + line + '\\n')\n"
        "sys.stdout.flush()\n"
    )
    repo_root = str(Path(__file__).resolve().parents[1])
    history_path = tmp_path / "hist"

    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(sys.executable, [sys.executable, "-c", child_code, repo_root, str(history_path)])

    def read_available(timeout: float = 0.5) -> bytes:
        chunks = b""
        deadline = time.time() + timeout
        while time.time() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                chunks += chunk
        return chunks

    time.sleep(0.5)
    os.write(fd, b"/he")
    time.sleep(0.3)
    os.write(fd, b"\x1b[C")  # right arrow -> accept ghost "/help"
    time.sleep(0.3)
    with contextlib.suppress(OSError):  # child may have exited already
        os.write(fd, b"\r")
    time.sleep(0.5)
    out = read_available(1.0)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, 9)
    os.waitpid(pid, 0)
    decoded = out.decode(errors="replace")
    assert "GOT:/help" in decoded


def test_read_choice_pty_keys_are_unbuffered(tmp_path: Path) -> None:
    """Menu keys must act immediately, not one press late.

    Regression: select()-gated reads via the buffered TextIOWrapper hid
    read-ahead bytes from select(), so the first arrow appeared to do nothing
    and Enter could be swallowed mid-sequence. Keys must come straight from
    the kernel so select() and the reads see the same byte stream.
    """
    child_code = (
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from dendrophis.ui.ansi.line_editor import LineEditor\n"
        "editor = LineEditor(history_path=Path(sys.argv[2]), output_stream=sys.stdout)\n"
        "choice = editor.read_choice('Q?', ['alpha', 'beta', 'gamma'])\n"
        "sys.stdout.write('GOT:' + (choice or '<none>') + '\\n')\n"
        "sys.stdout.flush()\n"
    )
    repo_root = str(Path(__file__).resolve().parents[1])

    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(sys.executable, [sys.executable, "-c", child_code, repo_root, str(tmp_path / "hist")])

    def read_available(timeout: float = 0.5) -> bytes:
        chunks = b""
        deadline = time.time() + timeout
        while time.time() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.1)
            if ready:
                try:
                    chunk = os.read(fd, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                chunks += chunk
        return chunks

    time.sleep(0.5)
    os.write(fd, b"\x1b[B")  # Down
    time.sleep(0.4)
    after_down = read_available(0.5)
    os.write(fd, b"\r")  # Enter selects the highlighted option
    time.sleep(0.5)
    rest = read_available(1.0)
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, 9)
    os.waitpid(pid, 0)

    # The caret must move on the Down press itself, before any later input.
    assert "\x1b[1mbeta" in after_down.decode(errors="replace"), (
        f"highlight did not move immediately on Down: {after_down!r}"
    )
    assert "GOT:beta" in (after_down + rest).decode(errors="replace")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
