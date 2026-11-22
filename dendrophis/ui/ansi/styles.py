"""ANSI escape sequences and compact formatting helpers for the ANSI frontend."""

from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path
from typing import TextIO

from rich.console import Console
from rich.syntax import Syntax

from dendrophis.ui.screens.write_confirmation import _lexer_for, truncate_preview

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
ITALIC = "\x1b[3m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
BLUE = "\x1b[34m"
MAGENTA = "\x1b[35m"
CYAN = "\x1b[36m"
CLEAR_LINE = "\r\x1b[2K"


def terminal_width(default_width: int = 100) -> int:
    """Return current terminal column width bounded to a readable range."""
    columns = shutil.get_terminal_size((default_width, 24)).columns
    return max(60, min(columns, 140))


def render_syntax_block(
    code_text: str,
    lexer_name: str,
    output_stream: TextIO,
    line_numbers: bool = False,
) -> None:
    """Render syntax-highlighted code or diff directly to ``output_stream``."""
    preview_text = truncate_preview(code_text)
    is_tty = bool(getattr(output_stream, "isatty", lambda: False)())
    console = Console(
        file=output_stream,
        force_terminal=is_tty,
        no_color=not is_tty,
        width=terminal_width(),
        highlight=False,
    )
    syntax = Syntax(
        preview_text,
        lexer=lexer_name,
        theme="monokai",
        word_wrap=True,
        line_numbers=line_numbers,
    )
    console.print(syntax)


def lexer_for_path(file_path: str) -> str:
    """Return Pygments lexer name for a file path."""
    return _lexer_for(file_path)


def format_ansi_tool_summary(tool_name: str, raw_arguments: str) -> str:
    """Return a short plain-text summary of key tool arguments for one-line display."""
    if not raw_arguments:
        return ""
    try:
        parsed_args = json.loads(raw_arguments)
    except Exception:
        compact_raw = " ".join(raw_arguments.split())
        return compact_raw[:60] + ("…" if len(compact_raw) > 60 else "")

    if not isinstance(parsed_args, dict) or not parsed_args:
        return ""

    if tool_name == "bash":
        command_text = str(parsed_args.get("command", "")).strip()
        return command_text[:72] + ("…" if len(command_text) > 72 else "")

    for path_key in ("file_path", "path", "directory", "target_file"):
        path_val = parsed_args.get(path_key)
        if path_val:
            path_str = str(path_val)
            with contextlib.suppress(ValueError):
                path_str = str(Path(path_str).relative_to(Path.cwd()))
            pattern_val = parsed_args.get("pattern")
            if pattern_val:
                return f"{pattern_val} in {path_str}"
            return path_str

    for primary_key in ("pattern", "query", "agent", "question", "action", "memory_id", "code", "content"):
        primary_val = parsed_args.get(primary_key)
        if primary_val:
            compact_val = " ".join(str(primary_val).split())
            return compact_val[:64] + ("…" if len(compact_val) > 64 else "")

    summary_parts: list[str] = []
    for arg_key, arg_val in parsed_args.items():
        if arg_val is None or arg_val == "":
            continue
        rendered_val = json.dumps(arg_val) if isinstance(arg_val, (dict, list)) else str(arg_val)
        if len(rendered_val) > 32:
            rendered_val = rendered_val[:29] + "…"
        summary_parts.append(f"{arg_key}={rendered_val}")
        if len(summary_parts) >= 3:
            break
    return ", ".join(summary_parts)
