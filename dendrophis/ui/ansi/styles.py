"""ANSI escape sequences, Markdown stream styler, and tool summary helpers."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
from pathlib import Path
from typing import TextIO

from rich.console import Console
from rich.syntax import Syntax

from dendrophis.ui.common import truncate_preview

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

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[-*]\s+(.*)$")
_ANSI_ESCAPE_RE = re.compile(r"(\x1b\[[0-9;]*m)")


def terminal_width(default_width: int = 100) -> int:
    """Return current terminal column width bounded to a readable range."""
    columns = shutil.get_terminal_size((default_width, 24)).columns
    return max(60, min(columns, 140))


def truncate_ansi_line(line_text: str, max_columns: int) -> str:
    """Truncate a single-line string by visible character count without splitting ANSI escapes."""
    if max_columns <= 1:
        return ""
    segments = _ANSI_ESCAPE_RE.split(line_text)
    visible_total = sum(len(segment) for seg_idx, segment in enumerate(segments) if seg_idx % 2 == 0)
    if visible_total <= max_columns:
        return line_text

    budget = max_columns - 1
    result_parts: list[str] = []
    for seg_idx, segment in enumerate(segments):
        if seg_idx % 2 == 1:
            result_parts.append(segment)
            continue
        if budget <= 0:
            break
        if len(segment) <= budget:
            result_parts.append(segment)
            budget -= len(segment)
        else:
            result_parts.append(segment[:budget] + "…")
            budget = 0
            break
    if len(segments) > 1:
        result_parts.append(RESET)
    return "".join(result_parts)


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


def format_ansi_tool_summary(tool_name: str, raw_arguments: str) -> str:
    """Return a short plain-text summary of key tool arguments for one-line display."""
    if not raw_arguments:
        return ""
    try:
        parsed_args = json.loads(raw_arguments)
    except (json.JSONDecodeError, TypeError, ValueError):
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


def parse_bash_tool_result(raw_content: str) -> tuple[int | None, str]:
    """Extract ``(returncode, stderr)`` from serialized bash tool JSON output."""
    if not raw_content:
        return None, ""
    try:
        parsed_bash = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None, ""
    if not isinstance(parsed_bash, dict):
        return None, ""
    raw_code = parsed_bash.get("returncode")
    if isinstance(raw_code, bool) or raw_code is None:
        exit_code = 0
    elif isinstance(raw_code, int):
        exit_code = raw_code
    else:
        try:
            exit_code = int(str(raw_code).strip())
        except ValueError:
            exit_code = 1
    stderr_text = str(parsed_bash.get("stderr", "")).strip()
    return exit_code, stderr_text


def format_ansi_tool_result_meta(tool_name: str, raw_content: str) -> str:
    """Extract compact result metadata (line ranges, match counts, diff stats) for tool output."""
    if not raw_content:
        return ""
    try:
        parsed = json.loads(raw_content)
    except (json.JSONDecodeError, TypeError, ValueError):
        return ""
    if not isinstance(parsed, dict):
        return ""

    if tool_name == "read":
        showing = parsed.get("showing_lines")
        total = parsed.get("total_lines")
        if showing and total is not None:
            return f"[{showing}] ({total} lines)"
        if total is not None:
            return f"({total} lines)"

    if tool_name == "glob":
        file_count = parsed.get("count")
        if file_count is None and isinstance(parsed.get("files"), list):
            file_count = len(parsed["files"])
        if file_count is not None:
            noun = "file" if int(file_count) == 1 else "files"
            return f"({file_count} {noun})"

    if tool_name == "ripgrep":
        match_count = parsed.get("count")
        if match_count is None and isinstance(parsed.get("matches"), list):
            match_count = len(parsed["matches"])
        if match_count is not None:
            noun = "match" if int(match_count) == 1 else "matches"
            return f"({match_count} {noun})"

    if tool_name in ("edit", "edit_function"):
        changes_text = parsed.get("changes")
        if changes_text:
            return f"({changes_text})"

    if tool_name == "patch":
        edit_count = parsed.get("applied_edits_count")
        if edit_count is not None:
            noun = "hunk" if int(edit_count) == 1 else "hunks"
            return f"({edit_count} {noun})"

    if tool_name == "write":
        written_bytes = parsed.get("written_bytes")
        if written_bytes is not None:
            return f"({int(written_bytes):,} B)"

    if tool_name == "append":
        appended_lines = parsed.get("appended_lines")
        if appended_lines is not None:
            return f"(+{appended_lines} lines)"

    if tool_name == "search_memory":
        hit_count = parsed.get("count")
        if hit_count is None and isinstance(parsed.get("results"), list):
            hit_count = len(parsed["results"])
        if hit_count is not None:
            noun = "hit" if int(hit_count) == 1 else "hits"
            return f"({hit_count} {noun})"

    return ""


def _style_inline_markdown(line_text: str) -> str:
    """Convert inline `` `code` `` and ``**bold**`` spans to ANSI SGR sequences.

    Single ``*`` characters (multiplication, globs, pointer syntax) are left untouched.
    """
    output_parts: list[str] = []
    index = 0
    length = len(line_text)

    while index < length:
        if line_text[index] == "`":
            closing_tick = line_text.find("`", index + 1)
            if closing_tick != -1:
                code_span = line_text[index + 1 : closing_tick]
                output_parts.append(f"{CYAN}{code_span}{RESET}")
                index = closing_tick + 1
                continue

        if line_text.startswith("**", index):
            closing_bold = line_text.find("**", index + 2)
            if closing_bold != -1 and closing_bold > index + 2:
                bold_inner = _style_inline_markdown(line_text[index + 2 : closing_bold])
                output_parts.append(f"{BOLD}{bold_inner}{RESET}")
                index = closing_bold + 2
                continue

        output_parts.append(line_text[index])
        index += 1

    return "".join(output_parts)


class AnsiMarkdownStreamer:
    """Append-only Markdown-to-ANSI streamer safe for arbitrary terminal widths and scrollback.

    Streams normal prose spans immediately while buffering only incomplete inline ``**``/`` ` ``
    spans, line-opening structural prefixes (headings, bullets, code fences), and code-fence lines.
    """

    def __init__(self, enabled: bool = True) -> None:
        self._enabled = enabled
        self._in_fence = False
        self._fence_lang = ""
        self._line_buf = ""
        self._line_prefix_resolved = False
        self._consecutive_blank_lines = 0

    def reset(self) -> None:
        self._in_fence = False
        self._fence_lang = ""
        self._line_buf = ""
        self._line_prefix_resolved = False
        self._consecutive_blank_lines = 0

    @property
    def has_pending_line(self) -> bool:
        """Return True if an incomplete prose/code line is currently buffered."""
        return bool(self._line_buf)

    def feed(self, chunk: str) -> str:
        """Consume a streaming text chunk and return ANSI-formatted text ready to write."""
        if not chunk:
            return ""
        if not self._enabled:
            return chunk

        rendered_parts: list[str] = []
        if "\n" not in chunk:
            self._line_buf += chunk
            if not self._in_fence:
                while True:
                    emitted_prefix = self._try_stream_partial_prose()
                    if not emitted_prefix:
                        break
                    rendered_parts.append(emitted_prefix)
            return "".join(rendered_parts)

        line_pieces = chunk.split("\n")
        last_piece_index = len(line_pieces) - 1
        for piece_index, piece in enumerate(line_pieces):
            if piece:
                self._line_buf += piece
            if piece_index < last_piece_index:
                rendered_parts.append(self._flush_complete_line(self._line_buf))
                self._line_buf = ""
                self._line_prefix_resolved = False
            elif not self._in_fence and self._line_buf:
                while True:
                    emitted_prefix = self._try_stream_partial_prose()
                    if not emitted_prefix:
                        break
                    rendered_parts.append(emitted_prefix)

        return "".join(rendered_parts)

    def flush(self) -> str:
        """Flush any remaining partial line at the end of a stream segment."""
        if not self._line_buf:
            self._line_prefix_resolved = False
            self._fence_lang = ""
            return ""
        if not self._enabled:
            remainder = self._line_buf
            self._line_buf = ""
            return remainder

        trailing_line = self._line_buf
        self._line_buf = ""
        was_prefix_resolved = self._line_prefix_resolved
        self._line_prefix_resolved = False
        self._fence_lang = ""
        if self._in_fence:
            self._in_fence = False
            if trailing_line.strip().startswith("```"):
                return f"{DIM}  ──────────{RESET}"
            return f"{CYAN}{trailing_line}{RESET}"

        if not was_prefix_resolved:
            return self._format_prose_line(trailing_line)
        return _style_inline_markdown(trailing_line)

    def _try_stream_partial_prose(self) -> str:
        """Emit safe prefixes of an in-progress prose line so tokens appear live before newline."""
        buf = self._line_buf
        if not self._line_prefix_resolved:
            stripped = buf.lstrip(" ")
            # Wait if the line might still become a code fence, heading, or bullet
            if not stripped:
                return ""
            if stripped in ("`", "``") or stripped.startswith("```"):
                return ""
            if (len(stripped) <= 6 and set(stripped) == {"#"}) or re.match(r"^#{1,6}\s", stripped):
                return ""
            if stripped in ("-", "*") or (len(stripped) >= 2 and stripped[0] in "-*" and stripped[1] == " "):
                if len(stripped) < 3:
                    return ""
                bullet_match = _BULLET_RE.match(buf)
                if bullet_match:
                    indent_str, rest = bullet_match.groups()
                    self._line_prefix_resolved = True
                    self._consecutive_blank_lines = 0
                    self._line_buf = rest
                    return f"{indent_str}{CYAN}•{RESET} "
            self._line_prefix_resolved = True
            self._consecutive_blank_lines = 0

        # Once line prefix is resolved, stream everything up to any unclosed ` or **
        buf = self._line_buf
        open_tick = buf.find("`")
        open_bold = buf.find("**")
        trailing_star = len(buf) - 1 if buf.endswith("*") and not buf.endswith("**") else -1

        cut_index = len(buf)
        if open_tick != -1 and (open_bold == -1 or open_tick < open_bold):
            second_tick = buf.find("`", open_tick + 1)
            if second_tick != -1:
                styled = _style_inline_markdown(buf[: second_tick + 1])
                self._line_buf = buf[second_tick + 1 :]
                return styled
            cut_index = min(cut_index, open_tick)

        if open_bold != -1 and (open_tick == -1 or open_bold < open_tick):
            closing_bold = buf.find("**", open_bold + 2)
            if closing_bold != -1:
                styled = _style_inline_markdown(buf[: closing_bold + 2])
                self._line_buf = buf[closing_bold + 2 :]
                return styled
            cut_index = min(cut_index, open_bold)
        elif open_bold != -1:
            cut_index = min(cut_index, open_bold)

        if trailing_star != -1:
            cut_index = min(cut_index, trailing_star)

        if cut_index > 0:
            safe_prefix = buf[:cut_index]
            self._line_buf = buf[cut_index:]
            return safe_prefix
        return ""

    def _flush_complete_line(self, line_content: str) -> str:
        stripped = line_content.strip()

        if self._in_fence:
            if stripped.startswith("```"):
                self._in_fence = False
                self._fence_lang = ""
                return f"{DIM}  ──────────{RESET}\n"
            return f"{CYAN}{line_content}{RESET}\n"

        if stripped.startswith("```"):
            self._in_fence = True
            self._fence_lang = stripped[3:].strip()
            self._consecutive_blank_lines = 0
            header_label = f" {self._fence_lang} " if self._fence_lang else ""
            return f"{DIM}  ──{header_label}────────{RESET}\n"

        if not stripped and not self._line_prefix_resolved:
            self._consecutive_blank_lines += 1
            if self._consecutive_blank_lines > 1:
                return ""
            return "\n"

        self._consecutive_blank_lines = 0
        if not self._line_prefix_resolved:
            return self._format_prose_line(line_content) + "\n"
        return _style_inline_markdown(line_content) + "\n"

    @staticmethod
    def _format_prose_line(line_content: str) -> str:
        heading_match = _HEADING_RE.match(line_content)
        if heading_match:
            hashes, heading_title = heading_match.groups()
            styled_title = _style_inline_markdown(heading_title.strip())
            if len(hashes) <= 2:
                return f"{BOLD}{CYAN}{styled_title}{RESET}"
            return f"{BOLD}{styled_title}{RESET}"

        bullet_match = _BULLET_RE.match(line_content)
        if bullet_match:
            indent_str, bullet_body = bullet_match.groups()
            return f"{indent_str}{CYAN}•{RESET} {_style_inline_markdown(bullet_body)}"

        return _style_inline_markdown(line_content)
