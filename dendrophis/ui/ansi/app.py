"""AnsiApp — lightweight scrollback-native ANSI terminal interface for Dendrophis."""

from __future__ import annotations

import asyncio
import contextlib
import getpass
import inspect
import json
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from dendrophis import __version__
from dendrophis.config.loader import ConfigLoader
from dendrophis.events import (
    AppendApprovalEvent,
    AppendProposalEvent,
    AuthFailedEvent,
    CompactionCompletedEvent,
    CompactionFailedEvent,
    CompactionStartedEvent,
    EditApprovalEvent,
    EditProposalEvent,
    ErrorEvent,
    EventBus,
    MemoryAssociationEvent,
    ModelSwitchedEvent,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    PythonExecApprovalEvent,
    PythonExecProposalEvent,
    ReasoningDeltaEvent,
    RetryEvent,
    StreamingFinishedEvent,
    StreamingStartedEvent,
    SubagentTaskFinishedEvent,
    SubagentTaskStartedEvent,
    TextDeltaEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
    ToolExecutionStartedEvent,
    ToolResultEvent,
    WriteApprovalEvent,
    WriteProposalEvent,
    listen,
    set_event_bus,
    shutdown_global_event_bus,
)
from dendrophis.llm.tag_parser import _decode_tool_call_payload
from dendrophis.memory.association import MemoryAssociationGenerator
from dendrophis.memory.search import MemorySearcher
from dendrophis.permissions import explain_confirmation
from dendrophis.session.factory import SessionFactory
from dendrophis.session.persister import scan_session_files
from dendrophis.ui.ansi.input_reader import AnsiInputReader, resolve_at_file_references
from dendrophis.ui.ansi.styles import (
    BLUE,
    BOLD,
    CLEAR_LINE,
    CYAN,
    DIM,
    GREEN,
    ITALIC,
    MAGENTA,
    RED,
    RESET,
    YELLOW,
    AnsiMarkdownStreamer,
    format_ansi_tool_result_meta,
    format_ansi_tool_summary,
    parse_bash_tool_result,
    render_syntax_block,
    terminal_width,
    truncate_ansi_line,
)
from dendrophis.ui.common import lexer_for_path

_THINK_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<|channel>thought\n", "<channel|>"),
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<reflection>", "</reflection>"),
    ("<reasoning>", "</reasoning>"),
)
_TOOL_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<tool_call|>", "</tool_call|>"),
)
_ALL_TAG_TOKENS: tuple[str, ...] = tuple(
    tag_text for pair in (*_THINK_TAG_PAIRS, *_TOOL_TAG_PAIRS) for tag_text in pair
)


@dataclass(frozen=True, slots=True)
class SlashCommandSpec:
    """Single source of truth for an ANSI slash command (dispatch, /help, completion)."""

    name: str
    usage: str
    description: str
    handler_name: str
    aliases: tuple[str, ...] = ()


SLASH_COMMAND_SPECS: tuple[SlashCommandSpec, ...] = (
    SlashCommandSpec("help", "/help", "Show this help message", "_cmd_help"),
    SlashCommandSpec(
        "status",
        "/status",
        "Show active model, context usage, tokens, cache, and cost",
        "_cmd_status",
    ),
    SlashCommandSpec("thoughts", "/thoughts [on|off]", "Toggle reasoning output", "_cmd_thoughts"),
    SlashCommandSpec(
        "model",
        "/model [id_or_filter]",
        "Switch to exact model ID or list matching text models (/fav to favorite without switching)",
        "_cmd_model",
    ),
    SlashCommandSpec(
        "fav",
        "/fav [id_or_filter]",
        "Toggle a model as favorite (favorites sort first in pickers)",
        "_cmd_fav",
        aliases=("favorite",),
    ),
    SlashCommandSpec("sessions", "/sessions", "List recent saved sessions", "_cmd_sessions"),
    SlashCommandSpec("memories", "/memories [query]", "List recent memories or search by query", "_cmd_memories"),
    SlashCommandSpec("clear", "/clear", "Clear chat and reset context (re-injects primer)", "_cmd_clear"),
    SlashCommandSpec("fresh", "/fresh", "Clear chat without primer", "_cmd_fresh"),
    SlashCommandSpec("compact", "/compact", "Compact older conversation history", "_cmd_compact"),
    SlashCommandSpec("fork", "/fork [name]", "Fork current context into a new session branch", "_cmd_fork"),
    SlashCommandSpec("origin", "/origin", "Switch to the parent (origin) session of a fork", "_cmd_origin"),
    SlashCommandSpec("export", "/export", "Export conversation to a Markdown file", "_cmd_export"),
    SlashCommandSpec("set", "/set <text>", "Override the last assistant response", "_cmd_set"),
    SlashCommandSpec("normal", "/normal", "Deactivate active skills", "_cmd_normal", aliases=("stop",)),
    SlashCommandSpec("hello", "/hello", "Greeting from Dendrophis", "_cmd_hello"),
    SlashCommandSpec("debug", "/debug", "Toggle debug log lines", "_cmd_debug"),
    SlashCommandSpec("quit", "/quit", "Save session and exit (or Ctrl+D)", "_cmd_quit", aliases=("exit", "q")),
)

_COMMAND_LOOKUP: dict[str, SlashCommandSpec] = {
    alias_or_name: spec for spec in SLASH_COMMAND_SPECS for alias_or_name in (spec.name, *spec.aliases)
}


def _looks_like_tool_payload(raw_body: str) -> bool:
    """Return True if ``raw_body`` inside ``<tool_call>`` is structured XML/JSON rather than prose."""
    stripped_body = raw_body.lstrip()
    if not stripped_body:
        return True
    if _decode_tool_call_payload(stripped_body) is not None:
        return True
    return stripped_body.startswith(("{", "<function="))


class _StreamTagFilter:
    """Backtick-aware streaming filter splitting inline think/tool tags without dropping prose."""

    def __init__(self) -> None:
        self.in_think: bool = False
        self.code_fence: str | None = None  # None | "`" | "```"
        self.pending: str = ""

    def reset(self) -> None:
        self.in_think = False
        self.code_fence = None
        self.pending = ""

    def feed(self, delta: str) -> list[tuple[str, str]]:
        """Return ordered ``(kind, text)`` chunks where kind is ``'text'`` or ``'reasoning'``."""
        buffer_text = self.pending + delta
        self.pending = ""
        emitted: list[tuple[str, str]] = []

        while buffer_text:
            if self.in_think:
                close_pos, close_tag = self._earliest(buffer_text, [pair[1] for pair in _THINK_TAG_PAIRS])
                if close_tag:
                    if close_pos > 0:
                        emitted.append(("reasoning", buffer_text[:close_pos]))
                    self.in_think = False
                    buffer_text = buffer_text[close_pos + len(close_tag) :]
                    continue
                partial_len = self._trailing_prefix_len(buffer_text, [pair[1] for pair in _THINK_TAG_PAIRS])
                if partial_len:
                    if len(buffer_text) > partial_len:
                        emitted.append(("reasoning", buffer_text[:-partial_len]))
                    self.pending = buffer_text[-partial_len:]
                else:
                    emitted.append(("reasoning", buffer_text))
                break

            if self.code_fence == "```":
                close_fence_pos = buffer_text.find("```")
                if close_fence_pos != -1:
                    emitted.append(("text", buffer_text[: close_fence_pos + 3]))
                    self.code_fence = None
                    buffer_text = buffer_text[close_fence_pos + 3 :]
                    continue
                trailing_ticks = 2 if buffer_text.endswith("``") else (1 if buffer_text.endswith("`") else 0)
                if trailing_ticks:
                    if len(buffer_text) > trailing_ticks:
                        emitted.append(("text", buffer_text[:-trailing_ticks]))
                    self.pending = buffer_text[-trailing_ticks:]
                else:
                    emitted.append(("text", buffer_text))
                break

            if self.code_fence == "`":
                close_tick_pos = buffer_text.find("`")
                newline_pos = buffer_text.find("\n")
                # Inline code spans do not cross newlines; reset on either closing ` or \n
                end_candidates = [pos for pos in (close_tick_pos, newline_pos) if pos != -1]
                if end_candidates:
                    end_pos = min(end_candidates)
                    emitted.append(("text", buffer_text[: end_pos + 1]))
                    self.code_fence = None
                    buffer_text = buffer_text[end_pos + 1 :]
                    continue
                emitted.append(("text", buffer_text))
                break

            backtick_pos = buffer_text.find("`")
            think_pos, think_open = self._earliest(buffer_text, [pair[0] for pair in _THINK_TAG_PAIRS])
            tool_pos, tool_open = self._earliest(buffer_text, [pair[0] for pair in _TOOL_TAG_PAIRS])

            earliest_tag_pos = min(
                think_pos if think_open else len(buffer_text),
                tool_pos if tool_open else len(buffer_text),
            )

            if backtick_pos != -1 and backtick_pos < earliest_tag_pos:
                if backtick_pos > 0:
                    emitted.append(("text", buffer_text[:backtick_pos]))
                tail_from_tick = buffer_text[backtick_pos:]
                if tail_from_tick in ("`", "``"):
                    self.pending = tail_from_tick
                    break
                if tail_from_tick.startswith("```"):
                    self.code_fence = "```"
                    emitted.append(("text", "```"))
                    buffer_text = tail_from_tick[3:]
                else:
                    self.code_fence = "`"
                    emitted.append(("text", "`"))
                    buffer_text = tail_from_tick[1:]
                continue

            if not think_open and not tool_open:
                open_tags = [pair[0] for pair in (*_THINK_TAG_PAIRS, *_TOOL_TAG_PAIRS)]
                partial_len = self._trailing_prefix_len(buffer_text, open_tags)
                if partial_len:
                    if len(buffer_text) > partial_len:
                        emitted.append(("text", buffer_text[:-partial_len]))
                    self.pending = buffer_text[-partial_len:]
                else:
                    emitted.append(("text", buffer_text))
                break

            if think_open and (not tool_open or think_pos <= tool_pos):
                if think_pos > 0:
                    emitted.append(("text", buffer_text[:think_pos]))
                self.in_think = True
                buffer_text = buffer_text[think_pos + len(think_open) :]
                continue

            if tool_pos > 0:
                emitted.append(("text", buffer_text[:tool_pos]))
            matching_close = next(close_t for open_t, close_t in _TOOL_TAG_PAIRS if open_t == tool_open)
            close_index = buffer_text.find(matching_close, tool_pos + len(tool_open))
            if close_index == -1:
                self.pending = buffer_text[tool_pos:]
                break
            inner_payload = buffer_text[tool_pos + len(tool_open) : close_index]
            if not _looks_like_tool_payload(inner_payload):
                emitted.append(("text", buffer_text[tool_pos : close_index + len(matching_close)]))
            buffer_text = buffer_text[close_index + len(matching_close) :]

        return emitted

    def flush(self) -> list[tuple[str, str]]:
        """Flush trailing text at end of stream without dropping non-payload prose."""
        emitted: list[tuple[str, str]] = []
        if self.pending:
            matched_tool_open = next(
                (open_t for open_t, _ in _TOOL_TAG_PAIRS if self.pending.startswith(open_t)),
                "",
            )
            if matched_tool_open:
                trailing_body = self.pending[len(matched_tool_open) :]
                if not _looks_like_tool_payload(trailing_body):
                    emitted.append(("text", self.pending))
            else:
                is_incomplete_tag_prefix = len(self.pending) >= 2 and any(
                    known_tag.startswith(self.pending) for known_tag in _ALL_TAG_TOKENS
                )
                if not is_incomplete_tag_prefix:
                    kind = "reasoning" if self.in_think else "text"
                    emitted.append((kind, self.pending))
        self.reset()
        return emitted

    @staticmethod
    def _earliest(haystack: str, needles: list[str]) -> tuple[int, str]:
        best_index = len(haystack)
        best_needle = ""
        for needle in needles:
            found_index = haystack.find(needle)
            if 0 <= found_index < best_index:
                best_index = found_index
                best_needle = needle
        return best_index, best_needle

    @staticmethod
    def _trailing_prefix_len(text: str, tags: list[str]) -> int:
        best_len = 0
        for tag_text in tags:
            max_check = min(len(tag_text) - 1, len(text))
            for length in range(max_check, best_len, -1):
                if text.endswith(tag_text[:length]):
                    best_len = length
                    break
        return best_len


class AnsiApp:
    """Scrollback-native ANSI REPL frontend connected to ``Session`` over ``EventBus``."""

    def __init__(
        self,
        config_loader: ConfigLoader,
        session_path: str | None = None,
        as_fork: bool = False,
        system_prompt_source: str | None = None,
        enable_web: bool = False,
        web_port: int = 9320,
        input_fn: Callable[[str], str] | None = None,
        output_stream: TextIO | None = None,
        history_path: Path | None = None,
        show_thoughts: bool = False,
    ) -> None:
        self._config_loader = config_loader
        self._session_path = session_path
        self._as_fork = as_fork
        self._system_prompt_source = system_prompt_source
        self._enable_web = enable_web
        self._web_port = web_port
        self._out: TextIO = output_stream or sys.stdout
        self._debug_enabled = False
        self._show_thoughts = show_thoughts

        self._event_bus = EventBus(max_workers=8)
        set_event_bus(self._event_bus)

        self._session = SessionFactory.create_session(
            config_loader=self._config_loader,
            event_bus=self._event_bus,
            debug_logger=self._on_debug_log,
        )
        self._events = self._event_bus.bind(self)
        self._web_bridge: Any = None
        self._web_server: Any = None

        self._reader = AnsiInputReader(
            commands_provider=self._slash_command_completions,
            skill_names_provider=self._skill_names,
            exclude_patterns_provider=lambda: self._session.config.caching.primer_exclude_patterns,
            input_fn=input_fn,
            history_path=history_path,
        )

        self._approval_lock = asyncio.Lock()
        self._startup_info_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._tag_filter = _StreamTagFilter()
        self._md_streamer = AnsiMarkdownStreamer(enabled=True)

        # Stream formatting state
        self._streaming = False
        self._stream_mode: str = "idle"  # "idle" | "reasoning" | "text"
        self._at_line_start: bool = True
        self._transient_active: bool = False
        self._had_activity_before_text: bool = False

        # Reasoning burst state
        self._thought_started_at: float = 0.0
        self._thought_preview_chars: str = ""
        self._last_thought_update_at: float = 0.0
        self._pending_reasoning_newlines: int = 0
        self._deferred_midline_reasoning: list[str] = []

        # Active in-flight tools for transient 1-line status
        self._in_flight_tools: list[tuple[str, str]] = []
        self._should_exit = False
        self._sigint_pending = False
        self._pending_read_task: asyncio.Task[str] | None = None

    # ── Output primitives ─────────────────────────────────────────────────────

    def _is_tty(self) -> bool:
        return bool(getattr(self._out, "isatty", lambda: False)())

    def _clear_transient(self) -> None:
        """Erase any in-place transient status line (thinking spinner or running tool line)."""
        if self._transient_active:
            if self._is_tty():
                self._out.write(CLEAR_LINE)
                self._out.flush()
            self._transient_active = False
            self._at_line_start = True

    def _write_transient(self, status_text: str) -> None:
        """Write a single-line status that can be overwritten in-place on TTYs."""
        if not self._is_tty():
            return
        max_cols = terminal_width() - 2
        compact_line = truncate_ansi_line(" ".join(status_text.splitlines()), max_cols)
        self._out.write(f"{CLEAR_LINE}{compact_line}{RESET}")
        self._out.flush()
        self._transient_active = True
        self._at_line_start = False

    def _write(self, text: str) -> None:
        if not text:
            return
        self._clear_transient()
        self._out.write(text)
        self._out.flush()
        self._at_line_start = text.endswith("\n")

    def _ensure_newline(self) -> None:
        self._clear_transient()
        if not self._at_line_start:
            self._write("\n")

    def _writeln(self, line: str = "") -> None:
        self._clear_transient()
        self._write(f"{line}\n")

    def _info(self, message: str) -> None:
        self._ensure_newline()
        self._writeln(f"{DIM}⚙ {message}{RESET}")

    def _error(self, message: str) -> None:
        self._ensure_newline()
        self._writeln(f"{RED}{BOLD}⚠ {message}{RESET}")

    def _on_debug_log(self, message: str) -> None:
        if self._debug_enabled:
            self._ensure_newline()
            self._writeln(f"{DIM}[debug] {message.rstrip()}{RESET}")

    @staticmethod
    def _slash_command_completions() -> list[str]:
        completions: list[str] = []
        for spec in SLASH_COMMAND_SPECS:
            completions.append(f"/{spec.name}")
            completions.extend(f"/{alias_name}" for alias_name in spec.aliases if len(alias_name) > 1)
        return completions

    def _skill_names(self) -> list[str]:
        skill_mgr = self._session.skill_manager
        return skill_mgr.list_skills() if skill_mgr is not None else []

    def _spawn_task(self, coroutine: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coroutine)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return task

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def run(self) -> None:
        """Run the interactive ANSI session until exit."""
        asyncio.run(self.run_async())

    async def run_async(self) -> None:
        """Async entry point for the ANSI REPL (also used directly in unit tests)."""
        running_loop = asyncio.get_running_loop()
        self._event_bus.set_event_loop(running_loop)

        self._install_sigint_handler(running_loop)
        try:
            await self._startup()
            await self._repl_loop()
        finally:
            self._remove_sigint_handler(running_loop)
            await self._shutdown()

    def _install_sigint_handler(self, running_loop: asyncio.AbstractEventLoop) -> None:
        def _handle_sigint() -> None:
            if self._streaming or self._session.is_streaming():
                self._session.cancel_streaming()
                self._close_active_stream_block()
                self._in_flight_tools.clear()
                self._sigint_pending = False
                self._ensure_newline()
                self._writeln(f"{YELLOW}^C Interrupted generation.{RESET}")
                return
            if self._sigint_pending:
                # Second Ctrl+C at the prompt: save session and exit.
                self._sigint_pending = False
                self._should_exit = True
                self._ensure_newline()
                self._writeln(f"{YELLOW}^C Exiting...{RESET}")
                # Unblock the REPL: it is parked awaiting the prompt read, and
                # only checks _should_exit once a line finishes. Cancel the read
                # (daemon-threaded, so it cannot block shutdown) and restore the
                # terminal out of cbreak mode immediately.
                self._reader.abort()
                if self._pending_read_task is not None and not self._pending_read_task.done():
                    self._pending_read_task.cancel()
                return
            self._sigint_pending = True
            self._ensure_newline()
            self._writeln(f"{YELLOW}Press Ctrl+C twice (or /quit) to exit.{RESET}")

        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            running_loop.add_signal_handler(signal.SIGINT, _handle_sigint)

    @staticmethod
    def _remove_sigint_handler(running_loop: asyncio.AbstractEventLoop) -> None:
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            running_loop.remove_signal_handler(signal.SIGINT)

    async def _startup(self) -> None:
        model_short = self._session.config.llm.model.split("/")[-1]
        short_id = self._session.session_id[:8]
        prompt_source = self._system_prompt_source or "default"
        self._writeln(
            f"{BOLD}{CYAN}Dendrophis{RESET} v{__version__} {DIM}[{short_id}] · {model_short} · "
            f"prompt:{prompt_source} · /help for commands{RESET}"
        )

        if self._enable_web:
            try:
                from dendrophis.web import EventBridge, WebObservabilityServer

                self._web_bridge = EventBridge(
                    history_size=200,
                    initial_model=self._session.config.llm.model,
                    context_limit=self._session.config.llm.context_limit,
                )
                self._web_bridge.attach_event_bus(self._event_bus)
                self._web_server = WebObservabilityServer(
                    bridge=self._web_bridge,
                    host="127.0.0.1",
                    port=self._web_port,
                )
                self._web_server.start_background()
                self._info(f"Web observability running at http://localhost:{self._web_port}")
            except Exception as web_error:
                self._error(f"Failed to start web observability server: {web_error}")

        if not self._session.config.llm.api_key:
            await self._prompt_api_key()

        self._spawn_task(self._safe_fetch_models())
        if getattr(self._session, "mcp_manager", None):
            self._spawn_task(self._session.mcp_manager.initialize_servers())

        if self._session_path:
            loaded_info = self._session.load_session(self._session_path, fork=self._as_fork)
            if loaded_info:
                verb = "Forked" if self._as_fork else "Resumed"
                self._info(
                    f"{verb} session [{self._session.session_id[:8]}] ({loaded_info.get('message_count', 0)} messages)"
                )
                # Resume replaces the context, so re-inject the primer manifest
                # (in place, replacing any stale copy from the saved session).
                self._session.load_project_primer()
                self._session.inject_primer_files()
            else:
                self._error(f"Failed to load session: {self._session_path}")
        else:
            primer_info = self._session.load_project_primer()
            if primer_info:
                self._session.inject_primer_files()
                self._info(
                    f"Primer loaded: {primer_info['project_name']} "
                    f"({primer_info['file_count']} file(s), manifest injected)"
                )

        self._startup_info_task = self._spawn_task(self._show_startup_info())

    async def _show_startup_info(self) -> None:
        """Print the config file location, then a startup hint (problem check
        first, else rotating pool).

        Checks run in a thread: they include a short network probe of the
        embeddings endpoint which must not block the event loop.
        """
        from dendrophis.hints import check_problem, format_config_location, pick_hint

        try:
            self._ensure_newline()
            self._writeln(f"{DIM}{format_config_location(self._session.config_loader)}{RESET}")

            def _collect() -> str | None:
                return check_problem(self._session.config) or pick_hint(self._session.config)

            hint_text = await asyncio.to_thread(_collect)
        except Exception as hint_error:
            self._on_debug_log(f"startup info failed: {hint_error}")
            return
        if hint_text:
            self._ensure_newline()
            self._writeln(f"{DIM}💡 {hint_text}{RESET}")

    async def _safe_fetch_models(self) -> None:
        with contextlib.suppress(Exception):
            await self._session.fetch_models()

    async def _prompt_api_key(self) -> None:
        async with self._approval_lock:
            self._writeln(f"{YELLOW}No API key configured for {self._session.config.llm.base_url}.{RESET}")
            is_stdin_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
            if is_stdin_tty and self._reader._input_fn is input:
                entered_key = (await asyncio.to_thread(getpass.getpass, "Enter API key (blank to skip): ")).strip()
            else:
                entered_key = (await self._reader.read_line("Enter API key (blank to skip): ")).strip()
            if entered_key:
                self._session.set_api_key(entered_key)
                self._info("API key saved to config.")

    async def _shutdown(self) -> None:
        self._clear_transient()
        self._reader.save_history()
        for bg_task in list(self._background_tasks):
            if not bg_task.done():
                bg_task.cancel()
                with contextlib.suppress(BaseException):
                    await bg_task
        self._background_tasks.clear()

        if self._web_bridge is not None:
            with contextlib.suppress(Exception):
                self._web_bridge.detach_event_bus()
        if self._web_server is not None:
            with contextlib.suppress(Exception):
                await self._web_server.stop()

        self._events.unsubscribe_all()
        await self._session.aclose()
        self._event_bus.shutdown(wait=False)
        shutdown_global_event_bus()

    # ── Main REPL loop ────────────────────────────────────────────────────────

    def _build_prompt_label(self) -> str:
        context_pct = self._session.context.token_pct * 100.0
        pct_prefix = f"[{context_pct:.0f}%] " if context_pct >= 1.0 else ""
        if self._is_tty():
            # \x01 / \x02 mark non-printing ANSI sequences so readline calculates cursor width accurately
            return f"\n\x01{DIM}\x02{pct_prefix}\x01{RESET}{BOLD}{BLUE}\x02>\x01{RESET}\x02 "
        return f"\n{pct_prefix}> "

    async def _repl_loop(self) -> None:
        # Let startup info (config path + hint) finish before the first prompt:
        # writing to stdout mid-readline stomps the prompt line.
        if self._startup_info_task is not None:
            startup_info_task = self._startup_info_task
            self._startup_info_task = None
            with contextlib.suppress(BaseException):
                await startup_info_task

        while not self._should_exit:
            read_task = asyncio.create_task(self._reader.read_prompt(self._build_prompt_label()))
            self._pending_read_task = read_task
            try:
                raw_input = await read_task
            except (EOFError, KeyboardInterrupt):
                self._ensure_newline()
                break
            except asyncio.CancelledError:
                # Double-Ctrl+C exit: the signal handler cancelled the prompt read.
                break
            finally:
                self._pending_read_task = None

            stripped_input = raw_input.strip()
            if not stripped_input:
                # Empty Enter resets the pending second-Ctrl+C exit state.
                self._sigint_pending = False
                continue

            if stripped_input.startswith("/"):
                await self._handle_slash_command(stripped_input)
                continue

            referenced_files = resolve_at_file_references(stripped_input)
            for file_path in referenced_files:
                with contextlib.suppress(OSError):
                    file_text = await asyncio.to_thread(file_path.read_text, errors="replace")
                    self._session.context.append_file(str(file_path), file_text)
                    self._info(f"Attached @{file_path}")

            try:
                await self._session.send_message(stripped_input)
            except KeyboardInterrupt:
                self._session.cancel_streaming()
                self._close_active_stream_block()
                self._in_flight_tools.clear()
                self._ensure_newline()
                self._writeln(f"{YELLOW}^C Interrupted.{RESET}")

    # ── Slash commands (driven by SLASH_COMMAND_SPECS) ───────────────────────

    async def _handle_slash_command(self, raw_command: str) -> None:
        parts = raw_command[1:].split(maxsplit=1)
        command_name = parts[0].lower() if parts else ""
        argument_text = parts[1].strip() if len(parts) > 1 else ""

        matched_spec = _COMMAND_LOOKUP.get(command_name)
        if matched_spec is not None:
            handler = getattr(self, matched_spec.handler_name)
            outcome = handler(argument_text)
            if inspect.isawaitable(outcome):
                await outcome
            return

        skill_mgr = self._session.skill_manager
        if skill_mgr is not None:
            skill_obj = skill_mgr.get_skill(command_name)
            if skill_obj is not None:
                skill_args = argument_text.split() if argument_text else []
                skill_mgr.activate(command_name, args=skill_args)
                instructions = skill_mgr.get_instructions()
                intensity_note = f" (intensity: {' '.join(skill_args)})" if skill_args else ""
                self._session.context.append_user(
                    f"[System: Skill '{skill_obj.name}' activated{intensity_note}]\n{instructions}"
                )
                first_desc_line = skill_obj.description.splitlines()[0] if skill_obj.description else ""
                self._info(f"Skill activated: /{skill_obj.name} — {first_desc_line}")
                return

        self._error(f"Unknown command: /{command_name} (try /help)")

    def _cmd_quit(self, _argument_text: str) -> None:
        self._should_exit = True

    def _cmd_help(self, _argument_text: str) -> None:
        thought_state = "full" if self._show_thoughts else "collapsed"
        help_lines = [f"{BOLD}Commands:{RESET}"]
        for spec in SLASH_COMMAND_SPECS:
            desc_text = (
                f"{spec.description} (currently: {thought_state})" if spec.name == "thoughts" else spec.description
            )
            help_lines.append(f"  {spec.usage:<22} {desc_text}")
        help_lines.append(
            f'{DIM}Tips: @path/to/file attaches file content; trailing \\ or """ starts multi-line input; '
            f"Ctrl+C interrupts streaming; Ctrl+C twice (or /quit) exits.{RESET}"
        )
        self._ensure_newline()
        self._writeln("\n".join(help_lines))

    def _cmd_hello(self, _argument_text: str) -> None:
        self._info("Hello! I'm Dendrophis, your coding assistant.")

    def _cmd_status(self, _argument_text: str) -> None:
        stats = self._session.stats
        ctx = self._session.context
        cache_pct = (stats.cached_tokens / stats.prompt_tokens * 100.0) if stats.prompt_tokens > 0 else 0.0
        thought_mode = "full" if self._show_thoughts else "collapsed"
        lines = [
            f"{BOLD}Session:{RESET} {self._session.session_id[:8]}  "
            f"{BOLD}Model:{RESET} {self._session.config.llm.model}  "
            f"{BOLD}Thoughts:{RESET} {thought_mode}",
            f"{BOLD}Context:{RESET} {ctx.token_count:,} / {self._session.config.llm.context_limit:,} "
            f"({ctx.token_pct * 100.0:.1f}%) · {ctx.get_turn_count()} turns",
            f"{BOLD}Tokens:{RESET}  {stats.prompt_tokens:,} in / {stats.completion_tokens:,} out · "
            f"cache {stats.cached_tokens:,} ({cache_pct:.1f}%) · "
            f"{stats.tokens_per_sec:.1f} tok/s · ${stats.total_cost_usd:.4f}",
        ]
        self._ensure_newline()
        self._writeln("\n".join(lines))

    def _cmd_thoughts(self, argument_text: str) -> None:
        lower_arg = argument_text.lower()
        if lower_arg in ("on", "full", "show", "true"):
            self._show_thoughts = True
        elif lower_arg in ("off", "collapse", "collapsed", "hide", "false"):
            self._show_thoughts = False
        else:
            self._show_thoughts = not self._show_thoughts
        mode_label = "full" if self._show_thoughts else "collapsed"
        self._info(f"Thought output: {mode_label}.")

    def _cmd_debug(self, _argument_text: str) -> None:
        self._debug_enabled = not self._debug_enabled
        state_str = "enabled" if self._debug_enabled else "disabled"
        self._info(f"Debug output {state_str}.")

    def _cmd_clear(self, _argument_text: str) -> None:
        self._session.reset()
        injection_result = self._session.inject_primer_files()
        suffix = " (primer manifest re-injected)" if injection_result.get("injected") else ""
        self._info(f"Context cleared{suffix}.")

    def _cmd_fresh(self, _argument_text: str) -> None:
        self._session.reset()
        self._info("Context reset (fresh start without primer).")

    async def _cmd_compact(self, _argument_text: str) -> None:
        before_tokens = self._session.context.token_count
        self._info(f"Compacting context ({before_tokens:,} tokens)...")
        await self._session.compact()

    def _cmd_fork(self, argument_text: str) -> None:
        if not self._session.context.messages:
            self._error("Context is empty — send a message before forking.")
            return
        fork_name = argument_text or None
        new_id = self._session.fork(name=fork_name)
        label = f" ({fork_name})" if fork_name else ""
        self._info(f"Forked into new session branch {new_id[:8]}{label}.")

    def _cmd_origin(self, _argument_text: str) -> None:
        if not self._session.parent_session_id:
            self._error("This session is not a fork — no origin to jump to.")
            return
        origin_short_id = self._session.parent_session_id[:8]
        loaded_info = self._session.go_to_origin()
        if not loaded_info:
            self._error(f"Origin session {origin_short_id} not found on disk (may have been pruned).")
            return
        message_count = loaded_info.get("message_count", 0)
        self._info(f"Switched to origin session {self._session.session_id[:8]} ({message_count} messages).")

    def _cmd_export(self, _argument_text: str) -> None:
        self._export_markdown()

    def _cmd_set(self, argument_text: str) -> None:
        if not argument_text:
            self._info("Usage: /set <replacement_text>")
            return
        if self._session.context.replace_last_assistant(argument_text):
            self._info("Last assistant response overridden.")
        else:
            self._error("No text-only assistant message to override.")

    def _cmd_normal(self, _argument_text: str) -> None:
        skill_mgr = self._session.skill_manager
        if skill_mgr is not None:
            skill_mgr.clear_active()
        self._session.context.append_user("[System: Skills deactivated. Returning to normal mode.]")
        self._info("Skills deactivated.")

    async def _cmd_model(self, argument_text: str) -> None:
        if not self._session.models:
            await self._safe_fetch_models()

        text_models = [model_item for model_item in self._session.models if model_item.is_text_generation]
        favorite_ids = set(self._session.config.llm.favorite_models)
        text_models.sort(key=lambda model_item: (model_item.id not in favorite_ids, model_item.id))
        if not argument_text:
            self._writeln(f"{BOLD}Active model:{RESET} {CYAN}{self._session.config.llm.model}{RESET}")
            for model_item in text_models[:20]:
                marker = "*" if model_item.id == self._session.config.llm.model else " "
                favorite_marker = "\u2605 " if model_item.id in favorite_ids else ""
                ctx_label = f"{model_item.context_window // 1024}k" if model_item.context_window > 0 else "?"
                self._writeln(f"  {marker} {favorite_marker}{model_item.id} {DIM}({ctx_label} ctx){RESET}")
            if len(text_models) > 20:
                self._writeln(f"  {DIM}... {len(text_models) - 20} more (use /model <filter>){RESET}")
            return

        exact_match = next((model_item for model_item in text_models if model_item.id == argument_text), None)
        if exact_match is not None or "/" in argument_text or not text_models:
            self._session.switch_model(argument_text)
            return

        lower_filter = argument_text.lower()
        matches = [model_item for model_item in text_models if lower_filter in model_item.id.lower()]
        if len(matches) == 1:
            self._session.switch_model(matches[0].id)
            return
        if not matches:
            self._session.switch_model(argument_text)
            return

        self._writeln(f"{BOLD}Matching models ({len(matches)}):{RESET}")
        for model_item in matches[:25]:
            self._writeln(f"  - {model_item.id}")

    async def _cmd_fav(self, argument_text: str) -> None:
        favorite_ids = list(self._session.config.llm.favorite_models)
        if not argument_text:
            if not favorite_ids:
                self._info("No favorite models. Use /fav <id_or_filter> to add one.")
                return
            self._writeln(f"{BOLD}Favorite models ({len(favorite_ids)}):{RESET}")
            for favorite_id in favorite_ids:
                self._writeln(f"  \u2605 {favorite_id}")
            return

        if not self._session.models:
            await self._safe_fetch_models()
        text_models = [model_item for model_item in self._session.models if model_item.is_text_generation]
        exact_match = next((model_item for model_item in text_models if model_item.id == argument_text), None)
        if exact_match is not None:
            target_id = exact_match.id
        else:
            lower_filter = argument_text.lower()
            matches = [model_item for model_item in text_models if lower_filter in model_item.id.lower()]
            if not matches:
                self._error(f"No text models match '{argument_text}'.")
                return
            if len(matches) > 1:
                self._writeln(f"{BOLD}Matching models ({len(matches)}):{RESET}")
                for model_item in matches[:25]:
                    self._writeln(f"  - {model_item.id}")
                return
            target_id = matches[0].id

        is_favorite = self._session.toggle_favorite_model(target_id)
        verb = "Added" if is_favorite else "Removed"
        self._info(f"{verb} {target_id} {'to' if is_favorite else 'from'} favorites.")

    async def _cmd_sessions(self, _argument_text: str) -> None:
        sessions_dir = Path.home() / ".config" / "dendrophis" / "sessions"
        if not sessions_dir.exists():
            self._info("No saved sessions directory found.")
            return
        recent_sessions = await asyncio.to_thread(scan_session_files, sessions_dir)
        if not recent_sessions:
            self._info("No saved sessions found.")
            return
        self._writeln(f"{BOLD}Recent sessions:{RESET}")
        for session_entry in recent_sessions[:12]:
            short_id = session_entry["session_id"][:8]
            msg_count = session_entry["message_count"]
            preview_str = (session_entry["preview"] or "(empty)")[:55]
            self._writeln(f"  {CYAN}{short_id}{RESET}  {msg_count:>3} msgs  {DIM}{preview_str}{RESET}")

    async def _cmd_memories(self, query_text: str) -> None:
        memory_store = self._session.memory_store
        if not memory_store:
            self._error("Memory store is not available.")
            return
        if not query_text:
            entries = await asyncio.to_thread(memory_store.list_memories, 10)
            if not entries:
                self._info("No memories stored yet.")
                return
            self._writeln(f"{BOLD}Recent memories ({len(entries)}):{RESET}")
            for memory_entry in entries:
                snippet = " ".join(memory_entry.content.split())[:80]
                tags_str = f" [{', '.join(memory_entry.tags)}]" if memory_entry.tags else ""
                self._writeln(f"  {CYAN}{memory_entry.id[:8]}{RESET}{DIM}{tags_str}{RESET} {snippet}")
            return

        searcher = MemorySearcher(memory_store)
        results = await asyncio.to_thread(searcher.search, query_text, 10)
        if not results:
            self._info(f"No memories matching '{query_text}'.")
            return
        self._writeln(f"{BOLD}Memory matches ({len(results)}):{RESET}")
        for match_result in results:
            snippet = " ".join(match_result.memory.content.split())[:80]
            self._writeln(
                f"  {CYAN}{match_result.memory.id[:8]}{RESET} {YELLOW}({match_result.score:.2f}){RESET} {snippet}"
            )

    def _export_markdown(self) -> None:
        short_id = self._session.session_id[:8]
        timestamp_str = datetime.now().strftime("%Y-%m-%d.%H%M%S")
        export_path = Path(f"session-{short_id}.{timestamp_str}.md")
        markdown_parts = [
            f"# Dendrophis Session Export - {short_id}\n",
            f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            f"**Model:** {self._session.config.llm.model}\n",
            "---\n",
        ]
        for message in self._session.context.messages:
            role_title = message.get("role", "unknown").capitalize()
            content_value = message.get("content", "")
            if isinstance(content_value, list):
                content_value = "\n".join(
                    part.get("text", "") for part in content_value if isinstance(part, dict) and part.get("text")
                )
            markdown_parts.append(f"### {role_title}\n")
            if content_value:
                markdown_parts.append(f"{content_value}\n")
            for tool_call in message.get("tool_calls", []):
                function_dict = tool_call.get("function", {})
                markdown_parts.append(f"> **Tool Call:** `{function_dict.get('name')}`\n")
                markdown_parts.append(f"> ```json\n> {function_dict.get('arguments')}\n> ```\n")
            markdown_parts.append("\n")

        try:
            export_path.write_text("\n".join(markdown_parts), encoding="utf-8")
            self._info(f"Session exported to {export_path}")
        except OSError as write_error:
            self._error(f"Export failed: {write_error}")

    # ── EventBus listeners (streaming, tools, stats, approvals) ──────────────

    def _render_in_flight_tools_transient(self) -> None:
        if not self._in_flight_tools or not self._is_tty():
            return
        if len(self._in_flight_tools) == 1:
            tool_name, summary_str = self._in_flight_tools[0]
            summary_part = f" {CYAN}{summary_str}{RESET}" if summary_str else ""
            self._write_transient(f"  {DIM}⚙ {tool_name}{RESET}{summary_part}")
            return
        unique_names = list(dict.fromkeys(name for name, _ in self._in_flight_tools))
        names_preview = ", ".join(unique_names[:3])
        self._write_transient(f"  {DIM}⚙ Running {len(self._in_flight_tools)} tools ({names_preview})…{RESET}")

    def _close_active_stream_block(self) -> None:
        if self._stream_mode == "reasoning":
            if self._show_thoughts:
                self._write(RESET)
                self._ensure_newline()
            else:
                elapsed = max(0.0, time.monotonic() - self._thought_started_at)
                self._clear_transient()
                if self._thought_preview_chars.strip():
                    self._writeln(f"  {DIM}💭 Thought ({elapsed:.1f}s){RESET}")
            self._pending_reasoning_newlines = 0
            self._thought_preview_chars = ""
            self._stream_mode = "idle"
            self._had_activity_before_text = True
        elif self._stream_mode == "text":
            flushed_md = self._md_streamer.flush()
            if flushed_md:
                self._write(flushed_md)
            self._md_streamer.reset()
            self._write(RESET)
            self._ensure_newline()
            self._stream_mode = "idle"
            self._had_activity_before_text = True
            if self._deferred_midline_reasoning:
                deferred_chunks = list(self._deferred_midline_reasoning)
                self._deferred_midline_reasoning.clear()
                if self._show_thoughts:
                    for deferred_chunk in deferred_chunks:
                        self._emit_reasoning_chunk(deferred_chunk)

    def _emit_reasoning_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        # Protect active mid-line prose against out-of-order late reasoning_content flushes (e.g. oMLX)
        if self._stream_mode == "text" and (self._md_streamer.has_pending_line or not self._at_line_start):
            if self._show_thoughts:
                self._deferred_midline_reasoning.append(chunk)
            return
        if self._stream_mode != "reasoning":
            stripped_leading = chunk.lstrip("\r\n ")
            if not stripped_leading:
                return
            self._close_active_stream_block()
            self._stream_mode = "reasoning"
            self._thought_started_at = time.monotonic()
            self._thought_preview_chars = ""
            self._last_thought_update_at = 0.0
            self._pending_reasoning_newlines = 0
            chunk = stripped_leading
            if self._show_thoughts:
                self._ensure_newline()
                self._write(f"{DIM}{ITALIC}💭 ")

        if not self._show_thoughts:
            self._thought_preview_chars = (self._thought_preview_chars + " " + " ".join(chunk.split())).strip()
            if len(self._thought_preview_chars) > 160:
                self._thought_preview_chars = self._thought_preview_chars[-160:]
            now = time.monotonic()
            if now - self._last_thought_update_at >= 0.06:
                self._last_thought_update_at = now
                elapsed = now - self._thought_started_at
                tail_snippet = self._thought_preview_chars[-64:]
                self._write_transient(f"  {DIM}{ITALIC}💭 Thinking ({elapsed:.1f}s) — {tail_snippet}{RESET}")
            return

        # Full thoughts mode: buffer trailing newlines so closing </think> never leaves 5 blank lines
        output_pieces: list[str] = []
        for character in chunk:
            if character == "\r":
                continue
            if character == "\n":
                self._pending_reasoning_newlines += 1
            else:
                if self._pending_reasoning_newlines > 0:
                    newline_count = min(self._pending_reasoning_newlines, 2)
                    output_pieces.append("\n" * newline_count)
                    self._pending_reasoning_newlines = 0
                output_pieces.append(character)

        if output_pieces:
            self._write(f"{DIM}{ITALIC}{''.join(output_pieces)}{RESET}")

    def _emit_text_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        if self._stream_mode == "reasoning":
            self._close_active_stream_block()
        if self._stream_mode != "text":
            stripped_start = chunk.lstrip("\r\n")
            if not stripped_start:
                return
            if self._had_activity_before_text:
                self._writeln()
            self._stream_mode = "text"
            self._md_streamer.reset()
            chunk = stripped_start

        styled_output = self._md_streamer.feed(chunk)
        if styled_output:
            self._write(styled_output)

    @listen
    def _on_streaming_started(self, event: StreamingStartedEvent) -> None:
        self._streaming = True
        self._stream_mode = "idle"
        self._had_activity_before_text = False
        self._in_flight_tools.clear()
        self._tag_filter.reset()
        self._md_streamer.reset()
        self._ensure_newline()

    @listen
    def _on_reasoning_delta(self, event: ReasoningDeltaEvent) -> None:
        self._emit_reasoning_chunk(event.delta)

    @listen
    def _on_text_delta(self, event: TextDeltaEvent) -> None:
        for chunk_kind, chunk_text in self._tag_filter.feed(event.delta):
            if chunk_kind == "reasoning":
                self._emit_reasoning_chunk(chunk_text)
            else:
                self._emit_text_chunk(chunk_text)

    @listen
    def _on_streaming_finished(self, event: StreamingFinishedEvent) -> None:
        for chunk_kind, chunk_text in self._tag_filter.flush():
            if chunk_kind == "reasoning":
                self._emit_reasoning_chunk(chunk_text)
            else:
                self._emit_text_chunk(chunk_text)
        self._close_active_stream_block()
        self._in_flight_tools.clear()
        self._clear_transient()
        self._streaming = False

        stats = self._session.stats
        if stats.prompt_tokens > 0 or stats.completion_tokens > 0:
            ctx_pct = self._session.context.token_pct * 100.0
            tps_part = f" · {stats.tokens_per_sec:.1f} tok/s" if stats.tokens_per_sec > 0 else ""
            cost_part = f" · ${stats.total_cost_usd:.4f}" if stats.total_cost_usd > 0 else ""
            self._writeln(
                f"{DIM}[{stats.prompt_tokens:,} in / {stats.completion_tokens:,} out"
                f"{tps_part} · ctx {ctx_pct:.1f}%{cost_part}]{RESET}"
            )

    @listen
    def _on_tool_execution_started(self, event: ToolExecutionStartedEvent) -> None:
        self._close_active_stream_block()
        self._had_activity_before_text = True
        arg_summary = format_ansi_tool_summary(event.tool_name, event.arguments)
        self._in_flight_tools.append((event.tool_name, arg_summary))
        if self._is_tty():
            self._render_in_flight_tools_transient()
        else:
            summary_part = f" {CYAN}{arg_summary}{RESET}" if arg_summary else ""
            desc_part = f" {DIM}— {event.description}{RESET}" if event.description else ""
            self._writeln(f"  {DIM}⚙ {event.tool_name}{RESET}{summary_part}{desc_part}")

    @listen
    def _on_tool_result(self, event: ToolResultEvent) -> None:
        self._close_active_stream_block()
        self._had_activity_before_text = True
        self._clear_transient()

        arg_summary = format_ansi_tool_summary(event.name, event.arguments)
        for item_index, (running_name, running_summary) in enumerate(self._in_flight_tools):
            if running_name == event.name and running_summary == arg_summary:
                self._in_flight_tools.pop(item_index)
                break
        else:
            for item_index, (running_name, _) in enumerate(self._in_flight_tools):
                if running_name == event.name:
                    self._in_flight_tools.pop(item_index)
                    break

        is_failure = event.consecutive_failures > 0
        bash_exit: int | None = None
        bash_stderr = ""
        if event.name == "bash" and event.content:
            bash_exit, bash_stderr = parse_bash_tool_result(event.content)
            if bash_exit not in (None, 0):
                is_failure = True

        icon = f"{RED}✗{RESET}" if is_failure else f"{GREEN}✓{RESET}"
        summary_part = f" {CYAN}{arg_summary}{RESET}" if arg_summary else ""
        meta_text = format_ansi_tool_result_meta(event.name, event.content)
        meta_part = f" {DIM}{meta_text}{RESET}" if meta_text else ""
        exit_part = (
            f" {RED}(exit {bash_exit}){RESET}"
            if bash_exit not in (None, 0)
            else (f" {DIM}(exit 0){RESET}" if bash_exit == 0 else "")
        )
        self._writeln(f"  {icon} {event.name}{summary_part}{meta_part}{exit_part}")

        if is_failure:
            detail_text = bash_stderr or event.content
            if detail_text:
                preview_lines = detail_text.strip().splitlines()[:6]
                for detail_line in preview_lines:
                    self._writeln(f"    {RED}{detail_line[:120]}{RESET}")

        if self._in_flight_tools:
            self._render_in_flight_tools_transient()

    @listen
    def _on_subagent_started(self, event: SubagentTaskStartedEvent) -> None:
        self._close_active_stream_block()
        self._had_activity_before_text = True
        task_desc = ""
        if isinstance(event.payload, dict):
            task_desc = str(
                event.payload.get("task") or event.payload.get("question") or event.payload.get("prompt") or ""
            )[:72]
        suffix = f": {task_desc}" if task_desc else ""
        self._writeln(f"  {MAGENTA}🤖 subagent:{event.agent_name}{RESET}{DIM}{suffix}{RESET}")

    @listen
    def _on_subagent_finished(self, event: SubagentTaskFinishedEvent) -> None:
        self._close_active_stream_block()
        self._had_activity_before_text = True
        icon = f"{GREEN}✓{RESET}" if event.success else f"{RED}✗{RESET}"
        self._writeln(f"  {icon} {MAGENTA}subagent:{event.agent_name}{RESET}")

    @listen
    def _on_compaction_started(self, event: CompactionStartedEvent) -> None:
        self._close_active_stream_block()
        self._info(f"Compacting context ({event.original_token_count:,} tokens)...")

    @listen
    def _on_compaction_completed(self, event: CompactionCompletedEvent) -> None:
        self._info(
            f"Context compacted: {event.previous_token_count:,} → {event.new_token_count:,} "
            f"(-{event.tokens_reclaimed:,} reclaimed)"
        )

    @listen
    def _on_compaction_failed(self, event: CompactionFailedEvent) -> None:
        self._info(f"Compaction skipped: {event.reason}")

    @listen
    def _on_memory_association(self, event: MemoryAssociationEvent) -> None:
        self._close_active_stream_block()
        formatted = MemoryAssociationGenerator.format_association(event)
        self._writeln(f"  {DIM}{ITALIC}💡 {formatted}{RESET}")

    @listen
    def _on_model_switched(self, event: ModelSwitchedEvent) -> None:
        self._info(f"Active model: {event.model_id} ({event.context_window:,} ctx)")

    @listen
    def _on_retry(self, event: RetryEvent) -> None:
        self._close_active_stream_block()
        self._writeln(f"{YELLOW}🔄 {event.message} (retrying in {event.delay:.1f}s){RESET}")

    @listen
    def _on_error(self, event: ErrorEvent) -> None:
        self._close_active_stream_block()
        self._error(event.message)

    @listen
    def _on_auth_failed(self, event: AuthFailedEvent) -> None:
        self._close_active_stream_block()
        self._error(f"Authentication failed for {event.url}")
        self._spawn_task(self._prompt_api_key())

    # ── Interactive approval handlers (serialized on _approval_lock) ─────────

    async def _ask_yes_no(self, prompt_label: str) -> bool:
        try:
            answer = (await self._reader.read_line(prompt_label)).strip().lower()
        except (EOFError, KeyboardInterrupt):
            self._ensure_newline()
            return False
        return answer in ("y", "yes")

    @listen
    async def _on_tool_confirmation_request(self, event: ToolConfirmationRequestEvent) -> None:
        async with self._approval_lock:
            self._close_active_stream_block()
            self._clear_transient()
            reason = event.reason or explain_confirmation(self._session.config, event.tool_name, event.arguments)
            self._writeln(f"\n{YELLOW}{BOLD}Tool Approval Required:{RESET} {CYAN}{event.tool_name}{RESET}")
            if reason:
                self._writeln(f"{DIM}Why: {reason}{RESET}")

            lexer_name = "json"
            preview_body = event.arguments
            with contextlib.suppress(Exception):
                loaded = json.loads(event.arguments)
                if event.tool_name == "bash" and isinstance(loaded, dict) and loaded.get("command"):
                    preview_body = str(loaded["command"])
                    lexer_name = "bash"
                elif event.tool_name == "execute_code" and isinstance(loaded, dict) and loaded.get("code"):
                    # Show the formatted Python source, not the raw argument JSON.
                    preview_body = str(loaded["code"])
                    lexer_name = "python"
                else:
                    preview_body = json.dumps(loaded, indent=2)

            render_syntax_block(preview_body[:4000], lexer_name, self._out, line_numbers=True)
            approved = await self._ask_yes_no(f"Approve {event.tool_name}? [y/N]: ")
            self._render_in_flight_tools_transient()
            self._event_bus.publish(ToolConfirmationResponseEvent(request_id=event.request_id, approved=approved))

    @listen
    async def _on_edit_proposal(self, event: EditProposalEvent) -> None:
        async with self._approval_lock:
            self._close_active_stream_block()
            self._clear_transient()
            self._writeln(f"\n{YELLOW}{BOLD}Edit Proposal:{RESET} {CYAN}{event.file_path}{RESET}")
            render_syntax_block(event.diff, "diff", self._out)
            approved = await self._ask_yes_no(f"Apply edit to {event.file_path}? [y/N]: ")
            self._render_in_flight_tools_transient()
            self._event_bus.publish(EditApprovalEvent(request_id=event.request_id, approved=approved))

    @listen
    async def _on_write_proposal(self, event: WriteProposalEvent) -> None:
        async with self._approval_lock:
            self._close_active_stream_block()
            self._clear_transient()
            self._writeln(f"\n{YELLOW}{BOLD}Write Proposal (new file):{RESET} {CYAN}{event.file_path}{RESET}")
            render_syntax_block(event.content, lexer_for_path(event.file_path), self._out, line_numbers=True)
            approved = await self._ask_yes_no(f"Write {event.file_path}? [y/N]: ")
            self._render_in_flight_tools_transient()
            self._event_bus.publish(WriteApprovalEvent(request_id=event.request_id, approved=approved))

    @listen
    async def _on_append_proposal(self, event: AppendProposalEvent) -> None:
        async with self._approval_lock:
            self._close_active_stream_block()
            self._clear_transient()
            self._writeln(f"\n{YELLOW}{BOLD}Append Proposal:{RESET} {CYAN}{event.file_path}{RESET}")
            render_syntax_block(event.content, lexer_for_path(event.file_path), self._out, line_numbers=True)
            approved = await self._ask_yes_no(f"Append to {event.file_path}? [y/N]: ")
            self._render_in_flight_tools_transient()
            self._event_bus.publish(AppendApprovalEvent(request_id=event.request_id, approved=approved))

    @listen
    async def _on_python_exec_proposal(self, event: PythonExecProposalEvent) -> None:
        async with self._approval_lock:
            self._close_active_stream_block()
            self._clear_transient()
            self._writeln(f"\n{YELLOW}{BOLD}Python Execution Proposal:{RESET}")
            render_syntax_block(event.code, "python", self._out, line_numbers=True)
            approved = await self._ask_yes_no("Execute Python snippet? [y/N]: ")
            self._render_in_flight_tools_transient()
            self._event_bus.publish(PythonExecApprovalEvent(request_id=event.request_id, approved=approved))

    @listen
    async def _on_multiple_choice_request(self, event: MultipleChoiceRequestEvent) -> None:
        async with self._approval_lock:
            self._close_active_stream_block()
            self._clear_transient()

            selected_option: str | None = None
            menu_active = bool(getattr(sys.stdin, "isatty", lambda: False)())
            menu_choice: str | None = None
            if menu_active:
                menu_choice = await self._reader.read_choice(f"{BOLD}{CYAN}? {event.question}{RESET}", event.options)
            if menu_choice is not None:
                selected_option = menu_choice
            else:
                # Non-TTY stdin, or Escape dismissed the arrow menu:
                # fall back to the plain numbered prompt.
                self._writeln(f"\n{BOLD}{CYAN}? {event.question}{RESET}")
                for option_index, option_text in enumerate(event.options, start=1):
                    self._writeln(f"  {BOLD}{option_index}.{RESET} {option_text}")
                self._writeln(f"  {DIM}0. Cancel{RESET}")
                try:
                    raw_choice = (await self._reader.read_line(f"Select [1-{len(event.options)}, 0=cancel]: ")).strip()
                    if raw_choice and raw_choice != "0":
                        choice_number = int(raw_choice)
                        if 1 <= choice_number <= len(event.options):
                            selected_option = event.options[choice_number - 1]
                except (ValueError, EOFError, KeyboardInterrupt):
                    selected_option = None

            self._render_in_flight_tools_transient()
            self._event_bus.publish(
                MultipleChoiceResponseEvent(request_id=event.request_id, selected_option=selected_option)
            )
