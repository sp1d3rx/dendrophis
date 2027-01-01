"""AnsiApp — lightweight scrollback-native ANSI terminal interface for Dendrophis."""

from __future__ import annotations

import asyncio
import contextlib
import enum
import getpass
import json
import signal
import sys
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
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
    ContextUpdatedEvent,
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
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
    ToolResultEvent,
    WriteApprovalEvent,
    WriteProposalEvent,
    listen,
    set_event_bus,
    shutdown_global_event_bus,
)
from dendrophis.memory.association import MemoryAssociationGenerator
from dendrophis.permissions import explain_confirmation
from dendrophis.session.factory import SessionFactory
from dendrophis.ui.ansi.commands import SLASH_COMMAND_SPECS, AnsiCommands
from dendrophis.ui.ansi.input_reader import AnsiInputReader, resolve_at_file_references
from dendrophis.ui.ansi.stream_filter import _StreamTagFilter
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


def tool_confirmation_preview(tool_name: str, arguments: str) -> tuple[str, str]:
    """Pick the confirmation preview body and lexer for a tool call.

    Surfaces the executable payload raw (bash command, python code) so the
    human reviews what actually runs; everything else is pretty-printed JSON.
    Malformed arguments fall back to the raw string under the json lexer.
    """
    try:
        loaded = json.loads(arguments)
    except json.JSONDecodeError:
        return arguments, "json"
    if isinstance(loaded, dict):
        if tool_name == "bash" and loaded.get("command"):
            return str(loaded["command"]), "bash"
        if tool_name == "execute_code" and loaded.get("code"):
            return str(loaded["code"]), "python"
    return json.dumps(loaded, indent=2), "json"


class _StreamMode(enum.Enum):
    IDLE = "idle"
    REASONING = "reasoning"
    TEXT = "text"


@dataclass
class _StreamState:
    """All mutable per-turn streaming render state, owned in one place.

    Replaces loose flags on AnsiApp so mode transitions and their resets
    cannot drift apart; output writing stays in the app.
    """

    mode: _StreamMode = _StreamMode.IDLE
    had_activity_before_text: bool = False
    thought_started_at: float = 0.0
    thought_preview_chars: str = ""
    last_thought_update_at: float = 0.0
    pending_reasoning_newlines: int = 0
    deferred_midline_reasoning: list[str] = field(default_factory=list)

    def begin_turn(self) -> None:
        self.mode = _StreamMode.IDLE
        self.had_activity_before_text = False
        self.thought_started_at = 0.0
        self.thought_preview_chars = ""
        self.last_thought_update_at = 0.0
        self.pending_reasoning_newlines = 0
        self.deferred_midline_reasoning.clear()

    def enter_reasoning(self) -> None:
        self.mode = _StreamMode.REASONING
        self.thought_started_at = time.monotonic()
        self.thought_preview_chars = ""
        self.last_thought_update_at = 0.0
        self.pending_reasoning_newlines = 0

    def enter_text(self) -> None:
        self.mode = _StreamMode.TEXT

    def mark_activity(self) -> None:
        self.had_activity_before_text = True


class AnsiApp(AnsiCommands):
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
        self._cancelled_confirmation_ids: deque[str] = deque(maxlen=64)
        self._active_approval_request_id: str | None = None
        self._startup_info_task: asyncio.Task[None] | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._tag_filter = _StreamTagFilter()
        self._md_streamer = AnsiMarkdownStreamer(enabled=True)

        # Stream formatting state (per-turn render state lives in _stream_state)
        self._streaming = False
        self._at_line_start: bool = True
        self._transient_active: bool = False
        self._stream_state = _StreamState()

        # Active in-flight tools for transient 1-line status
        # (tool_name, arg_summary, tool_call_id) — id may be empty for legacy emitters.
        self._in_flight_tools: list[tuple[str, str, str]] = []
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

    def _request_web_quit(self) -> None:
        """Quit request from the web UI quit button: same path as double Ctrl+C."""
        self._should_exit = True
        self._reader.abort()
        if self._pending_read_task is not None and not self._pending_read_task.done():
            self._pending_read_task.cancel()

    def _install_sigint_handler(self, running_loop: asyncio.AbstractEventLoop) -> None:
        def _handle_sigint() -> None:
            if self._streaming or self._session.is_streaming():
                self._streaming = False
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
                from dendrophis.web import EventBridge, WebObservabilityServer, llm_settings_snapshot

                self._web_bridge = EventBridge(
                    history_size=200,
                    initial_model=self._session.config.llm.model,
                    context_limit=self._session.config.llm.context_limit,
                )
                self._web_bridge.attach_event_bus(self._event_bus)
                self._web_bridge.set_settings_provider(lambda: llm_settings_snapshot(self._session.config.llm))
                self._web_bridge.set_config_session(self._session)
                self._web_server = WebObservabilityServer(
                    bridge=self._web_bridge,
                    host="127.0.0.1",
                    port=self._web_port,
                    on_quit=self._request_web_quit,
                )
                self._web_server.start_background()
                self._info(f"Web observability running at http://localhost:{self._web_port}")
            except Exception as web_error:
                self._error(f"Failed to start web observability server: {web_error}")

        if not self._session.config.llm.base_url:
            await self._prompt_endpoint()

        if not self._session.config.llm.model:
            await self._safe_fetch_models()
            await self._handle_slash_command("/model")
        else:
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
                # Resume replaces the context, so re-inject the scout directive
                # (in place, replacing any stale copy from the saved session).
                self._session.load_project_primer()
                self._session.inject_primer_files()
                self._event_bus.publish(
                    ContextUpdatedEvent(
                        token_count=self._session.context.token_count,
                        token_pct=self._session.context.token_pct,
                        turn_count=self._session.context.get_turn_count(),
                        full_chat_restored=False,
                    )
                )
            else:
                self._error(f"Failed to load session: {self._session_path}")
        else:
            primer_info = self._session.load_project_primer()
            if primer_info:
                self._session.inject_primer_files()
                self._event_bus.publish(
                    ContextUpdatedEvent(
                        token_count=self._session.context.token_count,
                        token_pct=self._session.context.token_pct,
                        turn_count=self._session.context.get_turn_count(),
                        full_chat_restored=False,
                    )
                )
                self._info(
                    f"Scout loaded the primer with {primer_info['file_count']} files tracked, "
                    "and is tracking new/updated files."
                )
                self._info(f"Primer loaded from: {primer_info['primer_path']}")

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
        # LLMClient.fetch_models already degrades to the offline catalog and logs
        # its own failures. This wrapper only guards against unexpected defects in
        # the session-side reconciliation (context-limit matching, cache flags),
        # which should stay visible in the debug log rather than kill startup.
        try:
            await self._session.fetch_models()
        except Exception as fetch_error:
            self._on_debug_log(f"model list reconciliation failed: {fetch_error}")

    async def _prompt_endpoint(self) -> None:
        async with self._approval_lock:
            self._writeln(f"{YELLOW}No LLM endpoint configured.{RESET}")
            entered_url = (
                await self._reader.read_line("Enter OpenAI-compatible base URL (e.g. http://localhost:11434/v1): ")
            ).strip()
            if not entered_url:
                return
            is_stdin_tty = bool(getattr(sys.stdin, "isatty", lambda: False)())
            if is_stdin_tty and self._reader._input_fn is input:
                entered_key = (
                    await asyncio.to_thread(getpass.getpass, "Enter API key (blank for local servers): ")
                ).strip()
            else:
                entered_key = (await self._reader.read_line("Enter API key (blank for local servers): ")).strip()
            self._session.set_endpoint(entered_url, entered_key)
            self._info("Endpoint saved to config.")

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
            with contextlib.suppress(BaseException):
                await self._startup_info_task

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

            # Any completed prompt submission/empty Enter disarms the pending second-Ctrl+C exit.
            self._sigint_pending = False
            stripped_input = raw_input.strip()
            if not stripped_input:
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
                self._streaming = False
                self._session.cancel_streaming()
                self._close_active_stream_block()
                self._in_flight_tools.clear()
                self._ensure_newline()
                self._writeln(f"{YELLOW}^C Interrupted.{RESET}")

    # ── Slash commands (driven by SLASH_COMMAND_SPECS) ───────────────────────

    # ── EventBus listeners (streaming, tools, stats, approvals) ──────────────

    def _render_in_flight_tools_transient(self) -> None:
        if not self._in_flight_tools or not self._is_tty():
            return
        if len(self._in_flight_tools) == 1:
            tool_name, summary_str, _ = self._in_flight_tools[0]
            summary_part = f" {CYAN}{summary_str}{RESET}" if summary_str else ""
            self._write_transient(f"  {DIM}⚙ {tool_name}{RESET}{summary_part}")
            return
        unique_names = list(dict.fromkeys(name for name, _, _ in self._in_flight_tools))
        names_preview = ", ".join(unique_names[:3])
        self._write_transient(f"  {DIM}⚙ Running {len(self._in_flight_tools)} tools ({names_preview})…{RESET}")

    def _close_active_stream_block(self) -> None:
        stream_state = self._stream_state
        if stream_state.mode is _StreamMode.REASONING:
            if self._show_thoughts:
                self._write(RESET)
                self._ensure_newline()
            else:
                elapsed = max(0.0, time.monotonic() - stream_state.thought_started_at)
                self._clear_transient()
                if stream_state.thought_preview_chars.strip():
                    self._writeln(f"  {DIM}💭 Thought ({elapsed:.1f}s){RESET}")
            stream_state.pending_reasoning_newlines = 0
            stream_state.thought_preview_chars = ""
            stream_state.mode = _StreamMode.IDLE
            stream_state.mark_activity()
        elif stream_state.mode is _StreamMode.TEXT:
            flushed_md = self._md_streamer.flush()
            if flushed_md:
                self._write(flushed_md)
            self._md_streamer.reset()
            self._write(RESET)
            self._ensure_newline()
            stream_state.mode = _StreamMode.IDLE
            stream_state.mark_activity()
            if stream_state.deferred_midline_reasoning:
                deferred_chunks = list(stream_state.deferred_midline_reasoning)
                stream_state.deferred_midline_reasoning.clear()
                if self._show_thoughts:
                    for deferred_chunk in deferred_chunks:
                        self._emit_reasoning_chunk(deferred_chunk)
                    if stream_state.mode is _StreamMode.REASONING:
                        self._write(RESET)
                        self._ensure_newline()
                        stream_state.pending_reasoning_newlines = 0
                        stream_state.thought_preview_chars = ""
                        stream_state.mode = _StreamMode.IDLE
                        stream_state.mark_activity()

    def _emit_reasoning_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        stream_state = self._stream_state
        # Protect active mid-line prose against out-of-order late reasoning_content flushes (e.g. oMLX)
        if stream_state.mode is _StreamMode.TEXT and (self._md_streamer.has_pending_line or not self._at_line_start):
            if self._show_thoughts:
                stream_state.deferred_midline_reasoning.append(chunk)
            return
        if stream_state.mode is not _StreamMode.REASONING:
            stripped_leading = chunk.lstrip("\r\n ")
            if not stripped_leading:
                return
            self._close_active_stream_block()
            stream_state.enter_reasoning()
            chunk = stripped_leading
            if self._show_thoughts:
                self._ensure_newline()
                self._write(f"{DIM}{ITALIC}💭 ")

        if not self._show_thoughts:
            stream_state.thought_preview_chars = (
                stream_state.thought_preview_chars + " " + " ".join(chunk.split())
            ).strip()
            if len(stream_state.thought_preview_chars) > 160:
                stream_state.thought_preview_chars = stream_state.thought_preview_chars[-160:]
            now = time.monotonic()
            if now - stream_state.last_thought_update_at >= 0.06:
                stream_state.last_thought_update_at = now
                elapsed = now - stream_state.thought_started_at
                tail_snippet = stream_state.thought_preview_chars[-64:]
                self._write_transient(f"  {DIM}{ITALIC}💭 Thinking ({elapsed:.1f}s) — {tail_snippet}{RESET}")
            return

        # Full thoughts mode: buffer trailing newlines so closing </think> never leaves 5 blank lines
        stream_state = self._stream_state
        output_pieces: list[str] = []
        for character in chunk:
            if character == "\r":
                continue
            if character == "\n":
                stream_state.pending_reasoning_newlines += 1
            else:
                if stream_state.pending_reasoning_newlines > 0:
                    newline_count = min(stream_state.pending_reasoning_newlines, 2)
                    output_pieces.append("\n" * newline_count)
                    stream_state.pending_reasoning_newlines = 0
                output_pieces.append(character)

        if output_pieces:
            self._write(f"{DIM}{ITALIC}{''.join(output_pieces)}{RESET}")

    def _emit_text_chunk(self, chunk: str) -> None:
        if not chunk:
            return
        stream_state = self._stream_state
        if stream_state.mode is _StreamMode.REASONING:
            self._close_active_stream_block()
        if stream_state.mode is not _StreamMode.TEXT:
            stripped_start = chunk.lstrip("\r\n")
            if not stripped_start:
                return
            if stream_state.had_activity_before_text:
                self._writeln()
            stream_state.enter_text()
            self._md_streamer.reset()
            chunk = stripped_start

        styled_output = self._md_streamer.feed(chunk)
        if styled_output:
            self._write(styled_output)

    @listen
    def _on_streaming_started(self, event: StreamingStartedEvent) -> None:
        self._streaming = True
        self._stream_state.begin_turn()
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
        self._stream_state.mark_activity()
        arg_summary = format_ansi_tool_summary(event.tool_name, event.arguments)
        self._in_flight_tools.append((event.tool_name, arg_summary, event.tool_call_id))
        if self._is_tty():
            self._render_in_flight_tools_transient()
        else:
            summary_part = f" {CYAN}{arg_summary}{RESET}" if arg_summary else ""
            desc_part = f" {DIM}— {event.description}{RESET}" if event.description else ""
            self._writeln(f"  {DIM}⚙ {event.tool_name}{RESET}{summary_part}{desc_part}")

    @listen
    def _on_tool_result(self, event: ToolResultEvent) -> None:
        self._close_active_stream_block()
        self._stream_state.mark_activity()
        self._clear_transient()

        arg_summary = format_ansi_tool_summary(event.name, event.arguments)
        if event.tool_call_id:
            # Unambiguous pairing: parallel identical calls share name+arguments,
            # so string matching alone would pop the wrong entry.
            for item_index, (_, _, running_call_id) in enumerate(self._in_flight_tools):
                if running_call_id == event.tool_call_id:
                    self._in_flight_tools.pop(item_index)
                    break
            else:
                self._pop_newest_in_flight_tool(event.name, arg_summary)
        else:
            self._pop_newest_in_flight_tool(event.name, arg_summary)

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
    def _on_tool_execution_finished(self, event: ToolExecutionFinishedEvent) -> None:
        """Remove failed tools that may never emit a matching ToolResultEvent."""
        if event.success:
            return
        if event.tool_call_id:
            for item_index, (_, _, running_call_id) in enumerate(self._in_flight_tools):
                if running_call_id == event.tool_call_id:
                    self._in_flight_tools.pop(item_index)
                    break
            else:
                self._pop_newest_in_flight_tool(event.tool_name, "")
        else:
            self._pop_newest_in_flight_tool(event.tool_name, "")
        if self._in_flight_tools:
            self._render_in_flight_tools_transient()
        else:
            self._clear_transient()

    def _pop_newest_in_flight_tool(self, tool_name: str, arg_summary: str) -> None:
        """Fallback pairing for legacy events without tool_call_id: newest exact match, then name."""
        for item_index in range(len(self._in_flight_tools) - 1, -1, -1):
            running_name, running_summary, _ = self._in_flight_tools[item_index]
            if running_name == tool_name and running_summary == arg_summary:
                self._in_flight_tools.pop(item_index)
                return
        for item_index in range(len(self._in_flight_tools) - 1, -1, -1):
            if self._in_flight_tools[item_index][0] == tool_name:
                self._in_flight_tools.pop(item_index)
                return

    @listen
    def _on_subagent_started(self, event: SubagentTaskStartedEvent) -> None:
        self._close_active_stream_block()
        self._stream_state.mark_activity()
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
        self._stream_state.mark_activity()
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

    def _record_cancelled_confirmation(self, request_id: str) -> None:
        if request_id not in self._cancelled_confirmation_ids:
            self._cancelled_confirmation_ids.append(request_id)

    def _consume_cancelled_confirmation(self, request_id: str | None) -> bool:
        if request_id is None:
            return False
        if request_id in self._cancelled_confirmation_ids:
            self._cancelled_confirmation_ids.remove(request_id)
            return True
        return False

    @listen
    def _on_tool_confirmation_cancelled(self, event: ToolConfirmationCancelledEvent) -> None:
        self._record_cancelled_confirmation(event.request_id)
        if self._active_approval_request_id == event.request_id:
            self._reader.abort()

    async def _request_approval(
        self,
        *,
        request_id: str | None = None,
        title: str,
        subtitle: str = "",
        body_text: str,
        lexer_name: str,
        prompt_label: str,
        show_line_numbers: bool = True,
        response_factory: Callable[[bool], Any],
    ) -> None:
        """Shared approval flow: serialized prompt, syntax-highlighted body, yes/no, response event.

        Every interactive confirmation routes through here so the lock ordering,
        transient-line handling, and response publishing can never drift between
        tool/edit/write/append/exec proposals.
        """
        if self._consume_cancelled_confirmation(request_id):
            return
        async with self._approval_lock:
            if self._consume_cancelled_confirmation(request_id):
                return
            self._active_approval_request_id = request_id
            try:
                self._close_active_stream_block()
                self._clear_transient()
                self._writeln(f"\n{YELLOW}{BOLD}{title}:{RESET} {CYAN}{subtitle}{RESET}")
                render_syntax_block(body_text, lexer_name, self._out, line_numbers=show_line_numbers)
                approved = await self._ask_yes_no(prompt_label)
            finally:
                self._active_approval_request_id = None
            self._render_in_flight_tools_transient()
            if self._consume_cancelled_confirmation(request_id):
                return
            self._event_bus.publish(response_factory(approved))

    @listen
    async def _on_tool_confirmation_request(self, event: ToolConfirmationRequestEvent) -> None:
        if self._consume_cancelled_confirmation(event.request_id):
            return
        async with self._approval_lock:
            if self._consume_cancelled_confirmation(event.request_id):
                return
            self._active_approval_request_id = event.request_id
            try:
                self._close_active_stream_block()
                self._clear_transient()
                reason = event.reason or explain_confirmation(self._session.config, event.tool_name, event.arguments)
                self._writeln(f"\n{YELLOW}{BOLD}Tool Approval Required:{RESET} {CYAN}{event.tool_name}{RESET}")
                if reason:
                    self._writeln(f"{DIM}Why: {reason}{RESET}")

                preview_body, lexer_name = tool_confirmation_preview(event.tool_name, event.arguments)

                render_syntax_block(preview_body[:4000], lexer_name, self._out, line_numbers=True)
                approved = await self._ask_yes_no(f"Approve {event.tool_name}? [y/N]: ")
            finally:
                self._active_approval_request_id = None
            self._render_in_flight_tools_transient()
            if self._consume_cancelled_confirmation(event.request_id):
                return
            self._event_bus.publish(ToolConfirmationResponseEvent(request_id=event.request_id, approved=approved))

    @listen
    async def _on_edit_proposal(self, event: EditProposalEvent) -> None:
        await self._request_approval(
            request_id=event.request_id,
            title="Edit Proposal",
            subtitle=event.file_path,
            body_text=event.diff,
            lexer_name="diff",
            show_line_numbers=False,
            prompt_label=f"Apply edit to {event.file_path}? [y/N]: ",
            response_factory=lambda approved: EditApprovalEvent(request_id=event.request_id, approved=approved),
        )

    @listen
    async def _on_write_proposal(self, event: WriteProposalEvent) -> None:
        await self._request_approval(
            request_id=event.request_id,
            title="Write Proposal (new file)",
            subtitle=event.file_path,
            body_text=event.content,
            lexer_name=lexer_for_path(event.file_path),
            prompt_label=f"Write {event.file_path}? [y/N]: ",
            response_factory=lambda approved: WriteApprovalEvent(request_id=event.request_id, approved=approved),
        )

    @listen
    async def _on_append_proposal(self, event: AppendProposalEvent) -> None:
        await self._request_approval(
            request_id=event.request_id,
            title="Append Proposal",
            subtitle=event.file_path,
            body_text=event.content,
            lexer_name=lexer_for_path(event.file_path),
            prompt_label=f"Append to {event.file_path}? [y/N]: ",
            response_factory=lambda approved: AppendApprovalEvent(request_id=event.request_id, approved=approved),
        )

    @listen
    async def _on_python_exec_proposal(self, event: PythonExecProposalEvent) -> None:
        await self._request_approval(
            request_id=event.request_id,
            title="Python Execution Proposal",
            body_text=event.code,
            lexer_name="python",
            prompt_label="Execute Python snippet? [y/N]: ",
            response_factory=lambda approved: PythonExecApprovalEvent(request_id=event.request_id, approved=approved),
        )

    @listen
    async def _on_multiple_choice_request(self, event: MultipleChoiceRequestEvent) -> None:
        if self._consume_cancelled_confirmation(event.request_id):
            return
        async with self._approval_lock:
            if self._consume_cancelled_confirmation(event.request_id):
                return
            self._active_approval_request_id = event.request_id
            try:
                self._close_active_stream_block()
                self._clear_transient()

                selected_option: str | None = None
                if self._reader.supports_choice_menu():
                    selected_option = await self._reader.read_choice(
                        f"{BOLD}{CYAN}? {event.question}{RESET}", event.options
                    )
                else:
                    # Non-TTY stdin or injected input_fn: use plain numbered prompt.
                    self._writeln(f"\n{BOLD}{CYAN}? {event.question}{RESET}")
                    for option_index, option_text in enumerate(event.options, start=1):
                        self._writeln(f"  {BOLD}{option_index}.{RESET} {option_text}")
                    self._writeln(f"  {DIM}0. Cancel{RESET}")
                    try:
                        raw_choice = (
                            await self._reader.read_line(f"Select [1-{len(event.options)}, 0=cancel]: ")
                        ).strip()
                        if raw_choice and raw_choice != "0":
                            choice_number = int(raw_choice)
                            if 1 <= choice_number <= len(event.options):
                                selected_option = event.options[choice_number - 1]
                    except (ValueError, EOFError, KeyboardInterrupt):
                        selected_option = None
            finally:
                self._active_approval_request_id = None

            self._render_in_flight_tools_transient()
            if self._consume_cancelled_confirmation(event.request_id):
                return
            self._event_bus.publish(
                MultipleChoiceResponseEvent(request_id=event.request_id, selected_option=selected_option)
            )
