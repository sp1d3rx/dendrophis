"""Headless runtime — web observability UI only, approvals in the terminal.

Run with ``dendrophis --headless``. No Textual or ANSI frontend starts: the
session, event bus, and web server carry the whole product. Chat, slash
commands, and interrupt all travel through the EventBus, so the browser
client needs nothing but the bridge. Tool approvals have no browser UI yet,
so they are surfaced as ANSI yes/no prompts on the controlling terminal and
answered there — the same proposal/response event contract the TUI modal and
the ANSI frontend use.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import dataclasses
import enum
import signal
import sys
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from dendrophis.events import (
    AppendApprovalEvent,
    AppendProposalEvent,
    AuthFailedEvent,
    ContextUpdatedEvent,
    DoneEvent,
    EditApprovalEvent,
    EditProposalEvent,
    ErrorEvent,
    EventBus,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    PythonExecApprovalEvent,
    PythonExecProposalEvent,
    SendMessageRequest,
    StreamingStartedEvent,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
    ToolExecutionStartedEvent,
    WriteApprovalEvent,
    WriteProposalEvent,
    set_event_bus,
    shutdown_global_event_bus,
)
from dendrophis.permissions import explain_confirmation
from dendrophis.session.factory import SessionFactory
from dendrophis.ui.ansi.app import tool_confirmation_preview
from dendrophis.ui.ansi.styles import BOLD, CYAN, DIM, RESET, YELLOW, render_syntax_block
from dendrophis.ui.common import lexer_for_path
from dendrophis.ui.program_status import (
    ProgramStatusEmitter,
    ProgramStatusKind,
    ProgramStatusState,
)
from dendrophis.web import EventBridge, WebObservabilityServer, llm_settings_snapshot

if TYPE_CHECKING:
    from dendrophis.config.loader import ConfigLoader


def _parse_yes_no(answer_line: str) -> bool:
    """Interpret a stdin answer line as a boolean approval."""
    return answer_line.strip().lower() in ("y", "yes")


def _parse_choice(answer_line: str, options: list[str]) -> str | None:
    """Interpret a stdin answer line as a 1-based option index."""
    try:
        choice = int(answer_line.strip())
    except ValueError:
        return None
    if 1 <= choice <= len(options):
        return options[choice - 1]
    return None


def _debug_line(message: str) -> None:
    """Headless debug sink: stderr only, never the chat stream."""
    print(f"[DEBUG] {message}", file=sys.stderr)


class _PromptChannel(enum.Enum):
    """Explicit outcome channel for an approval or multiple-choice prompt."""

    WEB = "web"
    TERMINAL = "terminal"
    CANCELLED = "cancelled"


@dataclasses.dataclass(frozen=True, slots=True)
class _PromptResult:
    """Result returned by ``HeadlessApprovalListener._prompt_for_answer``."""

    channel: _PromptChannel
    value: Any = None


class HeadlessStdinRouter:
    """Single-reader stdin dispatcher shared between approvals and chat input.

    Reads lines from ``input_stream`` on one daemon thread so approval prompts
    and incoming work (e.g. ``hc send`` in Herdr) never compete for stdin.
    When an approval listener is waiting for a terminal answer, the next line
    resolves that prompt; otherwise non-empty lines are published as
    ``SendMessageRequest`` events on the bus.
    """

    def __init__(
        self,
        event_bus: EventBus,
        input_stream: Any | None = None,
        *,
        running_loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._input_stream = input_stream if input_stream is not None else sys.stdin
        self._loop = running_loop if running_loop is not None else asyncio.get_running_loop()
        self._lock = threading.Lock()
        self._stopped = False
        self._prompt_consumer: Callable[[str | None], bool] | None = None
        self._reader_thread: threading.Thread | None = None

    def start(self) -> None:
        """Start the background stdin reader thread if not already running."""
        with self._lock:
            if self._reader_thread is not None or self._stopped:
                return
            self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
            self._reader_thread.start()

    def close(self) -> None:
        """Stop accepting further stdin lines and release any prompt consumer."""
        with self._lock:
            self._stopped = True
            self._prompt_consumer = None

    def register_prompt_consumer(self, consumer: Callable[[str | None], bool]) -> None:
        """Route the next stdin line to ``consumer`` instead of chat."""
        with self._lock:
            self._prompt_consumer = consumer

    def clear_prompt_consumer(self, consumer: Callable[[str | None], bool]) -> None:
        """Unregister ``consumer`` if it is still the active prompt waiter."""
        with self._lock:
            if self._prompt_consumer is consumer:
                self._prompt_consumer = None

    def dispatch_line(self, raw_line: str | None) -> bool:
        """Route one stdin line (or ``None`` on EOF). Returns False on EOF/stop."""
        with self._lock:
            if self._stopped:
                return False
            consumer = self._prompt_consumer
            if consumer is not None:
                self._prompt_consumer = None
        if consumer is not None:
            consumed = consumer(raw_line)
            if consumed:
                return raw_line is not None
        if raw_line is None:
            return False
        message_text = raw_line.strip()
        if message_text:
            self._event_bus.publish(SendMessageRequest(text=message_text))
        return True

    def _read_loop(self) -> None:
        while True:
            with self._lock:
                if self._stopped:
                    return
            try:
                raw_line = self._input_stream.readline()
            except (EOFError, KeyboardInterrupt, OSError, ValueError):
                raw_line = ""
            if raw_line == "":
                self.dispatch_line(None)
                return
            if not self.dispatch_line(raw_line.rstrip("\r\n")):
                return


class HeadlessApprovalListener:
    """Terminal-side approval gate for headless mode.

    Subscribes to every proposal event the session can raise, serializes
    prompts on one lock (two concurrent approvals must never interleave on
    stdout), renders the same syntax-highlighted preview the ANSI frontend
    uses, and publishes the matching response event. Cancellation events
    arriving mid-prompt suppress the response so a cancelled tool does not
    linger in the pending map.
    """

    def __init__(
        self,
        event_bus: EventBus,
        config: Any,
        web_gate: Callable[[], bool] | None = None,
        stdin_router: HeadlessStdinRouter | None = None,
    ) -> None:
        self._event_bus = event_bus
        self._config = config
        # Optional predicate: when True (a browser client is attached),
        # approvals wait for the web UI answer only — no terminal prompt.
        # Falls back to stdin when no client is connected so nothing hangs.
        self._web_gate = web_gate
        self._stdin_router = stdin_router
        self._approval_lock = asyncio.Lock()
        self._loop = asyncio.get_running_loop()
        self._cancelled_confirmation_ids: collections.deque[str] = collections.deque(maxlen=128)
        # request_id -> future resolved when the answer arrives via the web UI
        # instead of stdin; lets a terminal prompt stand down when the browser
        # answered first. The abandoned stdin thread lingers until Enter, which
        # is harmless: its result is discarded.
        self._pending_prompts: dict[str, asyncio.Future] = {}
        self._subscriptions = [
            event_bus.subscribe(ToolConfirmationRequestEvent, self._on_tool_confirmation_request),
            event_bus.subscribe(EditProposalEvent, self._on_edit_proposal),
            event_bus.subscribe(WriteProposalEvent, self._on_write_proposal),
            event_bus.subscribe(AppendProposalEvent, self._on_append_proposal),
            event_bus.subscribe(PythonExecProposalEvent, self._on_python_exec_proposal),
            event_bus.subscribe(MultipleChoiceRequestEvent, self._on_multiple_choice_request),
            event_bus.subscribe(ToolConfirmationCancelledEvent, self._on_tool_confirmation_cancelled),
            event_bus.subscribe(AuthFailedEvent, self._on_auth_failed),
            # Web-UI answers resolve the matching pending terminal prompt.
            event_bus.subscribe(EditApprovalEvent, self._on_response_event(lambda event: event.approved)),
            event_bus.subscribe(WriteApprovalEvent, self._on_response_event(lambda event: event.approved)),
            event_bus.subscribe(AppendApprovalEvent, self._on_response_event(lambda event: event.approved)),
            event_bus.subscribe(PythonExecApprovalEvent, self._on_response_event(lambda event: event.approved)),
            event_bus.subscribe(ToolConfirmationResponseEvent, self._on_response_event(lambda event: event.approved)),
            event_bus.subscribe(
                MultipleChoiceResponseEvent, self._on_response_event(lambda event: event.selected_option)
            ),
        ]

    def close(self) -> None:
        """Unsubscribe every handler and cancel pending prompt futures."""
        for subscription in self._subscriptions:
            with contextlib.suppress(Exception):
                subscription.unsubscribe()
        self._subscriptions.clear()
        pending_futures = list(self._pending_prompts.values())
        self._pending_prompts.clear()
        self._cancelled_confirmation_ids.clear()
        for pending_future in pending_futures:
            self._cancel_future_safely(pending_future)

    def _cancel_future_safely(self, pending_future: asyncio.Future) -> None:
        """Cancel a pending future on its owning loop if still open."""
        if pending_future.done():
            return
        if self._loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            if self._loop.is_running():
                try:
                    running_loop = asyncio.get_running_loop()
                except RuntimeError:
                    running_loop = None
                if running_loop is self._loop:
                    pending_future.cancel()
                else:
                    self._loop.call_soon_threadsafe(pending_future.cancel)
            else:
                pending_future.cancel()

    # ── Prompt primitives ──────────────────────────────────────────────────

    def _on_response_event(self, value_getter: Any):
        """Build a handler that resolves the pending prompt for an answered request."""

        def handler(event: Any) -> None:
            pending_future = self._pending_prompts.get(event.request_id)
            if pending_future is not None and not pending_future.done() and not self._loop.is_closed():
                # Sync handlers run on bus worker threads; only the owning
                # loop may wake the future.
                with contextlib.suppress(RuntimeError):
                    self._loop.call_soon_threadsafe(self._set_future_result, pending_future, value_getter(event))

        return handler

    @staticmethod
    def _set_future_result(future: asyncio.Future, value: Any) -> None:
        """Set a future's result, ignoring races where it is already done."""
        if not future.done():
            future.set_result(value)

    async def _read_stdin_line(self, prompt_label: str, running_loop: asyncio.AbstractEventLoop) -> str | None:
        """Read one stdin line via the shared router (or a daemon thread).

        Uses a daemon thread when no router is wired so an abandoned prompt
        never holds the process open at exit.
        """
        if self._stdin_router is not None:
            print(prompt_label, end="", flush=True)
            line_future: asyncio.Future[str | None] = running_loop.create_future()

            def consume_line(answer_line: str | None) -> bool:
                if line_future.done() or running_loop.is_closed():
                    return False
                with contextlib.suppress(RuntimeError):
                    running_loop.call_soon_threadsafe(self._set_future_result, line_future, answer_line)
                return True

            self._stdin_router.register_prompt_consumer(consume_line)
            try:
                return await line_future
            finally:
                self._stdin_router.clear_prompt_consumer(consume_line)

        line_future = running_loop.create_future()

        def stdin_reader() -> None:
            try:
                line = input(prompt_label)
            except (EOFError, KeyboardInterrupt):
                line = None
            if not running_loop.is_closed():
                with contextlib.suppress(RuntimeError):
                    running_loop.call_soon_threadsafe(self._set_future_result, line_future, line)

        threading.Thread(target=stdin_reader, daemon=True).start()
        return await line_future

    async def _prompt_for_answer(
        self,
        request_id: str | None,
        prompt_label: str,
        parse_answer: Any,
        *,
        default_on_eof: Any = False,
    ) -> _PromptResult:
        """Wait for stdin or a web-UI response, whichever lands first.

        Returns a ``_PromptResult`` distinguishing web UI answers (already
        published on the bus), terminal answers (must be published by caller),
        and cancelled prompts.
        """
        running_loop = asyncio.get_running_loop()
        answer_future = running_loop.create_future()
        if request_id:
            self._pending_prompts[request_id] = answer_future
        if self._web_gate is not None and self._web_gate():
            # A browser client is attached: wait for the web UI answer only.
            print(f"\n{DIM}(waiting for web UI answer…){RESET}")
            try:
                web_value = await answer_future
                return _PromptResult(_PromptChannel.WEB, web_value)
            except asyncio.CancelledError:
                return _PromptResult(_PromptChannel.CANCELLED)
            finally:
                if request_id:
                    self._pending_prompts.pop(request_id, None)
        input_task = asyncio.create_task(self._read_stdin_line(prompt_label, running_loop))
        try:
            # asyncio.wait accepts futures directly; no wrapper task needed.
            done_tasks, _pending_tasks = await asyncio.wait(
                {input_task, answer_future}, return_when=asyncio.FIRST_COMPLETED
            )
            if answer_future in done_tasks:
                if answer_future.cancelled():
                    return _PromptResult(_PromptChannel.CANCELLED)
                print(f"\n{DIM}(answered in web UI){RESET}")
                return _PromptResult(_PromptChannel.WEB, answer_future.result())
            answer_line = input_task.result()
            if answer_line is None:
                return _PromptResult(_PromptChannel.TERMINAL, default_on_eof)
            return _PromptResult(_PromptChannel.TERMINAL, parse_answer(answer_line))
        finally:
            if not input_task.done():
                input_task.cancel()
            if request_id:
                self._pending_prompts.pop(request_id, None)

    def _consume_cancelled(self, request_id: str | None) -> bool:
        """True when a cancellation for this request was pending (and consumed)."""
        if request_id is not None and request_id in self._cancelled_confirmation_ids:
            with contextlib.suppress(ValueError):
                self._cancelled_confirmation_ids.remove(request_id)
            return True
        return False

    async def _request_approval(
        self,
        *,
        request_id: str | None,
        title: str,
        subtitle: str = "",
        body_text: str,
        lexer_name: str,
        prompt_label: str,
        show_line_numbers: bool = True,
        response_factory: Any = None,
    ) -> None:
        """Shared approval flow: serialized prompt, preview, yes/no, response event."""
        if self._consume_cancelled(request_id):
            return
        async with self._approval_lock:
            if self._consume_cancelled(request_id):
                return
            print(f"\n{YELLOW}{BOLD}{title}:{RESET} {CYAN}{subtitle}{RESET}")
            render_syntax_block(body_text[:4000], lexer_name, sys.stdout, line_numbers=show_line_numbers)
            prompt_result = await self._prompt_for_answer(request_id, prompt_label, _parse_yes_no, default_on_eof=False)
            if self._consume_cancelled(request_id) or prompt_result.channel != _PromptChannel.TERMINAL:
                return
            if response_factory is not None:
                self._event_bus.publish(response_factory(prompt_result.value))

    # ── Event handlers ─────────────────────────────────────────────────────

    async def _on_tool_confirmation_request(self, event: ToolConfirmationRequestEvent) -> None:
        if self._consume_cancelled(event.request_id):
            return
        async with self._approval_lock:
            if self._consume_cancelled(event.request_id):
                return
            reason = event.reason or explain_confirmation(self._config, event.tool_name, event.arguments)
            print(f"\n{YELLOW}{BOLD}Tool Approval Required:{RESET} {CYAN}{event.tool_name}{RESET}")
            if reason:
                print(f"{DIM}Why: {reason}{RESET}")
            preview_body, lexer_name = tool_confirmation_preview(event.tool_name, event.arguments)
            render_syntax_block(preview_body[:4000], lexer_name, sys.stdout, line_numbers=True)
            prompt_result = await self._prompt_for_answer(
                event.request_id,
                f"Approve {event.tool_name}? [y/N]: ",
                _parse_yes_no,
                default_on_eof=False,
            )
            if self._consume_cancelled(event.request_id) or prompt_result.channel != _PromptChannel.TERMINAL:
                return
            self._event_bus.publish(
                ToolConfirmationResponseEvent(request_id=event.request_id, approved=prompt_result.value)
            )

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

    async def _on_python_exec_proposal(self, event: PythonExecProposalEvent) -> None:
        await self._request_approval(
            request_id=event.request_id,
            title="Python Execution Proposal",
            body_text=event.code,
            lexer_name="python",
            prompt_label="Execute Python snippet? [y/N]: ",
            response_factory=lambda approved: PythonExecApprovalEvent(request_id=event.request_id, approved=approved),
        )

    async def _on_multiple_choice_request(self, event: MultipleChoiceRequestEvent) -> None:
        """Numbered menu prompt; an out-of-range or empty answer means no choice."""
        if self._consume_cancelled(event.request_id):
            return
        async with self._approval_lock:
            if self._consume_cancelled(event.request_id):
                return
            print(f"\n{BOLD}{CYAN}? {event.question}{RESET}")
            for option_index, option_text in enumerate(event.options, start=1):
                print(f"  {option_index}) {option_text}")
            prompt_result = await self._prompt_for_answer(
                event.request_id,
                "Select [1-N]: ",
                lambda line: _parse_choice(line, event.options),
                default_on_eof=None,
            )
            if self._consume_cancelled(event.request_id) or prompt_result.channel != _PromptChannel.TERMINAL:
                return
            self._event_bus.publish(
                MultipleChoiceResponseEvent(request_id=event.request_id, selected_option=prompt_result.value)
            )

    async def _on_tool_confirmation_cancelled(self, event: ToolConfirmationCancelledEvent) -> None:
        self._cancelled_confirmation_ids.append(event.request_id)
        pending_future = self._pending_prompts.get(event.request_id)
        if pending_future is not None:
            self._cancel_future_safely(pending_future)

    async def _on_auth_failed(self, event: AuthFailedEvent) -> None:
        print(f"{YELLOW}Authentication failed for {event.url}{RESET}", file=sys.stderr)


class HeadlessStatusListener:
    """Maps session lifecycle events onto OSC 7501 program status states.

    Subscribes to the event bus and pushes working/blocked/done/error updates
    to a ``ProgramStatusEmitter``. Only active when headless mode runs with
    ``--osc`` and stdout is a TTY.
    """

    def __init__(self, event_bus: EventBus, emitter: ProgramStatusEmitter) -> None:
        self._emitter = emitter
        self._subscriptions = [
            event_bus.subscribe(
                StreamingStartedEvent, lambda _event: emitter.set_state(ProgramStatusState.WORKING, "thinking")
            ),
            event_bus.subscribe(
                ToolExecutionStartedEvent, lambda event: emitter.set_state(ProgramStatusState.WORKING, event.tool_name)
            ),
            event_bus.subscribe(
                ToolConfirmationRequestEvent,
                lambda event: emitter.set_state(
                    ProgramStatusState.BLOCKED, f"approve {event.tool_name}", kind=ProgramStatusKind.PERMISSION
                ),
            ),
            event_bus.subscribe(
                EditProposalEvent,
                lambda event: emitter.set_state(
                    ProgramStatusState.BLOCKED, f"edit {event.file_path}", kind=ProgramStatusKind.PERMISSION
                ),
            ),
            event_bus.subscribe(
                WriteProposalEvent,
                lambda event: emitter.set_state(
                    ProgramStatusState.BLOCKED, f"write {event.file_path}", kind=ProgramStatusKind.PERMISSION
                ),
            ),
            event_bus.subscribe(
                AppendProposalEvent,
                lambda event: emitter.set_state(
                    ProgramStatusState.BLOCKED, f"append {event.file_path}", kind=ProgramStatusKind.PERMISSION
                ),
            ),
            event_bus.subscribe(
                PythonExecProposalEvent,
                lambda _event: emitter.set_state(
                    ProgramStatusState.BLOCKED, "execute python", kind=ProgramStatusKind.PERMISSION
                ),
            ),
            event_bus.subscribe(
                MultipleChoiceRequestEvent,
                lambda event: emitter.set_state(
                    ProgramStatusState.BLOCKED, event.question, kind=ProgramStatusKind.QUESTION
                ),
            ),
            event_bus.subscribe(DoneEvent, lambda _event: emitter.set_state(ProgramStatusState.DONE)),
            event_bus.subscribe(ErrorEvent, lambda event: emitter.set_state(ProgramStatusState.ERROR, event.message)),
            event_bus.subscribe(AuthFailedEvent, lambda event: emitter.set_state(ProgramStatusState.ERROR, event.url)),
        ]

    def close(self) -> None:
        """Unsubscribe every handler."""
        for subscription in self._subscriptions:
            with contextlib.suppress(Exception):
                subscription.unsubscribe()
        self._subscriptions.clear()


async def run_headless(
    config_loader: ConfigLoader,
    session_path: str | None = None,
    as_fork: bool = False,
    web_port: int = 9320,
    host: str = "127.0.0.1",
    emit_osc: bool = False,
) -> None:
    """Run session + web server until interrupted; approvals happen in the terminal.

    Mirrors the startup the Textual app performs (bus, session, primer,
    config watcher, model fetch, MCP init, web bridge/server) without any
    frontend. Shutdown is signal-driven: SIGINT/SIGTERM set the stop event,
    then everything tears down in reverse order and the session is saved.
    """
    event_bus = EventBus(max_workers=8)
    set_event_bus(event_bus)
    event_bus.set_event_loop(asyncio.get_running_loop())

    session = SessionFactory.create_session(
        config_loader=config_loader,
        event_bus=event_bus,
        debug_logger=_debug_line,
    )

    if not session.config.llm.base_url:
        print("Error: no llm.base_url configured — headless mode cannot prompt for one.", file=sys.stderr)
        print(
            "Set llm.base_url (and llm.api_key / DENDROPHIS_API_KEY if required) in the config file and retry.",
            file=sys.stderr,
        )
        await session.aclose()
        event_bus.shutdown(wait=False)
        shutdown_global_event_bus()
        sys.exit(1)

    if session_path:
        loaded_info = session.load_session(session_path, fork=as_fork)
        if loaded_info:
            session.load_project_primer()
            session.inject_primer_files()
            event_bus.publish(
                ContextUpdatedEvent(
                    token_count=session.context.token_count,
                    token_pct=session.context.token_pct,
                    turn_count=session.context.get_turn_count(),
                    full_chat_restored=False,
                )
            )
            print(f"Loaded session [{session.session_id[:8]}] with {loaded_info.get('message_count', 0)} messages")
        else:
            print(f"Failed to load session: {session_path}", file=sys.stderr)
    else:
        session.load_project_primer()
        session.inject_primer_files()

    session.start_config_watcher()

    background_tasks: list[asyncio.Task] = [asyncio.create_task(session.fetch_models())]
    if getattr(session, "mcp_manager", None):
        background_tasks.append(asyncio.create_task(session.mcp_manager.initialize_servers()))

    bridge = EventBridge(
        history_size=200,
        initial_model=session.config.llm.model,
        context_limit=session.config.llm.context_limit,
    )
    bridge.attach_event_bus(event_bus)
    bridge.set_settings_provider(lambda: llm_settings_snapshot(session.config.llm))
    bridge.set_config_session(session)
    stop_event = asyncio.Event()
    allowed_origins = ["*"] if host in ("0.0.0.0", "::") else None
    server = WebObservabilityServer(
        bridge=bridge,
        host=host,
        port=web_port,
        allowed_origins=allowed_origins,
        on_quit=stop_event.set,
    )
    server.start_background()

    stdin_router = HeadlessStdinRouter(event_bus)
    approval_listener = HeadlessApprovalListener(
        event_bus,
        session.config,
        web_gate=lambda: bridge.has_connected_clients(),
        stdin_router=stdin_router,
    )

    status_listener: HeadlessStatusListener | None = None
    if emit_osc:
        status_emitter = ProgramStatusEmitter()
        status_listener = HeadlessStatusListener(event_bus, status_emitter)
        status_emitter.set_state(ProgramStatusState.IDLE)

    stdin_router.start()

    display_host = "localhost" if host in ("127.0.0.1", "::1") else host
    print(f"\n🐍 Dendrophis headless — session [{session.session_id[:8]}]")
    print(f"🌐 Web UI: http://{display_host}:{web_port}")
    if host in ("0.0.0.0", "::"):
        print("⚠️  Bound to all interfaces with no auth — use on a trusted LAN/Tailscale only.")
    print("💬 Stdin: send prompts directly (e.g. via hc send). Ctrl-C to quit.")
    print("🔐 Tool approvals: answer in the web UI (terminal prompt as fallback).\n")

    running_loop = asyncio.get_running_loop()
    for signal_name in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError, ValueError):
            running_loop.add_signal_handler(signal_name, stop_event.set)

    try:
        await stop_event.wait()
    finally:
        stdin_router.close()
        approval_listener.close()
        if status_listener is not None:
            status_listener.close()
        with contextlib.suppress(Exception):
            bridge.detach_event_bus()
        with contextlib.suppress(Exception):
            await server.stop()
        for background_task in background_tasks:
            background_task.cancel()
        await asyncio.gather(*background_tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            session.save_session()
        with contextlib.suppress(Exception):
            await session.aclose()
        event_bus.shutdown(wait=False)
        shutdown_global_event_bus()
        print("\nHeadless session saved and shut down.")
