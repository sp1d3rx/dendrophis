"""MainScreen — chat column + sidebar layout with event bus integration."""

from __future__ import annotations

import contextlib
import inspect
import os
import time
from collections import deque
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar

from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Footer, Header
from textual.worker import WorkerState

from dendrophis.events import ContextUpdatedEvent, HintEvent, ModelSwitchRequest, WaitingForInputEvent
from dendrophis.ui.screens.main_autocomplete import MainScreenAutocomplete
from dendrophis.ui.screens.main_commands import MainScreenCommands
from dendrophis.ui.screens.main_events import _CONFIRMATION_SCREEN_TYPES, MainScreenEventHandler
from dendrophis.ui.widgets.chat_view import ChatView
from dendrophis.ui.widgets.debug_log import DebugLogWidget
from dendrophis.ui.widgets.input_bar import FileAutocomplete, InputBar
from dendrophis.ui.widgets.panels.model_panel import ModelPanel
from dendrophis.ui.widgets.sidebar import Sidebar

if TYPE_CHECKING:
    from dendrophis.events import EventBus
    from dendrophis.session.session import Session


class _MainStreamState(StrEnum):
    IDLE = "idle"
    LAUNCHING = "launching"
    STREAMING = "streaming"


class MainScreen(MainScreenEventHandler, MainScreenCommands, MainScreenAutocomplete, Screen):
    """Primary screen: streaming chat + configurable sidebar with event bus."""

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("ctrl+l", "clear_chat", "Clear"),
        ("ctrl+o", "open_session_picker", "Resume"),
        ("ctrl+t", "open_settings", "Settings"),
        ("ctrl+m", "open_memory_viewer", "Memory"),
        ("ctrl+shift+d", "toggle_debug", "Debug"),
        ("ctrl+e", "export_session", "Export"),
        ("escape", "interrupt", "Interrupt"),
        ("ctrl+q", "quit", "Quit"),
    ]

    DEFAULT_CSS = """
    #main-layout {
        height: 1fr;
    }
    #chat-column {
        height: 1fr;
        width: 1fr;
    }
    #streaming-indicator {
        display: none;
        width: 1;
        padding: 0 1;
        color: $primary;
    }
    ChatView {
        height: 1fr;
        width: 100%;
        scrollbar-gutter: stable;
    }
    FileAutocomplete {
        dock: bottom;
        layer: top;
        offset: 2 -3;
    }
    """

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        self._session = session
        self._event_bus = event_bus
        self._streaming = False
        self._stream_state: _MainStreamState = _MainStreamState.IDLE
        self._stream_worker: Any = None
        # Running token estimate per streaming tool call index (progress display)
        self._tool_call_stream_tokens: dict[int, int] = {}
        self._tool_call_last_ui_update: dict[int, float] = {}
        self._tool_call_last_ui_tokens: dict[int, int] = {}
        # Wall-clock generation state for tool calls still streaming args
        self._tool_call_started_at: dict[int, float] = {}
        self._tool_call_generating_timers: dict[int, Any] = {}
        self._tool_call_saw_delta: set[int] = set()
        # Silence watchdog state (provider-buffered tool calls emit nothing mid-generation)
        self._last_stream_activity: float = time.monotonic()
        self._silence_watchdog: Any = None
        self._input_queue: deque[InputBar.Submitted] = deque(maxlen=10)
        self._debug_widget = DebugLogWidget()
        # True while a manual /compact worker is in flight (guard against
        # starting a second concurrent compaction from the UI).
        self._is_compacting = False
        self._compaction_call_id: str | None = None
        self._compaction_call_ids: deque[str] = deque()

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield self._debug_widget
        with Horizontal(id="main-layout"):
            with Vertical(id="chat-column"):
                yield ChatView(max_scrollback=self._session.config.ui.scrollback_limit)
                yield InputBar(language="markdown", soft_wrap=True)
            if Sidebar.should_render(self._session.config.ui.sidebar):
                yield Sidebar(
                    session=self._session,
                    event_bus=self._event_bus,
                )
        yield FileAutocomplete()
        yield Footer()

    def on_mount(self) -> None:
        self.query_one(InputBar).focus()
        # Subscribe to events
        self._setup_event_handlers()
        # Auto-load project primer if available (skip when startup --session/--fork will load & re-inject)
        if not getattr(self.app, "_session_path", None):
            self.call_later(self._auto_load_primer)
        # Show a startup hint (deferred so the chat UI is mounted first)
        self.call_later(self._show_startup_hint)
        target_settings_tab = os.environ.get("DENDROPHIS_OPEN_SETTINGS")
        if target_settings_tab:
            self.call_later(lambda: self.action_open_settings(initial_tab=target_settings_tab))

    def _show_startup_hint(self) -> None:
        """Publish a startup hint if one is available.

        Runs in a worker thread: problem checks include a short network probe
        of the embeddings endpoint, which must not block the UI.
        """
        self.run_worker(self._startup_hint_worker, thread=True, exclusive=True, exit_on_error=False)

    def _startup_hint_worker(self) -> None:
        from dendrophis.hints import check_problem, format_config_location, pick_hint

        config_line = format_config_location(self._session.config_loader)
        self._event_bus.publish(HintEvent(text=config_line, icon="📄"))

        hint_text = check_problem(self._session.config) or pick_hint(self._session.config)
        if hint_text:
            self._event_bus.publish(HintEvent(text=hint_text))

    def _auto_load_primer(self) -> None:
        """Automatically load project primer on session start."""
        chat = self.query_one(ChatView)
        primer_info = self._session.load_project_primer()
        if primer_info:
            # Inject the scout-first directive so the agent knows to consult
            # the scout before changing files.
            injection_result = self._session.inject_primer_files()
            if injection_result["injected"]:
                # Refresh context panels: injection bumped token_count but the
                # panels snapshotted it on mount, before this deferred injection.
                self._event_bus.publish(
                    ContextUpdatedEvent(
                        token_count=self._session.context.token_count,
                        token_pct=self._session.context.token_pct,
                        turn_count=self._session.context.get_turn_count(),
                        full_chat_restored=False,
                    )
                )
            # One concise line for the new-chat log. The scout's per-file
            # index stays on disk — it is primer data, not chat-log noise.
            chat.add_system_message(
                f"Scout loaded the primer with {primer_info['file_count']} files tracked, "
                "and is tracking new/updated files."
            )
            # Show where the primer file lives so the user can find/inspect it.
            chat.add_system_message(f"Primer loaded from: {primer_info['primer_path']}")
            self._debug_widget.write(
                f"[NOTIFY] Auto-loaded primer: {primer_info['project_name']} ({primer_info['file_count']} files)"
            )
        else:
            # No primer — show welcome help so user knows what's available
            if self._session.config.caching.pr_enabled:
                self._show_help()

    def on_input_bar_focused(self, event: InputBar.Focused) -> None:
        """User moved focus into the input line: snap the chat to the bottom."""
        self.query_one(ChatView).snap_to_latest()

    def on_input_bar_submitted(self, event: InputBar.Submitted) -> None:
        if self._streaming:
            if len(self._input_queue) == self._input_queue.maxlen:
                warning_message = f"Queue full ({self._input_queue.maxlen} max). Input dropped."
                self._debug_widget.write(f"[NOTIFY] {warning_message}")
                self.notify(warning_message, severity="warning", timeout=3.0)
                return
            self._input_queue.append(event)
            queue_message = f"Prompt queued. ({len(self._input_queue)}/{self._input_queue.maxlen} pending)"
            self._debug_widget.write(f"[NOTIFY] {queue_message}")
            self.notify(queue_message, severity="information", timeout=4.0)
            return

        self._process_input(event)

    def _begin_stream_launch(self) -> None:
        self._streaming = True
        self._stream_state = _MainStreamState.LAUNCHING
        with contextlib.suppress(Exception):
            self.query_one(InputBar).set_streaming(True)

    def _mark_stream_active(self) -> None:
        self._streaming = True
        self._stream_state = _MainStreamState.STREAMING

    def _reset_streaming_ui_state(self, *, clear_worker: bool = True) -> None:
        self._streaming = False
        self._stream_state = _MainStreamState.IDLE
        if clear_worker:
            self._stream_worker = None
        self._stop_silence_watchdog()
        self._reset_tool_call_progress_state()
        with contextlib.suppress(Exception):
            self.query_one(InputBar).set_streaming(False)

    def _dismiss_open_confirmations(self) -> None:
        MainScreenEventHandler._cancelled_request_ids(self).clear()
        screen_stack = getattr(self.app, "screen_stack", ())
        for stack_screen in screen_stack:
            if isinstance(stack_screen, _CONFIRMATION_SCREEN_TYPES):
                stack_screen.mark_cancelled()
        while isinstance(self.app.screen, _CONFIRMATION_SCREEN_TYPES):
            previous_top = self.app.screen
            with contextlib.suppress(Exception):
                self.app.pop_screen()
            if self.app.screen is previous_top:
                break

    def on_worker_state_changed(self, event: Any) -> None:
        if event.state == WorkerState.ERROR and event.worker.error:
            chat_view = self.query_one(ChatView)
            chat_view.add_error(f"Worker error: {event.worker.error}")
            self.app.debug_log(f"[ERROR] Worker error: {event.worker.error}")
        if event.worker is self._stream_worker and event.state in (WorkerState.ERROR, WorkerState.CANCELLED):
            self._reset_streaming_ui_state(clear_worker=True)
            with contextlib.suppress(Exception):
                chat_view = self.query_one(ChatView)
                chat_view.remove_retry_status()
                chat_view.finish_assistant_message()
            self._event_bus.publish(WaitingForInputEvent())

    def on_model_panel_switched(self, event: ModelPanel.Switched) -> None:
        """Handle click on model panel by opening the switcher."""
        from dendrophis.ui.screens.model_switcher import ModelSwitcherScreen

        def handle_model_selected(selected_result: tuple[str, bool] | None) -> None:
            if selected_result:
                model_identifier, should_clear_chat = selected_result
                if should_clear_chat:
                    self._session.switch_model(model_identifier)
                    self.action_clear_chat()
                else:
                    self._event_bus.publish(ModelSwitchRequest(model_id=model_identifier))

        self.app.push_screen(ModelSwitcherScreen(self._session), handle_model_selected)

    def action_open_session_picker(self) -> None:
        """Open the session picker to load a previous session."""
        from dendrophis.ui.screens.session_picker import SessionPickerScreen

        def handle_session_selected(selection_result: tuple[str, str] | str | None) -> None:
            if not selection_result:
                return

            if self._streaming:
                self.action_interrupt()

            if isinstance(selection_result, tuple):
                action_type, selected_path = selection_result
                as_fork = action_type == "fork"
            else:
                selected_path = selection_result
                as_fork = False

            async def _switch_session() -> None:
                # Save current session off the UI loop to avoid data loss without stalling frames.
                if self._session.context.messages:
                    save_async = getattr(self._session, "save_session_async", None)
                    if inspect.iscoroutinefunction(save_async):
                        saved_path = await save_async()
                    else:
                        saved_path = self._session.save_session()
                    if saved_path:
                        self._debug_widget.write(f"[NOTIFY] Session autosaved to: {saved_path}")

                load_async = getattr(self._session, "load_session_async", None)
                if inspect.iscoroutinefunction(load_async):
                    loaded_info = await load_async(selected_path, fork=as_fork)
                else:
                    loaded_info = self._session.load_session(selected_path, fork=as_fork)
                if not self.is_mounted:
                    return
                if loaded_info:
                    self.app._update_title()
                    message_count = loaded_info.get("message_count", 0)
                    # Resume replaced the context — re-inject the scout directive.
                    self._session.load_project_primer()
                    self._session.inject_primer_files()
                    # load_session emitted ContextUpdatedEvent before this re-injection
                    # bumped token_count; emit again so panels show the final count.
                    # full_chat_restored stays False: load_session already replayed the
                    # chat, and this emit only needs to refresh the token panels.
                    self._event_bus.publish(
                        ContextUpdatedEvent(
                            token_count=self._session.context.token_count,
                            token_pct=self._session.context.token_pct,
                            turn_count=self._session.context.get_turn_count(),
                            full_chat_restored=False,
                        )
                    )
                    if as_fork:
                        self.notify(
                            f"Forked session [{self._session.session_id[:8]}] with {message_count} messages",
                            severity="information",
                        )
                    else:
                        self.notify(f"Resumed session with {message_count} messages", severity="information")
                    self._debug_widget.write(f"[NOTIFY] Session loaded (fork={as_fork}): {selected_path}")
                else:
                    self.notify("Failed to load session", severity="error")
                    self._debug_widget.write(f"[NOTIFY ERROR] Failed to load session: {selected_path}")

            self.run_worker(_switch_session(), group="session-io", exclusive=True, exit_on_error=False)

        self.app.push_screen(SessionPickerScreen(self._session), handle_session_selected)

    def action_open_settings(self, initial_tab: str = "tab-llm") -> None:
        from dendrophis.ui.screens.settings import SettingsScreen

        self.app.push_screen(SettingsScreen(self._session, initial_tab=initial_tab))

    def action_open_memory_viewer(self) -> None:
        """Open the memory viewer."""
        from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen

        self.app.push_screen(MemoryViewerScreen(self._session))

    def action_interrupt(self) -> None:
        self._dismiss_open_confirmations()
        if self._streaming:
            self._input_queue.clear()
            self._session.cancel_streaming()
            stream_worker = getattr(self, "_stream_worker", None)
            if stream_worker is not None and not getattr(stream_worker, "is_finished", False):
                stream_worker.cancel()
            self._reset_streaming_ui_state(clear_worker=True)
            chat = self.query_one(ChatView)
            chat.remove_retry_status()
            chat.finish_assistant_message()
            # Reset status panel to "Ready"
            self._event_bus.publish(WaitingForInputEvent())

    def action_toggle_debug(self) -> None:
        """Toggle debug log visibility."""
        self._debug_widget.toggle()
