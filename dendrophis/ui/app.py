"""DendrophisApp — Textual application root with event bus integration."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import ClassVar

from textual.app import App
from textual.color import Color
from textual.notifications import SeverityLevel
from textual.theme import Theme

from dendrophis import __version__
from dendrophis.config.loader import ConfigLoader
from dendrophis.events import (
    AuthFailedEvent,
    ConfigReloadedEvent,
    ContextUpdatedEvent,
    EventBus,
    ModelSwitchedEvent,
    SessionResetEvent,
    listen,
    set_event_bus,
    shutdown_global_event_bus,
)
from dendrophis.session.factory import SessionFactory
from dendrophis.ui.screens.debug_log import DebugLogScreen
from dendrophis.ui.screens.main import MainScreen

#: Name of the runtime theme built from ui.colors in config.
CUSTOM_THEME_NAME = "dendrophis-custom"


class DendrophisApp(App):
    """Root Textual application with event bus integration."""

    CSS_PATH = Path(__file__).parent / "styles" / "dendrophis.tcss"
    TITLE = "Dendrophis"
    SUB_TITLE = "Python coding agent"

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("ctrl+q", "quit", "Quit"),
        ("ctrl+shift+d", "toggle_debug_log", "Debug Log"),
    ]

    def __init__(
        self,
        config_loader: ConfigLoader,
        session_path: str | None = None,
        as_fork: bool = False,
        system_prompt_source: str | None = None,
        enable_web: bool = False,
        web_port: int = 9320,
    ) -> None:
        super().__init__()
        self._config_loader = config_loader
        self._session_path = session_path
        self._as_fork = as_fork
        self._system_prompt_source = system_prompt_source
        self._enable_web = enable_web
        self._web_port = web_port
        self._web_server = None
        self._web_bridge = None

        # Initialize the event bus
        self._event_bus = EventBus(max_workers=8)
        set_event_bus(self._event_bus)

        # Use the SessionFactory for DI
        self._session = SessionFactory.create_session(
            config_loader=self._config_loader,
            event_bus=self._event_bus,
            debug_logger=self._on_debug_log,
        )

        self._debug_log_screen: DebugLogScreen | None = None
        self._main_screen: MainScreen | None = None
        self._debug_widget = None
        self._auth_prompt_open: bool = False
        self._calibration_prompted_models: set[str] = set()

    def _on_debug_log(self, message: str) -> None:
        """Callback for debug log messages."""
        # Write to docked debug widget if available
        if self._debug_widget:
            self._debug_widget.write(message)
        # Also write to screen debug log if it exists (for backward compatibility)
        elif self._debug_log_screen:
            self._debug_log_screen.write(message)

    def notify(
        self,
        message: str,
        *,
        title: str = "",
        severity: SeverityLevel = "information",
        timeout: float | None = None,
        markup: bool = True,
    ) -> None:
        """Show a toast and mirror it into the debug log.

        Toasts auto-dismiss, so anything worth seeing must also be recorded.
        Mirroring here (the single interception point every notify() passes
        through) keeps all call sites unchanged. The docked debug widget is
        hidden by default, so this never forces the debug panel open; the
        lines are there when the user toggles it (ctrl+shift+d).
        """
        super().notify(message, title=title, severity=severity, timeout=timeout, markup=markup)
        self._mirror_notification_to_debug_log(message, severity)

    def _mirror_notification_to_debug_log(self, message: str, severity: SeverityLevel) -> None:
        """Record a toast in the debug log with a greppable severity prefix."""
        notification_prefix = f"[NOTIFY {severity.upper()}]" if severity != "information" else "[NOTIFY]"
        self._on_debug_log(f"{notification_prefix} {message}")

    def _update_title(self) -> None:
        """Update the title bar with session ID and model name."""
        short_id = self._session.session_id[:8]
        model = self._session.config.llm.model.split("/")[-1][:40]
        self.title = f"Dendrophis v{__version__} [{short_id}]"
        self.sub_title = model

    async def on_mount(self) -> None:
        # Set event loop for async handlers
        self._event_bus.set_event_loop(asyncio.get_running_loop())

        # Apply custom colors from config
        self._apply_colors()

        # Subscribe to events
        self._setup_event_handlers()

        # Watch the config file for external (hand) edits and apply them live.
        self._session.start_config_watcher()
        self.set_interval(2.0, self._poll_config_changes)

        # Update title with session ID and model
        self._update_title()

        # Show system prompt source toast
        self._show_system_prompt_toast()
        self._show_os_sandbox_warning()

        # Setup and start Web Observability Interface if enabled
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
                    bridge=self._web_bridge, host="127.0.0.1", port=self._web_port, on_quit=self.exit
                )
                self._web_server.start_background()
                self.notify(
                    f"🌐 Web observability running at http://localhost:{self._web_port}",
                    severity="information",
                )
            except Exception as err:
                self.notify(f"Failed to start web server: {err}", severity="error")

        # Initialize MCP servers in background
        if getattr(self._session, "mcp_manager", None):
            self.run_worker(self._session.mcp_manager.initialize_servers())

        if not self._session.config.llm.base_url:
            from dendrophis.ui.screens.api_key_prompt import ApiKeyPromptScreen

            self._auth_prompt_open = True
            self.push_screen(ApiKeyPromptScreen(self._session), self._on_key_provided)
        else:
            self._push_main_screen()
            if not self._session.config.llm.model:
                self.call_later(self._open_model_picker)
            else:
                self.run_worker(self._session.fetch_models())

    def _load_session_deferred(self, session_path: str) -> None:
        loaded = self._session.load_session(session_path, fork=self._as_fork)
        if loaded:
            self._update_title()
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
            if self._as_fork:
                self.notify(f"Forked session into new branch [{self._session.session_id[:8]}]", severity="information")
            self.debug_log(f"[NOTIFY] SESSION LOADED: {loaded}")
            self.notify(f"Loaded session with {loaded['message_count']} messages", severity="information")
        else:
            self.debug_log(f"[NOTIFY ERROR] SESSION LOAD ERROR: Failed to load {session_path}")
            self.notify(f"Failed to load session: {session_path}", severity="error")

    def _setup_event_handlers(self) -> None:
        """Subscribe UI components to event bus events."""
        self._events = self._event_bus.bind(self)

    @listen
    def _on_model_switched(self, event: ModelSwitchedEvent) -> None:
        """Update title bar when model changes."""
        self._update_title()
        self.call_later(self._check_and_prompt_calibration, event.model_id)

    @listen
    def _on_session_reset(self, event: SessionResetEvent) -> None:
        """Update title bar with the freshly minted session ID."""
        self._update_title()

    @listen
    def _on_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        """Re-apply theme colors and title when configuration is saved."""
        self._apply_colors()
        self._update_title()
        # An external config edit applied live — tell the user what changed.
        if getattr(event, "external", False):
            self.notify("Config reloaded from disk", severity="information")

    @listen
    def _on_auth_failed(self, event: AuthFailedEvent) -> None:
        from dendrophis.ui.screens.api_key_prompt import ApiKeyPromptScreen

        def _on_key_updated(_key: str) -> None:
            self._auth_prompt_open = False
            self.run_worker(self._session.fetch_models())

        def _open_auth_prompt() -> None:
            screen_stack = getattr(self, "screen_stack", ())
            if self._auth_prompt_open or any(
                isinstance(stack_screen, ApiKeyPromptScreen) for stack_screen in screen_stack
            ):
                return
            self._auth_prompt_open = True
            self.push_screen(ApiKeyPromptScreen(self._session), _on_key_updated)

        self.call_later(_open_auth_prompt)

    def _on_key_provided(self, _key: str) -> None:
        self._auth_prompt_open = False
        self._push_main_screen()
        if not self._session.config.llm.model:
            self.call_later(self._open_model_picker)
        else:
            self.run_worker(self._session.fetch_models())

    def _open_model_picker(self) -> None:
        """Open the model picker so users can choose a model right after setup."""
        from dendrophis.ui.screens.model_switcher import ModelSwitcherScreen

        def handle_model_selected(selected_result: tuple[str, bool] | None) -> None:
            if not selected_result:
                return
            model_identifier, _should_clear = selected_result
            self._session.switch_model(model_identifier)
            self._update_title()

        self.push_screen(ModelSwitcherScreen(self._session), handle_model_selected)

    def _push_main_screen(self) -> None:
        """Push the main screen and connect event handlers."""
        self._main_screen = MainScreen(self._session, self._event_bus)
        self.push_screen(self._main_screen)
        # Get reference to debug widget for logging
        self._debug_widget = self._main_screen._debug_widget

        # Load session AFTER main screen is pushed so its event handlers
        # (e.g. ContextUpdatedEvent with full_chat_restored) are active even
        # when startup paused on ApiKeyPromptScreen first.
        if self._session_path:
            pending_session_path = self._session_path
            self._session_path = None
            self.call_later(self._load_session_deferred, pending_session_path)

        # Check calibration for initial model
        self.call_later(self._check_and_prompt_calibration, self._session.config.llm.model)

    def _poll_config_changes(self) -> None:
        """Timer tick: apply external config file edits to the live session."""
        # The toast is emitted by _on_config_reloaded via ConfigReloadedEvent;
        # notifying here too would double every reload toast.
        if self._session.poll_config_changes() and self._debug_widget:
            self._debug_widget.write("[NOTIFY] Config reloaded from disk")

    async def on_unmount(self) -> None:
        # Stop the web observability server so its uvicorn task doesn't keep the
        # event loop alive and hang the process on exit.
        if self._web_bridge is not None:
            with contextlib.suppress(Exception):
                self._web_bridge.detach_event_bus()
        if self._web_server is not None:
            with contextlib.suppress(Exception):
                await self._web_server.stop()
        await self._session.aclose()
        self._event_bus.shutdown(wait=False)
        # Clear the global so a shut-down bus is never reused (publishing to
        # it would silently drop events).
        shutdown_global_event_bus()

    def _show_system_prompt_toast(self) -> None:
        """Show toast notification about system prompt source."""
        if self._system_prompt_source == "system.md":
            self.notify("using system.md prompt", severity="information")
        else:
            self.notify("default system prompt loaded - create a system.md file to override", severity="information")

    def _show_os_sandbox_warning(self) -> None:
        """Warn if OS kernel sandboxing is enabled in config but unavailable on this host."""
        from dendrophis.tools.seatbelt import format_os_sandbox_unavailable_warning

        sandbox_enabled = bool(getattr(self._session.config.tools, "os_sandbox", True))
        warning_text = format_os_sandbox_unavailable_warning(sandbox_enabled)
        if not warning_text:
            return
        self.notify(warning_text, severity="warning", timeout=12)
        event_bus = getattr(self._session, "event_bus", None)
        if event_bus is not None:
            from dendrophis.events import HintEvent

            event_bus.publish(HintEvent(text=warning_text, icon="⚠️"))

    def action_toggle_debug_log(self) -> None:
        """Toggle the debug log window."""
        if self._debug_log_screen is not None and not self._debug_log_screen.is_mounted:
            self._debug_log_screen = None
        if self._debug_log_screen is None:
            debug_screen = DebugLogScreen()
            self._debug_log_screen = debug_screen

            def _on_debug_dismiss(_result: object = None) -> None:
                if self._debug_log_screen is debug_screen:
                    self._debug_log_screen = None

            self.push_screen(debug_screen, _on_debug_dismiss)
        else:
            active_debug = self._debug_log_screen
            self._debug_log_screen = None
            if isinstance(self.screen, DebugLogScreen):
                self.pop_screen()
            elif active_debug.is_mounted:
                active_debug.dismiss()

    def _apply_colors(self) -> None:
        """Activate the theme named by ``ui.theme``.

        Explicit selection, no inference: ``"dendrophis-custom"`` builds a
        Theme from ``ui.colors``; any other value must name one of Textual's
        built-in themes. Replaces the old ``stylesheet.update_variables``
        call, which never existed on Textual's App and always raised,
        silently dropping custom colors.
        """
        try:
            ui_config = self._session.config.ui
            if ui_config.theme == CUSTOM_THEME_NAME:
                self._apply_custom_theme(ui_config.colors)
            elif ui_config.theme in self.available_themes:
                self.theme = ui_config.theme
            else:
                self.debug_log(
                    f"Unknown ui.theme {ui_config.theme!r}; keeping current theme. "
                    f"Available: {', '.join(sorted(self.available_themes))}"
                )
        except Exception as error:
            # Fallback if colors are missing or invalid
            self.debug_log(f"Failed to apply custom colors: {error}")

    def _apply_custom_theme(self, colors) -> None:
        """Register and activate the user-defined theme from ui.colors."""
        # Derived variables for the stylesheet's $panel-darken-2 / $text-muted
        # references. Blend in Python because Textual's CSS tokenizer rejects
        # darken()/lighten() suffixes inside theme variable values.
        surface_color = Color.parse(colors.surface)
        derived_variables = {
            "panel-darken-2": surface_color.blend(Color.parse("black"), 0.1).hex,
            "panel-lighten-1": surface_color.blend(Color.parse("white"), 0.05).hex,
            "text-muted": f"{Color.parse(colors.text).hex} 60%",
        }
        theme = Theme(
            CUSTOM_THEME_NAME,
            primary=colors.primary,
            secondary=colors.secondary,
            success=colors.success,
            warning=colors.warning,
            error=colors.danger,
            accent=colors.primary,
            foreground=colors.text,
            background=colors.surface,
            surface=colors.surface,
            panel=colors.surface,
            variables=derived_variables,
        )
        self.register_theme(theme)
        self.theme = CUSTOM_THEME_NAME

    def debug_log(self, message: str) -> None:
        """Write a message to the debug log if it's open."""
        # Write to docked debug widget if available
        if self._debug_widget:
            self._debug_widget.write(message)
        # Also write to screen debug log if it exists
        if self._debug_log_screen:
            self._debug_log_screen.write(message)

    def _check_and_prompt_calibration(self, model_id: str) -> None:
        """Check if the model is calibrated and prompt the user to calibrate if not."""
        if not model_id:
            return
        prompted_models = getattr(self, "_calibration_prompted_models", None)
        if isinstance(prompted_models, set) and model_id in prompted_models:
            return

        from dendrophis.llm.calibration import ModelOverrideStore, format_injection_warning

        store = ModelOverrideStore()
        cached_caps = store.get(model_id)
        if not cached_caps:
            from dendrophis.ui.screens.api_key_prompt import ApiKeyPromptScreen
            from dendrophis.ui.screens.calibration_prompt import CalibrationPromptScreen

            current_screen = getattr(self, "screen", None)
            if isinstance(current_screen, (ApiKeyPromptScreen, CalibrationPromptScreen)):
                return
            if isinstance(prompted_models, set):
                prompted_models.add(model_id)

            def _on_prompt_result(should_calibrate: bool | None) -> None:
                if should_calibrate:
                    self.run_worker(self._run_calibration_in_background(model_id))

            self.push_screen(CalibrationPromptScreen(model_id), _on_prompt_result)
            return

        injection_warning = format_injection_warning(model_id, cached_caps)
        if injection_warning:
            if isinstance(prompted_models, set):
                prompted_models.add(model_id)
            self._emit_injection_warning(injection_warning)

    def _emit_injection_warning(self, warning_text: str) -> None:
        """Display a prompt-injection warning as both a toast and a chat view notice."""
        self.notify(warning_text, severity="warning", timeout=12)
        event_bus = getattr(self._session, "event_bus", None)
        if event_bus is not None:
            from dendrophis.events import HintEvent

            event_bus.publish(HintEvent(text=warning_text, icon="⚠️"))

    async def _run_calibration_in_background(self, model_id: str) -> None:
        """Run model calibration in the background and apply defaults to the active config YAML."""
        from dendrophis.llm.calibration import (
            apply_recommended_config_to_loader,
            calibrate_model,
            diff_calibration_changes,
            format_calibration_changes,
            format_calibration_summary,
            format_injection_warning,
        )

        self.notify(f"Calibrating {model_id}...", severity="information")
        try:
            api_key = self._session.config.llm.api_key
            base_url = self._session.config.llm.base_url
            capabilities = await calibrate_model(
                model_id=model_id,
                base_url=base_url,
                api_key=api_key,
                force=True,
            )
            summary_text = format_calibration_summary(capabilities)
            applied_keys: dict[str, object] = {}
            yaml_changes: dict[str, tuple[object, object]] = {}
            config_loader = getattr(self._session, "config_loader", None)
            raw_llm = (config_loader._raw.get("llm") or {}) if config_loader is not None else {}
            raw_model = raw_llm.get("model") if isinstance(raw_llm, dict) else None
            if (
                model_id == self._session.config.llm.model
                and config_loader is not None
                and (raw_model is None or raw_model == model_id)
            ):
                yaml_changes = diff_calibration_changes(capabilities, raw_llm)
                applied_keys = apply_recommended_config_to_loader(capabilities, config_loader)
                if applied_keys:
                    self._session.apply_loaded_config(external=False)

            if applied_keys and config_loader is not None:
                config_name = config_loader.path.name
                if yaml_changes:
                    changes_text = format_calibration_changes(yaml_changes)
                    self.notify(
                        f"Calibrated {model_id} — updated {config_name}: {changes_text}",
                        severity="success",
                        timeout=8,
                    )
                else:
                    self.notify(
                        f"Calibrated {model_id} — {config_name} already matches ({summary_text})",
                        severity="success",
                    )
            else:
                self.notify(f"Successfully calibrated {model_id} ({summary_text})", severity="success")

            injection_warning = format_injection_warning(model_id, capabilities)
            if injection_warning:
                self._emit_injection_warning(injection_warning)
        except Exception as error:
            self.notify(f"Calibration failed: {error}", severity="error")
