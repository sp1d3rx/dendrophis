"""Slash command handling and session action dispatcher for MainScreen."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from dendrophis.events import (
    ContextUpdatedEvent,
    StatsUpdatedEvent,
)
from dendrophis.ui.widgets.chat_view import ChatView
from dendrophis.ui.widgets.input_bar import InputBar

if TYPE_CHECKING:
    from dendrophis.events import EventBus
    from dendrophis.session.session import Session
    from dendrophis.ui.widgets.panels.skills_panel import SkillsPanel


class MainScreenCommands:
    """Mixin containing slash command processing and session actions for MainScreen."""

    _session: Session
    _event_bus: EventBus

    def action_export_session(self) -> None:
        """Handle ctrl+e to export session."""
        self._export_session()

    def _export_session(self) -> None:
        """Export the full conversation to a markdown file."""
        session_identifier = self._session.session_id[:8]
        timestamp_str = datetime.now().strftime("%Y-%m-%d.%H%M%S")
        export_filename = f"session-{session_identifier}.{timestamp_str}.md"

        try:
            markdown_parts = [f"# Dendrophis Session Export - {session_identifier}\n"]
            markdown_parts.append(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            markdown_parts.append(f"**Model:** {self._session.config.llm.model}\n")
            markdown_parts.append("---\n")

            for message in self._session.context.transcript or self._session.context.messages:
                role_name = message.get("role", "unknown").capitalize()
                message_content = message.get("content", "")
                if isinstance(message_content, list):
                    message_content = "\n".join(
                        part.get("text", "") for part in message_content if isinstance(part, dict) and part.get("text")
                    )

                markdown_parts.append(f"### {role_name}\n")
                if message_content:
                    markdown_parts.append(f"{message_content}\n")

                if "tool_calls" in message:
                    for tool_call in message["tool_calls"]:
                        function_dict = tool_call.get("function", {})
                        markdown_parts.append(f"> **Tool Call:** `{function_dict.get('name')}`\n")
                        markdown_parts.append(f"> ```json\n> {function_dict.get('arguments')}\n> ```\n")

                markdown_parts.append("\n")

            Path(export_filename).write_text("\n".join(markdown_parts), encoding="utf-8")

            notification_message = f"Session exported to {export_filename}"
            self._debug_widget.write(f"[NOTIFY] {notification_message}")
            self.notify(f"Session exported to [bold]{export_filename}[/bold]", severity="information")
        except Exception as export_error:
            error_message = f"Export failed: {export_error!s}"
            self._debug_widget.write(f"[NOTIFY ERROR] {error_message}")
            self.notify(error_message, severity="error")

    def _go_to_origin(self) -> None:
        """Save the current session and jump to its parent (origin) session."""
        chat = self.query_one(ChatView)
        if not self._session.parent_session_id:
            chat.add_system_message("[warning]This session is not a fork — no origin to jump to.[/warning]")
            return
        origin_short_id = self._session.parent_session_id[:8]
        loaded_info = self._session.go_to_origin()
        if not loaded_info:
            chat.add_system_message(
                f"[warning]Origin session [bold]{origin_short_id}[/bold] not found on disk "
                "(it may have been removed by session retention).[/warning]"
            )
            return
        self.app._update_title()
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
        chat.add_system_message(
            f"🍴 Switched to origin session [bold green]{self._session.session_id[:8]}[/bold green] "
            f"({loaded_info.get('message_count', 0)} messages)."
        )
        self._debug_widget.write(f"[NOTIFY] Switched to origin session {self._session.session_id[:8]}")

    def _open_theme_picker(self) -> None:
        """Push the theme picker modal (live preview, persists on confirm)."""
        from dendrophis.ui.screens.theme_picker import ThemePickerScreen

        self.app.push_screen(ThemePickerScreen(self._session))

    def _show_help(self) -> None:
        """Show available slash commands in the chat as a single compact message."""
        chat = self.query_one(ChatView)
        primer_enabled = self._session.config.caching.pr_enabled

        command_list = [
            ("  /hello       ", "Greeting from Dendrophis"),
            ("  /help        ", "Show this help message"),
        ]

        if primer_enabled:
            command_list.append(("  /clear       ", "Clear chat and reset context (primer re-injected)"))
            command_list.append(("  /fresh       ", "Clear chat without primer (truly fresh start)"))
        else:
            command_list.append(("  /clear       ", "Clear chat and reset context"))

        command_list.extend(
            [
                ("  /compact     ", "Manually compact context to reduce token usage"),
                ("  /fork        ", "Fork current context into a new session branch"),
                ("  /origin      ", "Switch to the parent (origin) session of a fork"),
                ("  /export      ", "Export conversation to markdown file"),
                ("  /theme       ", "Pick a UI theme with live preview"),
                ("  /settings    ", "Open settings screen"),
                ("  /recall      ", "Surface a memory association right now (/recall [hint])"),
                ("  /exit        ", "Save session and exit"),
            ]
        )

        command_list.append(("  /set         ", "Override the last assistant response"))

        message_sections = ["[bold]Slash Commands[/bold]"]
        for command_name, command_description in command_list:
            message_sections.append(f"{command_name}— {command_description}")

        message_sections.extend(
            [
                "",
                "[bold]Key Bindings[/bold]",
                "  Ctrl+L  — Clear chat (same as /clear)",
                "  Ctrl+O  — Open session picker",
                "  Ctrl+M  — Open memory viewer",
                "  Ctrl+T  — Open settings",
                "  Ctrl+E  — Export session (same as /export)",
                "  Esc     — Interrupt streaming",
                "  Ctrl+Q  — Quit",
            ]
        )

        if primer_enabled:
            message_sections.extend(
                [
                    "",
                    "[bold]Project Primer[/bold]",
                    "On a new session, any saved primer is loaded automatically — tracked\n"
                    "files are re-read from disk and injected into context so the LLM\n"
                    "already knows your project. Changed files are detected via content\n"
                    "hashing and re-read fresh. The primer auto-updates on the first\n"
                    "file the model edits in a session. Manage tracked files in the\n"
                    "primer screen (click the Primer panel in the sidebar).\n"
                    "Use /fresh to start without the primer.",
                ]
            )

        chat.add_system_message("\n".join(message_sections))

    def _process_input(self, event: InputBar.Submitted) -> None:
        """Route chat-bar input: slash commands dispatch, everything else sends."""
        stripped_input = event.text.strip()
        if stripped_input.startswith("/"):
            self._execute_slash_command(stripped_input)
            return

        chat = self.query_one(ChatView)

        # Inject @file contents into context
        for file_path in event.file_paths:
            try:
                file_text = file_path.read_text(errors="replace")
            except OSError as read_error:
                chat.add_error(f"Could not read @{file_path}: {read_error}")
                continue
            self._session.context.append_file(str(file_path), file_text)

        if not event.text:
            return

        chat.add_user_message(event.text)
        # Latch streaming state immediately so rapid follow-up submits queue
        # instead of launching a competing exclusive worker.
        self._begin_stream_launch()
        # Start streaming in background - events will update UI
        self._stream_worker = self.run_worker(
            self._session.send_message(event.text), exclusive=True, exit_on_error=False
        )

    def action_clear_chat(self) -> None:
        if self._streaming:
            self.action_interrupt()
        self.query_one(ChatView).clear()
        self._session.reset()
        injection_result = self._session.inject_primer_files()

        self._event_bus.publish(
            ContextUpdatedEvent(
                token_count=self._session.context.token_count,
                token_pct=self._session.context.token_pct,
                turn_count=self._session.context.get_turn_count(),
                full_chat_restored=False,
            )
        )
        self._event_bus.publish(
            StatsUpdatedEvent(
                prompt_tokens=self._session.stats.prompt_tokens,
                completion_tokens=self._session.stats.completion_tokens,
                total_cost_usd=self._session.stats.total_cost_usd,
                tokens_per_sec=0.0,
                time_to_first_token=0.0,
                cached_tokens=self._session.stats.cached_tokens,
            )
        )

        chat = self.query_one(ChatView)
        if injection_result["injected"]:
            tracked_count = len(injection_result.get("injected_files", []))
            chat.add_system_message(f"Scout directive re-injected — {tracked_count} file(s) tracked.")
        self._show_help()

    def _fresh_chat(self) -> None:
        """Clear chat without injecting primer — truly fresh start."""
        if self._streaming:
            self.action_interrupt()
        self.query_one(ChatView).clear()
        self._session.reset()

        self._event_bus.publish(
            ContextUpdatedEvent(
                token_count=self._session.context.token_count,
                token_pct=self._session.context.token_pct,
                turn_count=self._session.context.get_turn_count(),
                full_chat_restored=False,
            )
        )
        self._event_bus.publish(
            StatsUpdatedEvent(
                prompt_tokens=0,
                completion_tokens=0,
                total_cost_usd=0.0,
                tokens_per_sec=0.0,
                time_to_first_token=0.0,
            )
        )
        self._show_help()

    def _compact_context(self) -> None:
        """Manually trigger context compaction to reduce token usage.

        User feedback is rendered by the CompactionStarted/Completed/Failed
        event handlers in MainScreenEventHandler, so this only kicks off the
        compaction worker. The worker runs in its own 'compaction' group:
        Textual's worker manager is app-wide, so an exclusive worker in the
        default group would be silently cancelled by the next send_message
        (leaving the compact status widget orphaned and the compaction lost).
        """
        if self._streaming:
            self.query_one(ChatView).add_system_message(
                "Cannot compact while a response is streaming — wait for the turn to finish."
            )
            return
        if self._is_compacting:
            self.query_one(ChatView).add_system_message("Compaction already in progress — wait for it to finish.")
            return
        self._is_compacting = True
        before_token_count = self._session.context.token_count
        before_message_count = len(self._session.context.messages)
        self._debug_widget.write(
            f"[NOTIFY] Starting context compaction ({before_token_count:,} tokens, {before_message_count} messages)"
        )

        async def do_compact() -> None:
            try:
                compaction_result = await self._session.compact()
                self._debug_widget.write(
                    f"[NOTIFY] Compacted {compaction_result.get('messages_compacted', 0)} messages"
                    f" ({before_token_count:,} -> {self._session.context.token_count:,} tokens)"
                )
            except Exception as compaction_error:
                self._debug_widget.write(f"[NOTIFY ERROR] Context compaction failed: {compaction_error}")
            finally:
                self._is_compacting = bool(getattr(self, "_compaction_call_ids", ()))

        self.run_worker(do_compact(), group="compaction", exclusive=True, exit_on_error=False)

    def on_skills_panel_skill_clicked(self, event: SkillsPanel.SkillClicked) -> None:
        """Activate a skill clicked in the SkillsPanel with full chat feedback."""
        self._execute_slash_command(f"/{event.skill_name}")

    def _execute_slash_command(self, command: str) -> None:
        """Single dispatcher for every slash command.

        All builtin handlers live in one dict and receive the argument text
        (stripped, case preserved). A handler may return False to suppress the
        success feedback when it bails out on its own validation (e.g. /set
        with no replacement text). Skill resolution and the unknown-command
        error follow below.
        """
        command_parts = command[1:].split(maxsplit=1)
        command_name = command_parts[0].lower() if command_parts else ""
        argument_text = command_parts[1].strip() if len(command_parts) > 1 else ""

        builtin_commands: dict[str, Callable[[str], object]] = {
            "hello": lambda _argument: self.query_one(ChatView).add_system_message(
                "Hello! 👋 I'm Dendrophis, your coding assistant."
            ),
            "help": lambda _argument: self._show_help(),
            "clear": lambda _argument: self.action_clear_chat(),
            "fresh": lambda _argument: self._fresh_chat(),
            "compact": lambda _argument: self._compact_context(),
            "fork": self._fork_command,
            "set": self._set_command,
            "origin": lambda _argument: self._go_to_origin(),
            "export": lambda _argument: self._export_session(),
            "theme": lambda _argument: self._open_theme_picker(),
            "settings": lambda _argument: self.action_open_settings(),
            "recall": self._recall_command,
            "exit": lambda _argument: self.app.exit(),
            "quit": lambda _argument: self.app.exit(),
        }

        if command_name in builtin_commands:
            if builtin_commands[command_name](argument_text) is not False:
                feedback_message = f"[bold]✅[/bold] Command [code]/{command_name}[/code] executed"
            else:
                feedback_message = ""
        else:
            skill_manager_available = (
                hasattr(self, "_session")
                and self._session
                and hasattr(self._session, "_skill_manager")
                and self._session._skill_manager
            )
            if skill_manager_available:
                skill_instance = self._session._skill_manager.get_skill(command_name)
                if skill_instance is not None:
                    canonical_name = skill_instance.name
                    argument_parts = command_parts[1].split() if len(command_parts) > 1 else []
                    self._session._skill_manager.activate(command_name, args=argument_parts)
                    skill_instructions = self._session._skill_manager.get_instructions()
                    intensity_label = f" (intensity: {' '.join(argument_parts)})" if argument_parts else ""
                    self._session.context.append_user(
                        f"[System: Skill '{canonical_name}' activated{intensity_label}]\n{skill_instructions}"
                    )
                    skill_message = (
                        f"[bold]📚 Skill Activated: {skill_instance.name}[/bold]\n\n"
                        f"[italic]{skill_instance.description}[/italic]"
                    )

                    chat = self.query_one(ChatView)
                    chat.add_system_message(skill_message)

                    feedback_message = (
                        f"[bold][green]✓[/green][/bold] Skill [code]/{command_name}[/code] loaded. "
                        f"The skill documentation has been added to your context. "
                        f"You can now use its capabilities."
                    )
                elif command_name in ("stop", "normal"):
                    self._session._skill_manager.active_skills.clear()
                    self._session.context.append_user("[System: Skills deactivated. Returning to normal mode.]")
                    chat = self.query_one(ChatView)
                    chat.add_system_message("Skills deactivated. Returning to normal mode.")
                    feedback_message = "[bold][green]✓[/green][/bold] Normal mode activated."
                else:
                    feedback_message = f"[bold][red]✗[/red][/bold] Unknown command: [code]/{command_name}[/code]"
            else:
                feedback_message = (
                    f"[bold][yellow]⚠[/yellow][/bold] Skills not available yet. "
                    f"Command [code]/{command_name}[/code] queued."
                )

        if feedback_message:
            chat = self.query_one(ChatView)
            chat.add_system_message(feedback_message)

    def _recall_command(self, argument_text: str) -> bool | None:
        """/recall [hint] \u2014 surface a memory association immediately.

        Runs the association generator off the UI thread, then echoes the
        result into the chat view so the command is visible even without the
        memory_association sidebar panel mounted. Returns False (suppressing
        the dispatcher's success feedback) because it reports its own outcome.
        """
        chat = self.query_one(ChatView)
        if self._session.association_generator is None:
            chat.add_system_message("Memory associations unavailable \u2014 no memory store configured.")
            return False

        async def _recall_worker() -> None:
            recall_async = getattr(self._session, "recall_memory_async", None)
            if callable(recall_async):
                surfaced_association = await recall_async(argument_text)
            else:
                surfaced_association = await asyncio.to_thread(self._session.recall_memory, argument_text)
            if surfaced_association is None:
                chat.add_system_message("No memories to surface right now.")
            else:
                summary_text = surfaced_association.memory_summary or surfaced_association.memory_content[:80]
                chat.add_system_message(f"\U0001f4ad this reminds me of \u2014 {summary_text}")

        self.run_worker(_recall_worker, exit_on_error=False)
        return False

    def _fork_command(self, argument_text: str) -> bool | None:
        """/fork [name] — branch the session context into a new session.

        Returns False (suppressing success feedback) when there is nothing to
        fork; the fork name keeps its original case.
        """
        chat = self.query_one(ChatView)
        if not self._session.context.messages:
            chat.add_system_message("[warning]Context is empty — write some messages before forking context.[/warning]")
            return False

        fork_name_argument = argument_text or None
        fork_async = getattr(self._session, "fork_async", None)
        if not inspect.iscoroutinefunction(fork_async):
            new_session_id = self._session.fork(name=fork_name_argument)
            self.app._update_title()
            name_label = f" named '[bold cyan]{fork_name_argument}[/bold cyan]'" if fork_name_argument else ""
            chat.add_system_message(
                f"🍴 Context forked into new session branch [bold green]{new_session_id[:8]}[/bold green]{name_label}! "
                "Subsequent messages will be saved to this new session branch."
            )
            return None

        async def _run_fork() -> None:
            new_session_id = await fork_async(name=fork_name_argument)
            if not self.is_mounted:
                return
            self.app._update_title()
            name_label = f" named '[bold cyan]{fork_name_argument}[/bold cyan]'" if fork_name_argument else ""
            chat.add_system_message(
                f"🍴 Context forked into new session branch [bold green]{new_session_id[:8]}[/bold green]{name_label}! "
                "Subsequent messages will be saved to this new session branch."
            )

        self.run_worker(_run_fork(), group="session-io", exclusive=True, exit_on_error=False)
        return None

    def _set_command(self, argument_text: str) -> bool | None:
        """/set <replacement_text> — override the last assistant message.

        Returns False (suppressing success feedback) when no text was given.
        """
        chat = self.query_one(ChatView)
        if not argument_text:
            chat.add_system_message("Usage: /set <replacement_text>")
            return False
        if self._session.context.replace_last_assistant(argument_text):
            chat.add_system_message("Last response overridden.")
        else:
            chat.add_system_message("No text-only assistant message to override.")
        return None
