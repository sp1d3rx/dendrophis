"""Slash command handling and session action dispatcher for MainScreen."""

from __future__ import annotations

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

            for message in self._session.context.messages:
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
        chat.add_system_message(
            f"🍴 Switched to origin session [bold green]{self._session.session_id[:8]}[/bold green] "
            f"({loaded_info.get('message_count', 0)} messages)."
        )
        self._debug_widget.write(f"[NOTIFY] Switched to origin session {self._session.session_id[:8]}")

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
        """Handle user input from the chat bar."""
        command_string = event.text.strip().lower()
        if command_string == "/export":
            self._export_session()
            return
        if command_string == "/clear":
            self.action_clear_chat()
            return
        if command_string == "/fresh":
            self._fresh_chat()
            return
        if command_string == "/compact":
            self._compact_context()
            return
        if command_string == "/help":
            self._show_help()
            return
        if command_string == "/hello":
            chat = self.query_one(ChatView)
            chat.add_system_message("Hello! 👋 I'm Dendrophis, your coding assistant.")
            return
        if command_string.startswith("/fork") and (len(command_string) == 5 or command_string[5] == " "):
            chat = self.query_one(ChatView)
            if not self._session.context.messages:
                chat.add_system_message(
                    "[warning]Context is empty — write some messages before forking context.[/warning]"
                )
                return

            fork_name_argument = event.text.strip()[5:].strip() or None
            new_session_id = self._session.fork(name=fork_name_argument)
            self.app._update_title()

            name_label = f" named '[bold cyan]{fork_name_argument}[/bold cyan]'" if fork_name_argument else ""
            chat.add_system_message(
                f"🍴 Context forked into new session branch [bold green]{new_session_id[:8]}[/bold green]{name_label}! "
                "Subsequent messages will be saved to this new session branch."
            )
            return
        if command_string == "/origin":
            self._go_to_origin()
            return
        stripped_input = event.text.strip()
        if command_string == "/set" or command_string.startswith("/set "):
            chat = self.query_one(ChatView)
            override_text = stripped_input[4:].strip()
            if not override_text:
                chat.add_system_message("Usage: /set <replacement_text>")
                return
            if self._session.context.replace_last_assistant(override_text):
                chat.add_system_message("Last response overridden.")
            else:
                chat.add_system_message("No assistant message to override.")
            return
        if stripped_input.startswith("/"):
            self._execute_slash_command(stripped_input)
            return

        chat = self.query_one(ChatView)

        # Inject @file contents into context
        for file_path in event.file_paths:
            self._session.context.append_file(str(file_path), file_path.read_text(errors="replace"))

        if not event.text:
            return

        chat.add_user_message(event.text)
        # Start streaming in background - events will update UI
        self.run_worker(self._session.send_message(event.text), exclusive=True, exit_on_error=False)

    def action_clear_chat(self) -> None:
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
            injected_files = injection_result.get("injected_files", [])
            injected_summary = f" ({', '.join(injected_files)})" if injected_files else ""
            chat.add_system_message(
                f"Project primer re-loaded: {injection_result['injected']} file(s) injected{injected_summary}"
            )
        self._show_help()

    def _fresh_chat(self) -> None:
        """Clear chat without injecting primer — truly fresh start."""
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
                self._is_compacting = False

        self.run_worker(do_compact(), group="compaction", exclusive=True, exit_on_error=False)

    def on_skills_panel_skill_clicked(self, event: SkillsPanel.SkillClicked) -> None:
        """Activate a skill clicked in the SkillsPanel with full chat feedback."""
        self._execute_slash_command(f"/{event.skill_name}")

    def _execute_slash_command(self, command: str) -> None:
        """Execute a slash command immediately and provide feedback."""
        command_parts = command[1:].split(maxsplit=1)
        command_name = command_parts[0].lower() if command_parts else ""

        builtin_commands = {
            "hello": lambda: self.query_one(ChatView).add_system_message(
                "Hello! 👋 I'm Dendrophis, your coding assistant."
            ),
            "help": self._show_help,
            "clear": self.action_clear_chat,
            "fresh": self._fresh_chat,
            "compact": self._compact_context,
            "fork": lambda: self._process_input(InputBar.Submitted(command, [])),
            "export": self._export_session,
            "set": lambda: self._process_input(InputBar.Submitted(command, [])),
        }

        if command_name in builtin_commands:
            builtin_commands[command_name]()
            feedback_message = f"[bold]✅[/bold] Command [code]/{command_name}[/code] executed"
        else:
            skill_manager_available = (
                hasattr(self, "_session")
                and self._session
                and hasattr(self._session, "_skill_manager")
                and self._session._skill_manager
            )
            if skill_manager_available:
                canonical_name = self._session._skill_manager._resolve_name(command_name)
                if canonical_name in self._session._skill_manager._all_skills:
                    skill_instance = self._session._skill_manager._all_skills[canonical_name]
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

        chat = self.query_one(ChatView)
        chat.add_system_message(feedback_message)
