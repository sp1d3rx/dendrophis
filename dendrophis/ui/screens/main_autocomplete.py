"""Autocomplete and suggestion handling for MainScreen input."""

from __future__ import annotations

import asyncio
import re
from typing import TYPE_CHECKING

from dendrophis.ui.common import find_matching_files
from dendrophis.ui.widgets.input_bar import FileAutocomplete, InputBar

if TYPE_CHECKING:
    from dendrophis.session.session import Session

_ARGUMENT_COMMANDS = frozenset({"/set", "/fork"})
_find_matching_files = find_matching_files


class MainScreenAutocomplete:
    """Mixin handling file and slash command autocompletions for MainScreen."""

    _session: Session

    def on_input_bar_request_autocomplete(self, event: InputBar.RequestAutocomplete) -> None:
        """Find matching files or commands and update the suggestion list."""
        autocomplete_widget = self.query_one(FileAutocomplete)
        if event.prefix is None:
            autocomplete_widget.set_suggestions([])
            return

        if event.kind == "command":
            self._complete_commands(autocomplete_widget, event.prefix, request_id=event.request_id)
        else:
            self._complete_files(autocomplete_widget, event.prefix, request_id=event.request_id)

    def _get_input_bar_or_none(self) -> InputBar | None:
        try:
            return self.query_one(InputBar)
        except Exception:
            return None

    def _complete_commands(self, autocomplete_widget: FileAutocomplete, prefix: str, *, request_id: int = 0) -> None:
        """Filter available slash commands by prefix."""
        primer_enabled = self._session.config.caching.pr_enabled
        commands = [
            ("/hello", "Greeting from Dendrophis"),
            ("/help", "Show this help message"),
        ]
        if primer_enabled:
            commands.append(("/clear", "Clear chat and reset context (primer re-injected)"))
            commands.append(("/fresh", "Clear chat without primer (truly fresh start)"))
        else:
            commands.append(("/clear", "Clear chat and reset context"))

        commands.extend(
            [
                ("/compact", "Manually compact context to reduce token usage"),
                ("/fork", "Fork current context into a new session branch"),
                ("/origin", "Switch to the parent (origin) session of a fork"),
                ("/export", "Export conversation to markdown file"),
                ("/theme", "Pick a UI theme with live preview"),
                ("/settings", "Open settings screen"),
                ("/recall", "Surface a memory association right now (optionally /recall hint)"),
                ("/exit", "Save session and exit"),
            ]
        )

        commands.append(("/set", "Override the last assistant response"))

        if hasattr(self._session, "_skill_manager") and self._session._skill_manager:
            for skill_name in self._session._skill_manager.list_skills():
                skill_instance = self._session._skill_manager.get_skill(skill_name)
                if skill_instance is None:
                    continue
                description_lines = skill_instance.description.splitlines()
                first_line = description_lines[0] if description_lines else ""
                short_description = " ".join(first_line.split())[:60]
                commands.append((f"/{skill_name}", short_description))
        matched_commands = [
            (command_name, command_description)
            for command_name, command_description in commands
            if command_name.startswith("/" + prefix)
        ]
        suggestions = [
            f"{command_name}  \u2014 {command_description}" for command_name, command_description in matched_commands
        ]
        input_bar = self._get_input_bar_or_none()
        if input_bar is not None and not input_bar.set_autocomplete_open(bool(suggestions), request_id=request_id):
            return
        autocomplete_widget.set_suggestions(suggestions, kind="command")

    def _complete_files(self, autocomplete_widget: FileAutocomplete, prefix: str, *, request_id: int = 0) -> None:
        """Find matching files asynchronously off the UI thread."""
        exclude_patterns = self._session.config.caching.primer_exclude_patterns
        if not getattr(self, "is_running", False):
            matched_files = _find_matching_files(prefix, 15, exclude_patterns)
            input_bar = self._get_input_bar_or_none()
            if input_bar is not None and not input_bar.set_autocomplete_open(
                bool(matched_files), request_id=request_id
            ):
                return
            autocomplete_widget.set_suggestions(matched_files, kind="file")
            return
        self.run_worker(
            self._complete_files_async(autocomplete_widget, prefix, exclude_patterns, request_id=request_id),
            group="file_autocomplete",
            exclusive=True,
        )

    async def _complete_files_async(
        self,
        autocomplete_widget: FileAutocomplete,
        prefix: str,
        exclude_patterns: list[str],
        *,
        request_id: int = 0,
    ) -> None:
        """Run workspace file walk in a worker thread and apply suggestions."""
        matched_files = await asyncio.to_thread(_find_matching_files, prefix, 15, exclude_patterns)
        input_bar = self._get_input_bar_or_none()
        if input_bar is None:
            return
        if not input_bar.set_autocomplete_open(bool(matched_files), request_id=request_id):
            return
        autocomplete_widget.set_suggestions(matched_files, kind="file")

    def on_input_bar_navigate_autocomplete(self, event: InputBar.NavigateAutocomplete) -> None:
        """Navigate up/down in the suggestion list."""
        autocomplete_widget = self.query_one(FileAutocomplete)
        if autocomplete_widget.option_count > 0:
            if event.delta > 0:
                autocomplete_widget.action_cursor_down()
            else:
                autocomplete_widget.action_cursor_up()

    def on_input_bar_select_autocomplete(self, event: InputBar.SelectAutocomplete) -> None:
        """Apply the selected suggestion to the input bar."""
        autocomplete_widget = self.query_one(FileAutocomplete)
        input_bar = self.query_one(InputBar)
        selected_item = autocomplete_widget.selected

        # Hide immediately and close state so Enter never gets trapped.
        autocomplete_widget.set_suggestions([])
        input_bar.set_autocomplete_open(False)

        if selected_item:
            row_index, column_index = input_bar.cursor_location
            line_collection = input_bar.text.split("\n")
            if row_index < 0 or row_index >= len(line_collection):
                input_bar.focus()
                return
            current_line = line_collection[row_index]

            # Check if this is a command selection (contains em dash)
            if " — " in selected_item:
                command_name = selected_item.split(" — ")[0].strip()

                # Commands that take arguments are inserted with a trailing space
                if command_name.startswith("/") and command_name not in _ARGUMENT_COMMANDS:
                    self._execute_slash_command(command_name)
                    input_bar.reset_after_command()
                    input_bar.focus()
                    return

                new_line = command_name + " "
                line_collection[row_index] = new_line
                input_bar.text = "\n".join(line_collection)
                new_column = len(command_name) + 1
                input_bar.move_cursor((row_index, new_column))
            else:
                # File selection: replace the @prefix with @selected
                match_result = re.search(r"@(\S*)$", current_line[:column_index])
                if match_result:
                    start_index = match_result.start()
                    new_line = current_line[:start_index] + f"@{selected_item} " + current_line[column_index:]
                    line_collection[row_index] = new_line
                    input_bar.text = "\n".join(line_collection)
                    new_column = start_index + len(selected_item) + 2
                    input_bar.move_cursor((row_index, new_column))

        # Always restore focus to the input bar
        input_bar.focus()
