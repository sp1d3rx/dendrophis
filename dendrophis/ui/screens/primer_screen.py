"""PrimerScreen — manage tracked files in the project primer."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar

from rich.markup import escape
from textual import events, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, Static

from dendrophis.context.tokenizer import count_tokens
from dendrophis.memory.project import _project_id, detect_project_root, load_primer
from dendrophis.ui.common import find_matching_files
from dendrophis.ui.widgets.input_bar import FileAutocomplete

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class PrimerScreen(Screen):
    """Full-screen primer file manager."""

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("escape", "dismiss_modal", "Close"),
        ("delete", "untrack_selected", "Untrack selected file"),
    ]

    DEFAULT_CSS = """
    PrimerScreen {
        width: 100%;
        height: 100%;
        background: $surface;
    }
    #primer-container {
        width: 100%;
        height: 1fr;
        padding: 1 2;
    }
    .section-label {
        margin-top: 1;
        margin-bottom: 1;
        border-top: solid $primary 30%;
        padding-top: 1;
    }
    #file-table {
        height: 1fr;
        min-height: 12;
        border: solid $panel-lighten-1;
        margin-bottom: 1;
    }
    #add-row {
        height: 3;
        margin-top: 1;
    }
    #add-input {
        width: 1fr;
        margin-right: 1;
    }
    /* Explicit heights: the exclude row's Input/Label defaulted to auto and
       stretched the row to 9, eating the file list's 1fr share. */
    #exclude-row {
        height: 3;
        margin-top: 1;
    }
    #exclude-label {
        width: 22;
        height: 3;
        padding: 1 1 0 0;
        color: $text-muted;
    }
    #exclude-input {
        width: 1fr;
        height: 3;
    }
    #add-btn {
        width: 12;
    }
    #status-label {
        height: 1;
        color: $text-muted;
        margin-bottom: 1;
    }
    #actions {
        height: auto;
        margin-top: 1;
    }
    #untrack-btn {
        margin-right: 1;
    }
    #save-btn {
        margin-right: 1;
    }
    /* Dropdown overlays the add-row area (layer: top keeps it above the
       container). The vertical offset is computed in on_mount from the actual
       input/footer geometry — FileAutocomplete's own DEFAULT_CSS (offset 2 -6)
       wins over type selectors here, so it must not be relied on. */
    """

    def __init__(self, session: Session) -> None:
        super().__init__()
        self._session = session
        self._file_paths: list[str] = []
        self._completing: bool = False
        self._applying_suggestion: bool = False
        self._suppressed_autocomplete_value: str | None = None
        # Paths clicked for removal; confirmed by the Untrack button or Del.
        self._mark_for_removal: set[str] = set()

    def _current_exclude_patterns_text(self) -> str:
        return ", ".join(self._session.config.caching.primer_exclude_patterns)

    def _save_exclude_patterns(self) -> bool:
        """Persist the exclude-patterns input to caching.primer_exclude_patterns.

        No-op when unchanged. On change: write the config, reload the session
        config (refreshing the primer manager's patterns live), and refresh the
        file list so newly excluded entries prune immediately. Returns False
        only when saving failed so callers can keep the error visible.
        """
        status = self.query_one("#status-label", Label)
        patterns_text = self.query_one("#exclude-input", Input).value
        new_patterns = [pattern.strip() for pattern in patterns_text.split(",") if pattern.strip()]
        if new_patterns == list(self._session.config.caching.primer_exclude_patterns):
            return True
        try:
            self._session.config_loader.set_config_value(["caching", "primer_exclude_patterns"], new_patterns)
            # Mirror the change onto the in-memory config too: the file-list
            # prune below reads session.config, and a real Session.refresh
            # handles reload_config synchronously (no awaiting needed).
            self._session.config.caching.primer_exclude_patterns = new_patterns
            self._session.reload_config()
        except Exception as save_error:
            status.update(f"[red]Could not save exclude patterns: {escape(str(save_error))}[/red]")
            return False
        self._refresh_list()
        return True

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="primer-container"):
            yield Static("Project Primer — Tracked Files", classes="section-label")
            yield Label("", id="status-label")
            yield DataTable(id="file-table", cursor_type="row", zebra_stripes=True)
            with Horizontal(id="add-row"):
                yield Input(placeholder="File path to add (relative to project root)…", id="add-input")
                yield Button("Add File", id="add-btn", variant="primary")
            with Horizontal(id="exclude-row"):
                yield Label("Exclude patterns:", id="exclude-label")
                yield Input(value=self._current_exclude_patterns_text(), id="exclude-input")
            with Horizontal(id="actions"):
                yield Button("Untrack Selected", id="untrack-btn", variant="error")
                yield Button("Save Patterns", id="save-btn", variant="success")
                yield Button("Cancel (Esc)", id="close-btn")
        yield FileAutocomplete()
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#file-table", DataTable)
        table.add_column("File", key="path")
        table.add_column("Language", key="language")
        table.add_column("Summary Tokens", key="tokens")
        self._refresh_list()
        self.query_one("#add-input", Input).focus()

    def _position_autocomplete(self) -> None:
        """Anchor the dropdown directly below the add-input row.

        FileAutocomplete's own DEFAULT_CSS docks it to the screen bottom with a
        fixed offset tuned for the main input bar, which landed it on top of the
        typing area here. Called lazily when suggestions appear — at mount time
        the layout has not been measured yet. The dropdown sits entirely ABOVE
        the add-input row (covering the file list, like the main screen's
        dropdown above the input bar) so it never obscures what is being typed.
        """
        autocomplete = self.query_one(FileAutocomplete)
        add_input = self.query_one("#add-input", Input)
        footer = self.query_one(Footer)
        exclude_row = self.query_one("#exclude-row", Horizontal)
        actions = self.query_one("#actions", Horizontal)

        # Empirically (Textual 6.x) the docked baseline absorbs the widget's own
        # CSS offset: a lift of rows_to_clear + 1 puts the dropdown's bottom
        # edge at the input row's bottom edge, so adding the input's own height
        # lifts it clear to sit just above the input's top edge.
        rows_to_clear = (
            (exclude_row.size.height + 1)  # +1 margin
            + (actions.size.height + 1)
            + (self.screen.size.height - footer.region.y)  # footer strip
        )
        lift = rows_to_clear + 1 + add_input.region.height
        autocomplete.styles.width = 50
        autocomplete.styles.offset = (2, -lift)

    def _refresh_list(self) -> None:
        root = detect_project_root()
        table = self.query_one("#file-table", DataTable)
        table.clear()

        if root is None:
            self._file_paths = []
            self.query_one("#status-label", Label).update("No project root detected.")
            return

        primer = load_primer(_project_id(root), self._session.config.caching.primer_exclude_patterns)
        if primer is None or not primer.key_files:
            self._file_paths = []
            self.query_one("#status-label", Label).update("No files tracked yet. Add one below.")
            return

        self._file_paths = [entry.path for entry in primer.key_files]
        self._mark_for_removal.clear()
        count = len(self._file_paths)
        self.query_one("#status-label", Label).update(f"{count} file(s) tracked — click a row to mark ✗ for removal")
        total_tokens = 0
        for entry in primer.key_files:
            # Summary tokens: what this file actually costs the injected primer
            # manifest, not the full file size.
            tokens = count_tokens(entry.summary) if entry.summary else 0
            total_tokens += tokens
            table.add_row(entry.path, entry.language or "", f"{tokens:,}", key=entry.path)
        if count:
            self.query_one("#status-label", Label).update(
                f"{count} file(s) tracked, {total_tokens:,} summary tokens total — click a row to mark ✗"
            )

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        """Clicking a row toggles its ✗ removal marker (arrow-nav only moves the cursor)."""
        table = self.query_one("#file-table", DataTable)
        path = event.row_key.value
        row_index = next(
            (index for index, tracked in enumerate(self._file_paths) if tracked == path),
            None,
        )
        if row_index is None:
            return
        status = self.query_one("#status-label", Label)
        if path in self._mark_for_removal:
            self._mark_for_removal.discard(path)
            table.update_cell_at((row_index, 0), path)
            status.update(f"Un-marked '{escape(path)}'")
        else:
            self._mark_for_removal.add(path)
            table.update_cell_at((row_index, 0), f"✗ {path}")
            status.update(f"Marked '{escape(path)}' for removal — Untrack or Del to apply")

    def _untrack_selected(self) -> None:
        """Remove all ✗-marked rows (or the cursor row if none are marked)."""
        table = self.query_one("#file-table", DataTable)
        status = self.query_one("#status-label", Label)
        if table.row_count == 0:
            return
        previously_marked = set(self._mark_for_removal)
        if previously_marked:
            paths_to_remove = sorted(previously_marked)
        else:
            cell_key = table.coordinate_to_cell_key(table.cursor_coordinate)
            # RowKey is a StringKey wrapper; str() renders the object repr, not the path.
            cursor_path = cell_key.row_key.value
            paths_to_remove = [cursor_path]
        removed: list[str] = []
        failed: list[str] = []
        for path in paths_to_remove:
            if self._session.untrack_file(path):
                removed.append(path)
                self._mark_for_removal.discard(path)
            else:
                failed.append(path)
        if removed:
            self._refresh_list()
            for failed_path in failed:
                if failed_path in previously_marked:
                    row_index = next(
                        (index for index, tracked in enumerate(self._file_paths) if tracked == failed_path),
                        None,
                    )
                    if row_index is not None:
                        self._mark_for_removal.add(failed_path)
                        table.update_cell_at((row_index, 0), f"✗ {failed_path}")
        if failed:
            status.update(f"[red]Could not untrack: {escape(', '.join(failed))}[/red]")
        elif removed:
            status.update(f"Untracked '{escape(removed[-1])}'")

    def action_untrack_selected(self) -> None:
        self._untrack_selected()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "add-btn":
            self._add_file()
        elif event.button.id == "untrack-btn":
            self._untrack_selected()
        elif event.button.id == "close-btn":
            self.dismiss()
        elif event.button.id == "save-btn":
            self._save_and_close()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "add-input":
            self._add_file()

    def _save_and_close(self) -> None:
        # File removal is immediate (Untrack Selected / Del); Save only persists
        # the exclude-patterns field. Keep the screen open if saving failed.
        if self._save_exclude_patterns():
            self.dismiss()

    def _add_file(self) -> None:
        inp = self.query_one("#add-input", Input)
        path = inp.value.strip()
        if not path:
            return
        status = self.query_one("#status-label", Label)
        ok = self._session.track_file(path)
        if ok:
            inp.value = ""
            self._refresh_list()
        else:
            status.update(f"[red]Could not add '{escape(path)}' — file may not exist.[/red]")

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "add-input":
            if self._applying_suggestion:
                return
            if self._suppressed_autocomplete_value is not None:
                suppressed_value = self._suppressed_autocomplete_value
                self._suppressed_autocomplete_value = None
                if event.value == suppressed_value:
                    return
            self._update_autocomplete(event.value)

    def on_descendant_blur(self) -> None:
        self._close_autocomplete()

    def on_key(self, event: events.Key) -> None:
        if self._completing:
            autocomplete_dropdown = self.query_one(FileAutocomplete)
            input_field = self.query_one("#add-input", Input)

            if event.key in ("up", "down"):
                event.prevent_default()
                event.stop()
                if autocomplete_dropdown.option_count > 0:
                    if event.key == "down":
                        autocomplete_dropdown.action_cursor_down()
                    else:
                        autocomplete_dropdown.action_cursor_up()
                return

            if event.key in ("enter", "tab"):
                selected = autocomplete_dropdown.selected
                if selected:
                    event.prevent_default()
                    event.stop()
                    self._applying_suggestion = True
                    self._suppressed_autocomplete_value = selected
                    try:
                        input_field.value = selected
                        input_field.cursor_position = len(selected)
                        self._close_autocomplete()
                    finally:
                        self._applying_suggestion = False
                return

            if event.key == "escape":
                event.prevent_default()
                event.stop()
                self._close_autocomplete()
                return

    def _close_autocomplete(self) -> None:
        self._completing = False
        autocomplete_dropdown = self.query_one(FileAutocomplete)
        autocomplete_dropdown.set_suggestions([])

    def _update_autocomplete(self, prefix: str) -> None:
        cleaned_prefix = prefix.strip().lstrip("./")
        if not cleaned_prefix:
            self._close_autocomplete()
            return
        # Shared workspace walk (prunes ignored + primer-excluded directories,
        # descends straight into named subdirectories) off the UI thread.
        # Calling the decorated method starts the worker; exclusive=True in the
        # decorator cancels any in-flight walk from an earlier keystroke.
        self._autocomplete_job(cleaned_prefix)

    @work(exclusive=True, group="primer_file_autocomplete")
    async def _autocomplete_job(self, cleaned_prefix: str) -> None:
        if not self.is_mounted:
            return
        add_input = self.query_one("#add-input", Input)
        if not add_input.has_focus:
            self._close_autocomplete()
            return
        prefix = add_input.value  # re-read: the user may have typed while walking
        matches = await asyncio.to_thread(
            find_matching_files,
            prefix.strip().lstrip("./"),
            10,
            list(self._session.config.caching.primer_exclude_patterns),
        )
        if not self.is_mounted:
            return
        if (
            not add_input.has_focus
            or self._suppressed_autocomplete_value == add_input.value
            or not matches
            or add_input.value.strip().lstrip("./") != prefix.strip().lstrip("./")
        ):
            self._close_autocomplete()
            return
        autocomplete_dropdown = self.query_one(FileAutocomplete)
        self._completing = True
        # Position lazily: layout is measured by now, unlike at mount time.
        self._position_autocomplete()
        autocomplete_dropdown.set_suggestions(matches, kind="file")

    def action_dismiss_modal(self) -> None:
        self.dismiss()
