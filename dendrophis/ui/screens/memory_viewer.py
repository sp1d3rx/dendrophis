"""MemoryViewerScreen — searchable list and details of saved memories."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar

from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Input, Label, Static, TextArea

from dendrophis.memory.events import stats_updated_event
from dendrophis.memory.search import MemorySearcher

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class MemoryViewerScreen(ModalScreen[None]):
    """Modal for browsing, searching, and viewing saved memories."""

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("escape", "dismiss_modal", "Close"),
    ]

    DEFAULT_CSS = """
    MemoryViewerScreen {
        align: center middle;
    }
    #memory-picker-container {
        width: 95%;
        height: 90%;
        max-width: 160;
        max-height: 50;
        border: thick $accent;
        background: $panel;
        padding: 1;
        overflow: hidden;
    }
    #memory-list-container {
        width: 50%;
        height: 1fr;
        border-right: solid $panel-lighten-1;
        margin-top: 1;
        margin-right: 1;
        background: $surface;
        overflow-y: auto;
    }
    #memory-detail-container {
        width: 50%;
        height: 1fr;
        margin-top: 1;
        background: $surface;
        overflow-y: auto;
    }
    #memory-detail-container.hidden {
        display: none;
    }
    .detail-panel {
        width: 100%;
        height: 1fr;
    }
    .detail-panel.hidden {
        display: none;
    }
    #memory-picker-status {
        color: $text-muted;
        height: 1;
        margin: 0 1;
    }
    .panel-title {
        text-style: bold;
        margin-bottom: 1;
    }
    .memory-card {
        width: 100%;
        height: auto;
        padding: 0 1;
        margin: 0;
        border-bottom: solid $panel-lighten-1;
        background: $surface;
    }
    .memory-card:hover {
        background: $boost;
    }
    .memory-card.selected {
        background: $boost;
        border-bottom: solid $accent;
    }
    .detail-content {
        width: 100%;
        height: auto;
        padding: 1;
        border: solid $panel-lighten-1;
        background: $surface;
        margin-top: 1;
        overflow-y: auto;
    }
    .action-buttons {
        width: 100%;
        height: auto;
        margin-top: 1;
    }
    .action-buttons Button {
        width: 48%;
    }
    #edit-textarea {
        width: 100%;
        height: 1fr;
    }
    """

    # Search only kicks in once the query has real substance; shorter input
    # would fire an embedder round-trip per keystroke for noise results.
    MIN_SEARCH_CHARS = 4

    SEARCH_DEBOUNCE_SECONDS = 0.15

    def __init__(self, session: Session) -> None:
        super().__init__()
        self._session = session
        self._selected_memory_id: str | None = None
        self._search_timer: Timer | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="memory-picker-container"):
            yield Static("Browse & Search Memories", classes="panel-title")
            yield Input(placeholder="Search memories (semantic & keyword search)...", id="memory-search")
            yield Label("", id="memory-picker-status")
            with Horizontal(id="memory-picker-body"):
                with Vertical(id="memory-list-container"):
                    yield Label("Memories", id="memory-list-title")
                with Vertical(id="memory-detail-container", classes="hidden"):
                    # View panel — always in DOM
                    with Vertical(id="detail-view-panel", classes="detail-panel"):
                        yield Label("Memory Details", id="detail-title", classes="panel-title")
                        yield Static("", id="detail-content", classes="detail-content")
                        with Horizontal(id="view-actions", classes="action-buttons"):
                            yield Button("Edit", id="detail-edit")
                            yield Button("Delete", id="detail-delete")
                    # Edit panel — always in DOM
                    with Vertical(id="detail-edit-panel", classes="detail-panel hidden"):
                        yield TextArea(text="", id="edit-textarea")
                        yield Input(
                            placeholder="Tags (comma-separated), e.g. python, debugging",
                            id="edit-tags",
                        )
                        with Horizontal(id="edit-actions", classes="action-buttons"):
                            yield Button("Save Changes", id="edit-save")
                            yield Button("Cancel", id="edit-cancel")

    def on_mount(self) -> None:
        """Populate the memory list and focus search input."""
        self.query_one("#memory-search", Input).focus()
        self._update_list("")

    @staticmethod
    def _query_memories_sync(memory_store: Any, cleaned_query: str) -> tuple[str, list[tuple[float, Any, str]]]:
        """Query or search memories synchronously (safe to run in worker thread)."""
        if not cleaned_query:
            memories = memory_store.list_memories(limit=50)
            return (
                f"Loaded {len(memories)} recent memories.",
                [(1.0, memory_item, "saved") for memory_item in memories],
            )
        searcher = MemorySearcher(memory_store)
        results = searcher.search(query=cleaned_query, limit=50)
        return (
            f"Found {len(results)} matching memories for query.",
            [(result_item.score, result_item.memory, result_item.method) for result_item in results],
        )

    def _render_scored_memories(
        self,
        list_container: Vertical,
        status_label: Label,
        status_message: str,
        scored_memories: list[tuple[float, Any, str]],
        has_query: bool,
    ) -> None:
        list_container.remove_children(Button)
        status_label.update(status_message)
        for score, memory_item, _method in scored_memories:
            memory_id = memory_item.id
            short_id = memory_id[:8]
            content = memory_item.content
            tags = memory_item.tags
            created_at = memory_item.created_at
            source = memory_item.source

            readable_time = ""
            if created_at:
                try:
                    parsed_time = datetime.fromisoformat(created_at)
                    readable_time = parsed_time.strftime("%Y-%m-%d %H:%M:%S")
                except Exception:
                    readable_time = created_at[:19].replace("T", " ")

            card_parts = []
            header = f"[bold cyan]Memory {escape(short_id)}[/] [dim]•[/] [cyan]{escape(source)}[/]"
            if has_query:
                header += f" [dim]•[/] [yellow]score:{score:.4f}[/]"
            if readable_time:
                header += f" [dim]•[/] [dim]{escape(readable_time)}[/]"
            card_parts.append(header)

            preview_length = 180
            preview_text = content[:preview_length] + "..." if len(content) > preview_length else content
            card_parts.append(f"[white]{escape(preview_text)}[/white]")

            if tags:
                tags_str = ", ".join(f"#{escape(tag_item)}" for tag_item in tags)
                card_parts.append(f"[dim]Tags:[/] [italic green]{tags_str}[/]")

            card_button = Button("\n".join(card_parts))
            card_button._memory_id = memory_id
            card_button.add_class("memory-card")
            if self._selected_memory_id == memory_id:
                card_button.add_class("selected")
            list_container.mount(card_button)

    async def _update_list_async(self, cleaned_query: str) -> None:
        memory_store = self._session.memory_store
        status_label = self.query_one("#memory-picker-status", Label)
        list_container = self.query_one("#memory-list-container", Vertical)
        if not memory_store:
            list_container.remove_children(Button)
            status_label.update("[red]Memory store is not available.[/red]")
            return
        try:
            status_message, scored_memories = await asyncio.to_thread(
                self._query_memories_sync, memory_store, cleaned_query
            )
            self._render_scored_memories(
                list_container, status_label, status_message, scored_memories, bool(cleaned_query)
            )
        except Exception as error:
            status_label.update(f"[red]Error searching memories: {escape(str(error))}[/red]")

    def _update_list(self, filter_text: str) -> None:
        """Rebuild the memory list based on search/filter criteria."""
        cleaned_query = filter_text.strip()
        if self.is_running:
            self.run_worker(self._update_list_async(cleaned_query), group="memory_search", exclusive=True)
            return

        memory_store = self._session.memory_store
        status_label = self.query_one("#memory-picker-status", Label)
        list_container = self.query_one("#memory-list-container", Vertical)
        if not memory_store:
            list_container.remove_children(Button)
            status_label.update("[red]Memory store is not available.[/red]")
            return
        try:
            status_message, scored_memories = self._query_memories_sync(memory_store, cleaned_query)
            self._render_scored_memories(
                list_container, status_label, status_message, scored_memories, bool(cleaned_query)
            )
        except Exception as error:
            status_label.update(f"[red]Error searching memories: {escape(str(error))}[/red]")

    def _show_detail(self, memory_item) -> None:
        """Display the full detail panel for a memory."""
        if not memory_item:
            return

        self._selected_memory_id = memory_item.id

        # Show the detail container
        detail_container = self.query_one("#memory-detail-container", Vertical)
        detail_container.remove_class("hidden")

        # Show view panel, hide edit panel
        self.query_one("#detail-view-panel", Vertical).remove_class("hidden")
        self.query_one("#detail-edit-panel", Vertical).add_class("hidden")

        # Build detail content
        detail_parts = []

        # Header info
        detail_parts.append(f"[bold cyan]Memory ID:[/bold cyan] {escape(str(memory_item.id))}")
        detail_parts.append(f"[bold cyan]Source:[/bold cyan] {escape(str(memory_item.source))}")
        if memory_item.project_id:
            detail_parts.append(f"[bold cyan]Project:[/bold cyan] {escape(str(memory_item.project_id))}")
        if memory_item.session_id:
            detail_parts.append(f"[bold cyan]Session:[/bold cyan] {escape(str(memory_item.session_id))}")
        if memory_item.created_at:
            detail_parts.append(f"[bold cyan]Created:[/bold cyan] {escape(str(memory_item.created_at))}")
        if memory_item.updated_at:
            detail_parts.append(f"[bold cyan]Updated:[/bold cyan] {escape(str(memory_item.updated_at))}")
        if memory_item.score:
            detail_parts.append(f"[bold cyan]Score:[/bold cyan] {memory_item.score}")

        # Tags
        if memory_item.tags:
            tags_str = ", ".join(f"#{escape(tag_item)}" for tag_item in memory_item.tags)
            detail_parts.append(f"[bold cyan]Tags:[/bold cyan] {tags_str}")

        # Separator and content
        detail_parts.append("")
        detail_parts.append("[bold]Content:[/bold]")
        detail_parts.append(escape(memory_item.content))

        detail_text = "\n".join(detail_parts)
        detail_static = self.query_one("#detail-content", Static)
        detail_static.update(detail_text)

        # Update card selection state
        list_container = self.query_one("#memory-list-container", Vertical)
        for widget in list_container.query("Button"):
            widget.remove_class("selected")
            if getattr(widget, "_memory_id", None) == memory_item.id:
                widget.add_class("selected")

    def _clear_detail(self) -> None:
        """Clear the detail panel and selection."""
        self._selected_memory_id = None

        # Clear detail content in place
        detail_static = self.query_one("#detail-content", Static)
        detail_static.update("")

        # Hide the detail container entirely
        detail_container = self.query_one("#memory-detail-container", Vertical)
        detail_container.add_class("hidden")

        list_container = self.query_one("#memory-list-container", Vertical)
        for widget in list_container.query("Button"):
            widget.remove_class("selected")

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter the memory list as the user types, debounced.

        Each keystroke resets a short timer instead of querying immediately:
        every search embeds the query via an HTTP round-trip to the embedder,
        so firing per keystroke would waste requests on partial words whose
        results are discarded anyway.
        """
        if event.input.id != "memory-search":
            return
        if self._search_timer is not None:
            self._search_timer.stop()
        query_text = event.value.strip()
        if len(query_text) < self.MIN_SEARCH_CHARS:
            # Below the threshold: show the recent list immediately, no embed.
            self._update_list("")
            return
        self._search_timer = self.set_timer(self.SEARCH_DEBOUNCE_SECONDS, lambda: self._update_list(query_text))

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Enter searches immediately, cancelling any pending debounce."""
        if event.input.id == "memory-search":
            if self._search_timer is not None:
                self._search_timer.stop()
            self._update_list(event.value.strip())

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle card selection, edit, and delete actions."""
        button_id = event.button.id

        # Card selection (cards store memory_id as custom attribute)
        memory_id = getattr(event.button, "_memory_id", None)
        if memory_id:
            if self._session.memory_store:
                memory_item = self._session.memory_store.get_memory(memory_id)
                if memory_item:
                    self._show_detail(memory_item)
            return

        # Edit button (view panel)
        if button_id == "detail-edit":
            self._start_edit()
            return

        # Delete button (view panel)
        if button_id == "detail-delete":
            self._delete_memory()
            return

        # Save button (edit panel)
        if button_id == "edit-save":
            self._save_edit()
            return

        # Cancel button (edit panel)
        if button_id == "edit-cancel":
            self._cancel_edit()
            return

    def _start_edit(self) -> None:
        """Switch the detail panel to edit mode."""
        if not self._selected_memory_id or not self._session.memory_store:
            return

        memory_item = self._session.memory_store.get_memory(self._selected_memory_id)
        if not memory_item:
            return

        # Hide view panel, show edit panel
        self.query_one("#detail-view-panel", Vertical).add_class("hidden")
        self.query_one("#detail-edit-panel", Vertical).remove_class("hidden")

        # Populate edit fields
        edit_textarea = self.query_one("#edit-textarea", TextArea)
        edit_textarea.text = memory_item.content

        tags_input = self.query_one("#edit-tags", Input)
        tags_input.value = ", ".join(memory_item.tags) if memory_item.tags else ""

    def _save_edit(self) -> None:
        """Save edited memory content and tags."""
        if not self._selected_memory_id or not self._session.memory_store:
            return

        edit_textarea = self.query_one("#edit-textarea", TextArea)
        new_content = edit_textarea.text

        # Parse tags from comma-separated input
        tags_input = self.query_one("#edit-tags", Input)
        new_tags = [tag.strip().lstrip("#") for tag in tags_input.value.split(",") if tag.strip()]

        # Update the memory
        self._session.memory_store.update_memory(self._selected_memory_id, content=new_content, tags=new_tags)
        # Tag edits can shift tag stats; keep bus consumers in sync.
        self._publish_stats_updated()

        # Refresh the list and show detail again
        self._update_list(self.query_one("#memory-search", Input).value)
        self._show_detail(self._session.memory_store.get_memory(self._selected_memory_id))
        self.query_one("#memory-search", Input).focus()

    def _cancel_edit(self) -> None:
        """Cancel editing and restore detail view."""
        if not self._selected_memory_id or not self._session.memory_store:
            return

        memory_item = self._session.memory_store.get_memory(self._selected_memory_id)
        if not memory_item:
            return

        # Switch back to view panel
        self.query_one("#detail-view-panel", Vertical).remove_class("hidden")
        self.query_one("#detail-edit-panel", Vertical).add_class("hidden")

        # Rebuild detail content
        self._update_list(self.query_one("#memory-search", Input).value)
        self._show_detail(memory_item)

    def _delete_memory(self) -> None:
        """Delete the currently selected memory."""
        if not self._selected_memory_id or not self._session.memory_store:
            return

        memory_id = self._selected_memory_id
        self._session.memory_store.delete_memory(memory_id)
        # The store changed outside the memory tools; publish fresh stats so
        # web bridge / stats consumers do not drift until the next tool save.
        self._publish_stats_updated()

        # Refresh the list and clear detail
        self._update_list("")
        self._clear_detail()
        self.query_one("#memory-search", Input).focus()

    def _publish_stats_updated(self) -> None:
        """Publish MemoryStatsUpdatedEvent after a direct store mutation.

        Best-effort: a missing bus or a stats failure must never break the
        viewer interaction.
        """
        event_bus = getattr(self._session, "event_bus", None)
        memory_store = self._session.memory_store
        if event_bus is None or memory_store is None:
            return
        try:
            stats_event = stats_updated_event(memory_store)
            if stats_event is not None:
                event_bus.publish(stats_event)
        except Exception:
            pass

    def action_dismiss_modal(self) -> None:
        """Close the memory viewer modal."""
        self.dismiss()
