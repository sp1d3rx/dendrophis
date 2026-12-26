"""MemoryViewerScreen — searchable list and details of saved memories."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

from rich.markup import escape
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.timer import Timer
from textual.widgets import Button, Input, Label, Static, TextArea

from dendrophis.memory.events import stats_updated_event
from dendrophis.memory.scope import GLOBAL_PROJECT_ID, default_scope
from dendrophis.memory.search import MemorySearcher

if TYPE_CHECKING:
    from dendrophis.memory.models import MemoryEntry
    from dendrophis.session.session import Session

    #: A memory paired with its relevance score and the matching method.
    ScoredMemory = tuple[float, MemoryEntry, str]

logger = logging.getLogger(__name__)

#: Card previews longer than this get an ellipsis.
PREVIEW_LENGTH = 180

#: Project labels longer than this get truncated (terminal width budget).
PROJECT_LABEL_LENGTH = 24

#: Seconds a Delete press stays armed for confirmation before disarming.
DELETE_CONFIRM_SECONDS = 3.0


class _DetailMode(StrEnum):
    NONE = "none"
    VIEWING = "viewing"
    EDITING = "editing"
    SAVING = "saving"
    DELETING = "deleting"


class MemoryCard(Button):
    """A clickable list-card representing one memory.

    Carries its :class:`MemoryEntry` as a typed attribute so the screen can
    resolve clicks without stashing ids on arbitrary widgets.
    """

    def __init__(self, markup: str, memory_item: MemoryEntry) -> None:
        super().__init__(markup)
        self.memory = memory_item
        self.add_class("memory-card")


class MemoryViewerScreen(ModalScreen[None]):
    """Modal for browsing, searching, and viewing saved memories."""

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("escape", "dismiss_modal", "Close"),
        ("s", "toggle_scope", "Toggle scope (current project / all memories)"),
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
    /* Fill the container so long content scrolls inside the panel instead
       of pushing the action buttons out of view. */
    .detail-panel {
        width: 100%;
        height: 100%;
    }
    .detail-panel.hidden {
        display: none;
    }
    #memory-picker-status {
        color: $text-muted;
        height: 1;
        margin: 0 1;
    }
    #scope-header {
        width: 100%;
        height: auto;
    }
    #scope-header .panel-title {
        width: 1fr;
    }
    .scope-toggle-button {
        width: auto;
        margin-bottom: 1;
    }
    .scope-toggle-button.scope-all {
        border: solid $accent;
    }
    .memory-load-more {
        width: 100%;
        margin: 1 0;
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
    /* 1fr minus the two action rows keeps the buttons pinned at the bottom. */
    .detail-content {
        width: 100%;
        height: 1fr;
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
    /* Flex the edit panel so the textarea absorbs slack and the save/cancel
       row stays visible however long the memory is. */
    #detail-edit-panel {
        layout: vertical;
    }
    #edit-textarea {
        width: 100%;
        height: 1fr;
    }
    """

    # Search only kicks in once the query has real substance; shorter input
    # would fire an embedder round-trip per keystroke for noise results.
    MIN_SEARCH_CHARS = 4

    #: Memories fetched per page; "Load more" appends the next page.
    PAGE_SIZE = 50

    SEARCH_DEBOUNCE_SECONDS = 0.15

    def __init__(self, session: Session) -> None:
        super().__init__()
        self._session = session
        self._selected_memory_id: str | None = None
        self._search_timer: Timer | None = None
        # Default to the current project's scope (plus global/legacy tier);
        # toggled off to browse every project's memories.
        self._show_all_scopes = False
        # Cards rendered in the current unfiltered page-window (paging offset).
        self._loaded_count = 0
        # Delete is a destructive action; the first press only arms the button,
        # and the arm is bound to the memory id it was armed for.
        self._delete_armed_timer: Timer | None = None
        self._delete_armed_memory_id: str | None = None
        self._delete_armed: bool = False
        self._detail_mode: _DetailMode = _DetailMode.NONE

    # ------------------------------------------------------------------
    # Composition
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        with Vertical(id="memory-picker-container"):
            with Horizontal(id="scope-header"):
                yield Static("Browse & Search Memories", classes="panel-title")
                yield Button("Scope: current project", id="scope-toggle", classes="scope-toggle-button")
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
        self._refresh_scope_toggle_label()
        self.query_one("#memory-search", Input).focus()
        self._update_list("")

    def on_unmount(self) -> None:
        """Stop pending debounce and delete-arm timers when closing."""
        if self._search_timer is not None:
            self._search_timer.stop()
            self._search_timer = None
        if self._delete_armed_timer is not None:
            self._delete_armed_timer.stop()
            self._delete_armed_timer = None
        self._delete_armed = False
        self._delete_armed_memory_id = None

    # ------------------------------------------------------------------
    # Scope handling
    # ------------------------------------------------------------------

    def _active_scope_project_ids(self) -> list[str] | None:
        """Return the project-id filter for the current scope mode.

        ``None`` (no filter) when browsing all memories, otherwise the
        default scope: current project + global tier + legacy unscoped.
        """
        if self._show_all_scopes:
            return None
        return default_scope()

    def _refresh_scope_toggle_label(self) -> None:
        """Update the scope toggle button text to reflect the current mode."""
        toggle_button = self.query_one("#scope-toggle", Button)
        if self._show_all_scopes:
            toggle_button.label = "Scope: all memories"
            toggle_button.add_class("scope-all")
        else:
            toggle_button.label = "Scope: current project"
            toggle_button.remove_class("scope-all")

    def _effective_query(self) -> str:
        """The search input's text if it has real substance, else empty.

        Queries shorter than MIN_SEARCH_CHARS are treated as no query so
        stale short-input state falls back to the recent list without an
        embedder round-trip.
        """
        query_text = self.query_one("#memory-search", Input).value.strip()
        return query_text if len(query_text) >= self.MIN_SEARCH_CHARS else ""

    def _refresh_after_scope_change(self) -> None:
        """Re-render the current query after the scope mode flipped."""
        self._refresh_scope_toggle_label()
        self._update_list(self._effective_query())

    def action_toggle_scope(self) -> None:
        """Switch between the current-project scope and all memories."""
        self._show_all_scopes = not self._show_all_scopes
        if not self.is_mounted:
            return
        self._refresh_after_scope_change()

    # ------------------------------------------------------------------
    # Data gathering (pure; safe to run in a worker thread)
    # ------------------------------------------------------------------

    def _gather_memories(self, cleaned_query: str, offset: int = 0) -> tuple[str, list[ScoredMemory]]:
        """Load or search memories for a query, returning status text and scored rows.

        ``scope_project_ids`` restricts the query to the active scope; no
        filter means all memories regardless of project. Never touches the
        widget tree, so it is safe inside ``asyncio.to_thread``.
        """
        memory_store = self._session.memory_store
        if not memory_store:
            return ("[red]Memory store is not available.[/red]", [])

        scope_project_ids = self._active_scope_project_ids()
        scope_note = "in current scope" if scope_project_ids is not None else "across all projects"

        if not cleaned_query:
            memory_items = memory_store.list_memories(
                limit=self.PAGE_SIZE, offset=offset, project_ids=scope_project_ids
            )
            shown_note = f"showing {offset + len(memory_items)}" if offset else "recent"
            return (
                f"Loaded {len(memory_items)} {shown_note} memories {scope_note}.",
                [(1.0, memory_item, "saved") for memory_item in memory_items],
            )

        search_results = MemorySearcher(memory_store).search(
            query=cleaned_query, limit=self.PAGE_SIZE, project_ids=scope_project_ids
        )
        return (
            f"Found {len(search_results)} matching memories {scope_note}.",
            [(result_item.score, result_item.memory, result_item.method) for result_item in search_results],
        )

    # ------------------------------------------------------------------
    # List rendering
    # ------------------------------------------------------------------

    @staticmethod
    def _format_created_at(created_at: str) -> str:
        """Render an ISO timestamp readably, falling back to a raw prefix."""
        if not created_at:
            return ""
        try:
            parsed_time = datetime.fromisoformat(created_at)
        except (ValueError, TypeError):
            return created_at[:19].replace("T", " ")
        return parsed_time.strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _project_label(memory_item: MemoryEntry) -> str:
        """Short project tag shown on cards in all-scopes mode."""
        project_id = memory_item.project_id
        if not project_id or project_id == GLOBAL_PROJECT_ID:
            return "global"
        return project_id[:PROJECT_LABEL_LENGTH]

    def _build_card_button(self, memory_item: MemoryEntry, score: float, has_query: bool) -> MemoryCard:
        """Compose one list-card widget for a memory."""
        header_parts = [
            f"[bold cyan]Memory {escape(memory_item.id[:8])}[/] [dim]•[/] [cyan]{escape(memory_item.source)}[/]"
        ]
        if self._show_all_scopes:
            header_parts.append(f"[dim]•[/] [magenta]{escape(self._project_label(memory_item))}[/]")
        if has_query:
            header_parts.append(f"[dim]•[/] [yellow]score:{score:.4f}[/]")
        readable_time = self._format_created_at(memory_item.created_at)
        if readable_time:
            header_parts.append(f"[dim]•[/] [dim]{escape(readable_time)}[/]")

        card_lines = [" ".join(header_parts)]

        preview_text = memory_item.content
        if len(preview_text) > PREVIEW_LENGTH:
            preview_text = preview_text[:PREVIEW_LENGTH] + "..."
        card_lines.append(f"[white]{escape(preview_text)}[/white]")

        if memory_item.tags:
            tags_markup = ", ".join(f"#{escape(tag_item)}" for tag_item in memory_item.tags)
            card_lines.append(f"[dim]Tags:[/] [italic green]{tags_markup}[/]")

        card_button = MemoryCard("\n".join(card_lines), memory_item)
        if self._selected_memory_id == memory_item.id:
            card_button.add_class("selected")
        return card_button

    def _render_scored_memories(
        self,
        list_container: Vertical,
        status_label: Label,
        status_message: str,
        scored_memories: list[ScoredMemory],
        has_query: bool,
        is_append: bool = False,
    ) -> None:
        """Swap (or extend, for paging) the list contents with rendered cards."""
        if not is_append:
            self._loaded_count = 0
            list_container.remove_children(MemoryCard)
        status_label.update(status_message)
        for score, memory_item, _method in scored_memories:
            self._loaded_count += 1
            list_container.mount(self._build_card_button(memory_item, score, has_query))
        if not has_query:
            list_container.mount(self._build_load_more_button())

    def _show_search_error(self, error: Exception) -> None:
        self.query_one("#memory-picker-status", Label).update(
            f"[red]Error searching memories: {escape(str(error))}[/red]"
        )

    def _build_load_more_button(self) -> Button:
        """The "Load more" pager button appended under an unfiltered list."""
        load_more_button = Button(f"Load more ({self.PAGE_SIZE} at a time)", id="memory-load-more")
        load_more_button.add_class("memory-load-more")
        return load_more_button

    async def _refresh_memories_async(self, cleaned_query: str, offset: int = 0) -> None:
        """Gather memories off the UI thread, then render."""
        try:
            status_message, scored_memories = await asyncio.to_thread(self._gather_memories, cleaned_query, offset)
        except Exception as error:
            logger.exception("Memory gather failed for query=%r offset=%d", cleaned_query, offset)
            if self.is_mounted:
                self._show_search_error(error)
            return
        if not self.is_mounted:
            return
        list_container = self.query_one("#memory-list-container", Vertical)
        # Textual defers remove_children until awaited; free the pager button's
        # ID before _render_scored_memories remounts it, or DuplicateIds fires.
        await list_container.remove_children("#memory-load-more")
        self._render_scored_memories(
            list_container,
            self.query_one("#memory-picker-status", Label),
            status_message,
            scored_memories,
            bool(cleaned_query),
            is_append=offset > 0,
        )

    def _update_list(self, filter_text: str) -> None:
        """Rebuild the memory list based on search/filter criteria."""
        self.run_worker(self._refresh_memories_async(filter_text.strip()), group="memory_search", exclusive=True)

    def _load_more_memories(self) -> None:
        """Append the next page of recent memories to the current list.

        Paging is only defined for the unfiltered list; a search result set
        has no offset semantics, so ignore the request if a query is active.
        """
        if self._effective_query():
            return
        self.run_worker(self._refresh_memories_async("", self._loaded_count), group="memory_search", exclusive=True)

    # ------------------------------------------------------------------
    # Detail panel
    # ------------------------------------------------------------------

    def _show_detail(self, memory_item: MemoryEntry | None) -> None:
        """Display the full detail panel for a memory."""
        if not memory_item:
            return

        self._selected_memory_id = memory_item.id
        # A stale arm belongs to the previous selection; disarm it so a second
        # Delete press cannot delete this (different) memory.
        self._disarm_delete(self.query_one("#detail-delete", Button))
        self._detail_mode = _DetailMode.VIEWING

        self.query_one("#memory-detail-container", Vertical).remove_class("hidden")
        self.query_one("#detail-view-panel", Vertical).remove_class("hidden")
        self.query_one("#detail-edit-panel", Vertical).add_class("hidden")

        detail_parts = self._build_detail_lines(memory_item)
        self.query_one("#detail-content", Static).update("\n".join(detail_parts))
        self._mark_selected_card(memory_item.id)

    @staticmethod
    def _build_detail_lines(memory_item: MemoryEntry) -> list[str]:
        """Render the detail panel's metadata and content lines."""
        detail_parts = [
            f"[bold cyan]Memory ID:[/bold cyan] {escape(memory_item.id)}",
            f"[bold cyan]Source:[/bold cyan] {escape(memory_item.source)}",
        ]
        if memory_item.project_id:
            detail_parts.append(f"[bold cyan]Project:[/bold cyan] {escape(memory_item.project_id)}")
        if memory_item.session_id:
            detail_parts.append(f"[bold cyan]Session:[/bold cyan] {escape(memory_item.session_id)}")
        if memory_item.created_at:
            detail_parts.append(f"[bold cyan]Created:[/bold cyan] {escape(memory_item.created_at)}")
        if memory_item.updated_at:
            detail_parts.append(f"[bold cyan]Updated:[/bold cyan] {escape(memory_item.updated_at)}")
        # MemoryEntry.score defaults to 0.0, which means "never scored";
        # suppress that sentinel explicitly rather than relying on truthiness.
        if memory_item.score != 0.0:
            detail_parts.append(f"[bold cyan]Score:[/bold cyan] {memory_item.score}")
        if memory_item.tags:
            tags_markup = ", ".join(f"#{escape(tag_item)}" for tag_item in memory_item.tags)
            detail_parts.append(f"[bold cyan]Tags:[/bold cyan] {tags_markup}")

        detail_parts.extend(["", "[bold]Content:[/bold]", escape(memory_item.content)])
        return detail_parts

    def _mark_selected_card(self, memory_id: str | None) -> None:
        """Highlight the selected card; ``None`` clears every highlight."""
        for card_widget in self.query_one("#memory-list-container", Vertical).query(MemoryCard):
            if memory_id is not None and card_widget.memory.id == memory_id:
                card_widget.add_class("selected")
            else:
                card_widget.remove_class("selected")

    def _clear_detail(self) -> None:
        """Clear the detail panel and selection."""
        with contextlib.suppress(Exception):
            self._disarm_delete(self.query_one("#detail-delete", Button))
        if self._delete_armed_timer is not None:
            self._delete_armed_timer.stop()
            self._delete_armed_timer = None
        self._delete_armed = False
        self._delete_armed_memory_id = None
        self._selected_memory_id = None
        self._detail_mode = _DetailMode.NONE
        self.query_one("#detail-content", Static).update("")
        self.query_one("#memory-detail-container", Vertical).add_class("hidden")
        self._mark_selected_card(None)

    # ------------------------------------------------------------------
    # Search input
    # ------------------------------------------------------------------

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
        if len(query_text) < self.MIN_SEARCH_CHARS:  # same threshold as _effective_query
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

    # ------------------------------------------------------------------
    # Button actions
    # ------------------------------------------------------------------

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle card selection and the detail-panel action buttons."""
        if isinstance(event.button, MemoryCard):
            self._show_detail(event.button.memory)
            return
        match event.button.id:
            case "memory-load-more":
                self._load_more_memories()
            case "detail-edit":
                self._start_edit()
            case "detail-delete":
                await self._delete_memory()
            case "scope-toggle":
                self.action_toggle_scope()
            case "edit-save":
                await self._save_edit()
            case "edit-cancel":
                self._cancel_edit()

    def _start_edit(self) -> None:
        """Switch the detail panel to edit mode."""
        if self._detail_mode in (_DetailMode.SAVING, _DetailMode.DELETING):
            return
        memory_item = self._selected_memory_from_store()
        if not memory_item:
            return
        self._disarm_delete(self.query_one("#detail-delete", Button))
        self._detail_mode = _DetailMode.EDITING
        self.query_one("#detail-view-panel", Vertical).add_class("hidden")
        self.query_one("#detail-edit-panel", Vertical).remove_class("hidden")
        self.query_one("#edit-textarea", TextArea).text = memory_item.content
        tags_input = self.query_one("#edit-tags", Input)
        tags_input.value = ", ".join(memory_item.tags) if memory_item.tags else ""

    async def _save_edit(self) -> None:
        """Save edited memory content and tags off the UI event loop."""
        if self._detail_mode != _DetailMode.EDITING or not self._selected_memory_id or not self._session.memory_store:
            return

        memory_id = self._selected_memory_id
        memory_store = self._session.memory_store
        new_content = self.query_one("#edit-textarea", TextArea).text
        tags_input = self.query_one("#edit-tags", Input)
        new_tags = [tag.strip().lstrip("#") for tag in tags_input.value.split(",") if tag.strip()]
        self._detail_mode = _DetailMode.SAVING

        try:
            await asyncio.to_thread(memory_store.update_memory, memory_id, content=new_content, tags=new_tags)
            # Tag edits can shift tag stats; keep bus consumers in sync off-loop.
            await self._publish_stats_updated_async()
            if not self.is_mounted:
                return

            self._update_list(self._effective_query())
            updated_memory = await asyncio.to_thread(memory_store.get_memory, memory_id)
            if not self.is_mounted:
                return
            if self._selected_memory_id == memory_id:
                if updated_memory is None:
                    # Deleted elsewhere between edit and save: drop out of the panel
                    # instead of stranding the user on stale content.
                    self._clear_detail()
                else:
                    self._show_detail(updated_memory)
                self.query_one("#memory-search", Input).focus()
        finally:
            if self._detail_mode == _DetailMode.SAVING:
                self._detail_mode = _DetailMode.EDITING if self._selected_memory_id == memory_id else self._detail_mode

    def _cancel_edit(self) -> None:
        """Cancel editing and restore detail view."""
        if self._detail_mode == _DetailMode.SAVING:
            return
        memory_item = self._selected_memory_from_store()
        self.query_one("#detail-view-panel", Vertical).remove_class("hidden")
        self.query_one("#detail-edit-panel", Vertical).add_class("hidden")
        if not memory_item:
            # The memory vanished while editing; leave the panel cleanly.
            self._clear_detail()
            return
        self._show_detail(memory_item)

    async def _delete_memory(self) -> None:
        """Delete the currently selected memory, behind a two-press confirmation.

        The first press arms the button ("Sure? Delete?"); a second press
        within DELETE_CONFIRM_SECONDS performs the delete. Any arm timer is
        stopped on both paths so no callback fires against a stale button.
        """
        if (
            self._detail_mode in (_DetailMode.SAVING, _DetailMode.DELETING)
            or not self._selected_memory_id
            or not self._session.memory_store
        ):
            return

        delete_button = self.query_one("#detail-delete", Button)
        if not self._is_delete_armed(delete_button):
            if self._delete_armed_timer is not None:
                self._delete_armed_timer.stop()
            delete_button.label = "Sure? Delete?"
            delete_button.add_class("danger")
            self._delete_armed = True
            self._delete_armed_memory_id = self._selected_memory_id
            self._delete_armed_timer = self.set_timer(
                DELETE_CONFIRM_SECONDS, lambda: self._disarm_delete(delete_button)
            )
            return
        self._disarm_delete(delete_button)

        memory_id = self._selected_memory_id
        self._detail_mode = _DetailMode.DELETING
        try:
            await asyncio.to_thread(self._session.memory_store.delete_memory, memory_id)
            # The store changed outside the memory tools; publish fresh stats so
            # web bridge / stats consumers do not drift until the next tool save.
            await self._publish_stats_updated_async()
            if not self.is_mounted:
                return

            self._update_list(self._effective_query())
            if self._selected_memory_id == memory_id:
                self._clear_detail()
                self.query_one("#memory-search", Input).focus()
        finally:
            if self._detail_mode == _DetailMode.DELETING:
                self._detail_mode = _DetailMode.VIEWING if self._selected_memory_id else _DetailMode.NONE

    async def _publish_stats_updated_async(self) -> None:
        """Publish MemoryStatsUpdatedEvent off the UI event loop."""
        memory_store = getattr(self._session, "memory_store", None)
        event_bus = getattr(self._session, "event_bus", None)
        if memory_store is None or event_bus is None:
            return
        try:
            stats_event = await asyncio.to_thread(stats_updated_event, memory_store)
            event_bus.publish(stats_event)
        except Exception as stats_error:
            logger.debug("Failed to publish memory stats update: %s", stats_error)

    def _is_delete_armed(self, delete_button: Button) -> bool:
        """True when the arm is live AND still points at the selected memory.

        The id check closes the card-switch window: pressing another card
        within DELETE_CONFIRM_SECONDS changes the selection, and a second
        press must not delete the newly selected memory on the old arm.
        """
        del delete_button
        return (
            self._delete_armed
            and self._delete_armed_memory_id is not None
            and self._delete_armed_memory_id == self._selected_memory_id
        )

    def _disarm_delete(self, delete_button: Button) -> None:
        """Reset the Delete button and clear any pending arm timer."""
        if self._delete_armed_timer is not None:
            self._delete_armed_timer.stop()
            self._delete_armed_timer = None
        self._delete_armed = False
        self._delete_armed_memory_id = None
        delete_button.label = "Delete"
        delete_button.remove_class("danger")

    def _selected_memory_from_store(self) -> MemoryEntry | None:
        """Fetch the currently selected memory, or None if unavailable."""
        if not self._selected_memory_id or not self._session.memory_store:
            return None
        return self._session.memory_store.get_memory(self._selected_memory_id)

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
        except Exception as stats_error:
            # Best-effort contract: log instead of swallowing silently.
            logger.warning("Failed to publish memory stats update: %s", stats_error)

    def action_dismiss_modal(self) -> None:
        """Close the memory viewer modal, first backing out of edit mode.

        Escape while the edit panel is open would otherwise dismiss the
        screen and silently discard unsaved edits; cancel the edit instead so
        a second Escape is required to close.
        """
        if self._detail_mode == _DetailMode.EDITING:
            self._cancel_edit()
            return
        self.dismiss()
