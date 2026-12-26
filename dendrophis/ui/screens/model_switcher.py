"""ModelSwitcherScreen — searchable list of available models."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from rich.markup import escape
from rich.table import Table
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Footer, Input, Label, OptionList, Static
from textual.widgets.option_list import Option

if TYPE_CHECKING:
    from dendrophis.session.session import Session

logger = logging.getLogger(__name__)


class ModelSwitcherScreen(ModalScreen[tuple[str, bool]]):
    """Modal for switching the active LLM model using virtualized OptionList."""

    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("escape", "dismiss_modal", "Cancel"),
        ("ctrl+f", "toggle_favorite", "Toggle favorite"),
    ]

    DEFAULT_CSS = """
    ModelSwitcherScreen {
        align: center middle;
    }
    #switcher-container {
        width: 80%;
        height: 80%;
        max-width: 120;
        max-height: 40;
        border: thick $accent;
        background: $panel;
        padding: 1;
        overflow: hidden;
    }
    #model-list {
        height: 1fr;
        border: solid $panel-lighten-1;
        margin-top: 1;
        background: $surface;
    }
    #switcher-status {
        color: $text-muted;
        height: 1;
        margin: 0 1;
    }
    #clear-context {
        height: 1;
        margin: 1 0 0 0;
        background: $surface;
        border: none;
        padding: 0 1;
    }
    #clear-context > .toggle--label {
        color: $text;
    }
    #clear-context > .toggle--button {
        color: $accent;
        background: $panel-darken-2;
    }
    #clear-context.-on > .toggle--button {
        color: $success;
        background: $panel-darken-2;
    }
    .panel-title {
        text-style: bold;
        margin-bottom: 1;
    }
    #switcher-hints {
        color: $text-muted;
        height: 1;
        margin: 0 1;
    }
    #switcher-actions {
        height: auto;
        width: 100%;
        margin-top: 1;
        align-horizontal: right;
    }
    #switcher-actions Button {
        margin-left: 1;
    }
    """

    def __init__(self, session: Session) -> None:
        super().__init__()
        self._session = session
        self._all_models = []
        self._visible_models: list = []
        self._is_loading = False

    def compose(self) -> ComposeResult:
        with Vertical(id="switcher-container"):
            yield Static("Switch Model (Text-Generation Only)", classes="panel-title")
            yield Input(placeholder="Search text models...", id="model-search")
            yield Label("", id="switcher-status")
            yield OptionList(id="model-list")
            yield Static(
                "click / \u2191\u2193: select model \u2022 ctrl+f: \u2605 favorite \u2022 esc: cancel",
                id="switcher-hints",
            )
            yield Checkbox("Clear conversation on switch", id="clear-context")
            with Horizontal(id="switcher-actions"):
                yield Button("Favorite", id="favorite-model-btn", variant="default")
                yield Button("Switch", id="switch-model-btn", variant="primary")
                yield Button("Cancel", id="cancel-model-btn", variant="default")
        yield Footer()

    def on_mount(self) -> None:
        """Populate the list and focus the search input on first display."""
        self.query_one("#model-search", Input).focus()

        status = self.query_one("#switcher-status", Label)

        # Initial filter list from whatever models we have
        self._all_models = [model_info for model_info in self._session.models if model_info.is_text_generation]
        if not self._all_models:
            self.run_worker(self._load_models())
        else:
            status.update(f"Showing {len(self._all_models)} cached text models.")
            self._update_list("")
            # Refresh in the background when the cache is just the hardcoded
            # fallback catalog, so real served models replace it.
            if self._session.models_are_fallback:
                self.run_worker(self._load_models())

    async def _load_models(self) -> None:
        """Fetch models in background and update UI."""
        if self._is_loading:
            return
        self._is_loading = True
        status = self.query_one("#switcher-status", Label)
        status.update("Fetching models from API...")

        was_mounted = self.is_mounted
        try:
            await self._session.fetch_models()
            if was_mounted and not self.is_mounted:
                return
            previous_model = self._highlighted_model()
            previous_model_id = getattr(previous_model, "id", None)
            self._all_models = [model_info for model_info in self._session.models if model_info.is_text_generation]
            status.update(f"Loaded {len(self._all_models)} text models.")
            raw_filter = self.query_one("#model-search", Input).value
            self._update_list(raw_filter if isinstance(raw_filter, str) else "", keep_highlight_id=previous_model_id)
        except Exception as model_fetch_error:
            logger.error("Error loading models: %s", model_fetch_error, exc_info=True)
            if not was_mounted or self.is_mounted:
                status.update(f"Error loading models: {escape(str(model_fetch_error))}")
        finally:
            self._is_loading = False

    def _update_list(self, filter_text: str, keep_highlight_id: str | None = None) -> None:
        """Rebuild the model list using virtualized Options.

        Order: current model first, then favorites, then the rest by ID.
        ``keep_highlight_id`` re-highlights that model after a rebuild
        (used when toggling a favorite reshuffles the list).
        """
        option_list = self.query_one("#model-list", OptionList)
        option_list.clear_options()

        filter_text = filter_text.lower()
        current_model_id = self._session.config.llm.model
        favorite_ids = set(self._session.config.llm.favorite_models)
        sorted_models = sorted(
            self._all_models,
            key=lambda model: (model.id != current_model_id, model.id not in favorite_ids, model.id),
        )
        visible_models = [model for model in sorted_models if filter_text in model.id.lower()]
        self._visible_models = visible_models

        for model in visible_models:
            # Create a rich table for the label to keep the nice layout
            table = Table.grid(expand=True)
            table.add_column()  # ID
            table.add_column(justify="right")  # Meta

            ctx_val = model.context_window
            ctx_str = f"{ctx_val // 1024}k" if ctx_val > 0 else "?"

            price_val = model.cost_per_1m
            price_str = f" • ${price_val:.2f}/1M" if price_val > 0 else " • free"

            # Tool support indicator
            tool_str = "[green]✓ tools[/]" if model.supports_tools else "[red]✗ tools[/]"
            current_str = " [bold cyan]● current[/]" if model.id == current_model_id else ""
            favorite_str = "[yellow]★[/] " if model.id in favorite_ids else ""

            table.add_row(
                f"{favorite_str}{escape(model.id)}",
                f"{current_str}{tool_str} [dim]{ctx_str} ctx{price_str}[/dim]",
            )
            # No Option id: model IDs (e.g. "meta-llama/Llama-3.1-8B") contain
            # characters Textual rejects as DOM ids, and selection resolves via
            # the index-mapped _visible_models list instead.
            option_list.add_option(Option(table))

        # Keep the first (current) model highlighted after every rebuild,
        # unless a specific model should retain the highlight.
        if visible_models:
            highlight_index = 0
            if keep_highlight_id is not None:
                highlight_index = next(
                    (index for index, model in enumerate(visible_models) if model.id == keep_highlight_id),
                    0,
                )
            option_list.highlighted = highlight_index
        else:
            if not self._is_loading:
                status = self.query_one("#switcher-status", Label)
                status.update(f"No text models match {filter_text!r}." if filter_text else "No text models available.")
        self._sync_action_buttons()

    def _highlighted_model(self) -> object | None:
        """Return the currently highlighted ModelInfo, or None if no valid selection."""
        option_list = self.query_one("#model-list", OptionList)
        highlighted = option_list.highlighted
        if highlighted is None or highlighted < 0 or highlighted >= len(self._visible_models):
            return None
        return self._visible_models[highlighted]

    def _sync_action_buttons(self) -> None:
        """Keep the Favorite/Unfavorite and Switch buttons synced with the highlighted model."""
        selected_model = self._highlighted_model()
        try:
            favorite_button = self.query_one("#favorite-model-btn", Button)
            switch_button = self.query_one("#switch-model-btn", Button)
        except Exception:
            return

        if selected_model is None:
            favorite_button.label = "Favorite"
            favorite_button.disabled = True
            switch_button.disabled = True
            return

        favorite_ids = set(self._session.config.llm.favorite_models)
        is_favorite = selected_model.id in favorite_ids
        favorite_button.label = "Unfavorite" if is_favorite else "Favorite"
        favorite_button.disabled = False
        switch_button.disabled = False

    def on_input_changed(self, event: Input.Changed) -> None:
        """Filter the model list as the user types."""
        if event.input.id == "model-search":
            self._update_list(event.value)

    def on_option_list_option_highlighted(self, event: OptionList.OptionHighlighted) -> None:
        """Update Favorite/Unfavorite button label as the highlighted model changes."""
        self._sync_action_buttons()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        """Clicking a model only highlights it so the user can favorite or click Switch."""
        if event.option_index is None or event.option_index >= len(self._visible_models):
            return
        option_list = self.query_one("#model-list", OptionList)
        option_list.highlighted = event.option_index
        self._sync_action_buttons()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle Switch, Favorite/Unfavorite, and Cancel button clicks."""
        if event.button.id == "switch-model-btn":
            self.action_switch_model()
        elif event.button.id == "favorite-model-btn":
            self.action_toggle_favorite()
        elif event.button.id == "cancel-model-btn":
            self.action_dismiss_modal()

    def action_switch_model(self) -> None:
        """Dismiss with (model_id, clear_context) for the currently highlighted model."""
        model = self._highlighted_model()
        if model is None:
            return
        clear = self.query_one("#clear-context", Checkbox).value
        if model.id == self._session.config.llm.model and not clear:
            # Already active; nothing to switch (don't emit a switch event).
            self.dismiss(None)
            return
        self.dismiss((model.id, clear))

    def action_toggle_favorite(self) -> None:
        """Toggle the highlighted model as a favorite and rebuild the list."""
        model = self._highlighted_model()
        if model is None:
            return
        is_favorite = self._session.toggle_favorite_model(model.id)
        status = self.query_one("#switcher-status", Label)
        verb = "Added" if is_favorite else "Removed"
        status.update(f"{verb} {model.id} {'to' if is_favorite else 'from'} favorites.")
        self._update_list(self.query_one("#model-search", Input).value, keep_highlight_id=model.id)

    def action_dismiss_modal(self) -> None:
        """Close the switcher without changing the model."""
        self.dismiss()
