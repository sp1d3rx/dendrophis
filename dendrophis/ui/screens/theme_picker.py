"""Theme picker screen: choose the active UI theme with live preview.

Lists the user-defined ``dendrophis-custom`` theme (built from ``ui.colors``)
plus every built-in Textual theme. Moving the cursor previews the theme live;
Enter/click persists the choice to the config YAML and reloads it so the rest
of the app picks it up through the normal ConfigReloadedEvent path. Escape
restores whatever theme was active when the picker opened.
"""

from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Label, ListItem, ListView, Sparkline, Static

from dendrophis.ui.app import CUSTOM_THEME_NAME


class ThemePickerScreen(ModalScreen[str | None]):
    """Pick a theme; dismisses with the chosen theme name or None on cancel."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    CSS = """
    ThemePickerScreen {
        align: center middle;
    }
    #theme-picker-container {
        width: 60;
        height: 80%;
        border: round $accent;
        padding: 1 2;
        background: $surface;
    }
    #theme-picker-title {
        width: 100%;
        height: 1;
        content-align: center middle;
        text-style: bold;
    }
    #theme-picker-list {
        height: 1fr;
        border: tall $panel;
        margin-top: 1;
    }
    #theme-picker-list:focus {
        border: tall $accent;
    }
    .theme-row {
        width: 100%;
        height: 1;
    }
    .theme-row-active {
        text-style: bold;
    }
    #theme-picker-hint {
        width: 100%;
        height: 1;
        content-align: center middle;
        color: $text-muted;
        margin-top: 1;
    }
    #sample-panel {
        height: auto;
        border: round $panel;
        padding: 0 1;
        margin-top: 1;
    }
    #sample-sparkline {
        height: 1;
        margin-top: 1;
    }
    #sample-thought {
        height: auto;
        border: round $secondary;
        padding: 0 1;
        margin-top: 1;
        color: $text-muted;
    }
    #sample-buttons {
        height: auto;
        align: center middle;
        margin-top: 1;
    }
    #sample-buttons Button {
        margin: 0 1;
    }
    """

    def __init__(self, session) -> None:
        super().__init__()
        self._session = session
        # Theme name that was active when the picker opened, restored on cancel.
        self._previous_theme_name = session.config.ui.theme
        # Last theme highlighted by the cursor; what Approve accepts.
        self._highlighted_theme_name = session.config.ui.theme

    def compose(self) -> ComposeResult:
        yield Vertical(
            Label("Choose Theme", id="theme-picker-title"),
            self._build_list(),
            Static("Tokens/sec  TTFT: 0.42s", id="sample-panel"),
            Sparkline(data=[3.0, 7.0, 5.0, 12.0, 9.0, 14.0, 11.0, 18.0, 15.0], id="sample-sparkline"),
            Static("▸ thinking about the theme preview…", id="sample-thought"),
            Horizontal(
                Button("Approve", variant="primary", id="sample-approve"),
                Button("Reject", variant="error", id="sample-reject"),
                Button("Cancel", id="sample-cancel"),
                id="sample-buttons",
            ),
            Label("↑/↓ preview · Enter apply · Esc cancel", id="theme-picker-hint"),
            id="theme-picker-container",
        )
        yield Footer()

    def _build_list(self) -> ListView:
        theme_names = self._theme_names()
        active_name = self._session.config.ui.theme
        rows: list[ListItem] = []
        for theme_name in theme_names:
            marker = "✓ " if theme_name == active_name else "   "
            row_classes = "theme-row theme-row-active" if theme_name == active_name else "theme-row"
            row_label = Label(f"{marker}{self._row_markup(theme_name)}", classes=row_classes)
            rows.append(ListItem(row_label, name=theme_name))
        return ListView(*rows, id="theme-picker-list")

    def _theme_names(self) -> list[str]:
        """Custom theme first, then built-ins sorted by display name."""
        app = self.app
        # The custom theme is registered into available_themes when applied,
        # so it is always listed explicitly first and excluded from the rest.
        builtin_names = sorted(
            (name for name in app.available_themes if name != CUSTOM_THEME_NAME),
            key=lambda name: app.available_themes[name].name,
        )
        return [CUSTOM_THEME_NAME, *builtin_names]

    def _row_markup(self, theme_name: str) -> str:
        """Theme name with color swatches for its key palette entries."""
        display_name = self._display_name(theme_name)
        swatches = " ".join(self._swatch(color) for color in self._preview_colors(theme_name))
        return f"{display_name}  {swatches}"

    @staticmethod
    def _display_name(theme_name: str) -> str:
        if theme_name == CUSTOM_THEME_NAME:
            return "dendrophis-custom (ui.colors)"
        return str(theme_name)

    def _preview_colors(self, theme_name: str) -> list[str]:
        """Primary/accent/background/foreground hex values for swatch rendering."""
        if theme_name == CUSTOM_THEME_NAME:
            colors = self._session.config.ui.colors
            return [colors.primary, colors.secondary, colors.surface, colors.text]
        theme = self.app.available_themes[theme_name]
        return [theme.primary, theme.accent, theme.background, theme.foreground]

    @staticmethod
    def _swatch(hex_color: str) -> str:
        """A two-cell color block rendered in the given hex color."""
        return f"[bold {hex_color}]██[/bold {hex_color}]"

    @on(ListView.Highlighted)
    def _preview_theme(self, event: ListView.Highlighted) -> None:
        """Apply the highlighted theme live so the picker previews in place."""
        if event.item is not None:
            self._highlighted_theme_name = str(event.item.name)
            self._apply_preview(self._highlighted_theme_name)

    @on(ListView.Selected)
    def _choose_theme(self, event: ListView.Selected) -> None:
        if event.item is not None:
            self._confirm(str(event.item.name))

    # Clicking a row: ListView handles item clicks natively and posts
    # Selected, which _choose_theme already covers.

    def _apply_preview(self, theme_name: str) -> None:
        """Activate a theme for preview without persisting anything."""
        app = self.app
        if theme_name == CUSTOM_THEME_NAME:
            app._apply_custom_theme(self._session.config.ui.colors)
        elif theme_name in app.available_themes:
            app.theme = theme_name

    def _confirm(self, theme_name: str) -> None:
        """Persist the choice to the config YAML and reload it app-wide."""
        if theme_name != self._session.config.ui.theme:
            self._session.config_loader.set_config_value(["ui", "theme"], theme_name)
            # Reload emits ConfigReloadedEvent so DendrophisApp._apply_colors
            # runs through the same path as any other config change.
            self._session.reload_config()
        self.dismiss(theme_name)

    def action_cancel(self) -> None:
        """Restore the theme that was active before the picker opened."""
        self._apply_preview(self._previous_theme_name)
        self.dismiss(None)

    @on(Button.Pressed, "#sample-approve")
    def _sample_approve(self) -> None:
        """Accept the currently highlighted theme, same as pressing Enter."""
        self._confirm(self._highlighted_theme_name)

    @on(Button.Pressed, "#sample-reject")
    def _sample_reject(self) -> None:
        """Revert the live preview to the pre-picker theme but keep browsing."""
        self._apply_preview(self._previous_theme_name)

    @on(Button.Pressed, "#sample-cancel")
    def _sample_cancel(self) -> None:
        """Undo the preview and close, same as pressing Esc."""
        self.action_cancel()


__all__ = ["ThemePickerScreen"]
