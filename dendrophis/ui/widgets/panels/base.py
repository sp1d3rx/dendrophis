"""Base panel hierarchy for sidebar panels."""

from __future__ import annotations

from abc import ABC, ABCMeta, abstractmethod
from typing import ClassVar

from textual.visual import visualize
from textual.widgets import Static


class PanelMetaclass(type(Static), ABCMeta):
    pass


class Panel(Static, ABC, metaclass=PanelMetaclass):
    """Fundamental abstract class for all sidebar panels.

    Handles CSS, and basic metadata.
    """

    REFRESH_INTERVAL: float = 0.0  # 0 = event-driven only

    # Auto-assigned by PanelRegistry
    panel_id: ClassVar[str] = ""
    panel_name: ClassVar[str] = ""

    DEFAULT_CSS = """
    Panel {
        height: auto;
        margin-bottom: 1;
        padding: 0 1;
        background: $surface-darken-1;
        border: solid $panel-darken-2;
        color: $text-muted;
    }
    Panel:hover {
        background: $surface;
        border: solid $primary;
    }
    """

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        name = cls.__name__
        if name.endswith("Panel"):
            name = name[:-5]
        # Convert CamelCase to snake_case
        parts = []
        for char_index, character in enumerate(name):
            if char_index > 0 and name[char_index - 1].islower() and character.isupper():
                parts.append("_")
            parts.append(character.lower())
        cls.panel_id = "".join(parts)
        cls.panel_name = cls.panel_id

    def on_mount(self) -> None:
        if self.REFRESH_INTERVAL > 0:
            self.set_interval(self.REFRESH_INTERVAL, self._on_refresh_tick)

    def _on_refresh_tick(self) -> None:
        """Called at REFRESH_INTERVAL. Subclasses override as needed."""
        pass

    def update_value(self, *args, **kwargs) -> None:
        """Force a refresh of the panel's state/display."""
        self._on_refresh_tick()


class TextPanel(Panel):
    """Simple panel that updates its content via a string return value.

    Subclasses implement render_value().
    """

    def on_mount(self) -> None:
        super().on_mount()
        # Initial update
        self.update_value()

    def _on_refresh_tick(self) -> None:
        """Default tick for TextPanels: re-render from render_value().

        Without this, a REFRESH_INTERVAL timer fires into Panel's no-op tick
        and the panel only ever renders once at mount — live counters silently
        freeze until restart. Subclasses with bespoke tick behavior override.
        """
        self.update_value()

    def update_value(self, *args, **kwargs) -> None:
        """Force a full update of the content from render_value().

        Skips the Textual refresh when the rendered string is unchanged, and
        uses ``layout=False`` when the panel's rendered height at the current
        width did not change so periodic color/counter updates (such as
        StatusPanel's 0.5s blink) repaint in place without a full-screen reflow.
        """
        try:
            content = self.render_value()
        except Exception:
            content = "—"
        previous_content = getattr(self, "_last_rendered_content", None)
        if content == previous_content:
            return
        self._last_rendered_content = content

        needs_layout = True
        if previous_content is not None and self.is_mounted:
            content_width = self.content_region.size.width
            if content_width > 0:
                try:
                    previous_height = self.visual.get_height(self.styles, content_width)
                    candidate_visual = visualize(self, content, markup=self._render_markup)
                    needs_layout = candidate_visual.get_height(self.styles, content_width) != previous_height
                except Exception:
                    needs_layout = True
        self.update(content, layout=needs_layout)

    @abstractmethod
    def render_value(self) -> str:
        """Return the string to display as the panel's current value."""
