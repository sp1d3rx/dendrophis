"""Modal color picker for the settings screen's UI custom color fields.

Dismisses with a ``#rrggbb`` hex string when a color is chosen, or None on
cancel. Composed of a preset swatch grid, saturation/brightness sliders over
a hue track, a hex input with live preview, and a large swatch preview.
"""

from __future__ import annotations

import colorsys
import re
from typing import ClassVar

from textual import on
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.message import Message
from textual.screen import ModalScreen
from textual.widget import Widget
from textual.widgets import Button, Footer, Input, Label, Static

#: A permissive hex-color pattern; #rgb is expanded to #rrggbb.
HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


class ColorInput(Input):
    """Input that posts ColorFocused when it gains focus.

    Textual 8 has no Input.Focused message; this subclass hooks the internal
    _on_focus transition so settings can open its picker modal.
    """

    class ColorFocused(Message):
        """Posted when a color input gains focus."""

        def __init__(self, input_widget: ColorInput) -> None:
            super().__init__()
            self.input = input_widget

    def _on_focus(self, event) -> None:  # type: ignore[no-untyped-def]
        super()._on_focus(event)
        self.post_message(self.ColorFocused(self))


def normalize_hex(value: str) -> str | None:
    """Return the value as a canonical #rrggbb string, or None if not a color."""
    stripped = value.strip()
    if not HEX_COLOR_RE.match(stripped):
        return None
    digits = stripped.lstrip("#")
    if len(digits) == 3:
        digits = "".join(char * 2 for char in digits)
    return f"#{digits.lower()}"


def hex_to_hls(hex_color: str) -> tuple[int, int, int]:
    """Convert '#rrggbb' to (hue 0-359, saturation 0-100, lightness 0-100)."""
    digits = normalize_hex(hex_color) or "#89b4fa"
    red = int(digits[1:3], 16) / 255
    green = int(digits[3:5], 16) / 255
    blue = int(digits[5:7], 16) / 255
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    return round(hue * 360), round(saturation * 100), round(lightness * 100)


def hls_to_hex(hue: int, saturation: int, lightness: int) -> str:
    """Convert (hue 0-359, saturation 0-100, lightness 0-100) to '#rrggbb'."""
    red, green, blue = colorsys.hls_to_rgb(hue / 360, lightness / 100, saturation / 100)
    return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"


def _interpolate_row(start: tuple[int, int, int], end: tuple[int, int, int], steps: int = 10) -> list[str]:
    """Linearly interpolate between two RGB endpoints into a row of hex colors."""
    colors: list[str] = []
    for step in range(steps):
        fraction = step / (steps - 1)
        channels = [
            round(start_channel + (end_channel - start_channel) * fraction)
            for start_channel, end_channel in zip(start, end, strict=True)
        ]
        colors.append("#{:02x}{:02x}{:02x}".format(*channels))
    return colors


def _build_preset_palette() -> tuple[str, ...]:
    """Quick-pick palette: three RGB-blend rows plus a greyscale ramp.

    Row 1 blends red -> green, row 2 red -> blue, row 3 blue -> green;
    together they cover most of the visible rainbow (including yellow, cyan
    and magenta at their midpoints). Row 4 is the neutral greyscale ramp.
    Fine-tuned colors come from the sliders and hex input.
    """
    red = (255, 0, 0)
    green = (0, 255, 0)
    blue = (0, 0, 255)
    colors: list[str] = []
    colors.extend(_interpolate_row(red, green))
    colors.extend(_interpolate_row(red, blue))
    colors.extend(_interpolate_row(blue, green))
    colors.extend(
        f"#{grey_level:02x}{grey_level:02x}{grey_level:02x}" for grey_level in (90, 78, 66, 54, 42, 30, 22, 16, 10, 5)
    )
    return tuple(colors)


#: Quick-pick palette shown above the sliders (3 blend rows + greys).
PRESET_COLORS: tuple[str, ...] = _build_preset_palette()


class HueTrack(Widget, can_focus=True):
    """Horizontal selector track: a gradient bar with a draggable marker.

    Modes: 'hue' paints a full hue gradient (0-359), 'saturation' and
    'brightness' paint greyscale-to-vivid ramps at the current hue. Left /
    right arrows or clicks move the marker; posts TrackChanged on adjust.
    """

    DEFAULT_CSS = """
    HueTrack {
        /* Tall borders reserve one row each, so height 3 leaves one content
           row for the gradient; height 2 would render an empty track. */
        height: 3;
        width: 1fr;
        border: tall transparent;
    }
    HueTrack:focus {
        border: tall $accent;
    }
    """

    class TrackChanged(Message):
        """Posted whenever the selected track value changes."""

        control: HueTrack

        def __init__(self, track_id: str, value: int) -> None:
            super().__init__()
            self.track_id = track_id
            self.value = value

        @property
        def track(self) -> HueTrack:
            return self.control  # type: ignore[return-value]

    def __init__(self, mode: str, initial_value: int = 0, **kwargs) -> None:
        super().__init__(**kwargs)
        if mode not in ("hue", "saturation", "brightness"):
            raise ValueError(f"unknown HueTrack mode: {mode}")
        self._mode = mode
        self._value = max(0, min(initial_value, 359 if mode == "hue" else 100))
        self._scrubbing = False

    @property
    def current_value(self) -> int:
        return self._value

    @property
    def maximum(self) -> int:
        return 359 if self._mode == "hue" else 100

    def set_value(self, new_value: int) -> None:
        """Move the marker without posting TrackChanged (for external sync)."""
        self._value = max(0, min(int(new_value), self.maximum))
        self.refresh()

    def _cell_color(self, cell_index: int, track_width: int) -> str:
        """Background hex for one gradient cell."""
        fraction = cell_index / max(1, track_width - 1)
        if self._mode == "hue":
            hue = round(fraction * 359)
            red, green, blue = colorsys.hls_to_rgb(hue / 360, 0.5, 1.0)
        elif self._mode == "saturation":
            saturation = fraction
            red, green, blue = colorsys.hls_to_rgb(self._value / 360, 0.5, saturation)
        else:
            lightness = fraction
            red, green, blue = colorsys.hls_to_rgb(self._value / 360, lightness, 1.0)
        return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"

    def render(self) -> str:
        track_width = max(1, self.size.width - 2)
        cells = [f"[on {self._cell_color(cell_index, track_width)}] " for cell_index in range(track_width)]
        marker_index = int(self._value / self.maximum * (track_width - 1))
        if 0 <= marker_index < track_width:
            cells[marker_index] = "[black on white]▌[/]"
        return "".join(cells)

    def _set_value(self, new_value: int) -> None:
        clamped = max(0, min(new_value, self.maximum))
        if clamped != self._value:
            self._value = clamped
            self.refresh()
            self.post_message(self.TrackChanged(self.id, clamped))

    def key_left(self) -> None:
        self._set_value(self._value - 1)

    def key_right(self) -> None:
        self._set_value(self._value + 1)

    def _value_from_event_x(self, event) -> int:  # type: ignore[no-untyped-def]
        content_offset = event.get_content_offset(self)
        if content_offset is None:
            return self._value
        track_width = max(1, self.size.width)
        fraction = max(0, min(content_offset.x, track_width - 1)) / max(1, track_width - 1)
        return round(fraction * self.maximum)

    def on_click(self, event) -> None:  # type: ignore[no-untyped-def]
        self._set_value(self._value_from_event_x(event))

    def on_mouse_down(self, event) -> None:  # type: ignore[no-untyped-def]
        """Begin drag-scrubbing: capture the mouse and jump to the click point.

        Textual's default press behaviour starts a text selection; the track
        is a control, not selectable content, so the selection is cancelled.
        """
        self.app.screen.clear_selection()
        self._scrubbing = True
        self.capture_mouse()
        self._set_value(self._value_from_event_x(event))

    def on_mouse_move(self, event) -> None:  # type: ignore[no-untyped-def]
        """Continue scrubbing only while a drag is active.

        Hovering over the track must never change the value; scrubbing only
        follows the cursor between a press and release.
        """
        if self._scrubbing:
            self._set_value(self._value_from_event_x(event))

    def on_mouse_up(self, event) -> None:  # type: ignore[no-untyped-def]
        self._scrubbing = False
        self.release_mouse()


class ColorPickerScreen(ModalScreen[str | None]):
    """Pick a color; dismisses with '#rrggbb' or None on cancel."""

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("escape", "cancel", "Cancel", show=True),
    ]

    DEFAULT_CSS = """
    ColorPickerScreen {
        align: center middle;
    }
    #color-picker-dialog {
        width: 64;
        height: auto;
        border: round $accent;
        padding: 1 2;
        background: $surface;
    }
    #color-picker-title {
        width: 100%;
        height: 1;
        content-align: center middle;
        text-style: bold;
    }
    #color-picker-body {
        width: 100%;
        height: auto;
        /* max-height is set in on_mount from the terminal height so the
           fixed button row always stays inside the dialog; the body
           scrolls instead of overflowing on short terminals. */
        overflow-y: auto;
    }
    #color-picker-preview {
        width: 100%;
        height: 5;
        content-align: center middle;
        margin-top: 1;
    }
    .preset-row {
        width: 100%;
        height: auto;
        margin-top: 1;
    }
    .preset-swatch {
        width: 4;
        height: 1;
        min-width: 0;
        min-height: 0;
        margin-right: 1;
        border: none;
        padding: 0;
    }
    #picker-hex-input {
        width: 100%;
        margin-top: 1;
    }
    .picker-slider-row {
        width: 100%;
        height: auto;
        margin-top: 1;
    }
    .picker-slider-row Label {
        width: 4;
    }
    .picker-slider-row Input {
        width: 6;
    }
    #color-picker-buttons {
        width: 100%;
        height: auto;
        align: center middle;
        margin-top: 1;
    }
    #color-picker-buttons Button {
        margin: 0 1;
    }
    """

    def __init__(self, initial_color: str = "") -> None:
        super().__init__()
        self._initial_color = normalize_hex(initial_color) or "#89b4fa"

    def compose(self) -> ComposeResult:
        hue, saturation, lightness = hex_to_hls(self._initial_color)
        with Vertical(id="color-picker-dialog"):
            yield Label("Pick Color", id="color-picker-title")
            with ScrollableContainer(id="color-picker-body"):
                yield Static(id="color-picker-preview")
                yield from self._preset_rows()
                yield Input(value=self._initial_color, id="picker-hex-input", placeholder="#rrggbb")
                with Horizontal(classes="picker-slider-row"):
                    yield Label("Hue")
                    yield HueTrack(mode="hue", initial_value=hue, id="picker-hue")
                    yield Input(value=str(hue), id="picker-hue-value")
                with Horizontal(classes="picker-slider-row"):
                    yield Label("Sat")
                    yield HueTrack(mode="saturation", initial_value=saturation, id="picker-saturation")
                    yield Input(value=str(saturation), id="picker-saturation-value")
                with Horizontal(classes="picker-slider-row"):
                    yield Label("Bri")
                    yield HueTrack(mode="brightness", initial_value=lightness, id="picker-brightness")
                    yield Input(value=str(lightness), id="picker-brightness-value")
            with Horizontal(id="color-picker-buttons"):
                yield Button("Choose", variant="primary", id="picker-choose")
                yield Button("Cancel", id="picker-cancel")
        yield Footer()

    def _preset_rows(self):
        """Yield preset swatch rows for compose."""
        row_size = 10
        for row_start in range(0, len(PRESET_COLORS), row_size):
            with Horizontal(classes="preset-row"):
                for hex_color in PRESET_COLORS[row_start : row_start + row_size]:
                    swatch_button = Button("", id=f"preset_{hex_color.lstrip('#')}", classes="preset-swatch")
                    swatch_button.styles.background = hex_color
                    yield swatch_button

    def on_mount(self) -> None:
        self._refresh_preview(self._initial_color)
        # Focus the hex input so Enter accepts the current color immediately.
        self.query_one("#picker-hex-input", Input).focus()
        # Cap the scrollable body so title + body + button row fit the
        # terminal: overhead is border (2) + padding (2) + title (1) +
        # button row with margin (4) + footer (1) + one spare row.
        body = self.query_one("#color-picker-body")
        body.styles.max_height = max(4, self.app.size.height - 10)

    def _current_hex(self) -> str:
        return self.query_one("#picker-hex-input", Input).value

    def _slider_values(self) -> tuple[int, int, int]:
        def _int_value(widget_id: str) -> int:
            try:
                return max(0, min(100 if "hue" not in widget_id else 359, int(self.query_one(widget_id, Input).value)))
            except ValueError:
                return 0

        hue = _int_value("#picker-hue-value")
        saturation = _int_value("#picker-saturation-value")
        lightness = _int_value("#picker-brightness-value")
        return hue, saturation, lightness

    def _slider_hex(self) -> str:
        hue, saturation, lightness = self._slider_values()
        return hls_to_hex(hue, saturation, lightness)

    def _refresh_preview(self, hex_color: str) -> None:
        normalized = normalize_hex(hex_color) or "#89b4fa"
        self.query_one("#color-picker-preview", Static).update(f"[bold {normalized}]{'█' * 20}[/bold {normalized}]")

    def _sync_track_values(self, hex_color: str) -> None:
        """Move the H/S/B tracks and value inputs to match a hex color.

        Greys (saturation ~0) have no meaningful hue, and hex_to_hls reports
        degenerate values for them (white -> hue 0, saturation 0). Resetting
        the tracks there would silently change the color on the next slider
        move, so for greys the previous hue/saturation are preserved and only
        brightness follows the new value.
        """
        hue, saturation, lightness = hex_to_hls(hex_color)
        if saturation == 0:
            hue_input = self.query_one("#picker-hue-value", Input)
            saturation_input = self.query_one("#picker-saturation-value", Input)
            try:
                hue = int(hue_input.value)
                saturation = int(saturation_input.value)
            except ValueError:
                pass
        self.query_one("#picker-hue", HueTrack).set_value(hue)
        self.query_one("#picker-saturation", HueTrack).set_value(saturation)
        self.query_one("#picker-brightness", HueTrack).set_value(lightness)
        self.query_one("#picker-hue-value", Input).value = str(hue)
        self.query_one("#picker-saturation-value", Input).value = str(saturation)
        self.query_one("#picker-brightness-value", Input).value = str(lightness)

    @on(Input.Changed, "#picker-hex-input")
    def _on_hex_changed(self, event: Input.Changed) -> None:
        if normalize_hex(event.value):
            self._refresh_preview(event.value)
            self._sync_track_values(event.value)

    @on(Input.Submitted, "#picker-hex-input")
    def _on_hex_submitted(self) -> None:
        chosen = normalize_hex(self._current_hex())
        if chosen:
            self.dismiss(chosen)

    @on(HueTrack.TrackChanged)
    def _sync_hex_from_track(self, event: HueTrack.TrackChanged) -> None:
        """Track markers drive the hex field; keep the value inputs in sync."""
        value_input_ids = {
            "picker-hue": "#picker-hue-value",
            "picker-saturation": "#picker-saturation-value",
            "picker-brightness": "#picker-brightness-value",
        }
        value_input_id = value_input_ids.get(event.track_id)
        if value_input_id:
            self.query_one(value_input_id, Input).value = str(event.value)
        slider_hex = self._slider_hex()
        self.query_one("#picker-hex-input", Input).value = slider_hex
        self._refresh_preview(slider_hex)

    @on(Input.Changed, "#picker-hue-value, #picker-saturation-value, #picker-brightness-value")
    def _apply_slider_value_inputs(self) -> None:
        hue, saturation, lightness = self._slider_values()
        slider_hex = hls_to_hex(hue, saturation, lightness)
        self.query_one("#picker-hex-input", Input).value = slider_hex
        self._refresh_preview(slider_hex)

    @on(Button.Pressed, ".preset-swatch")
    def _on_preset_pressed(self, event: Button.Pressed) -> None:
        hex_color = normalize_hex(f"#{str(event.button.id or '').removeprefix('preset_')}") or self._initial_color
        self.query_one("#picker-hex-input", Input).value = hex_color
        self._sync_track_values(hex_color)
        self._refresh_preview(hex_color)

    @on(Button.Pressed, "#picker-choose")
    def _on_choose(self) -> None:
        chosen = normalize_hex(self._current_hex())
        self.dismiss(chosen or self._initial_color)

    @on(Button.Pressed, "#picker-cancel")
    def _on_cancel_button(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["PRESET_COLORS", "ColorInput", "ColorPickerScreen", "HueTrack", "hex_to_hls", "hls_to_hex", "normalize_hex"]
