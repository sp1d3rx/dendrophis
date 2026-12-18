---
name: textual
aliases: [tui, tcss, textual-css]
description: >
  Building high-fidelity, responsive Textual TUIs: proven widget patterns (scroll
  containers, collapsibles, custom widgets), clickable/draggable slider controls,
  plus TCSS styling rules — terminal grid physics differ from web CSS (integer
  cells, no floats, no auto margins).
---

# Textual TUI Development Skill

Best practices and proven patterns for building high-fidelity, responsive
Terminal User Interfaces (TUIs) with the Textual framework, including its
stylesheet language (TCSS).

## 1. Core Principles
- **Prefer `VerticalScroll` for Scrolling**: A raw `Static` with `overflow-y: scroll` often fails to trigger scrollbars correctly when nested inside `height: auto` parents. Always use `VerticalScroll` for content areas that might grow.
- **Interactive Widgets**: Ensure any widget meant to be scrollable via mouse wheel or keyboard has `can_focus = True`.
- **Aesthetic Precision**: Use `$panel`, `$surface`, and `$accent` variables from the theme instead of hardcoded hex values. Use `scrollbar-size-vertical: 1` for slim indicators.

## 2. Proven Code Patterns

### Sleek Autocomplete Menus
Use `OptionList` with absolute positioning and slim scrollbars for non-intrusive overlays.

```python
class FileAutocomplete(OptionList):
    DEFAULT_CSS = """
    FileAutocomplete {
        width: 44;
        max-height: 14;
        background: $surface;
        border: solid $primary;
        layer: top;
        dock: bottom;
        offset: 2 -6;
        scrollbar-size-vertical: 1;
    }
    """
```

### Dynamic Height Scrollable Containers
For widgets that should grow with content but lock to a specific height once they reach a limit (e.g., Reasoning/Thought bubbles):

```python
class ThoughtBubble(VerticalScroll):
    DEFAULT_CSS = """
    ThoughtBubble {
        background: $panel;
        height: auto;
        max-height: 6;
        scrollbar-gutter: stable;
        scrollbar-size-vertical: 1;
    }
    """

    def append_text(self, text: str) -> None:
        self.query_one("#text", Static).update(text)
        # Force height lock once limit is reached to enable internal scrolling
        if self.virtual_size.height > 6:
            self.styles.height = 6
        self.scroll_end(animate=False)
```

### Dynamic Button Injection
To inject custom widgets (like Copy buttons) above Markdown code blocks, iterate through the children of a `Markdown` widget after rendering:

```python
def finalize(self) -> None:
    async def _inject() -> None:
        # MarkdownFence is the internal Textual widget for code blocks
        for child in list(self._markdown.children):
            if isinstance(child, MarkdownFence) and child.code:
                # Mount flush above the code block
                await self._markdown.mount(CopyCodeButton(child.code), before=child)

    self.run_worker(_inject())
```

### Layout Stability
Use `scrollbar-gutter: stable` to prevent the UI from shifting horizontally when a vertical scrollbar appears or disappears.

### Collapsible/Expandable Custom Widgets (Static DOM Pattern)
Avoid calling `recompose()` to toggle the size or visibility of collapsible children. Destroying and recreating widgets dynamically can lead to scrollbar layout failures, clipping, and swallowed pointer click events on children.

Instead, define all child widgets statically in `compose()`, keep references to them, and toggle their visibility via `.styles.display = "block" | "none"` and update contents via `.update()` inside a state-refreshing method triggered by `on_mount` and click/event handlers:

```python
class CollapsibleResult(Vertical):
    def __init__(self, content: str) -> None:
        super().__init__()
        self._content = content
        self._expanded = False

    def on_mount(self) -> None:
        self._update_display_state()

    def on_click(self) -> None:
        self._expanded = not self._expanded
        self._update_display_state()

    def _update_display_state(self) -> None:
        # Toggle child display styles and update text
        self._content_static.styles.display = "block" if self._expanded else "none"
        self._hint_static.update("(click to collapse)" if self._expanded else "click to expand")

    def compose(self) -> ComposeResult:
        yield Static("● Header Label")
        self._content_static = Static(self._content, markup=False)
        yield self._content_static
        self._hint_static = Static("", markup=False)
        yield self._hint_static
```

### Safe Markup in Dynamic Labels
When rendering labels containing dynamic content (e.g. tool arguments, filenames, descriptions) alongside Rich markup tags (e.g. `[success]●[/success]`), always use `escape` from `rich.markup` on the dynamic portions. Unescaped brackets `[` or `]` in user data or arguments will break the markup parser, causing hidden text, swallowed characters, or rendering crashes.

### Widget Layout and Size Configuration (No Constructor Keyword Arguments)
Textual widgets (such as `TextArea`, `Input`, `Checkbox`, etc.) do **not** accept layout or styling attributes (like `height`, `width`, `margin`, or `padding`) as constructor keyword arguments. Doing so triggers a `TypeError` at runtime.

Always configure the layout, dimensions, and visual properties of these widgets using:
1. `DEFAULT_CSS` rules (e.g. `#system_prompt { height: 10; }`).
2. Widget classes (e.g. CSS class matching `classes="..."`).
3. Direct style mutations on mount (e.g. `self.styles.height = 10` inside `on_mount`).

### Clickable / Drag-Slidable Custom Controls (Hard-Won Lessons)
Building an interactive track widget (gradient bar with a draggable marker — see `HueTrack` in `dendrophis/ui/screens/settings/color_picker.py`) surfaced four traps:

1. **Coordinate clicks with `event.get_content_offset(self)`, not raw event coords.** It returns the click offset relative to the widget's content area (border/padding excluded), or `None` when the click landed outside the content. Map it to a value by fraction of width: `fraction = clamp(offset.x, 0, width - 1) / (width - 1)`.
2. **Default press behaviour starts a text selection.** A mouse-down on a control that is not selectable content begins a drag-selection; scrubbing then paints a selection rectangle instead of moving the marker. Cancel it in `on_mouse_down`: `self.app.screen.clear_selection()`.
3. **Scrubbing requires explicit mouse capture.** `on_click` only fires on the initial click. For drag-to-scrub, in `on_mouse_down` call `self.capture_mouse()`, track a `self._scrubbing` flag, update on `on_mouse_move` **only while the flag is set** (hover must never change the value), and clear + `self.release_mouse()` in `on_mouse_up`.
4. **Borders eat rows out of short widgets.** A widget with `border: tall` reserves one content row per side; `height: 2` with tall borders leaves *zero* content rows and renders an empty control. For a 1-row gradient track use `height: 3` (or thin borders).

Also: `set_value()` for external sync must **not** re-post the change message (guard with a private setter vs. public setter split), or programmatic updates bounce back through the handler and fight user input.

### Simplify Layout Context Managers
When nesting multiple Textual layout containers inside a screen's `compose()` method, avoid nesting multiple `with` statements if they can be written as a single `with` statement with multiple contexts. This satisfies Ruff `SIM117` style checks:
```python
# Preferred:
with TabPane("Hooks", id="tab-hooks"), VerticalScroll(), Horizontal(classes="column-layout"):
    yield ...
```

## 3. Custom Widget Creation

There are two primary ways to define the content and behavior of a custom `Widget` subclass:

### Using `compose()` (Structural/Compound)
Use `compose()` when your widget is a container for other widgets. You `yield` child widgets, and Textual manages the hierarchy.

- **Best for**: Complex UI blocks, sidebars, or headers.
- **Implementation**: Return a `ComposeResult` (an iterable of widgets).

```python
class MyCompoundWidget(Widget):
    def compose(self) -> ComposeResult:
        yield Static("Title")
        yield Button("Click Me")
```

### Using `render()` (Visual/Leaf)
Use `render()` when you want to define exactly how the widget's surface looks using Rich renderables (strings with markup, Tables, etc.).

- **Best for**: Labels, custom status indicators, or data visualizations.
- **Performance**: More efficient than `compose()` for non-interactive content as it avoids child widget overhead.
- **Implementation**: Return a `RenderResult` (any Rich-compatible object).

```python
class StatusBadge(Widget):
    def render(self) -> RenderResult:
        return "[bold white on green] ACTIVE [/]"
```

*Note: If you use both, `render()` defines the background/canvas and `compose()` layers children on top.*

## 4. "Render-Only" Panels

Many simple displays can be a single `Widget` with `render()` instead of a
`Static` container chain. The "Better Way" pattern:

1.  **Inherit from `Widget`** (not `Static`).
2.  **Use `render()`** to define the visual state.
3.  **Use `self.refresh()`** in event handlers to trigger a re-render.
4.  **Rely on `border_title`** for labels instead of internal `Static` children.

**Comparison:**
- **Current (Compound)**: Container Widget → Title Static → Value Static (3 widgets per panel).
- **Improved (Render-Only)**: Single Widget with `border_title` and `render()` logic (1 widget per panel).

```python
class ImprovedPanel(Widget):
    def on_mount(self) -> None:
        self.border_title = "My Panel"

    def render(self) -> RenderResult:
        data = self.get_data()
        return f"[bold green]{data.value}[/]"
```

*This pattern significantly reduces the total widget count and simplifies data-to-display logic. For sidebar panels specifically, see the `panels` skill — dendrophis panels use the `TextPanel`/`EventPanel` bases, not raw `Widget`.*

## 5. TCSS: Terminal vs. Web

TCSS is **not** HTML CSS. The underlying physics are different.

| Feature | Web CSS | TCSS |
| :--- | :--- | :--- |
| **Basic Unit** | Pixel (`px`) | Character Cell (one grid block) |
| **Scaling** | Sub-pixel precision | Integer-based (discrete) |
| **Flow** | Floats/Flex/Grid | Nested Containers/Grid |
| **Precision** | High (0.5px exists) | Low (Must be whole cells) |

### Units & Sizing
- **Integer units (default)**: an integer is a number of character cells — `width: 20;` is 20 columns.
- **Percentages**: relative to the parent container — `width: 100%;`.
- **Fractional (`fr`)**: distribute remaining space in `Grid` layouts — `columns: 1fr 2fr;`.

### Layout & Alignment Rules
- **No floats**: `float` does not exist in TCSS. Layout comes from the widget hierarchy defined in `compose()` and managed via containers.
- **No flexbox `align-items`**: use the native `align` shorthand instead — `align: left middle;`, `align: center center;`.
- **No `auto` margins**: `margin: 0 auto;` crashes stylesheet parsing on mount; margins only accept integer cell counts (`margin: 1 2;` = 1 cell top/bottom, 2 left/right). To center a child: set `align-horizontal: center;` on the **parent** and give the child a `width`/`max-width`.

### Selectors
- **Widget type**: `Button { ... }` · **Class**: `.warning { ... }` · **ID**: `#main-view { ... }`
- **Descendant**: `Vertical > Label { ... }` (direct children only).

### Visual Styling Rules
- **Colors**: theme variables (`$primary`, `$surface`, `$accent`, `$error`) over hardcoded hex.
- **Borders**: `border: [style] [color];` (e.g., `border: solid $primary;`).
- **Scrolling**: `scrollbar-gutter: stable;` prevents jitter when scrollbars appear/disappear.