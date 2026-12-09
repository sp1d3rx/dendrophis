---
name: panels
description: >
  How to build sidebar panels in Dendrophis. Covers the Panel/TextPanel base
  classes, event subscription via @listen, auto-registration, and a full
  catalog of available events. Use when asked to create, modify, or explain
  sidebar panels, or when the user says "make a panel", "add a panel",
  "panel skill", or "what events exist".
aliases:
  - panel-dev
  - sidebar-panel
---

# Panel Development Skill

This skill provides patterns for creating sidebar panels in Dendrophis.

## 1. Quick Start — Minimal Panel

Create a file in `dendrophis/ui/widgets/panels/` (e.g. `my_panel.py`):

```python
"""MyPanel — displays something useful."""

from __future__ import annotations

from dendrophis.events import ContextUpdatedEvent, EventBus, listen
from dendrophis.ui.widgets.panels.base import TextPanel


class MyPanel(TextPanel):
    """Shows context token count."""

    def __init__(self, event_bus: EventBus) -> None:
        super().__init__()
        self._event_bus = event_bus
        self._token_count: int = 0

    def on_mount(self) -> None:
        self._events = self._event_bus.bind(self)
        super().on_mount()

    def on_unmount(self) -> None:
        self._events.unsubscribe_all()

    @listen
    def _on_context_updated(self, event: ContextUpdatedEvent) -> None:
        self._token_count = event.token_count
        self.update_value()

    def render_value(self) -> str:
        return f"Tokens: {self._token_count}"
```

The panel is auto-discovered by `PanelRegistry.discover()` on import.
Its `panel_id` is derived from the class name: `MyPanel` → `my`.

## 2. Base Classes

| Class | Use When |
|-------|----------|
| `TextPanel` | Read-only text display. Implement `render_value() -> str`. |
| `Panel` | Full control. Override `render()` or use `Static.update()`. |
| `Vertical`/`VerticalScroll` | Interactive panels with child widgets (buttons, inputs). |

### TextPanel Lifecycle

1. `__init__(self, event_bus)` — store refs, init local cache
2. `on_mount()` — call `self._event_bus.bind(self)`, then `super().on_mount()`
3. `@listen` handlers — update cache, call `self.update_value()`
4. `render_value()` — return display string (called by `update_value()`)
5. `on_unmount()` — call `self._events.unsubscribe_all()`

### Panel (low-level)

```python
from dendrophis.ui.widgets.panels.base import Panel

class MyPanel(Panel):
    REFRESH_INTERVAL = 5.0  # optional: poll every 5s

    def on_mount(self) -> None:
        self.border_title = "My Panel"
        super().on_mount()

    def render(self):
        return "[bold green]Hello[/]"
```

## 3. Event Subscription

Use the `@listen` decorator from `dendrophis.events`. The event type is
inferred from the handler's first parameter annotation:

```python
from dendrophis.events import listen

@listen
def _on_stats_updated(self, event: StatsUpdatedEvent) -> None:
    ...
```

Bind the bus in `on_mount()`:
```python
self._events = self._event_bus.bind(self)
```

Unbind in `on_unmount()`:
```python
self._events.unsubscribe_all()
```

## 4. Registration & Config

- Panels are auto-discovered by scanning `dendrophis/ui/widgets/panels/*.py`
- The `panel_id` is auto-derived: `MyPanel` → `my`, `ContextPanel` → `context`
- To show a panel, add its id to `ui.sidebar.panels` in the config YAML:
  ```yaml
  ui:
    sidebar:
      panels:
        - model
        - context
        - my   # <-- your panel
  ```
- Default panels: model, status, primer, tokens, speed, context, temperature, cache, cost, sysinfo

## 5. Layout Rules

- **Never use `recompose()`** — causes layout jumps and swallows pointer events
- Toggle visibility with `self.styles.display = "block" | "none"`
- Update content with `.update()` (Static) or `self.refresh()` (Widget.render)
- Set `REFRESH_INTERVAL > 0` only for polling; prefer event-driven updates

## 6. Event Catalog

All events live in `dendrophis/events/types.py`. Subscribe with `@listen`.

### Stream Events (LLM output pipeline)

| Event | Key Fields | When |
|-------|-----------|------|
| `StreamingStartedEvent` | `user_message` | New assistant turn begins |
| `TextDeltaEvent` | `delta` | Text chunk from LLM |
| `ReasoningDeltaEvent` | `delta` | Reasoning/thought token |
| `ToolCallStartEvent` | `index`, `id`, `name` | Tool call begins streaming |
| `ToolCallDeltaEvent` | `index`, `arguments_delta` | Partial tool arguments |
| `ToolCallDoneEvent` | `tool_call` | Tool call fully accumulated |
| `ToolResultEvent` | `tool_name`, `content`, `success` | Tool execution result |
| `UsageEvent` | `prompt_tokens`, `completion_tokens` | Token usage for turn |
| `StreamingFinishedEvent` | — | Turn complete |
| `DoneEvent` | — | Entire request done |
| `ErrorEvent` | `message`, `error_type` | Error during streaming |
| `RetryEvent` | `attempt`, `max_retries` | Retrying after error |
| `AuthFailedEvent` | `message` | Authentication failed |

### Tool Execution Events

| Event | Key Fields | When |
|-------|-----------|------|
| `ToolExecutionStartedEvent` | `tool_name`, `tool_call_id` | Tool starts executing |
| `ToolExecutionFinishedEvent` | `tool_name`, `success` | Tool finishes |

### Session Events

| Event | Key Fields | When |
|-------|-----------|------|
| `MessageSentEvent` | `message_text` | User message sent |
| `WaitingForInputEvent` | — | Ready for user input |
| `SessionResetEvent` | — | Context/stats reset |
| `TodoUpdatedEvent` | `todos` | Todo list changed |
| `FileCreatedEvent` | `path` | File created by tool |
| `FileModifiedEvent` | `path` | File modified by tool |
| `SubagentTaskStartedEvent` | `task_id`, `description` | Subagent spawned |
| `SubagentProgressEvent` | `task_id`, `progress` | Subagent progress |
| `SubagentTaskFinishedEvent` | `task_id`, `result` | Subagent done |
| `HintEvent` | `text` | Startup hint to display |

### Context & Compaction Events

| Event | Key Fields | When |
|-------|-----------|------|
| `ContextUpdatedEvent` | `token_count`, `token_pct` | Context window changed |
| `CompactionStartedEvent` | — | Compaction begins |
| `CompactionCompletedEvent` | `tokens_before`, `tokens_after` | Compaction done |
| `CompactionFailedEvent` | `error` | Compaction failed |

### Model & Config Events

| Event | Key Fields | When |
|-------|-----------|------|
| `ModelSwitchedEvent` | `model_id`, `context_window` | Model changed |
| `ConfigReloadedEvent` | — | Config reloaded from disk |
| `TemperatureChangedEvent` | `temperature` | Temperature adjusted |
| `ReasoningEffortChangedEvent` | `effort` | Reasoning effort changed |

### Stats & Primer Events

| Event | Key Fields | When |
|-------|-----------|------|
| `StatsUpdatedEvent` | `total_cost`, `total_tokens` | Cost/token stats updated |
| `PrimerLoadedEvent` | `project_name`, `file_count` | Project primer loaded |
| `UnderstandingStatsUpdatedEvent` | `files_analyzed` | Project understanding updated |

### Memory Events

| Event | Key Fields | When |
|-------|-----------|------|
| `MemorySavedEvent` | `entry_id`, `content` | Memory saved |
| `MemoryStatsUpdatedEvent` | `total_entries` | Memory stats changed |
| `MemoryAssociationEvent` | `source_id`, `linked_ids` | Memory associations updated |

### Confirmation/Approval Events (requests + responses)

| Event | Key Fields | When |
|-------|-----------|------|
| `ToolConfirmationRequestEvent` | `tool_name`, `arguments` | Tool needs approval |
| `EditProposalEvent` / `EditApprovalEvent` | `path`, `diff` | Edit proposed/approved |
| `WriteProposalEvent` / `WriteApprovalEvent` | `path`, `content` | Write proposed/approved |
| `AppendProposalEvent` / `AppendApprovalEvent` | `path` | Append proposed/approved |
| `PythonExecProposalEvent` / `PythonExecApprovalEvent` | `code` | Python exec proposed/approved |

### Request Events (publish to request actions)

| Event | Purpose |
|-------|---------|
| `ModelSwitchRequest` | Switch to a different model |
| `CompactRequest` | Trigger manual compaction |
| `SessionResetRequest` | Reset session |
| `SessionSaveRequest` / `SessionLoadRequest` | Save/load session |
| `SendMessageRequest` | Send a message |
| `CancelStreamingRequest` | Cancel current stream |
| `TodoRequestEvent` | Open todo panel |
| `TrackFileRequest` / `UntrackFileRequest` | Track/untrack a file |
| `MemorySearchRequest` | Search memories |
| `PrimerSaveRequest` / `PrimerLoadRequest` / `PrimerInjectRequest` | Primer operations |

## 7. Example: Full Panel with Multiple Events

```python
"""SpeedPanel — shows tokens/sec during streaming."""

from __future__ import annotations

import time

from dendrophis.events import (
    StreamingStartedEvent,
    StreamingFinishedEvent,
    TextDeltaEvent,
    EventBus,
    listen,
)
from dendrophis.ui.widgets.panels.base import TextPanel


class SpeedPanel(TextPanel):
    def __init__(self, event_bus: EventBus) -> None:
        super().__init__()
        self._event_bus = event_bus
        self._tokens: int = 0
        self._start_time: float = 0.0
        self._speed: float = 0.0

    def on_mount(self) -> None:
        self._events = self._event_bus.bind(self)
        super().on_mount()

    def on_unmount(self) -> None:
        self._events.unsubscribe_all()

    @listen
    def _on_streaming_started(self, event: StreamingStartedEvent) -> None:
        self._tokens = 0
        self._start_time = time.monotonic()
        self._speed = 0.0
        self.update_value()

    @listen
    def _on_text_delta(self, event: TextDeltaEvent) -> None:
        self._tokens += len(event.delta) // 4  # rough token estimate
        elapsed = time.monotonic() - self._start_time
        if elapsed > 0:
            self._speed = self._tokens / elapsed
        self.update_value()

    @listen
    def _on_streaming_finished(self, event: StreamingFinishedEvent) -> None:
        self.update_value()

    def render_value(self) -> str:
        if self._speed > 0:
            return f"[cyan]{self._speed:.1f} tok/s[/]"
        return "[dim]idle[/]"
```