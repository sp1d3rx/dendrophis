"""Debug panel showing live runtime internals: threads, tasks, widgets, tokens."""

from __future__ import annotations

import asyncio
import threading

from dendrophis.events import EventBus
from dendrophis.events.diagnostics import start_loop_backlog_probe
from dendrophis.ui.widgets.panels.base import TextPanel


class DebugPanel(TextPanel):
    """Surfaces the numbers behind 'why is this sluggish' without a debugger.

    Shows thread/task counts, mounted widget count, and token accounting, all
    sampled from the live process on a refresh tick. Purely informational —
    every value is best-effort and degrades to '—' when unavailable.
    """

    REFRESH_INTERVAL: float = 2.0

    def __init__(self, session, event_bus: EventBus) -> None:
        super().__init__()
        self._session = session
        self._event_bus = event_bus

    def render_value(self) -> str:
        thread_count = threading.active_count()
        task_count = self._count_loop_tasks()
        widget_count = self._count_widgets()
        prompt_tokens, completion_tokens = self._token_counts()

        lines = [
            "[bold]Debug[/]",
            f"threads:  {thread_count}",
            f"tasks:    {task_count}",
            f"widgets:  {widget_count}",
        ]
        if prompt_tokens is not None:
            lines.append(f"prompt:   {prompt_tokens:,}")
            lines.append(f"compl:    {completion_tokens:,}")
        lines.extend(self._backlog_lines())
        slow_line = self._slowest_handler_line()
        if slow_line is not None:
            lines.append(slow_line)
        return "\n".join(lines)

    def _slowest_handler_line(self) -> str | None:
        """Worst handler by max duration — attributes loop lag to a handler."""
        handler_stats = getattr(self._event_bus, "handler_stats", None)
        if handler_stats is None:
            return None
        try:
            rows = handler_stats()
        except Exception:
            return None
        if not rows:
            return None
        worst = rows[0]
        return f"slow:    {worst['handler']} {worst['max_ms']:.1f}ms (x{worst['count']})"

    def _backlog_lines(self) -> list[str]:
        """Event-loop dispatch pressure: ready-deque depth and callback lag.

        Lazily starts the (idempotent) backlog probe on first render; values
        accumulate for the process lifetime, so late-opened panels still see
        the worst backlog observed since startup.
        """
        try:
            probe = start_loop_backlog_probe(self._event_bus)
            snapshot = probe.snapshot()
        except Exception:
            return []
        ready_latest = snapshot["ready_latest"]
        ready_max = snapshot["ready_max"]
        lag_max_ms = snapshot["lag_max_ms"]
        if isinstance(ready_latest, int) and ready_latest >= 0:
            ready_text = f"{ready_latest} (max {ready_max})"
        else:
            ready_text = "n/a"
        return [
            f"loop q:   {ready_text}",
            f"lag max:  {lag_max_ms:.1f}ms",
        ]

    def _count_loop_tasks(self) -> int:
        """Task count on the event bus loop, when one is attached."""
        loop = getattr(self._event_bus, "_loop", None)
        if loop is None:
            return -1  # no loop bound yet
        try:
            return len(asyncio.all_tasks(loop))
        except RuntimeError:
            # Loop closed or running on a different thread we can't introspect.
            return -1

    def _count_widgets(self) -> int:
        """Total mounted widgets in the app tree, if reachable."""
        try:
            app = self.app
            return sum(1 for _ in app.walk_children())
        except Exception:
            return -1

    def _token_counts(self) -> tuple[int | None, int | None]:
        stats = getattr(self._session, "stats", None)
        if stats is None:
            return None, None
        prompt_tokens = getattr(stats, "prompt_tokens", None)
        completion_tokens = getattr(stats, "completion_tokens", None)
        if prompt_tokens is None:
            return None, None
        return int(prompt_tokens), int(completion_tokens or 0)
