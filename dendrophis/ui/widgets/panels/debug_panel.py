"""Debug panel showing live runtime internals: threads, tasks, widgets, tokens."""

from __future__ import annotations

import asyncio
import threading

from dendrophis.events import EventBus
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
        return "\n".join(lines)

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
