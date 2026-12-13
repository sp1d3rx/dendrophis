"""CachePanel — displays cached token savings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from dendrophis.config.schema import CachingConfig
from dendrophis.events import ConfigReloadedEvent, EventBus, ModelSwitchedEvent, StatsUpdatedEvent, listen
from dendrophis.ui.widgets.panels.base import TextPanel

if TYPE_CHECKING:
    from dendrophis.session.session import Session


class CachePanel(TextPanel):
    """Panel showing cached token savings."""

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        self._session = session
        self._event_bus = event_bus
        # Local cache
        self._cached_tokens: int = 0
        self._prompt_tokens: int = 0
        self._caching_enabled: bool = session.is_caching_enabled()
        self._tier_str: str = self._build_tier_str(session.config.caching)

    def on_mount(self) -> None:
        self._events = self._event_bus.bind(self)
        # Initialize from current session state
        stats = self._session.stats
        self._cached_tokens = stats.cached_tokens
        self._prompt_tokens = stats.prompt_tokens
        super().on_mount()

    def on_unmount(self) -> None:
        """Unsubscribe to prevent memory leaks."""
        self._events.unsubscribe_all()

    def _build_tier_str(self, caching_config: CachingConfig) -> str:
        """Build tier indicator string from config."""
        tiers = []
        if caching_config.tier1_system_prompt or caching_config.tier1_tool_definitions:
            tiers.append("T1")
        if caching_config.tier2_file_blocks or caching_config.tier2_project_understanding:
            tiers.append("T2")
        if caching_config.tier3_on_compaction:
            tiers.append("T3")
        if not tiers:
            return "[dim]none[/dim]"
        return "[#94e2d5]" + "+".join(tiers) + "[/]"

    @listen
    def _on_stats_updated(self, event: StatsUpdatedEvent) -> None:
        """Update local cache when stats change."""
        self._cached_tokens = event.cached_tokens
        self._prompt_tokens = event.prompt_tokens
        self.update_value()

    @listen
    def _on_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        """Update config cache when config reloads."""
        self._caching_enabled = self._session.is_caching_enabled()
        self._tier_str = self._build_tier_str(self._session.config.caching)
        self.update_value()

    @listen
    def _on_model_switched(self, event: ModelSwitchedEvent) -> None:
        """Update caching enabled when model switches."""
        self._caching_enabled = self._session.is_caching_enabled()
        self.update_value()

    def render_value(self) -> str:
        """Return the cache display string."""
        if not self._caching_enabled and self._cached_tokens == 0:
            return "[dim]N/A[/dim]"

        if self._cached_tokens > 0:
            pct = (self._cached_tokens / self._prompt_tokens * 100) if self._prompt_tokens > 0 else 0
            return f"{self._tier_str} [dim]{self._cached_tokens:,} ({pct:.1f}%)[/]"
        return f"{self._tier_str} [dim]waiting...[/dim]"
