"""Memory association generator - "this makes me think of..."

Surfaces memories with narrative framing, not search results.
Sometimes relevant, sometimes random, always contemplative.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from dendrophis.events.types import MemoryAssociationEvent
from dendrophis.memory.scope import default_scope
from dendrophis.memory.search import MemorySearcher

if TYPE_CHECKING:
    from dendrophis.memory.memory import MemoryStore
    from dendrophis.memory.models import MemoryEntry

logger = logging.getLogger(__name__)


class MemoryAssociationGenerator:
    """Generates memory associations - moments of "hmm, this reminds me of..."

    Not deterministic search. Sometimes finds relevant connections,
    sometimes surfaces random memories when nothing fits.
    Always frames them with uncertainty and narrative voice.
    """

    # Cosine thresholds for the semantic path (raw cosine against stored
    # embeddings, so they are not comparable to the hybrid scores in search()).
    SEMANTIC_STRONG_THRESHOLD = 0.5
    SEMANTIC_WEAK_THRESHOLD = 0.35

    # Historic defaults; overridable via memory.association_min_interval/max_interval.
    DEFAULT_MIN_INTERVAL = 8
    DEFAULT_MAX_INTERVAL = 15

    def __init__(
        self,
        store: MemoryStore,
        association_min_interval: int = DEFAULT_MIN_INTERVAL,
        association_max_interval: int = DEFAULT_MAX_INTERVAL,
    ) -> None:
        self._store = store
        self._searcher = MemorySearcher(store)
        self._association_min_interval, self._association_max_interval = self._normalize_interval(
            association_min_interval, association_max_interval
        )
        self._turns_since_last = 0
        self._next_trigger = self._random_trigger_interval()

    def _normalize_interval(self, min_interval: int, max_interval: int) -> tuple[int, int]:
        """Clamp configured bounds; fall back to defaults when inverted or non-positive."""
        if min_interval <= 0 or max_interval < min_interval:
            logger.warning(
                "Invalid association interval bounds (min=%s, max=%s); using defaults %s..%s",
                min_interval,
                max_interval,
                self.DEFAULT_MIN_INTERVAL,
                self.DEFAULT_MAX_INTERVAL,
            )
            return self.DEFAULT_MIN_INTERVAL, self.DEFAULT_MAX_INTERVAL
        return min_interval, max_interval

    def _random_trigger_interval(self) -> int:
        """Random interval between associations - feels organic."""
        return random.randint(self._association_min_interval, self._association_max_interval)

    def reset(self) -> None:
        """Reset turn counter and pick a new trigger interval."""
        self._turns_since_last = 0
        self._next_trigger = self._random_trigger_interval()

    def on_turn(self, user_message: str) -> MemoryAssociationEvent | None:
        """Called each turn. May return an association, may not."""
        self._turns_since_last += 1

        if self._turns_since_last < self._next_trigger:
            return None

        association_event = self._generate_association(user_message)
        if association_event is not None:
            self.reset()
            return association_event

        # Nothing surfaced (e.g. empty store): retry on the next turn instead
        # of sleeping another full interval.
        self._turns_since_last = self._next_trigger - 1
        return None

    def _generate_association(self, trigger: str) -> MemoryAssociationEvent | None:
        """Find a memory and frame it with narrative voice."""
        # Scope to the current project + global tier so other projects'
        # memories don't leak into this session's associations.
        scope = default_scope()

        # Semantic first: embed the turn once, cosine against stored vectors.
        # This is the channel where the embeddings actually earn their keep.
        semantic = self._searcher.search_semantic(
            trigger, limit=3, min_score=self.SEMANTIC_WEAK_THRESHOLD, project_ids=scope
        )
        if semantic:
            top = semantic[0]
            confidence = "strong" if top.score >= self.SEMANTIC_STRONG_THRESHOLD else "weak"
            return self._build_event(trigger, top.memory, top.score, confidence)

        if semantic is None:
            # Embedder unavailable (none configured or endpoint down) - degrade
            # to lexical/recency hybrid search without re-calling the failed embedder.
            results = self._searcher.search(
                trigger,
                limit=3,
                min_score=0.3,
                project_ids=scope,
                skip_embedding=True,
            )
            if results and results[0].score > 0.6:
                return self._build_event(trigger, results[0].memory, results[0].score, "strong")
            if results and results[0].score > 0.4:
                return self._build_event(trigger, results[0].memory, results[0].score, "weak")

        # Embeddings say nothing is close - random memory with "my mind wandered" framing
        return self._random_association(trigger)

    def _build_event(
        self, trigger: str, memory: MemoryEntry, relevance_score: float, confidence: str
    ) -> MemoryAssociationEvent:
        return MemoryAssociationEvent(
            trigger=trigger[:100],  # Keep it brief
            memory_content=memory.content,
            memory_summary=memory.summary or self._truncate(memory.content, 120),
            memory_id=memory.id,
            relevance_score=relevance_score,
            confidence=confidence,
            when=self._humanize_time(memory.created_at),
            source=memory.source,
        )

    def _random_association(self, trigger: str) -> MemoryAssociationEvent | None:
        """Pick a random memory when nothing seems relevant."""
        # Get recent memories (scoped to current project + global tier), pick one randomly
        memories = self._store.list_memories(limit=20, project_ids=default_scope())
        if not memories:
            return None

        return self._build_event(trigger, random.choice(memories), 0.0, "random")

    @staticmethod
    def _truncate(text: str, max_len: int) -> str:
        """Truncate text with ellipsis if too long."""
        if len(text) > max_len:
            return text[: max_len - 3] + "..."
        return text

    @staticmethod
    def _humanize_time(iso_timestamp: str) -> str:
        """Convert ISO timestamp to human-friendly relative time.

        "Tuesday" for recent, "last month" for older, "a while back" for ancient.
        """
        try:
            dt = datetime.fromisoformat(iso_timestamp)
            if dt.tzinfo is not None:
                dt = dt.astimezone().replace(tzinfo=None)
            now = datetime.now()
            age = now - dt

            if age < timedelta(days=1):
                return "earlier today"
            if age < timedelta(days=2):
                return "yesterday"
            if age < timedelta(days=7):
                return dt.strftime("%A")  # Day name like "Tuesday"
            if age < timedelta(days=14):
                return "last week"
            if age < timedelta(days=30):
                return "a few weeks ago"
            if age < timedelta(days=60):
                return "last month"
            if age < timedelta(days=365):
                return dt.strftime("%B")  # Month name like "March"
            return "a while back"
        except (ValueError, TypeError):
            return "some time ago"

    @staticmethod
    def format_association(event: MemoryAssociationEvent) -> str:
        """Format an association with narrative voice based on confidence."""

        if event.confidence == "strong":
            openers = [
                "This reminds me of",
                "This brings to mind",
                "I'm remembering",
            ]
        elif event.confidence == "weak":
            openers = [
                "Not sure why, but this makes me think of",
                "My mind keeps drifting to",
                "There's something about this that connects to",
                "This feels related to",
            ]
        else:  # random
            openers = [
                "My mind wandered to something from",
                "Unrelated, but I was just thinking about",
                "This probably doesn't matter, but",
                "Random thought - I was remembering",
            ]

        opener = random.choice(openers)

        # Use summary (already truncated if needed)
        summary = event.memory_summary or MemoryAssociationGenerator._truncate(event.memory_content, 120)

        if event.confidence == "random":
            return f"{opener} {event.when}... {summary} (ID: {event.memory_id})"
        return f"{opener} {event.when}: {summary} (ID: {event.memory_id})"
