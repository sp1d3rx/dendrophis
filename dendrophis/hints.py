"""Startup hints system.

Rotates a small pool of hints on every launch. Hints can be gated on
runtime state (e.g. the embedding hint only fires when no embedding
model is configured). State is persisted to
``~/.config/dendrophis/hints.json`` so the rotation doesn't repeat
itself too quickly.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

HINTS_STATE_PATH = Path.home() / ".config" / "dendrophis" / "hints.json"

# Suggested embedding model for the hint (matches MemoryConfig default).
SUGGESTED_EMBEDDING_MODEL = "Qwen3-Embedding-0.6B-8bit"


@dataclass(frozen=True, slots=True)
class Hint:
    """A single startup hint."""

    text: str
    # Optional gate: only show when this returns True.
    condition: object = field(default=None, compare=False)


def _load_state() -> dict:
    try:
        if HINTS_STATE_PATH.exists():
            return json.loads(HINTS_STATE_PATH.read_text())
    except (json.JSONDecodeError, OSError) as err:
        logger.debug("Could not load hint state: %s", err)
    return {"shown": []}


def _save_state(state: dict) -> None:
    try:
        HINTS_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        HINTS_STATE_PATH.write_text(json.dumps(state))
    except OSError as err:
        logger.debug("Could not save hint state: %s", err)


def _embedding_configured(config) -> bool:
    """True when an embedding endpoint is plausibly configured."""
    memory = getattr(config, "memory", None)
    if memory is None:
        return False
    base_url = getattr(memory, "base_url", "") or ""
    model = getattr(memory, "model", "") or ""
    return bool(base_url.strip()) and bool(model.strip())


def _build_pool(config) -> list[Hint]:
    """Build the hint pool, applying conditional gates."""
    pool: list[Hint] = [
        Hint(
            "Memory works best with an embedding model. Set memory.base_url and "
            f"memory.model in your config (e.g. {SUGGESTED_EMBEDDING_MODEL} via omlx or LM Studio)."
        ),
        Hint("Press /help to see available slash commands."),
        Hint("Use dendrophis -a for ANSI mode if the TUI ever crashes."),
        Hint("Ask me to remember something and I'll save it to long-term memory."),
        Hint("Run dendrophis doctor to verify your setup."),
        Hint("Check the sidebar for context stats and model info."),
    ]

    # Gate the embedding hint: only show when embeddings aren't configured.
    if _embedding_configured(config):
        pool = [hint for hint in pool if "embedding model" not in hint.text.lower()]

    return pool


def pick_hint(config) -> str | None:
    """Pick a hint to show, avoiding recently-shown ones. Returns None if pool is empty."""
    pool = _build_pool(config)
    if not pool:
        return None

    state = _load_state()
    shown: list[str] = state.get("shown", [])

    # Prefer hints not shown recently. If all have been shown, reset.
    unshown = [hint for hint in pool if hint.text not in shown]
    if not unshown:
        shown = []
        unshown = pool

    chosen = random.choice(unshown)

    # Record it, keeping only the last 20 entries.
    shown.append(chosen.text)
    _save_state({"shown": shown[-20:]})

    return chosen.text
