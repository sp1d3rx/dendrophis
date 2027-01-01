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
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import httpx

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
        Hint(
            "Want orchestrator-led multi-agent delegation? Enable subagents.orchestrator_mode "
            "(and set subagents.background > 0) in /settings → Subagents, and try the "
            "'Subagent-First' preset under Permissions."
        ),
    ]

    # Gate the embedding hint: only show when embeddings aren't configured.
    if _embedding_configured(config):
        pool = [hint for hint in pool if "embedding model" not in hint.text.lower()]

    # Gate the orchestrator hint: only show when orchestrator_mode is still off.
    if getattr(getattr(config, "subagents", None), "orchestrator_mode", False):
        pool = [hint for hint in pool if "orchestrator_mode" not in hint.text]

    # Gate the sidebar hint: ANSI mode has no sidebar.
    if getattr(config.ui, "mode", "tui") == "ansi":
        pool = [hint for hint in pool if "sidebar" not in hint.text.lower()]

    return pool


def _check_memory_db(config) -> str | None:
    """Problem check: memory DB path must be creatable and writable."""
    db_path = Path(str(config.memory_db)).expanduser()
    parent = db_path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        probe_file = parent / ".dendrophis_write_test"
        probe_file.write_text("")
        probe_file.unlink()
    except OSError:
        return (
            f"Memory DB path {db_path} isn't writable — memories can't be saved. "
            "Fix it in Settings \u2192 General & Tools."
        )
    if db_path.exists() and not os.access(db_path, os.W_OK):
        return (
            f"Memory DB {db_path} isn't writable — memories can't be saved. Fix it in Settings \u2192 General & Tools."
        )
    return None


def _check_ansi_mode(config) -> str | None:
    """Problem check: user fell back to ANSI mode; nudge toward the TUI (once)."""
    if getattr(config.ui, "mode", "tui") != "ansi":
        return None
    state = _load_state()
    if state.get("ansi_nudge_shown"):
        return None
    state["ansi_nudge_shown"] = True
    _save_state(state)
    return "Running in ANSI mode — set ui.mode: tui in your config for the full TUI experience."


def _probe_embeddings(config) -> str | None:
    """Problem check: embeddings configured but endpoint unreachable or model missing.

    Network-bound; callers should run this off the UI thread. Short timeout.
    """
    if not _embedding_configured(config):
        return None  # "not configured" is handled by the rotating hint pool
    memory = config.memory
    base_url = str(memory.base_url).rstrip("/")
    if not base_url.endswith("/v1"):
        base_url += "/v1"
    api_key = memory.api_key or config.llm.api_key or "dummy"
    try:
        response = httpx.get(
            f"{base_url}/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=2.0,
        )
        response.raise_for_status()
        model_ids = [entry.get("id", "") for entry in response.json().get("data", [])]
    except Exception:
        return (
            f"Embeddings endpoint at {memory.base_url} didn't respond — memory search "
            "will be degraded. Check the server or update Settings \u2192 General & Tools "
            "\u2192 Memory Embeddings."
        )
    if memory.model and model_ids and memory.model not in model_ids:
        available = ", ".join(model_ids[:3]) or "none"
        return (
            f"Embedding model '{memory.model}' not found at {memory.base_url} "
            f"(available: {available}). Fix it in Settings \u2192 General & Tools "
            "\u2192 Memory Embeddings."
        )
    return None


def format_config_location(config_loader) -> str:
    """Return 'config file loaded: <path>' with the home directory shortened to ~."""
    path = Path(str(config_loader._path)).expanduser()
    try:
        display = f"~/{path.relative_to(Path.home())}"
    except ValueError:
        display = str(path)
    return f"config file loaded: {display}"


def check_problem(config) -> str | None:
    """Run state checks; return the first problem hint found, else None.

    Cheap config checks run first; the network probe runs last.
    """
    for check in (_check_memory_db, _check_ansi_mode, _probe_embeddings):
        try:
            result = check(config)
        except Exception as err:  # never let a hint check break startup
            logger.debug("Hint check %s failed: %s", check.__name__, err)
            result = None
        if result:
            return result
    return None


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

    # Record it, keeping only the last 20 entries (preserving other state keys).
    shown.append(chosen.text)
    state["shown"] = shown[-20:]
    _save_state(state)

    return chosen.text
