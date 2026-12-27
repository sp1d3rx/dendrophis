"""Lock-free session state holder for the web bridge.

Owns the cross-cutting aggregates that many event handlers mutate: the
SESSION_STATS dict, the per-turn TPS accumulators, the subagent graph, the
tool-execution timeline, and the active-node-call sets.

This object holds NO lock of its own. The composition root (``EventBridge``)
owns the single ``_state_lock`` RLock; every mutation here happens inside a
``with bridge._state_lock:`` block in the calling handler, or inside a method
documented as caller-locked. That preserves the original concurrency
semantics exactly: one critical section per handler, no lock-ordering bugs.
"""

from __future__ import annotations

from collections import deque
from typing import Any


def _initial_subagents() -> dict[str, dict[str, Any]]:
    """Fresh subagent graph with only the root coordinator node."""
    return {
        "dendrophis-core": {
            "id": "dendrophis-core",
            "name": "Dendrophis Root",
            "kind": "root",
            "status": "active",
            "task": "Coordinator",
            "parent": None,
            "calls": 0,
        }
    }


class SessionState:
    """Session stats, TPS accumulators, subagent graph, and tool timeline.

    All attributes are plain data; the bridge mutates them under its own
    ``_state_lock``. Methods never acquire a lock themselves unless their
    docstring says the caller must hold one.
    """

    def __init__(self, initial_model: str, context_limit: int) -> None:
        self.stats: dict[str, Any] = {
            "model": initial_model,
            "context_limit": context_limit,
            "context_tokens": 0,
            "context_pct": 0.0,
            "turn_count": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "cache_hit_pct": 0.0,
            "total_cost_usd": 0.0,
            "tokens_per_sec": 0.0,
            "avg_tokens_per_sec": 0.0,
            "tps_history": [],
            "time_to_first_token": 0.0,
            "compactions_count": 0,
            "tokens_reclaimed": 0,
            "total_memories": 0,
            "todos": [],
        }
        self.turn_tps_sum: float = 0.0
        self.turn_tps_samples: int = 0
        self.speed_turn_count: int = 0
        self.subagents: dict[str, dict[str, Any]] = _initial_subagents()
        self.tool_executions: deque[dict[str, Any]] = deque(maxlen=100)
        self.active_node_calls: dict[str, set[str]] = {}
        self.mcp_status: dict[str, Any] = {
            "success": None,
            "connected_servers": [],
            "tool_count": 0,
            "error": "",
        }

    def stats_snapshot(self, session_identity: dict[str, str]) -> dict[str, Any]:
        """SESSION_STATS payload copy, always carrying the live session identity."""
        stats_snapshot = dict(self.stats)
        stats_snapshot["tps_history"] = list(self.stats.get("tps_history", []))
        stats_snapshot.update(session_identity)
        return stats_snapshot

    def finalize_turn_tps(self, session_identity: dict[str, str]) -> dict[str, Any] | None:
        """Roll accumulated turn TPS samples into the running average.

        Caller must hold the bridge's state lock (mirrors the original
        ``_finalize_turn_tps_locked``). Returns the SESSION_STATS payload or
        None when no samples accumulated this turn.
        """
        if self.turn_tps_samples <= 0:
            return None
        turn_mean = self.turn_tps_sum / self.turn_tps_samples
        if self.speed_turn_count == 0:
            updated_avg = turn_mean
        else:
            updated_avg = (self.speed_turn_count * float(self.stats.get("avg_tokens_per_sec", 0.0)) + turn_mean) / (
                self.speed_turn_count + 1
            )
        self.stats["avg_tokens_per_sec"] = round(updated_avg, 1)
        self.speed_turn_count += 1
        self.turn_tps_sum = 0.0
        self.turn_tps_samples = 0
        return self.stats_snapshot(session_identity)

    def record_tps_sample(self, tokens_per_sec: float) -> None:
        """Add one turn's tokens-per-second observation to the accumulators."""
        self.turn_tps_sum += float(tokens_per_sec)
        self.turn_tps_samples += 1

    def reset_stats(self) -> None:
        """Zero the session-scoped stats keys and TPS accumulators."""
        self.stats["prompt_tokens"] = 0
        self.stats["completion_tokens"] = 0
        self.stats["cached_tokens"] = 0
        self.stats["cache_hit_pct"] = 0.0
        self.stats["total_cost_usd"] = 0.0
        self.stats["tokens_per_sec"] = 0.0
        self.stats["avg_tokens_per_sec"] = 0.0
        self.stats["tps_history"] = []
        self.turn_tps_sum = 0.0
        self.turn_tps_samples = 0
        self.speed_turn_count = 0
        self.stats["time_to_first_token"] = 0.0
        self.stats["context_tokens"] = 0
        self.stats["context_pct"] = 0.0
        self.stats["turn_count"] = 0
        self.stats["compactions_count"] = 0
        self.stats["tokens_reclaimed"] = 0
        self.stats["todos"] = []

    def reset_subagents(self) -> None:
        """Rebuild the subagent graph back to the root coordinator node."""
        self.subagents = _initial_subagents()

    def agents_snapshot(self) -> list[dict[str, Any]]:
        """Copy of every subagent node for SUBAGENT_STATE payloads."""
        return [dict(agent_info) for agent_info in self.subagents.values()]

    def executions_snapshot(self) -> list[dict[str, Any]]:
        """Copy of the tool-execution timeline for TOOL_TIMELINE payloads."""
        return [dict(execution_item) for execution_item in self.tool_executions]
