"""Chat history buffer, state-entry coalescing, and CHAT_HISTORY replay builder.

Extracted from bridge.py (Phase A step 2 of the bridge split). The event deque,
the per-state-type coalescing map, and the cached replay snapshot live here.
Every mutating method is caller-locked — the bridge holds its single
``_state_lock`` around each call — so this holder owns no lock of its own. The
session context needed by the replay builder is reached through the two
provider callables injected at construction, keeping the holder free of any
direct dependency on the bridge's domain state.
"""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

_STATE_SNAPSHOT_EVENT_TYPES = frozenset(
    {"SUBAGENT_STATE", "FILESYSTEM_CHANGE", "TOOL_TIMELINE", "SESSION_STATS", "CHAT_HISTORY"}
)
_CHAT_TRANSIENT_EVENT_TYPES = frozenset({"THOUGHT_LOG", "APPROVAL", "TOOL_CALL_DELTA", "TOOL_CALL_DONE"})
_USER_TIMESTAMP_PREFIX_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*")


def _extract_message_text(raw_content: Any) -> str:
    """Extract displayable text from a message content string or block list."""
    if isinstance(raw_content, list):
        return " ".join(
            str(part.get("text", "")) for part in raw_content if isinstance(part, dict) and part.get("text")
        )
    return str(raw_content or "")


def _is_tool_error_content(raw_text: str) -> bool:
    """Detect whether a persisted tool result represents an error."""
    stripped_text = raw_text.strip()
    if not stripped_text:
        return False
    if stripped_text.startswith(("Error:", "❌")):
        return True
    if stripped_text.startswith("{"):
        try:
            parsed_body = json.loads(stripped_text)
            if isinstance(parsed_body, dict) and parsed_body.get("error"):
                return True
        except Exception:
            return False
    return False


class ChatHistory:
    """Lock-free chat history store: event buffer, coalescing map, replay snapshot.

    All methods are documented caller-locked: the bridge invokes them while
    holding its shared ``_state_lock`` (the replay builder additionally reads
    the attached session context, matching the pre-split call sites).
    """

    def __init__(
        self,
        history_size: int = 200,
        *,
        session_provider: Callable[[], Any],
        session_id_provider: Callable[[], str],
    ) -> None:
        self._entries: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._state_entries: dict[str, dict[str, Any]] = {}
        # Last full chat replay payload built on session load/fork (or lazily on snapshot).
        self._snapshot: dict[str, Any] | None = None
        self._session_provider = session_provider
        self._session_id_provider = session_id_provider

    @property
    def entries(self) -> deque[dict[str, Any]]:
        """The live event buffer (tests and StreamBuffers read/append it in place)."""
        return self._entries

    @property
    def snapshot_payload(self) -> dict[str, Any] | None:
        """Cached CHAT_HISTORY replay payload, if one has been built."""
        return self._snapshot

    def set_snapshot(self, payload: dict[str, Any]) -> None:
        """Cache a freshly built CHAT_HISTORY replay payload (caller-locked)."""
        self._snapshot = payload

    def has_thought_log(self) -> bool:
        """True when any buffered entry is a THOUGHT_LOG (caller-locked)."""
        return any(entry.get("type") == "THOUGHT_LOG" for entry in self._entries)

    def record(self, event_data: dict[str, Any], *, now_iso: str) -> None:
        """Coalesce one broadcast event package into the buffer (caller-locked).

        State-snapshot event types keep at most one entry each (updated in
        place); THOUGHT_LOG deltas coalesce with the newest entry carrying the
        same stream_id; everything else appends.
        """
        event_type = event_data["type"]
        payload = event_data["payload"]
        if event_type in _STATE_SNAPSHOT_EVENT_TYPES:
            # Keep at most one coalesced entry per state event type in the buffer
            # so reconnect snapshots and history buffers don't accumulate redundant copies.
            existing_state_entry = self._state_entries.get(event_type)
            if existing_state_entry is not None and existing_state_entry in self._entries:
                existing_state_entry["payload"] = payload
                existing_state_entry["timestamp"] = now_iso
            else:
                self._entries.append(event_data)
                self._state_entries[event_type] = event_data
        else:
            # Coalesce streaming THOUGHT_LOG deltas with the same stream_id in history
            stream_identifier = payload.get("stream_id") if event_type == "THOUGHT_LOG" else None
            updated_existing = False
            if stream_identifier and self._entries:
                for history_entry in reversed(self._entries):
                    if (
                        history_entry.get("type") == "THOUGHT_LOG"
                        and history_entry.get("payload", {}).get("stream_id") == stream_identifier
                    ):
                        history_entry["payload"] = payload
                        history_entry["timestamp"] = now_iso
                        updated_existing = True
                        break

            if not updated_existing:
                self._entries.append(event_data)

    def snapshot_tail(self) -> list[dict[str, Any]]:
        """History entries for a reconnect snapshot, minus coalesced state types (caller-locked).

        Excluded state-snapshot entries are already provided as fresh authoritative
        snapshots by the snapshot builder. Each entry dict is copied so subsequent
        in-place coalescing in the buffer cannot mutate a snapshot already handed
        to a connecting client.
        """
        return [
            {
                **entry,
                "payload": dict(entry["payload"]) if isinstance(entry.get("payload"), dict) else entry.get("payload"),
            }
            for entry in self._entries
            if entry.get("type") not in _STATE_SNAPSHOT_EVENT_TYPES
        ]

    def clear(self) -> None:
        """Drop every buffered entry and the cached replay snapshot (caller-locked)."""
        self._entries.clear()
        self._state_entries.clear()
        self._snapshot = None

    def clear_transient(self) -> None:
        """Remove prior session's transient chat/approval entries from history (caller-locked)."""
        kept_entries = [entry for entry in self._entries if entry.get("type") not in _CHAT_TRANSIENT_EVENT_TYPES]
        self._entries = deque(kept_entries, maxlen=self._entries.maxlen)
        self._state_entries = {
            event_type: entry
            for event_type, entry in self._state_entries.items()
            if event_type in _STATE_SNAPSHOT_EVENT_TYPES and entry in self._entries
        }
        self._snapshot = None
        self._state_entries.pop("CHAT_HISTORY", None)

    def reset_session(self) -> None:
        """Invalidate the cached CHAT_HISTORY replay after a session reset (caller-locked)."""
        self._snapshot = None
        self._state_entries.pop("CHAT_HISTORY", None)

    def build_replay_payload(self) -> dict[str, Any] | None:
        """Build a normalized CHAT_HISTORY replay payload from the attached session context."""
        config_session = self._session_provider()
        context = getattr(config_session, "context", None) if config_session is not None else None
        if context is None:
            return None
        replay_source = getattr(context, "transcript", None) or getattr(context, "messages", None) or []
        raw_scrollback = getattr(getattr(getattr(config_session, "config", None), "ui", None), "scrollback_limit", 200)
        try:
            scrollback_limit = max(20, min(int(raw_scrollback or 200), 500))
        except (TypeError, ValueError):
            scrollback_limit = 200

        pending_tool_calls: dict[str, dict[str, str]] = {}
        normalized_messages: list[dict[str, Any]] = []
        for message_index, message in enumerate(replay_source):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "")
            raw_text = _extract_message_text(message.get("content"))
            cleaned_text = raw_text
            if role == "system":
                if message_index == 0 or not cleaned_text.strip():
                    continue
                normalized_messages.append({"role": "system", "content": cleaned_text})
            elif role == "user":
                cleaned_text = _USER_TIMESTAMP_PREFIX_RE.sub("", raw_text)
                if cleaned_text.strip():
                    normalized_messages.append({"role": "user", "content": cleaned_text})
            elif role == "assistant":
                reasoning_text = str(message.get("reasoning_content") or "")
                tool_calls_payload: list[dict[str, str]] = []
                for tool_call in message.get("tool_calls") or []:
                    if not isinstance(tool_call, dict):
                        continue
                    call_id = str(tool_call.get("id") or "")
                    function_dict = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
                    tool_name = str(function_dict.get("name") or "tool")
                    tool_arguments = str(function_dict.get("arguments") or "")
                    if call_id:
                        pending_tool_calls[call_id] = {"name": tool_name, "arguments": tool_arguments}
                    tool_calls_payload.append({"id": call_id, "name": tool_name, "arguments": tool_arguments[:4000]})
                if reasoning_text or cleaned_text or tool_calls_payload:
                    normalized_messages.append(
                        {
                            "role": "assistant",
                            "reasoning": reasoning_text,
                            "content": cleaned_text,
                            "tool_calls": tool_calls_payload,
                        }
                    )
            elif role == "tool":
                call_id = str(message.get("tool_call_id") or "")
                matched_call = pending_tool_calls.pop(call_id, None) if call_id else None
                tool_name = matched_call["name"] if matched_call is not None else str(message.get("name") or "tool")
                tool_arguments = matched_call["arguments"] if matched_call is not None else ""
                normalized_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "tool_name": tool_name,
                        "arguments": tool_arguments[:4000],
                        "is_error": _is_tool_error_content(raw_text),
                    }
                )

        windowed_messages = normalized_messages[-scrollback_limit:]
        return {
            "session_id": self._session_id_provider(),
            "messages": windowed_messages,
            "total_messages": len(normalized_messages),
            "cwd": str(Path.cwd()),
        }
