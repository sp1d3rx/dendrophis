"""Lock-free approval registry for the web bridge.

Owns the ``request_id -> approval kind`` map for proposals awaiting a browser
answer, plus the kind-to-response-event mapping used when the browser replies.
Moved verbatim from ``EventBridge``: the proposal handlers record each
request's kind here; ``respond_to_approval`` maps that kind back onto the
concrete response event the session's tools are waiting for. An unknown or
already-resolved request_id yields an error string, never a silent drop.

Lock discipline mirrors the original exactly: the registry acquires the
injected shared ``_state_lock`` around the map lookup and the pop-and-publish
handoff, and nowhere else. No new per-object lock is created.
"""

from __future__ import annotations

import threading
from typing import Any

from dendrophis.events.types import (
    AppendApprovalEvent,
    EditApprovalEvent,
    MultipleChoiceResponseEvent,
    PythonExecApprovalEvent,
    ToolConfirmationResponseEvent,
    WriteApprovalEvent,
)


class ApprovalRegistry:
    """Pending approval kinds and the browser-answer response mapping."""

    def __init__(self, state_lock: threading.RLock) -> None:
        self._state_lock = state_lock
        # request_id -> approval kind (edit/write/append/python_exec/
        # tool_confirmation/multiple_choice) for proposals awaiting a browser
        # answer; consumed by respond_to_approval and cleared on resolution.
        self.pending_kinds: dict[str, str] = {}
        self.pending_meta: dict[str, dict[str, Any]] = {}

    def record(self, request_id: str, kind: str, *, tool_name: str = "", arguments: str = "") -> None:
        """Register a pending proposal's kind and metadata (caller holds the state lock)."""
        self.pending_kinds[request_id] = kind
        self.pending_meta[request_id] = {"kind": kind, "tool_name": tool_name, "arguments": arguments}

    def get_meta(self, request_id: str) -> dict[str, Any]:
        """Return recorded metadata for a pending request (empty dict if unknown)."""
        with self._state_lock:
            meta = self.pending_meta.get(request_id)
            if meta is not None:
                return dict(meta)
            kind = self.pending_kinds.get(request_id)
            return {"kind": kind, "tool_name": "", "arguments": ""} if kind else {}

    def pop(self, request_id: str) -> None:
        """Drop a resolved request (caller holds the state lock)."""
        self.pending_kinds.pop(request_id, None)
        self.pending_meta.pop(request_id, None)

    def clear(self) -> None:
        """Drop every pending approval (caller holds the state lock)."""
        self.pending_kinds.clear()
        self.pending_meta.clear()

    def respond_to_approval(self, payload: dict[str, Any], event_bus: Any) -> str | None:
        """Answer a pending approval from the browser with the matching response event.

        Returns an error string (sent to the originating client by the caller,
        or returned as a JSON error by the REST fallback) or None on success.
        """
        request_id = str(payload.get("request_id", ""))
        with self._state_lock:
            approval_kind = self.pending_kinds.get(request_id)
        if not request_id or approval_kind is None:
            return f"No pending approval for request {request_id!r}."
        if event_bus is None:
            return "Approval unavailable: no event bus attached."
        approved = bool(payload.get("approved", False))
        response_event: Any
        if approval_kind == "tool_confirmation":
            response_event = ToolConfirmationResponseEvent(request_id=request_id, approved=approved)
        elif approval_kind == "edit":
            response_event = EditApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "write":
            response_event = WriteApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "append":
            response_event = AppendApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "python_exec":
            response_event = PythonExecApprovalEvent(request_id=request_id, approved=approved)
        elif approval_kind == "multiple_choice":
            selected_option = payload.get("selected_option")
            response_event = MultipleChoiceResponseEvent(
                request_id=request_id,
                selected_option=str(selected_option) if selected_option is not None else None,
            )
        else:
            return f"Unknown approval kind: {approval_kind!r}"
        with self._state_lock:
            popped_kind = self.pending_kinds.pop(request_id, None)
            self.pending_meta.pop(request_id, None)
        if popped_kind is None:
            return f"No pending approval for request {request_id!r}."
        event_bus.publish(response_event)
        return None
