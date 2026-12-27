"""Shared context handed to every extracted bridge event handler.

EventBridge is the composition root: it builds one HandlerContext in __init__
and passes it to each handler function, so the handlers never reach back into
the bridge object itself. Field semantics match the EventBridge attributes the
original method bodies used: ``broadcast``, ``_state_lock``, ``_session_state``,
``_stats_snapshot``, ``_approvals``, ``_chat_history``, ``_filesystem``,
``_reset_stream_buffers``, ``_session_identity``, ``_stream_buffers``,
``_schedule_stream_flush``, and ``_flush_pending_stream_deltas``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dendrophis.web.approvals import ApprovalRegistry
from dendrophis.web.filesystem import FilesystemTracker
from dendrophis.web.history import ChatHistory
from dendrophis.web.session_state import SessionState
from dendrophis.web.stream_buffers import StreamBuffers


@dataclass(frozen=True)
class HandlerContext:
    """Services the extracted handlers need, injected by EventBridge."""

    broadcast: Callable[[str, dict[str, Any]], None]
    state_lock: threading.RLock
    session_state: SessionState
    stats_snapshot: Callable[[], dict[str, Any]]
    approvals: ApprovalRegistry
    chat_history: ChatHistory
    filesystem: FilesystemTracker
    reset_stream_buffers: Callable[[], None]
    session_identity: Callable[[], dict[str, str]]
    stream_buffers: StreamBuffers
    schedule_stream_flush: Callable[[], None]
    flush_pending_stream_deltas: Callable[..., None]
