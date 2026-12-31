"""Shared buffer for browser console errors reported by the web UI.

The web frontend hooks ``window.onerror`` and ``unhandledrejection`` and ships
each error to the bridge as a ``client_error`` inbound message. The bridge
records entries here; the ``get_console_errors`` tool reads them back so the
agent can inspect browser-side failures (connection refused, script errors,
failed fetches) without the user copying console output by hand.
"""

from __future__ import annotations

import threading
from collections import deque
from datetime import UTC, datetime
from typing import Any

MAX_CLIENT_ERRORS = 100

_lock = threading.Lock()
_errors: deque[dict[str, Any]] = deque(maxlen=MAX_CLIENT_ERRORS)


def record_client_error(
    message: str,
    *,
    source: str = "",
    line: int = 0,
    column: int = 0,
    stack: str = "",
    kind: str = "error",
) -> dict[str, Any]:
    """Append one browser-reported error to the bounded buffer and return it."""
    entry = {
        "kind": kind,
        "message": message,
        "source": source,
        "line": line,
        "column": column,
        "stack": stack,
        "timestamp": datetime.now(UTC).isoformat(),
    }
    with _lock:
        _errors.append(entry)
    return entry


def recent_client_errors(limit: int = 50) -> list[dict[str, Any]]:
    """Return the most recent buffered errors, oldest first."""
    bounded_limit = max(1, min(limit, MAX_CLIENT_ERRORS))
    with _lock:
        return list(_errors)[-bounded_limit:]


def clear_client_errors() -> None:
    """Drop all buffered errors (used by tests and session resets)."""
    with _lock:
        _errors.clear()
