"""OSC 7501 Program Status Protocol emitter.

Encodes program status as ``ESC ] 7501 ; state=<state>[:message=<text>] ESC \\``
so supporting terminals (kitty, Contour, ghostty, otty, ...) can show what the
program is doing: working, blocked on the user, done, or failed.

Only used by headless mode behind ``--osc``. Emission is skipped entirely when
stdout is not a TTY so pipes and logs stay clean.
"""

from __future__ import annotations

import enum
import sys
import threading
from typing import TextIO

_OSC_PREFIX = "\x1b]7501;"
_ST = "\x1b\\"


class ProgramStatusState(enum.Enum):
    """The five program status states defined by OSC 7501."""

    IDLE = "idle"
    WORKING = "working"
    BLOCKED = "blocked"
    DONE = "done"
    ERROR = "error"


def _sanitize_value(text: str) -> str:
    """Make a value safe for the colon-separated key=value payload."""
    return text.replace(":", " ").replace("\n", " ").replace("\r", " ").strip()


def encode_program_status(state: ProgramStatusState, message: str = "") -> str:
    """Build the full OSC 7501 sequence for a state (and optional message)."""
    payload = f"state={state.value}"
    sanitized_message = _sanitize_value(message)
    if sanitized_message:
        payload += f":message={sanitized_message}"
    return f"{_OSC_PREFIX}{payload}{_ST}"


class ProgramStatusEmitter:
    """Thread-safe OSC 7501 emitter that suppresses duplicate states.

    Handlers run on bus worker threads and the asyncio loop, so writes are
    serialized on a lock. Re-emitting the same state/message is a no-op.
    """

    def __init__(self, stream: TextIO | None = None) -> None:
        self._stream = stream if stream is not None else sys.stdout
        self._lock = threading.Lock()
        self._last_payload: str | None = None

    @property
    def enabled(self) -> bool:
        """True when the controlling stream is a TTY that can show the status."""
        return bool(getattr(self._stream, "isatty", lambda: False)())

    def set_state(self, state: ProgramStatusState, message: str = "") -> None:
        """Emit the status unless it is unchanged or the stream is not a TTY."""
        if not self.enabled:
            return
        sanitized_message = _sanitize_value(message)
        payload = f"state={state.value}" + (f":message={sanitized_message}" if sanitized_message else "")
        with self._lock:
            if payload == self._last_payload:
                return
            self._last_payload = payload
            try:
                self._stream.write(f"{_OSC_PREFIX}{payload}{_ST}")
                self._stream.flush()
            except (OSError, ValueError):
                # Closed or broken stream: stop trying rather than spam errors.
                self._last_payload = None
