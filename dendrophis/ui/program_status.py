"""OSC 7501 Program Status Protocol emitter.

Encodes program status as colon-separated key=value pairs after ``ESC ] 7501;``:
``state`` (required), ``kind`` (permission/question/auth, with blocked),
``progress`` (0-100, working/blocked), ``app``, ``id`` (record path), and
``title``/``msg`` (base64-encoded UTF-8, capped at 192/2048 decoded bytes;
whole sequence capped at 4096 bytes). Terminated by ``ESC \\``.

Only used by headless mode behind ``--osc``. Emission is skipped entirely when
stdout is not a TTY so pipes and logs stay clean.
"""

from __future__ import annotations

import base64
import enum
import sys
import threading
from typing import TextIO

_OSC_PREFIX = "\x1b]7501;"
_ST = "\x1b\\"
_MAX_SEQUENCE_BYTES = 4096
_MAX_TITLE_BYTES = 192
_MAX_MSG_BYTES = 2048


class ProgramStatusState(enum.Enum):
    """The program status states defined by OSC 7501."""

    IDLE = "idle"
    WORKING = "working"
    BLOCKED = "blocked"
    DONE = "done"
    ERROR = "error"
    CLEAR = "clear"


class ProgramStatusKind(enum.Enum):
    """Why the program is blocked."""

    PERMISSION = "permission"
    QUESTION = "question"
    AUTH = "auth"


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Cut text so its UTF-8 encoding fits max_bytes without splitting runes."""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def _encode_value(text: str) -> str:
    """Base64-encode a title/msg value without line wrapping."""
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def encode_program_status(
    state: ProgramStatusState,
    message: str = "",
    *,
    kind: ProgramStatusKind | None = None,
    progress: int | None = None,
    app: str = "dendrophis",
    record_id: str | None = None,
    title: str = "",
) -> str:
    """Build the full OSC 7501 sequence from the spec's core fields."""
    parts = [f"state={state.value}"]
    if kind is not None and state is ProgramStatusState.BLOCKED:
        parts.append(f"kind={kind.value}")
    if progress is not None and state in (ProgramStatusState.WORKING, ProgramStatusState.BLOCKED):
        parts.append(f"progress={max(0, min(100, progress))}")
    if app:
        parts.append(f"app={app}")
    if record_id:
        parts.append(f"id={record_id}")
    if title:
        parts.append(f"title={_encode_value(_truncate_utf8(title, _MAX_TITLE_BYTES))}")
    if message:
        parts.append(f"msg={_encode_value(_truncate_utf8(message, _MAX_MSG_BYTES))}")
    sequence = f"{_OSC_PREFIX}{':'.join(parts)}{_ST}"
    if len(sequence.encode("utf-8")) > _MAX_SEQUENCE_BYTES:
        parts = [parts[0], parts[2]] if len(parts) > 2 else parts[:1]
        sequence = f"{_OSC_PREFIX}{':'.join(parts)}{_ST}"
    return sequence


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

    def set_state(
        self,
        state: ProgramStatusState,
        message: str = "",
        *,
        kind: ProgramStatusKind | None = None,
        progress: int | None = None,
    ) -> None:
        """Emit the status unless it is unchanged or the stream is not a TTY."""
        if not self.enabled:
            return
        payload = encode_program_status(state, message, kind=kind, progress=progress)
        with self._lock:
            if payload == self._last_payload:
                return
            self._last_payload = payload
            try:
                self._stream.write(payload)
                self._stream.flush()
            except (OSError, ValueError):
                # Closed or broken stream: stop trying rather than spam errors.
                self._last_payload = None
