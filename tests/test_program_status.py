"""Tests for the OSC 7501 program status emitter and headless listener."""

from __future__ import annotations

import base64
import time

from dendrophis.events import (
    DoneEvent,
    ErrorEvent,
    EventBus,
    MultipleChoiceRequestEvent,
    StreamingStartedEvent,
    ToolExecutionStartedEvent,
)
from dendrophis.headless import HeadlessStatusListener
from dendrophis.ui.program_status import (
    ProgramStatusEmitter,
    ProgramStatusKind,
    ProgramStatusState,
    encode_program_status,
)


def _msg(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


class _FakeTTY:
    """Minimal stdout stand-in that reports itself as a TTY."""

    def __init__(self) -> None:
        self.written: list[str] = []

    def isatty(self) -> bool:
        return True

    def write(self, text: str) -> int:
        self.written.append(text)
        return len(text)

    def flush(self) -> None:
        pass


class _FakePipe:
    """Non-TTY stream: the emitter must stay silent."""

    def isatty(self) -> bool:
        return False

    def write(self, text: str) -> int:
        raise AssertionError("must not write to a non-TTY stream")

    def flush(self) -> None:
        pass


def test_encode_basic() -> None:
    assert (
        encode_program_status(ProgramStatusState.WORKING, "thinking")
        == f"\x1b]7501;state=working:app=dendrophis:msg={_msg('thinking')}\x1b\\"
    )


def test_encode_without_message() -> None:
    assert encode_program_status(ProgramStatusState.DONE) == "\x1b]7501;state=done:app=dendrophis\x1b\\"


def test_encode_blocked_with_kind_and_progress() -> None:
    encoded = encode_program_status(
        ProgramStatusState.BLOCKED, "approve bash", kind=ProgramStatusKind.PERMISSION, progress=40
    )
    assert (
        encoded
        == f"\x1b]7501;state=blocked:kind=permission:progress=40:app=dendrophis:msg={_msg('approve bash')}\x1b\\"
    )


def test_encode_kind_dropped_when_not_blocked() -> None:
    encoded = encode_program_status(ProgramStatusState.WORKING, kind=ProgramStatusKind.PERMISSION)
    assert "kind=" not in encoded


def test_encode_truncates_long_message() -> None:
    encoded = encode_program_status(ProgramStatusState.WORKING, "x" * 5000)
    decoded = base64.b64decode(encoded.split("msg=")[1].removesuffix("\x1b\\")).decode("utf-8")
    assert len(decoded.encode("utf-8")) == 2048


def test_emitter_writes_and_dedupes() -> None:
    stream = _FakeTTY()
    emitter = ProgramStatusEmitter(stream)
    emitter.set_state(ProgramStatusState.WORKING, "thinking")
    emitter.set_state(ProgramStatusState.WORKING, "thinking")
    emitter.set_state(ProgramStatusState.DONE)
    assert stream.written == [
        f"\x1b]7501;state=working:app=dendrophis:msg={_msg('thinking')}\x1b\\",
        "\x1b]7501;state=done:app=dendrophis\x1b\\",
    ]


def test_emitter_silent_on_non_tty() -> None:
    emitter = ProgramStatusEmitter(_FakePipe())
    emitter.set_state(ProgramStatusState.WORKING)  # must not raise


def _publish_and_wait(
    event_bus: EventBus, event: object, emitter: ProgramStatusEmitter, expected_payload: str, timeout: float = 2.0
) -> None:
    event_bus.publish(event)
    deadline = time.monotonic() + timeout
    while emitter._last_payload != expected_payload and time.monotonic() < deadline:
        time.sleep(0.01)
    assert emitter._last_payload == expected_payload


def test_listener_maps_lifecycle_events() -> None:
    event_bus = EventBus(max_workers=2)
    stream = _FakeTTY()
    emitter = ProgramStatusEmitter(stream)
    listener = HeadlessStatusListener(event_bus, emitter)
    try:
        _publish_and_wait(
            event_bus,
            StreamingStartedEvent(user_message="hi"),
            emitter,
            f"\x1b]7501;state=working:app=dendrophis:msg={_msg('thinking')}\x1b\\",
        )
        _publish_and_wait(
            event_bus,
            ToolExecutionStartedEvent(tool_name="bash"),
            emitter,
            f"\x1b]7501;state=working:app=dendrophis:msg={_msg('bash')}\x1b\\",
        )
        _publish_and_wait(
            event_bus,
            MultipleChoiceRequestEvent(request_id="r1", question="Pick one?", options=["a"]),
            emitter,
            f"\x1b]7501;state=blocked:kind=question:app=dendrophis:msg={_msg('Pick one?')}\x1b\\",
        )
        _publish_and_wait(
            event_bus, DoneEvent(finish_reason="stop"), emitter, "\x1b]7501;state=done:app=dendrophis\x1b\\"
        )
        _publish_and_wait(
            event_bus,
            ErrorEvent(message="boom"),
            emitter,
            f"\x1b]7501;state=error:app=dendrophis:msg={_msg('boom')}\x1b\\",
        )
    finally:
        listener.close()
        event_bus.shutdown(wait=False)


def test_listener_close_stops_updates() -> None:
    event_bus = EventBus(max_workers=2)
    stream = _FakeTTY()
    emitter = ProgramStatusEmitter(stream)
    listener = HeadlessStatusListener(event_bus, emitter)
    _publish_and_wait(
        event_bus,
        StreamingStartedEvent(user_message="hi"),
        emitter,
        f"\x1b]7501;state=working:app=dendrophis:msg={_msg('thinking')}\x1b\\",
    )
    listener.close()
    write_count = len(stream.written)
    _publish_and_wait(
        event_bus,
        DoneEvent(finish_reason="stop"),
        emitter,
        f"\x1b]7501;state=working:app=dendrophis:msg={_msg('thinking')}\x1b\\",
    )
    assert len(stream.written) == write_count
    event_bus.shutdown(wait=False)
