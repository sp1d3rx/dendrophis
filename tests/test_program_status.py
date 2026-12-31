"""Tests for the OSC 7501 program status emitter and headless listener."""

from __future__ import annotations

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
    ProgramStatusState,
    encode_program_status,
)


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
        == "\x1b]7501;state=working:message=thinking\x1b\\"
    )


def test_encode_without_message() -> None:
    assert encode_program_status(ProgramStatusState.DONE) == "\x1b]7501;state=done\x1b\\"


def test_encode_sanitizes_message() -> None:
    encoded = encode_program_status(ProgramStatusState.BLOCKED, "edit a:b\nc")
    assert encoded == "\x1b]7501;state=blocked:message=edit a b c\x1b\\"


def test_emitter_writes_and_dedupes() -> None:
    stream = _FakeTTY()
    emitter = ProgramStatusEmitter(stream)
    emitter.set_state(ProgramStatusState.WORKING, "thinking")
    emitter.set_state(ProgramStatusState.WORKING, "thinking")
    emitter.set_state(ProgramStatusState.DONE)
    assert stream.written == [
        "\x1b]7501;state=working:message=thinking\x1b\\",
        "\x1b]7501;state=done\x1b\\",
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
            event_bus, StreamingStartedEvent(user_message="hi"), emitter, "state=working:message=thinking"
        )
        _publish_and_wait(event_bus, ToolExecutionStartedEvent(tool_name="bash"), emitter, "state=working:message=bash")
        _publish_and_wait(
            event_bus,
            MultipleChoiceRequestEvent(request_id="r1", question="Pick one?", options=["a"]),
            emitter,
            "state=blocked:message=Pick one?",
        )
        _publish_and_wait(event_bus, DoneEvent(finish_reason="stop"), emitter, "state=done")
        _publish_and_wait(event_bus, ErrorEvent(message="boom"), emitter, "state=error:message=boom")
    finally:
        listener.close()
        event_bus.shutdown(wait=False)


def test_listener_close_stops_updates() -> None:
    event_bus = EventBus(max_workers=2)
    stream = _FakeTTY()
    emitter = ProgramStatusEmitter(stream)
    listener = HeadlessStatusListener(event_bus, emitter)
    _publish_and_wait(event_bus, StreamingStartedEvent(user_message="hi"), emitter, "state=working:message=thinking")
    listener.close()
    write_count = len(stream.written)
    _publish_and_wait(event_bus, DoneEvent(finish_reason="stop"), emitter, "state=working:message=thinking")
    assert len(stream.written) == write_count
    event_bus.shutdown(wait=False)
