"""Zero-message sessions must not be saved or listed in the resume picker."""

from __future__ import annotations

import json
import lzma
import typing
from pathlib import Path

import pytest

from dendrophis.config.schema import DendrophisConfig
from dendrophis.session.chat import SessionStats
from dendrophis.session.persister import SessionPersister, scan_session_files

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_session,
]


class _SystemOnlyContext:
    messages: typing.ClassVar[list] = [{"role": "system", "content": "You are Dendrophis."}]
    transcript: typing.ClassVar[list] = [{"role": "system", "content": "You are Dendrophis."}]


class _UserContext:
    messages: typing.ClassVar[list] = [{"role": "user", "content": "hello"}]
    transcript: typing.ClassVar[list] = [{"role": "user", "content": "hello"}]


def _make_persister(context: object) -> SessionPersister:
    return SessionPersister(context=context, stats=SessionStats(), config=DendrophisConfig())  # type: ignore[arg-type]


def test_system_only_session_is_not_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)
    persister = _make_persister(_SystemOnlyContext())
    assert persister.save(session_id="empty12345") is None
    assert list(tmp_path.glob("session-*.json*")) == []


def test_session_with_messages_still_saves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)
    persister = _make_persister(_UserContext())
    saved_path = persister.save(session_id="full12345")
    assert saved_path is not None
    assert saved_path.exists()


def test_scan_skips_zero_message_session_files(tmp_path: Path) -> None:
    empty_payload = {
        "session_id": "empty12345",
        "timestamp": "2026-12-31T00:00:00",
        "model": "test-model",
        "messages": [{"role": "system", "content": "You are Dendrophis."}],
    }
    full_payload = {
        "session_id": "full12345",
        "timestamp": "2026-12-31T00:00:01",
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    for filename, payload in (
        ("session-empty12345.json.xz", empty_payload),
        ("session-full12345.json.xz", full_payload),
    ):
        with lzma.open(tmp_path / filename, "wb", preset=0) as file_handle:
            file_handle.write(json.dumps(payload).encode())

    summaries = scan_session_files(tmp_path)
    assert [summary["session_id"] for summary in summaries] == ["full12345"]
