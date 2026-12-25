"""Tests for session retention — automatic deletion of old session files.

Covers:
- prune_old_sessions() deletes session files older than the configured age
- retention disabled (0 / negative) is a no-op
- SessionPersister.save() triggers the prune using sessions.session_retention_days
- SessionsConfig default and YAML round-trip via from_dict
"""

from __future__ import annotations

import json
import lzma
import os
import time
import typing
from pathlib import Path

import pytest

from dendrophis.config.schema import DendrophisConfig, SessionsConfig
from dendrophis.session import persister as persister_module
from dendrophis.session.chat import SessionStats
from dendrophis.session.persister import SessionPersister, prune_old_sessions

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_session,
]


def _make_session_file(sessions_dir: Path, session_id: str, age_seconds: float) -> Path:
    """Write a minimal valid session file and backdate its mtime."""
    filepath = sessions_dir / f"session-{session_id}.json.xz"
    payload = {
        "session_id": session_id,
        "timestamp": "2026-12-01T00:00:00",
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
    }
    with lzma.open(filepath, "wb", preset=0) as file_handle:
        file_handle.write(json.dumps(payload).encode())
    old_timestamp = time.time() - age_seconds
    os.utime(filepath, (old_timestamp, old_timestamp))
    return filepath


class TestPruneOldSessions:
    def test_deletes_files_older_than_retention(self, tmp_path: Path) -> None:
        old_file = _make_session_file(tmp_path, "old", age_seconds=10 * 24 * 3600)
        fresh_file = _make_session_file(tmp_path, "fresh", age_seconds=60)

        prune_old_sessions(tmp_path, retention_days=7)

        assert not old_file.exists()
        assert fresh_file.exists()

    def test_disabled_retention_is_noop(self, tmp_path: Path) -> None:
        ancient_file = _make_session_file(tmp_path, "ancient", age_seconds=999 * 24 * 3600)

        prune_old_sessions(tmp_path, retention_days=0)

        assert ancient_file.exists()

    def test_negative_retention_is_noop(self, tmp_path: Path) -> None:
        ancient_file = _make_session_file(tmp_path, "ancient", age_seconds=999 * 24 * 3600)

        prune_old_sessions(tmp_path, retention_days=-1)

        assert ancient_file.exists()

    def test_missing_directory_is_noop(self, tmp_path: Path) -> None:
        prune_old_sessions(tmp_path / "nope", retention_days=7)  # must not raise

    def test_unrelated_files_untouched(self, tmp_path: Path) -> None:
        old_file = _make_session_file(tmp_path, "old", age_seconds=10 * 24 * 3600)
        other_old_file = tmp_path / "notes.txt"
        other_old_file.write_text("keep me")
        old_timestamp = time.time() - 10 * 24 * 3600
        os.utime(other_old_file, (old_timestamp, old_timestamp))

        prune_old_sessions(tmp_path, retention_days=7)

        assert not old_file.exists()
        assert other_old_file.exists()


class TestSaveTriggersPrune:
    def _make_persister(self, tmp_path: Path, retention_days: int) -> SessionPersister:
        config = DendrophisConfig()
        config.sessions.session_retention_days = retention_days

        class _Context:
            messages: typing.ClassVar[list] = [{"role": "user", "content": "hello"}]
            transcript: typing.ClassVar[list] = [{"role": "user", "content": "hello"}]

            def clear_read_hashes(self) -> None:
                pass

            def recalculate_tokens(self) -> None:
                pass

        return SessionPersister(
            context=_Context(),  # type: ignore[arg-type]
            stats=SessionStats(),
            config=config,
        )

    def test_save_prunes_old_sessions(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        old_file = _make_session_file(tmp_path, "old", age_seconds=10 * 24 * 3600)
        monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)

        persister = self._make_persister(tmp_path, retention_days=7)
        saved_path = persister.save(session_id="newsess1234")

        assert saved_path is not None
        assert saved_path.exists()
        assert not old_file.exists()

    def test_save_does_not_prune_when_nothing_to_save(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An empty session saves nothing and must not prune (operator decision)."""
        old_file = _make_session_file(tmp_path, "old", age_seconds=10 * 24 * 3600)
        monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)

        config = DendrophisConfig()
        config.sessions.session_retention_days = 7

        class _EmptyContext:
            messages: typing.ClassVar[list] = []
            transcript: typing.ClassVar[list] = []

        persister = SessionPersister(context=_EmptyContext(), stats=SessionStats(), config=config)  # type: ignore[arg-type]
        assert persister.save(session_id="empty12345") is None
        assert old_file.exists()

    def test_save_prunes_after_saving(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Prune must run only after the current session file is on disk."""
        old_file = _make_session_file(tmp_path, "old", age_seconds=10 * 24 * 3600)
        monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)

        call_order: list[tuple[str, bool]] = []
        real_prune = persister_module.prune_old_sessions

        def _spy_prune(sessions_directory: Path, retention_days: int) -> int:
            # The new session file must already exist when prune runs.
            saved_files = [path for path in tmp_path.glob("session-newses*") if path.exists()]
            call_order.append(("prune", bool(saved_files)))
            return real_prune(sessions_directory, retention_days)

        monkeypatch.setattr(persister_module, "prune_old_sessions", _spy_prune)

        persister = self._make_persister(tmp_path, retention_days=7)
        saved_path = persister.save(session_id="newsess1234")

        assert saved_path is not None
        assert call_order == [("prune", True)]
        assert not old_file.exists()

    def test_save_survives_prune_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A pruning error must not turn a successful save into None."""
        monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)

        def _exploding_prune(sessions_directory: Path, retention_days: int) -> int:
            raise OSError("disk on fire")

        monkeypatch.setattr(persister_module, "prune_old_sessions", _exploding_prune)

        persister = self._make_persister(tmp_path, retention_days=7)
        saved_path = persister.save(session_id="newsess1234")

        assert saved_path is not None
        assert saved_path.exists()

    def test_save_respects_disabled_retention(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        old_file = _make_session_file(tmp_path, "old", age_seconds=10 * 24 * 3600)
        monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)

        persister = self._make_persister(tmp_path, retention_days=0)
        persister.save(session_id="newsess1234")

        assert old_file.exists()


class TestSessionsConfig:
    def test_default_retention_is_disabled(self) -> None:
        assert SessionsConfig().session_retention_days == 0
        assert DendrophisConfig().sessions.session_retention_days == 0

    def test_from_dict_round_trip(self) -> None:
        config = DendrophisConfig.from_dict({"sessions": {"session_retention_days": 30}})
        assert config.sessions.session_retention_days == 30
