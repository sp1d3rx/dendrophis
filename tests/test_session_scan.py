"""Session file scanning: summaries, mtime-keyed caching, invalidation."""

from __future__ import annotations

import json
import lzma
import time
from pathlib import Path

import pytest

from dendrophis.session import persister as persister_module
from dendrophis.session.persister import scan_session_files

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_session,
]


@pytest.fixture(autouse=True)
def _clear_scan_cache():
    persister_module._SCAN_CACHE.clear()
    yield
    persister_module._SCAN_CACHE.clear()


def _write_session(directory: Path, name: str, preview: str, *, compress: bool = True) -> Path:
    payload = {
        "session_id": name,
        "model": "m",
        "messages": [{"role": "user", "content": preview}],
        "transcript": [{"role": "user", "content": preview}, {"role": "assistant", "content": "answer"}],
        "stats": {},
    }
    data = json.dumps(payload).encode()
    if compress:
        path = directory / f"session-{name}.json.xz"
        with lzma.open(path, "wb") as handle:
            handle.write(data)
    else:
        path = directory / f"session-{name}.json"
        path.write_bytes(data)
    return path


def test_scan_summarizes_sessions(tmp_path: Path) -> None:
    _write_session(tmp_path, "aaa", "first prompt")
    _write_session(tmp_path, "bbb", "second prompt", compress=False)

    sessions = scan_session_files(tmp_path)

    assert len(sessions) == 2
    by_id = {s["session_id"]: s for s in sessions}
    assert by_id["aaa"]["preview"] == "first prompt"
    # Transcript preferred for counts: 2 non-system messages, not 1.
    assert by_id["aaa"]["message_count"] == 2
    assert by_id["bbb"]["preview"] == "second prompt"


def test_scan_caches_by_mtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_session(tmp_path, "aaa", "prompt")
    _write_session(tmp_path, "bbb", "prompt")

    scan_session_files(tmp_path)

    open_calls: list[int] = []
    real_open = lzma.open

    def counting_open(*args, **kwargs):
        open_calls.append(1)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(lzma, "open", counting_open)

    sessions = scan_session_files(tmp_path)

    assert len(sessions) == 2
    assert open_calls == []  # both files served from cache


def test_scan_cache_invalidates_on_file_change(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write_session(tmp_path, "aaa", "old prompt")
    first = scan_session_files(tmp_path)
    assert first[0]["preview"] == "old prompt"

    # Rewrite with different content; mtime+size key must miss the cache.
    time.sleep(0.01)
    _write_session(tmp_path, "aaa", "new prompt with different length")

    open_calls: list[int] = []
    real_open = lzma.open

    def counting_open(*args, **kwargs):
        open_calls.append(1)
        return real_open(*args, **kwargs)

    monkeypatch.setattr(lzma, "open", counting_open)

    second = scan_session_files(tmp_path)

    assert second[0]["preview"] == "new prompt with different length"
    assert len(open_calls) == 1  # re-read because the cache key changed
    assert path.exists()


def test_scan_skips_unreadable_files(tmp_path: Path) -> None:
    _write_session(tmp_path, "good", "prompt")
    (tmp_path / "session-bad.json.xz").write_bytes(b"not lzma data")

    sessions = scan_session_files(tmp_path)

    assert [session["session_id"] for session in sessions] == ["good"]


def test_scan_ignores_temp_files(tmp_path: Path) -> None:
    _write_session(tmp_path, "good", "prompt")
    (tmp_path / "session-temp.json.xz.tmp").write_text("partial", encoding="utf-8")

    sessions = scan_session_files(tmp_path)

    assert [session["session_id"] for session in sessions] == ["good"]


def test_resave_plain_json_session_keeps_json_format(tmp_path: Path) -> None:
    """Re-saving a loaded uncompressed .json session must keep valid JSON, not LZMA bytes."""
    from dendrophis.config.schema import DendrophisConfig
    from dendrophis.context.manager import ContextManager
    from dendrophis.session.chat_stats import SessionStats
    from dendrophis.session.persister import SessionPersister

    plain_path = _write_session(tmp_path, "plain01", "initial prompt", compress=False)
    config = DendrophisConfig()
    context = ContextManager(config)
    stats = SessionStats()
    persister = SessionPersister(context=context, stats=stats, config=config)
    persister.DEFAULT_SESSIONS_DIR = tmp_path

    summary, loaded_id, loaded_file = persister.load(str(plain_path))
    assert summary is not None
    assert loaded_file == plain_path

    context.append_user("follow up prompt")
    resaved_path = persister.save(loaded_id, session_file=loaded_file)
    assert resaved_path == plain_path

    # Must still be readable as plain UTF-8 JSON and reload cleanly.
    raw_payload = json.loads(plain_path.read_text(encoding="utf-8"))
    assert raw_payload["session_id"] == "plain01"
    reloaded_summary, _reloaded_id, _reloaded_file = persister.load(str(plain_path))
    assert reloaded_summary is not None
    assert reloaded_summary["message_count"] >= 2


def test_atomic_save_preserves_existing_file_on_write_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failure during save must not truncate or corrupt an existing session file."""
    from dendrophis.config.schema import DendrophisConfig
    from dendrophis.context.manager import ContextManager
    from dendrophis.session.chat_stats import SessionStats
    from dendrophis.session.persister import SessionPersister

    existing_path = _write_session(tmp_path, "keepme", "precious prompt", compress=True)
    original_bytes = existing_path.read_bytes()

    config = DendrophisConfig()
    context = ContextManager(config)
    context.append_user("new message")
    persister = SessionPersister(context=context, stats=SessionStats(), config=config)
    persister.DEFAULT_SESSIONS_DIR = tmp_path

    def _failing_lzma_open(*_args, **_kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(lzma, "open", _failing_lzma_open)

    result = persister.save("keepme", session_file=existing_path)
    assert result is None
    assert existing_path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp")) == []
