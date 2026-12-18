"""Session file scanning: summaries, mtime-keyed caching, invalidation."""

from __future__ import annotations

import json
import lzma
import time
from pathlib import Path

import pytest

from dendrophis.session import persister as persister_module
from dendrophis.session.persister import scan_session_files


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

    assert [s["session_id"] for s in sessions] == ["good"]
