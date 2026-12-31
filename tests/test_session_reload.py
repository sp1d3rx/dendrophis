"""Tests for deterministic LLM client release on config reload.

Covers the leak fixed in Session.reload_config(): the previous LLMClient was
replaced without ever being closed, leaking its httpx.AsyncClient socket pool
on every hot config reload. The old client is now retired and deterministically
released in Session.aclose().
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

import pytest

import dendrophis.session.session as session_module
from dendrophis.config.loader import ConfigLoader
from dendrophis.session.session import Session

pytestmark = [
        pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_primer,
    pytest.mark.subsystem_session,
]
CONFIG_ENV_VARS = ("DENDROPHIS_API_KEY", "DENDROPHIS_BASE_URL", "DENDROPHIS_MODEL", "DENDROPHIS_CONFIG")


def _write_config(config_file: Path, model: str) -> None:
    config_file.write_text(f"llm:\n  model: {model}\n  api_key: test-key\n  base_url: http://127.0.0.1:9/v1\n")


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for env_var in CONFIG_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    path = tmp_path / "dendrophis.yaml"
    _write_config(path, "model-before")
    return path


def _make_session(config_file: Path, mcp_manager: object | None = None) -> Session:
    load_result = ConfigLoader.load(str(config_file))
    return Session(config_loader=load_result.loader, mcp_manager=mcp_manager)


@pytest.mark.tier1
async def test_reload_retires_previous_client_and_aclose_releases_it(config_file: Path) -> None:
    """Retired client stays usable until session close, then is released."""
    session = _make_session(config_file)
    original_client = session.llm

    _write_config(config_file, "model-after")
    session.reload_config()

    reloaded_client = session.llm
    assert reloaded_client is not original_client
    assert reloaded_client._config.model == "model-after"
    # Behavior preserved: the retired client is still open until aclose()
    # (the chat orchestrator and subagent handlers may still reference it).
    assert original_client._http.is_closed is False
    assert session._retired_llm_clients == [original_client]

    await session.aclose()

    assert original_client._http.is_closed is True
    assert reloaded_client._http.is_closed is True
    assert session._retired_llm_clients == []


@pytest.mark.tier2
async def test_multiple_reloads_release_every_retired_client(config_file: Path) -> None:
    """Every reload retires one client; aclose releases them all."""
    session = _make_session(config_file)
    retired_clients = []
    for model in ("model-1", "model-2", "model-3"):
        previous_client = session.llm
        _write_config(config_file, model)
        session.reload_config()
        retired_clients.append(previous_client)

    for client in retired_clients:
        assert client._http.is_closed is False

    await session.aclose()

    assert session._retired_llm_clients == []
    for client in retired_clients:
        assert client._http.is_closed is True
    assert session.llm._http.is_closed is True


@pytest.mark.tier2
async def test_reload_config_failure_keeps_current_client_active(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If constructing the replacement client fails, nothing is retired."""
    session = _make_session(config_file)
    original_client = session.llm

    def _raise(_llm_config):
        raise RuntimeError("simulated client construction failure")

    monkeypatch.setattr(session_module, "LLMClient", _raise)
    _write_config(config_file, "model-after")

    with pytest.raises(RuntimeError, match="simulated client construction failure"):
        session.reload_config()

    # No partial retirement: current client unchanged and still open.
    assert session.llm is original_client
    assert session._retired_llm_clients == []
    assert original_client._http.is_closed is False

    await session.aclose()
    assert original_client._http.is_closed is True


# ---------------------------------------------------------------------------
# MCP background sync task: exception observation + deterministic drain on close
# ---------------------------------------------------------------------------
class _FakeMCPManager:
    """Minimal MCP manager stand-in recording the sync/close lifecycle."""

    def __init__(self, sync_behavior: str = "ok") -> None:
        self.sync_behavior = sync_behavior
        self.events: list[str] = []
        self.aclose_called = False
        self._hold = asyncio.Event()

    async def sync_servers(self) -> None:
        self.events.append("sync_start")
        if self.sync_behavior == "fail":
            raise RuntimeError("simulated sync failure")
        if self.sync_behavior == "hang":
            try:
                await self._hold.wait()
            except asyncio.CancelledError:
                self.events.append("sync_cancelled")
                raise
        self.events.append("sync_done")

    async def aclose(self) -> None:
        self.aclose_called = True
        self.events.append("manager_aclose")


@pytest.mark.tier2
async def test_reload_sync_failure_is_logged_not_swallowed(config_file: Path, caplog) -> None:
    """A failing background MCP sync must be observed (logged), not lost."""
    manager = _FakeMCPManager(sync_behavior="fail")
    session = _make_session(config_file, mcp_manager=manager)
    original_client = session.llm

    with caplog.at_level(logging.WARNING):
        _write_config(config_file, "model-after")
        session.reload_config()
        task = session._mcp_sync_task
        assert task is not None
        await asyncio.wait([task])

    # Failure observed: the task raised and the done callback logged it.
    assert isinstance(task.exception(), RuntimeError)
    assert any("MCP config sync failed" in record.message for record in caplog.records)
    # Contract unchanged: reload still retired the previous client.
    assert session.llm is not original_client
    assert session._retired_llm_clients == [original_client]


@pytest.mark.tier2
async def test_aclose_drains_inflight_sync_before_manager_close(config_file: Path) -> None:
    """aclose must cancel+await an in-flight sync before closing the manager."""
    manager = _FakeMCPManager(sync_behavior="hang")
    session = _make_session(config_file, mcp_manager=manager)

    _write_config(config_file, "model-after")
    session.reload_config()
    task = session._mcp_sync_task
    assert task is not None
    await asyncio.sleep(0)  # let the sync task start, then block on the hold event
    assert "sync_start" in manager.events
    assert not task.done()  # in flight (hung)

    await session.aclose()

    # The in-flight sync was cancelled and fully unwound before manager close.
    assert task.cancelled()
    assert manager.aclose_called
    assert "sync_cancelled" in manager.events
    assert manager.events.index("sync_cancelled") < manager.events.index("manager_aclose")


@pytest.mark.tier2
async def test_reload_successful_sync_not_flagged(config_file: Path, caplog) -> None:
    """A healthy sync completes normally and is not logged as a failure."""
    manager = _FakeMCPManager(sync_behavior="ok")
    session = _make_session(config_file, mcp_manager=manager)
    original_client = session.llm

    with caplog.at_level(logging.WARNING):
        _write_config(config_file, "model-after")
        session.reload_config()
        task = session._mcp_sync_task
        assert task is not None
        await asyncio.wait([task])

    assert task.done()
    assert not task.cancelled()
    assert task.exception() is None
    assert "sync_done" in manager.events
    # No spurious failure log for a healthy sync.
    assert not any("MCP config sync failed" in record.message for record in caplog.records)
    # Contract unchanged: reload still retired the previous client.
    assert session.llm is not original_client
    assert session._retired_llm_clients == [original_client]


# ---------------------------------------------------------------------------
# Live config sync: external edits to the config YAML apply without restart
# ---------------------------------------------------------------------------


@pytest.mark.tier1
def test_check_config_changes_applies_external_yaml_edit(config_file: Path) -> None:
    """An mtime change on the config file applies the new config live."""
    session = _make_session(config_file)
    assert session.config.llm.model == "model-before"

    _write_config(config_file, "model-external")
    # Ensure the mtime differs even on coarse-grained filesystems.
    future_mtime = config_file.stat().st_mtime + 2
    os.utime(config_file, (future_mtime, future_mtime))

    session.check_config_changes()

    assert session.config.llm.model == "model-external"


@pytest.mark.tier2
def test_check_config_changes_noop_without_mtime_change(config_file: Path) -> None:
    """Without an mtime change, no reload happens (no client churn)."""
    session = _make_session(config_file)
    original_client = session.llm

    session.check_config_changes()

    assert session.llm is original_client
    assert session._retired_llm_clients == []


@pytest.mark.tier2
def test_check_config_changes_tolerates_unreadable_config(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient read failure (e.g. mid-write) must not raise or reload."""

    def _raise(*_args, **_kwargs):
        raise OSError("simulated read failure")

    monkeypatch.setattr(session_module.ConfigLoader, "reload", _raise)
    session = _make_session(config_file)
    original_client = session.llm

    session.check_config_changes()  # must not raise

    assert session.llm is original_client


@pytest.mark.tier2
async def test_config_watcher_starts_and_stops_with_session(config_file: Path) -> None:
    """Starting the watcher registers a callback; closing the session removes it."""
    session = _make_session(config_file)
    try:
        session.start_config_watcher()
        assert session._config_watcher_active is True
    finally:
        await session.aclose()
    assert session._config_watcher_active is False


@pytest.mark.tier2
async def test_switch_config_updates_event_handler_loader(tmp_path: Path, config_file: Path) -> None:
    """Switching config files must retarget SessionEventHandler._config_loader to the new file."""
    from dendrophis.events import EventBus, TemperatureChangeRequest
    from dendrophis.session.factory import SessionFactory

    second_config = tmp_path / "second.yaml"
    _write_config(second_config, "model-second")

    bus = EventBus()
    bus.set_event_loop(asyncio.get_running_loop())
    load_result = ConfigLoader.load(str(config_file))
    session = SessionFactory.create_session(load_result.loader, event_bus=bus, no_interactive=True)
    try:
        session.switch_config(second_config)
        assert session._event_handler is not None
        assert session._event_handler._config_loader is session.config_loader

        bus.publish(TemperatureChangeRequest(temperature=0.75))
        await asyncio.sleep(0.05)
        assert "0.75" in second_config.read_text(encoding="utf-8")
        assert "0.75" not in config_file.read_text(encoding="utf-8")
    finally:
        await session.aclose()
        if session.memory_store is not None:
            session.memory_store.close()
        bus.shutdown(wait=False)


@pytest.mark.tier2
async def test_aclose_unsubscribes_primer_auto_save(config_file: Path) -> None:
    """Session.aclose() must close PrimerManager so its EventBus subscription does not leak."""
    from dendrophis.events import EventBus, ToolExecutionFinishedEvent
    from dendrophis.session.primer import PrimerManager

    bus = EventBus()
    bus.set_event_loop(asyncio.get_running_loop())
    save_calls: list[list[str] | None] = []
    load_result = ConfigLoader.load(str(config_file))
    session = Session(config_loader=load_result.loader, event_bus=bus)
    primer_manager = PrimerManager(
        context=session.context,
        understanding_detector=session._understanding_detector,
        event_bus=bus,
        saver=lambda paths: save_calls.append(paths) or "proj",
    )
    session._primer_manager = primer_manager
    try:
        await session.aclose()
        assert primer_manager._auto_save_subscription is None
        bus.publish(
            ToolExecutionFinishedEvent(
                tool_name="write",
                success=True,
                tool_call_id="call_after_close",
                duration_seconds=0.01,
                mutates_files=True,
            )
        )
        await asyncio.sleep(0.05)
        assert save_calls == []
    finally:
        bus.shutdown(wait=False)


@pytest.mark.tier2
async def test_session_and_chat_share_compaction_lock_and_aclose_is_idempotent(config_file: Path) -> None:
    """Session and ChatOrchestrator share one compaction_lock, and aclose() blocks subsequent reloads."""
    from dendrophis.session.factory import SessionFactory

    load_result = ConfigLoader.load(str(config_file))
    factory_session = SessionFactory.create_session(load_result.loader, no_interactive=True)
    try:
        assert factory_session._chat is not None
        assert factory_session._compaction_lock is factory_session._chat.compaction_lock

        direct_session = _make_session(config_file)
        try:
            assert direct_session._chat is not None
            assert direct_session._compaction_lock is direct_session._chat.compaction_lock
        finally:
            await direct_session.aclose()
            await direct_session.aclose()  # idempotent
    finally:
        await factory_session.aclose()
        if factory_session.memory_store is not None:
            factory_session.memory_store.close()

    client_after_close = factory_session.llm
    _write_config(config_file, "model-after-close")
    factory_session.reload_config()
    assert factory_session.llm is client_after_close


@pytest.mark.tier2
async def test_check_config_changes_defers_while_streaming_and_syncs_transcript(config_file: Path) -> None:
    """External config edits wait until streaming ends, and system prompt reload syncs transcript[0]."""
    session = _make_session(config_file)
    try:
        session.context.messages = [{"role": "system", "content": "old prompt"}]
        session.context.transcript = [{"role": "system", "content": "old prompt"}]

        config_file.write_text(
            "system_prompt: new prompt\nllm:\n  model: model-stream-test\n  api_key: test-key\n"
            "  base_url: http://127.0.0.1:9/v1\n",
            encoding="utf-8",
        )
        future_mtime = config_file.stat().st_mtime + 2
        os.utime(config_file, (future_mtime, future_mtime))

        assert session._chat is not None
        session._chat._streaming = True
        assert session.check_config_changes() is False
        assert session.config.llm.model == "model-before"

        session._chat._streaming = False
        assert session.check_config_changes() is True
        assert session.config.llm.model == "model-stream-test"
        assert session.context.messages[0]["content"] == session.config.system_prompt
        assert session.context.transcript[0]["content"] == session.config.system_prompt
    finally:
        await session.aclose()


@pytest.mark.tier1
async def test_event_handler_rejects_reset_and_load_while_streaming_and_preserves_session_file(
    tmp_path: Path,
    config_file: Path,
) -> None:
    """Reset/load reject while streaming, and empty/failed save does not overwrite _session_file."""
    from dendrophis.events import ErrorEvent, EventBus, SessionLoadRequest, SessionResetRequest, SessionSaveRequest
    from dendrophis.session.events import SessionEventHandler
    from dendrophis.session.persister import SessionPersister

    bus = EventBus()
    bus.set_event_loop(asyncio.get_running_loop())
    errors_seen: list[ErrorEvent] = []
    bus.subscribe(ErrorEvent, lambda event: errors_seen.append(event))

    load_result = ConfigLoader.load(str(config_file))
    session = Session(config_loader=load_result.loader, event_bus=bus)
    persister = SessionPersister(context=session.context, stats=session.stats, config=session.config)
    persister.DEFAULT_SESSIONS_DIR = tmp_path
    session._persister = persister
    handler = SessionEventHandler(
        session=session,
        event_bus=bus,
        config_loader=load_result.loader,
        context=session.context,
        llm=session.llm,
        stats=session.stats,
        understanding_detector=session._understanding_detector,
        debug_logger=None,
        stream_lock=session._stream_lock,
        cancel_flag=session._cancel_flag,
        pending_confirmations=session._pending_confirmations,
        confirmation_results=session._confirmation_results,
    )
    session._event_handler = handler
    try:
        original_file = Path("/tmp/original-session.json.xz")
        session._session_file = original_file
        session.context.messages = []
        bus.publish(SessionSaveRequest(path="/tmp/unsaved-target.json.xz"))
        await asyncio.sleep(0.05)
        assert session._session_file == original_file

        assert session._chat is not None
        session._chat._streaming = True
        bus.publish(SessionResetRequest())
        bus.publish(SessionLoadRequest(path="/tmp/missing.json.xz"))
        await asyncio.sleep(0.05)
        assert any("Cannot reset session while streaming" in event.message for event in errors_seen)
        assert any("Cannot load session while streaming" in event.message for event in errors_seen)

        # fork() clears stale surfaced_memories and _verdict_cursor
        session._chat._streaming = False
        session._persister.DEFAULT_SESSIONS_DIR = tmp_path
        session._chat.surfaced_memories.append(("mem_1", "summary"))
        session._chat._verdict_cursor = 1
        session.fork(name="branch")
        assert session._chat.surfaced_memories == []
        assert session._chat._verdict_cursor == 0
    finally:
        await session.aclose()
        bus.shutdown(wait=False)
