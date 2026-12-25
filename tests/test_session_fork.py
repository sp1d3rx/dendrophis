"""Tests for session forking functionality."""

from __future__ import annotations

import json
import lzma
from pathlib import Path

import pytest

from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.manager import ContextManager
from dendrophis.session.persister import SessionPersister
from dendrophis.session.session import SessionStats

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_memory,
    pytest.mark.subsystem_session,
]


@pytest.fixture
def mock_config() -> DendrophisConfig:
    config = DendrophisConfig()
    config.llm.model = "test-model"
    return config


@pytest.fixture
def mock_context(mock_config: DendrophisConfig) -> ContextManager:
    context_manager = ContextManager(mock_config)
    context_manager.append_user("Hello from user")
    context_manager.append_assistant("Hello from assistant")
    return context_manager


def test_session_persister_fork_save_and_load(
    tmp_path: Path,
    mock_config: DendrophisConfig,
    mock_context: ContextManager,
) -> None:
    session_stats = SessionStats()
    persister = SessionPersister(context=mock_context, stats=session_stats, config=mock_config)
    persister.DEFAULT_SESSIONS_DIR = tmp_path

    original_session_id = "original-session-12345"
    saved_file_path = persister.save(
        session_id=original_session_id,
        fork_name="primed-base",
    )
    assert saved_file_path is not None
    assert saved_file_path.exists()

    # Inspect saved JSON content
    with lzma.open(saved_file_path, "rb") as file_handle:
        data = json.loads(file_handle.read().decode())
    assert data["session_id"] == original_session_id
    assert data["fork_name"] == "primed-base"
    assert len(data["messages"]) == 3

    # Load as fork
    new_context = ContextManager(mock_config)
    new_stats = SessionStats()
    fork_persister = SessionPersister(context=new_context, stats=new_stats, config=mock_config)
    info, loaded_session_id, loaded_session_file = fork_persister.load(
        str(saved_file_path),
        as_fork=True,
    )

    assert info is not None
    assert info["is_fork"] is True
    assert info["fork_name"] == "primed-base"
    assert info["parent_session_id"] == original_session_id
    assert loaded_session_id != original_session_id
    assert loaded_session_file is None
    assert len(new_context.messages) == 3


def test_session_fork_method(
    tmp_path: Path,
    mock_config: DendrophisConfig,
    mock_context: ContextManager,
) -> None:
    from unittest.mock import MagicMock

    from dendrophis.config.loader import ConfigLoader, ConfigLoadResult

    session_stats = SessionStats()
    persister = SessionPersister(context=mock_context, stats=session_stats, config=mock_config)
    persister.DEFAULT_SESSIONS_DIR = tmp_path

    mock_loader = MagicMock(spec=ConfigLoader)
    mock_loader.config = mock_config
    loader_result = ConfigLoadResult(loader=mock_loader, system_prompt_source="default")

    from dendrophis.session.session import Session

    session = Session(
        config_loader=loader_result,
        context=mock_context,
        stats=session_stats,
        persister=persister,
    )
    session._persister = persister

    initial_session_id = session.session_id

    # Fork session with a custom name
    new_session_id = session.fork(name="react-prime")

    assert new_session_id != initial_session_id
    assert session.session_id == new_session_id
    assert session.parent_session_id == initial_session_id
    assert session.fork_name == "react-prime"

    # Check saved files in tmp_path
    session_files = list(tmp_path.glob("session-*.json*"))
    assert len(session_files) >= 1


def _build_session(mock_config: DendrophisConfig, mock_context: ContextManager, tmp_path: Path):
    """Build a Session wired to a persister writing into tmp_path."""
    from unittest.mock import MagicMock

    from dendrophis.config.loader import ConfigLoader, ConfigLoadResult
    from dendrophis.session.session import Session

    session_stats = SessionStats()
    persister = SessionPersister(context=mock_context, stats=session_stats, config=mock_config)
    persister.DEFAULT_SESSIONS_DIR = tmp_path

    mock_loader = MagicMock(spec=ConfigLoader)
    mock_loader.config = mock_config
    loader_result = ConfigLoadResult(loader=mock_loader, system_prompt_source="default")

    session = Session(
        config_loader=loader_result,
        context=mock_context,
        stats=session_stats,
        persister=persister,
    )
    session._persister = persister
    return session


def test_go_to_origin_loads_parent_session(
    tmp_path: Path,
    mock_config: DendrophisConfig,
    mock_context: ContextManager,
) -> None:
    session = _build_session(mock_config, mock_context, tmp_path)
    base_session_id = session.session_id

    session.fork(name="experiment")
    fork_session_id = session.session_id
    assert fork_session_id != base_session_id

    # Diverge: add a fork-only message, then jump back to the origin
    session.context.append_user("fork-only message")
    loaded_summary = session.go_to_origin()

    assert loaded_summary is not None
    assert session.session_id == base_session_id
    assert session.parent_session_id is None
    restored_messages = [message["content"] for message in session.context.messages]
    assert not any("fork-only message" in content for content in restored_messages)
    assert any("Hello from user" in content for content in restored_messages)
    # The fork's divergent state was saved before switching
    fork_files = list(tmp_path.glob(f"session-{fork_session_id[:8]}*.json*"))
    assert fork_files, "fork branch was not saved before switching to origin"


def test_go_to_origin_without_parent_returns_none(
    tmp_path: Path,
    mock_config: DendrophisConfig,
    mock_context: ContextManager,
) -> None:
    session = _build_session(mock_config, mock_context, tmp_path)
    assert session.parent_session_id is None
    assert session.go_to_origin() is None


def test_go_to_origin_missing_parent_file_returns_none(
    tmp_path: Path,
    mock_config: DendrophisConfig,
    mock_context: ContextManager,
) -> None:
    session = _build_session(mock_config, mock_context, tmp_path)
    session.parent_session_id = "deadbeefdeadbeef"
    assert session.go_to_origin() is None


def test_fork_preserves_parent_fork_name(
    tmp_path: Path,
    mock_config: DendrophisConfig,
    mock_context: ContextManager,
) -> None:
    """Forking with a name must not overwrite the parent session's saved fork_name."""
    session = _build_session(mock_config, mock_context, tmp_path)
    base_session_id = session.session_id
    assert session.fork_name is None

    fork_session_id = session.fork(name="experiment-branch")
    assert fork_session_id != base_session_id
    assert session.fork_name == "experiment-branch"

    parent_file = session._persister.find_saved_session_file(base_session_id)
    assert parent_file is not None
    with lzma.open(parent_file, "rb") as file_handle:
        parent_payload = json.loads(file_handle.read().decode("utf-8"))
    assert parent_payload.get("fork_name") is None

    loaded_origin = session.go_to_origin()
    assert loaded_origin is not None
    assert session.fork_name is None


def test_reset_detaches_previous_session_file(
    tmp_path: Path,
    mock_config: DendrophisConfig,
    mock_context: ContextManager,
) -> None:
    """Session.reset() must start a fresh session ID and detach _session_file."""
    session = _build_session(mock_config, mock_context, tmp_path)
    original_id = session.session_id
    original_path = session.save_session(fork_name="saved-before-clear")
    assert original_path is not None

    session.reset()
    assert session.session_id != original_id
    assert session._session_file is None
    assert session.fork_name is None
    assert session.parent_session_id is None
    assert session._chat.session_id == session.session_id

    session.context.append_user("brand new conversation after clear")
    new_path = session.save_session()
    assert new_path is not None
    assert new_path != original_path

    # Original session file remains untouched with its original messages.
    with lzma.open(original_path, "rb") as file_handle:
        original_payload = json.loads(file_handle.read().decode("utf-8"))
    assert original_payload["session_id"] == original_id
    assert any("Hello from user" in str(msg.get("content", "")) for msg in original_payload["messages"])


def test_session_factory_uses_null_embedder_when_embeddings_unconfigured(tmp_path: Path) -> None:
    """Blank memory.base_url or memory.model must fall back to NullEmbedder instead of crashing."""
    from dendrophis.config.loader import ConfigLoader
    from dendrophis.memory.embedder import NullEmbedder
    from dendrophis.session.factory import SessionFactory

    config_file = tmp_path / "dendrophis.yaml"
    config_file.write_text(
        "llm:\n"
        "  model: test-model\n"
        "  api_key: test-key\n"
        "  base_url: http://127.0.0.1:9/v1\n"
        "memory:\n"
        "  base_url: ''\n"
        "  model: ''\n"
        "  dimension: 0\n"
        f"memory_db: {tmp_path / 'memory.db'}\n",
        encoding="utf-8",
    )
    load_result = ConfigLoader.load(str(config_file))
    created_session = SessionFactory.create_session(load_result.loader, no_interactive=True)
    assert created_session.memory_store is not None
    assert isinstance(created_session.memory_store.embedder, NullEmbedder)
    created_session.memory_store.close()
