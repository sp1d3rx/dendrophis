"""SessionPersister — save and load session state.

Responsibilities:
- Save session (messages, stats, model) to compressed JSON
- Load session from compressed JSON
- Handle session file paths
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import lzma
import os
import time
import uuid
from collections.abc import Callable
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dendrophis.context.tokenizer import count_messages_tokens
from dendrophis.llm.models import supports_prompt_cache_key_by_id
from dendrophis.utils import ensure_secure_dir, ensure_secure_file

if TYPE_CHECKING:
    from dendrophis.config.schema import DendrophisConfig
    from dendrophis.context.manager import ContextManager
    from dendrophis.session.session import SessionStats

logger = logging.getLogger(__name__)


def prune_old_sessions(sessions_directory: Path, retention_days: int) -> int:
    """Delete session files older than ``retention_days``. Returns count removed.

    A retention of 0 or less disables pruning. Uses the file's mtime as the
    age (session files are written once and never edited in place).
    """
    if retention_days <= 0 or not sessions_directory.exists():
        return 0

    cutoff_timestamp = time.time() - retention_days * 86400
    removed_count = 0
    for session_file in sessions_directory.glob("session-*.json*"):
        try:
            if session_file.stat().st_mtime < cutoff_timestamp:
                session_file.unlink()
                removed_count += 1
        except OSError as stat_error:
            logger.debug("Skipping session file during retention prune %s: %s", session_file, stat_error)
    if removed_count:
        logger.info("Session retention pruned %d file(s) older than %d days", removed_count, retention_days)
    return removed_count


def _summarize_session_payload(session_payload: dict[str, Any], session_file: Path) -> dict[str, Any]:
    """Build the picker summary dict from a parsed session payload."""
    session_id = session_payload.get("session_id", "unknown")
    fork_name = session_payload.get("fork_name")
    timestamp = session_payload.get("timestamp", "")
    model_name = session_payload.get("model", "unknown")
    # Prefer the full-fidelity transcript for preview/counts; fall back
    # to the LLM working set for sessions saved before it existed.
    messages = session_payload.get("transcript") or session_payload.get("messages", [])

    first_user_prompt = ""
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content", "")
            if isinstance(content, list):
                content = " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            first_user_prompt = str(content).strip().replace("\n", " ")
            break

    message_count = sum(1 for message in messages if message.get("role") != "system")
    return {
        "path": str(session_file),
        "session_id": session_id,
        "fork_name": fork_name,
        "timestamp": timestamp,
        "model": model_name,
        "message_count": message_count,
        "preview": first_user_prompt,
    }


# Per-file scan summaries keyed by (path, mtime_ns, size). Repeated picker
# opens previously re-decompressed every session file (measured 600ms for 50
# large files); mtime+size keying invalidates naturally on re-save/replace.
_SCAN_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_SCAN_CACHE_LIMIT = 256
_INDEX_FILENAME = ".session_index.json"


def _load_disk_session_index(target_dir: Path) -> dict[str, dict[str, Any]]:
    """Load the lightweight per-directory session summary index if present."""
    index_path = target_dir / _INDEX_FILENAME
    try:
        if index_path.is_file():
            raw_index = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(raw_index, dict):
                return raw_index
    except (OSError, json.JSONDecodeError, TypeError):
        pass
    return {}


def _save_disk_session_index(target_dir: Path, index_data: dict[str, dict[str, Any]]) -> None:
    """Atomically persist the lightweight session summary index."""
    index_path = target_dir / _INDEX_FILENAME
    tmp_path = target_dir / f"{_INDEX_FILENAME}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(json.dumps(index_data, ensure_ascii=False), encoding="utf-8")
        ensure_secure_file(tmp_path)
        tmp_path.replace(index_path)
    except OSError as index_error:
        logger.debug("Could not write session index %s: %s", index_path, index_error)
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)


def _scan_session_file(
    session_file: Path,
    *,
    file_stat: os.stat_result | None = None,
    disk_index: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, bool]:
    """Read and summarize one session file using memory + disk mtime/size index."""
    try:
        stat = file_stat if file_stat is not None else session_file.stat()
    except OSError as err:
        logger.debug("Skipping unreadable session file %s: %s", session_file, err)
        return None, False

    cache_key = (str(session_file), stat.st_mtime_ns, stat.st_size)
    cached = _SCAN_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached), False

    if disk_index is not None:
        index_entry = disk_index.get(session_file.name)
        if (
            isinstance(index_entry, dict)
            and index_entry.get("mtime_ns") == stat.st_mtime_ns
            and index_entry.get("size") == stat.st_size
            and isinstance(index_entry.get("summary"), dict)
        ):
            indexed_summary = dict(index_entry["summary"])
            indexed_summary["path"] = str(session_file)
            if len(_SCAN_CACHE) >= _SCAN_CACHE_LIMIT:
                _SCAN_CACHE.pop(next(iter(_SCAN_CACHE)))
            _SCAN_CACHE[cache_key] = indexed_summary
            return dict(indexed_summary), False

    try:
        if session_file.suffix == ".xz":
            with lzma.open(session_file, "rb") as file_handle:
                session_payload = json.loads(file_handle.read().decode("utf-8"))
        else:
            session_payload = json.loads(session_file.read_text(encoding="utf-8"))
        summary = _summarize_session_payload(session_payload, session_file)
    except (OSError, lzma.LZMAError, UnicodeDecodeError, json.JSONDecodeError, TypeError, AttributeError) as err:
        logger.debug("Skipping unreadable session file %s: %s", session_file, err)
        return None, False

    if len(_SCAN_CACHE) >= _SCAN_CACHE_LIMIT:
        _SCAN_CACHE.pop(next(iter(_SCAN_CACHE)))
    _SCAN_CACHE[cache_key] = summary
    if disk_index is not None:
        disk_index[session_file.name] = {
            "mtime_ns": stat.st_mtime_ns,
            "size": stat.st_size,
            "summary": summary,
        }
    return dict(summary), True


def scan_session_files(sessions_directory: Path | None = None, limit: int = 50) -> list[dict[str, Any]]:
    """Read and summarize up to ``limit`` recent saved session files."""
    target_dir = sessions_directory or (Path.home() / ".config" / "dendrophis" / "sessions")
    if not target_dir.exists():
        return []

    candidates_with_stat: list[tuple[float, Path, os.stat_result]] = []
    try:
        with os.scandir(target_dir) as dir_entries:
            for dir_entry in dir_entries:
                name = dir_entry.name
                if not name.startswith("session-") or not name.endswith((".json", ".json.xz")):
                    continue
                try:
                    entry_stat = dir_entry.stat()
                except OSError:
                    continue
                candidates_with_stat.append((entry_stat.st_mtime, Path(dir_entry.path), entry_stat))
    except OSError:
        return []

    candidates_with_stat.sort(key=lambda item: item[0], reverse=True)
    disk_index = _load_disk_session_index(target_dir)
    index_dirty = False
    loaded_sessions: list[dict[str, Any]] = []
    for _mtime, session_file, entry_stat in candidates_with_stat[:limit]:
        summary, was_parsed = _scan_session_file(session_file, file_stat=entry_stat, disk_index=disk_index)
        if was_parsed:
            index_dirty = True
        # Hide zero-message sessions (system-prompt-only saves) from the picker.
        if summary is not None and summary.get("message_count", 0) > 0:
            loaded_sessions.append(summary)

    if index_dirty:
        _save_disk_session_index(target_dir, disk_index)
    return loaded_sessions


def _sanitize_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop orphaned tool messages from a message list.

    A tool message is orphaned when the nearest preceding non-tool message is
    not an assistant message with tool_calls — e.g. after compaction cut through
    a tool-call sequence, or a session was saved in a broken state.
    """
    sanitized_messages: list[dict[str, Any]] = []
    last_non_tool_message: dict[str, Any] | None = None
    for message in messages:
        role = message.get("role")
        if role == "tool":
            if not (
                last_non_tool_message is not None
                and last_non_tool_message.get("role") == "assistant"
                and last_non_tool_message.get("tool_calls")
            ):
                continue
        else:
            last_non_tool_message = message
        sanitized_messages.append(message)
    return sanitized_messages


class SessionPersister:
    """Handles saving and loading session state to/from disk.

    Sessions are saved as compressed JSON files in:
    ~/.config/dendrophis/sessions/session-{id}.{timestamp}.json.xz
    """

    DEFAULT_SESSIONS_DIR = Path.home() / ".config" / "dendrophis" / "sessions"

    def __init__(
        self,
        context: ContextManager,
        stats: SessionStats,
        config: DendrophisConfig,
        debug_logger: Callable[[str], None] | None = None,
    ) -> None:
        self._context = context
        self._stats = stats
        self._config = config
        self._debug_logger = debug_logger

    def _log(self, message: str) -> None:
        """Log a debug message if logger is configured."""
        if self._debug_logger:
            self._debug_logger(message)

    def _prepare_save_request(
        self,
        session_id: str,
        session_file: Path | None,
        fork_name: str | None,
        parent_session_id: str | None,
    ) -> tuple[Path, dict[str, Any], int] | None:
        # Skip empty sessions: nothing saved yet, or only system-prompt
        # messages. Both would show up as 0-message rows in the resume picker.
        if not any(message.get("role") != "system" for message in self._context.messages):
            return None

        sessions_dir = self.DEFAULT_SESSIONS_DIR
        ensure_secure_dir(sessions_dir)

        if session_file:
            filepath = session_file
        else:
            short_id = session_id[:8] if session_id else "unknown"
            timestamp = datetime.now().strftime("%Y-%m-%d.%H%M%S")
            filepath = sessions_dir / f"session-{short_id}.{timestamp}.json.xz"

        # Shallow-copy message lists so background serialization sees a stable snapshot.
        working_messages = list(self._context.messages)
        transcript_messages = list(self._context.transcript)
        session_data: dict[str, Any] = {
            "session_id": session_id,
            "timestamp": datetime.now().isoformat(),
            "model": self._config.llm.model,
            "messages": working_messages,
            "stats": {
                "prompt_tokens": self._stats.prompt_tokens,
                "completion_tokens": self._stats.completion_tokens,
                "cached_tokens": self._stats.cached_tokens,
                "total_cost_usd": self._stats.total_cost_usd,
            },
        }
        if transcript_messages != working_messages:
            session_data["transcript"] = transcript_messages

        if fork_name is not None:
            session_data["fork_name"] = fork_name
        if parent_session_id is not None:
            session_data["parent_session_id"] = parent_session_id
        if self._config.llm.prompt_cache_key is not None:
            session_data["prompt_cache_key"] = self._config.llm.prompt_cache_key

        retention_days = getattr(self._config.sessions, "session_retention_days", 0)
        return filepath, session_data, retention_days

    def _write_session_bundle(
        self,
        filepath: Path,
        session_data: dict[str, Any],
        retention_days: int,
        sessions_dir: Path,
    ) -> Path | None:
        tmp_path = filepath.parent / f".{filepath.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            data = json.dumps(session_data, ensure_ascii=False).encode("utf-8")
            if filepath.suffix == ".xz":
                with lzma.open(tmp_path, "wb", preset=0) as file_handle:
                    file_handle.write(data)
            else:
                tmp_path.write_bytes(data)
            ensure_secure_file(tmp_path)
            tmp_path.replace(filepath)
        except Exception as save_error:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            self._log(f"save_session failed for {filepath}: {save_error!s}")
            return None

        # Update lightweight metadata index so future cold scans skip LZMA decompression.
        try:
            saved_stat = filepath.stat()
            summary = _summarize_session_payload(session_data, filepath)
            disk_index = _load_disk_session_index(filepath.parent)
            disk_index[filepath.name] = {
                "mtime_ns": saved_stat.st_mtime_ns,
                "size": saved_stat.st_size,
                "summary": summary,
            }
            _save_disk_session_index(filepath.parent, disk_index)
        except OSError as index_error:
            self._log(f"Failed to update session index: {index_error}")

        try:
            prune_old_sessions(sessions_dir, retention_days)
        except Exception as prune_error:
            self._log(f"prune_old_sessions failed: {prune_error!s}")

        return filepath

    def save(
        self,
        session_id: str,
        session_file: Path | None = None,
        fork_name: str | None = None,
        parent_session_id: str | None = None,
    ) -> Path | None:
        """Save the current session to a JSON file.

        Args:
            session_id: The session identifier.
            session_file: Optional path to save to (for resaving existing session).
            fork_name: Optional custom fork name.
            parent_session_id: Optional ID of parent session if this is a fork.

        Returns:
            The path to the saved file, or None if there are no messages to save.
        """
        prepared = self._prepare_save_request(session_id, session_file, fork_name, parent_session_id)
        if prepared is None:
            return None
        filepath, session_data, retention_days = prepared
        return self._write_session_bundle(filepath, session_data, retention_days, self.DEFAULT_SESSIONS_DIR)

    async def save_async(
        self,
        session_id: str,
        session_file: Path | None = None,
        fork_name: str | None = None,
        parent_session_id: str | None = None,
    ) -> Path | None:
        """Save the current session with JSON/LZMA/disk I/O offloaded off the event loop."""
        prepared = self._prepare_save_request(session_id, session_file, fork_name, parent_session_id)
        if prepared is None:
            return None
        filepath, session_data, retention_days = prepared
        return await asyncio.to_thread(
            self._write_session_bundle,
            filepath,
            session_data,
            retention_days,
            self.DEFAULT_SESSIONS_DIR,
        )

    def find_saved_session_file(self, session_id: str) -> Path | None:
        """Return the most recent saved file for a session ID, or None.

        Matches the ``session-{short_id}`` file naming, preferring the
        newest file by modification time when multiple saves exist.
        """
        if not session_id:
            return None
        candidate_files = sorted(
            self.DEFAULT_SESSIONS_DIR.glob(f"session-{session_id[:8]}*.json*"),
            key=lambda candidate: candidate.stat().st_mtime,
            reverse=True,
        )
        return candidate_files[0] if candidate_files else None

    def _read_session_bundle(
        self,
        filepath: Path,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], int] | None:
        try:
            if filepath.suffix == ".xz":
                with lzma.open(filepath, "rb") as file_handle:
                    session_payload = json.loads(file_handle.read().decode())
            else:
                with open(filepath, encoding="utf-8") as file_handle:
                    session_payload = json.load(file_handle)

            loaded_messages = _sanitize_tool_messages(session_payload.get("messages", []))
            loaded_transcript = session_payload.get("transcript")
            if loaded_transcript is None:
                loaded_transcript = deepcopy(loaded_messages)
            sanitized_transcript = _sanitize_tool_messages(loaded_transcript)
            token_count = count_messages_tokens(loaded_messages)
            return session_payload, loaded_messages, sanitized_transcript, token_count
        except Exception as load_error:
            self._log(f"load_session failed for {filepath}: {load_error!s}")
            return None

    def _apply_session_bundle(
        self,
        filepath: Path,
        bundle: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], int],
        *,
        as_fork: bool,
    ) -> tuple[dict[str, Any], str, Path | None]:
        session_payload, loaded_messages, sanitized_transcript, token_count = bundle
        original_session_id = session_payload.get("session_id", "")
        if as_fork:
            session_id = uuid.uuid4().hex
            session_file = None
            parent_session_id = original_session_id
            fork_name = session_payload.get("fork_name")
        else:
            session_id = original_session_id
            session_file = filepath
            parent_session_id = session_payload.get("parent_session_id")
            fork_name = session_payload.get("fork_name")

        self._context.messages = loaded_messages
        self._context.transcript = sanitized_transcript
        self._context.clear_read_hashes()
        self._context.token_count = token_count

        # Restore stats (reset first so transient fields like visual_tokens_saved/TPS do not bleed across sessions)
        self._stats.reset()
        stats_data = session_payload.get("stats", {})
        self._stats.prompt_tokens = stats_data.get("prompt_tokens", 0)
        self._stats.completion_tokens = stats_data.get("completion_tokens", 0)
        self._stats.cached_tokens = stats_data.get("cached_tokens", 0)
        self._stats.total_cost_usd = stats_data.get("total_cost_usd", 0.0)

        saved_model = session_payload.get("model")
        if saved_model:
            self._config.llm.model = saved_model

        if as_fork:
            if supports_prompt_cache_key_by_id(self._config.llm.model):
                self._config.llm.prompt_cache_key = f"dendrophis-{session_id[:16]}"
        else:
            saved_prompt_cache_key = session_payload.get("prompt_cache_key")
            if saved_prompt_cache_key:
                self._config.llm.prompt_cache_key = saved_prompt_cache_key

        session_summary = {
            "message_count": sum(1 for message in self._context.transcript if message.get("role") != "system"),
            "model": saved_model,
            "fork_name": fork_name,
            "parent_session_id": parent_session_id,
            "is_fork": as_fork,
        }
        return session_summary, session_id, session_file

    def load(
        self,
        path: str,
        as_fork: bool = False,
    ) -> tuple[dict[str, Any] | None, str, Path | None]:
        """Load a session from a JSON file.

        Args:
            path: Path to the session JSON file.
            as_fork: If True, assign a new session ID and do not link to original file.

        Returns:
            Tuple of (info_dict, session_id, session_file) where info_dict contains
            message_count, model, and fork metadata, or None if loading failed.
        """
        filepath = Path(path).expanduser()
        if not filepath.exists():
            self._log(f"load_session: file not found: {filepath}")
            return None, "", None

        bundle = self._read_session_bundle(filepath)
        if bundle is None:
            return None, "", None
        return self._apply_session_bundle(filepath, bundle, as_fork=as_fork)

    async def load_async(
        self,
        path: str,
        as_fork: bool = False,
    ) -> tuple[dict[str, Any] | None, str, Path | None]:
        """Load a session with LZMA/JSON decoding and token counting offloaded off the event loop."""
        filepath = Path(path).expanduser()
        if not filepath.exists():
            self._log(f"load_session: file not found: {filepath}")
            return None, "", None

        bundle = await asyncio.to_thread(self._read_session_bundle, filepath)
        if bundle is None:
            return None, "", None
        return self._apply_session_bundle(filepath, bundle, as_fork=as_fork)
