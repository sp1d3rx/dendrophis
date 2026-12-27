"""Lock-free filesystem tracker for the web bridge.

Owns the tracked-files map and per-file detail records, the activity recorder
(prunes vanished paths, evicts the oldest entry at the cap, bumps touch
counts, truncates diffs), and the file-domain helpers the tool handlers use
to pull target paths and diffs out of tool arguments/results. Moved verbatim
from ``EventBridge``.

Lock discipline mirrors the original exactly: ``record_activity`` acquires the
injected shared ``_state_lock`` around its mutation window and returns the
detail copy for the caller to broadcast; the snapshot/untrack/clear helpers
are called by the bridge while it already holds the lock. No new per-object
lock is created.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_MAX_TRACKED_FILES = 500

FILE_TOOL_ACTIONS: dict[str, str] = {
    "read": "accessed",
    "read_file": "accessed",
    "view_file": "accessed",
    "list_dir": "accessed",
    "edit": "modified",
    "edit_function": "modified",
    "replace_function": "modified",
    "patch": "modified",
    "replace_file_content": "modified",
    "multi_replace_file_content": "modified",
    "append": "modified",
    "write": "created",
    "write_file": "created",
    "write_to_file": "created",
}


def extract_file_path_from_args(raw_arguments: str, fallback_description: str = "") -> str | None:
    """Extract a target file path from JSON tool arguments or fallback string."""
    if raw_arguments:
        stripped_arguments = raw_arguments.strip()
        if stripped_arguments.startswith("{"):
            try:
                parsed_args = json.loads(stripped_arguments)
                if isinstance(parsed_args, dict):
                    for key_name in ("file_path", "path", "target_file", "directory", "dir_path"):
                        candidate = parsed_args.get(key_name)
                        if isinstance(candidate, str) and candidate.strip():
                            return candidate.strip()
            except Exception:
                pass
        elif "\n" not in stripped_arguments and len(stripped_arguments) < 260:
            return stripped_arguments
    if fallback_description and "\n" not in fallback_description and len(fallback_description) < 260:
        return fallback_description.strip()
    return None


def extract_diff_from_content(raw_content: str) -> str:
    """Extract unified diff string from a JSON tool result if present."""
    if not raw_content:
        return ""
    try:
        parsed_result = json.loads(raw_content)
        if isinstance(parsed_result, dict):
            diff_value = parsed_result.get("diff")
            if isinstance(diff_value, str):
                return diff_value
    except Exception:
        pass
    return ""


class FilesystemTracker:
    """Tracked file paths and their incremental detail records."""

    def __init__(self, state_lock: threading.RLock) -> None:
        self._state_lock = state_lock
        self.tracked_files: dict[str, str] = {}
        self.file_details: dict[str, dict[str, Any]] = {}

    def record_activity(
        self,
        file_path: str,
        action: str,
        diff_text: str = "",
        tool_name: str = "",
    ) -> dict[str, Any] | None:
        """Record file activity and return the detail copy for broadcasting.

        Returns None when ``file_path`` is empty (nothing recorded, nothing to
        broadcast). Prunes tracked paths whose files vanished from disk (rm'd
        temp files and the like) so the tracker never shows ghosts, and evicts
        the oldest entry when the cap is reached.
        """
        if not file_path:
            return None
        with self._state_lock:
            for stale_path in [tracked_path for tracked_path in self.tracked_files if not Path(tracked_path).exists()]:
                self.tracked_files.pop(stale_path, None)
                self.file_details.pop(stale_path, None)
            if file_path not in self.tracked_files and len(self.tracked_files) >= _MAX_TRACKED_FILES:
                oldest_file = next(iter(self.tracked_files))
                self.tracked_files.pop(oldest_file, None)
                self.file_details.pop(oldest_file, None)
            self.tracked_files[file_path] = action
            existing_detail = self.file_details.get(file_path, {})
            touch_count = int(existing_detail.get("touch_count", 0)) + 1
            updated_diff = diff_text or existing_detail.get("diff", "")
            detail_record = {
                "path": file_path,
                "action": action,
                "touch_count": touch_count,
                "tool_name": tool_name or existing_detail.get("tool_name", ""),
                "diff": updated_diff[:8000] if updated_diff else "",
                "updated_at": datetime.now(UTC).isoformat(),
            }
            self.file_details[file_path] = detail_record
            return dict(detail_record)

    def untrack(self, file_path: str) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        """Drop one path and return (files, details) snapshots (caller holds the lock)."""
        self.tracked_files.pop(file_path, None)
        self.file_details.pop(file_path, None)
        return dict(self.tracked_files), dict(self.file_details)

    def clear(self) -> None:
        """Drop every tracked path and detail (caller holds the lock)."""
        self.tracked_files.clear()
        self.file_details.clear()

    def snapshot(self) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
        """Return (files, details) copies for FILESYSTEM_CHANGE snapshots."""
        return dict(self.tracked_files), dict(self.file_details)
