"""File block tracking for caching stability and invalidation."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Any

from dendrophis.utils import _hash_content


class FileBlockState(enum.Enum):
    """Explicit lifecycle state for a tracked FileBlock."""

    TRACKED = "tracked"
    CACHED = "cached"
    INVALIDATED = "invalidated"
    EVICTED = "evicted"


@dataclass
class FileBlock:
    """Metadata for a cached file block."""

    path: str
    content_hash: str
    turn_added: int
    turns_stable: int = 0
    cached: bool = False
    message_index: int = -1
    state: FileBlockState = FileBlockState.TRACKED

    def is_stable_for(self, current_turn: int, threshold: int = 3) -> bool:
        """Check if file has been stable long enough to cache."""
        turns_since_added = current_turn - self.turn_added
        return turns_since_added >= threshold

    def validate_hash(self, current_content: str) -> bool:
        """Check if current file content matches cached hash."""
        current_hash = _hash_content(current_content)
        return current_hash == self.content_hash


@dataclass
class FileBlockTracker:
    """Tracks file reads, hashing, and cache state."""

    _files: dict[str, FileBlock] = field(default_factory=dict)  # path -> FileBlock
    _stable_threshold: int = 3  # Mark cacheable after N turns
    _last_seen_turn: int = 0

    def track_file(self, path: str, content: str, turn: int, message_index: int) -> None:
        """Register a file read at current turn."""
        if turn > self._last_seen_turn:
            self._last_seen_turn = turn
        content_hash = _hash_content(content)

        if path in self._files:
            existing_block = self._files[path]
            if existing_block.content_hash == content_hash:
                if existing_block.state in (FileBlockState.INVALIDATED, FileBlockState.EVICTED):
                    existing_block.turn_added = turn
                    existing_block.turns_stable = 0
                    existing_block.cached = False
                    existing_block.state = FileBlockState.TRACKED
                elif existing_block.message_index != message_index:
                    # Moving the block to a new message invalidates the prior breakpoint.
                    existing_block.cached = False
                    existing_block.state = FileBlockState.TRACKED
                else:
                    existing_block.turns_stable += 1
                existing_block.message_index = message_index
            else:
                existing_block.content_hash = content_hash
                existing_block.turn_added = turn
                existing_block.turns_stable = 0
                existing_block.cached = False
                existing_block.state = FileBlockState.TRACKED
                existing_block.message_index = message_index
        else:
            self._files[path] = FileBlock(
                path=path,
                content_hash=content_hash,
                turn_added=turn,
                message_index=message_index,
                state=FileBlockState.TRACKED,
            )

    def mark_cacheable(self, path: str) -> None:
        """Mark a tracked, non-evicted, non-invalidated file block as cacheable."""
        file_block = self._files.get(path)
        if file_block is None:
            return
        if file_block.message_index < 0 or file_block.state in (
            FileBlockState.INVALIDATED,
            FileBlockState.EVICTED,
        ):
            return
        file_block.cached = True
        file_block.state = FileBlockState.CACHED

    def get_cacheable_files(self, current_turn: int) -> list[str]:
        """Return list of tracked, non-evicted files ready to cache (stable for N+ turns)."""
        if current_turn > self._last_seen_turn:
            self._last_seen_turn = current_turn
        cacheable = []
        for path, block in self._files.items():
            if (
                not block.cached
                and block.message_index >= 0
                and block.state == FileBlockState.TRACKED
                and block.is_stable_for(current_turn, self._stable_threshold)
            ):
                cacheable.append(path)
        return cacheable

    def invalidate_file(self, path: str, current_turn: int | None = None) -> None:
        """Invalidate cache for a file (content changed or user signal)."""
        if path in self._files:
            reset_turn = current_turn if current_turn is not None else self._last_seen_turn
            file_block = self._files[path]
            file_block.cached = False
            file_block.turns_stable = 0
            file_block.message_index = -1
            file_block.state = FileBlockState.INVALIDATED
            file_block.turn_added = max(file_block.turn_added, reset_turn)

    def invalidate_all(self, current_turn: int | None = None) -> None:
        """Invalidate all file caches (user says 'project changed')."""
        reset_turn = current_turn if current_turn is not None else self._last_seen_turn
        for block in self._files.values():
            block.cached = False
            block.turns_stable = 0
            block.message_index = -1
            block.state = FileBlockState.INVALIDATED
            block.turn_added = max(block.turn_added, reset_turn)

    def check_file_changed(self, path: str, current_content: str) -> bool:
        """Check if a file's content has changed since last read."""
        if path not in self._files:
            return False
        return not self._files[path].validate_hash(current_content)

    def get_file_message_index(self, path: str) -> int:
        """Get the message index for a cached file block."""
        if path in self._files:
            return self._files[path].message_index
        return -1

    def all_file_blocks(self) -> list[FileBlock]:
        """All tracked file blocks (mutation-safe for index rebasing)."""
        return list(self._files.values())

    def shift_message_indexes(self, removed_count: int, inserted_count: int) -> None:
        """Rebase stored message indexes after the message list changed in place.

        Every tracked index moves by (inserted_count - removed_count): messages
        inserted before a position push it down, messages removed pull it up.
        Positions >= 0 only; untracked (-1) entries stay as-is.
        """
        index_shift = inserted_count - removed_count
        for file_block in self._files.values():
            if file_block.message_index >= 0:
                rebased_index = file_block.message_index + index_shift
                if rebased_index < 0:
                    file_block.message_index = -1
                    file_block.cached = False
                    file_block.state = FileBlockState.EVICTED
                else:
                    file_block.message_index = rebased_index

    def list_cached_files(self) -> list[str]:
        """Return list of currently cached files."""
        return [path for path, block in self._files.items() if block.cached]

    def get_stats(self) -> dict[str, Any]:
        """Return caching statistics."""
        total = len(self._files)
        cached = len([block for block in self._files.values() if block.cached])
        return {
            "total_files_tracked": total,
            "files_cached": cached,
            "files_pending": total - cached,
            "cache_threshold": self._stable_threshold,
        }
