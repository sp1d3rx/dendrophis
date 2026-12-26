"""Ring-2 regression tests for FileBlock and FileBlockTracker explicit state transitions."""

from __future__ import annotations

import pytest

from dendrophis.caching.file_tracker import FileBlockState, FileBlockTracker

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_caching,
]


def test_evicted_and_invalidated_blocks_are_never_cacheable() -> None:
    """Evicted (message_index == -1) and invalidated blocks must never be cached or returned."""
    tracker = FileBlockTracker(_stable_threshold=2)
    tracker.track_file("evicted.py", "print(1)", turn=1, message_index=0)
    tracker.track_file("invalidated.py", "print(2)", turn=1, message_index=4)

    tracker.shift_message_indexes(removed_count=2, inserted_count=0)
    assert tracker.get_file_message_index("evicted.py") == -1
    assert tracker._files["evicted.py"].state == FileBlockState.EVICTED

    tracker.invalidate_file("invalidated.py", current_turn=2)
    assert tracker.get_file_message_index("invalidated.py") == -1
    assert tracker._files["invalidated.py"].state == FileBlockState.INVALIDATED

    tracker.mark_cacheable("evicted.py")
    tracker.mark_cacheable("invalidated.py")
    assert tracker.list_cached_files() == []
    assert tracker.get_cacheable_files(current_turn=10) == []


def test_reread_at_new_message_index_clears_cached_until_remarked() -> None:
    """Re-reading an unchanged file at a different message_index resets CACHED -> TRACKED."""
    tracker = FileBlockTracker(_stable_threshold=1)
    tracker.track_file("stable.py", "alpha = 1\n", turn=1, message_index=2)
    tracker.mark_cacheable("stable.py")
    assert tracker._files["stable.py"].state == FileBlockState.CACHED

    tracker.track_file("stable.py", "alpha = 1\n", turn=2, message_index=6)
    updated_block = tracker._files["stable.py"]
    assert updated_block.message_index == 6
    assert updated_block.cached is False
    assert updated_block.state == FileBlockState.TRACKED
