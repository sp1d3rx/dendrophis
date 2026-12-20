"""Shared UI-agnostic helpers used by both Textual TUI and ANSI frontends."""

from __future__ import annotations

import os
import time
from collections import OrderedDict, deque
from collections.abc import Sequence
from pathlib import Path

from dendrophis.memory.project import is_excluded_from_primer

MAX_PREVIEW_CHARS = 20_000
_FILE_WALK_CACHE_TTL_S = 5.0
_FILE_WALK_CACHE_MAX = 8
_FILE_WALK_MAX_FILES = 10_000
_FILE_WALK_CACHE: OrderedDict[tuple[str, str, tuple[str, ...]], tuple[float, list[str]]] = OrderedDict()

_EXT_TO_LEXER: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".html": "html",
    ".css": "css",
    ".rs": "rust",
    ".go": "go",
    ".rb": "ruby",
    ".java": "java",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".sql": "sql",
    ".xml": "xml",
}

_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)


def lexer_for_path(file_path: str) -> str:
    """Return Pygments lexer name for ``file_path``."""
    extension = Path(file_path).suffix.lower()
    return _EXT_TO_LEXER.get(extension, "text")


def truncate_preview(text: str, limit: int = MAX_PREVIEW_CHARS) -> str:
    """Bound large code/diff previews so syntax highlighting never freezes the UI."""
    if len(text) <= limit:
        return text
    omitted_chars = len(text) - limit
    return f"{text[:limit]}\n\n... [{omitted_chars:,} characters truncated for preview] ..."


def _walk_workspace_files(walk_root: str, exclude_patterns: Sequence[str]) -> list[str]:
    """Return cached relative file paths under ``walk_root`` via bounded breadth-first scandir."""
    cwd_path = os.getcwd()
    patterns_key = tuple(exclude_patterns)
    cache_key = (cwd_path, walk_root, patterns_key)
    now_monotonic = time.monotonic()

    cached_entry = _FILE_WALK_CACHE.get(cache_key)
    if cached_entry is not None:
        cached_at, cached_files = cached_entry
        if now_monotonic - cached_at < _FILE_WALK_CACHE_TTL_S:
            _FILE_WALK_CACHE.move_to_end(cache_key)
            return cached_files

    collected_paths: list[str] = []
    initial_rel = "" if walk_root == "." else walk_root.removeprefix("./").removeprefix(".\\")
    pending_dirs: deque[tuple[str, str]] = deque([(walk_root, initial_rel)])

    try:
        while pending_dirs and len(collected_paths) < _FILE_WALK_MAX_FILES:
            current_dir, rel_root = pending_dirs.popleft()
            try:
                dir_iterator = os.scandir(current_dir)
            except OSError:
                continue
            with dir_iterator:
                for dir_entry in dir_iterator:
                    entry_name = dir_entry.name
                    try:
                        is_directory = dir_entry.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    rel_path = f"{rel_root}/{entry_name}" if rel_root else entry_name
                    if is_directory:
                        if (
                            entry_name in _EXCLUDED_DIRS
                            or entry_name.startswith(".git")
                            or entry_name.startswith(".venv")
                        ):
                            continue
                        if exclude_patterns and is_excluded_from_primer(rel_path, exclude_patterns):
                            continue
                        pending_dirs.append((dir_entry.path, rel_path))
                    else:
                        if exclude_patterns and is_excluded_from_primer(rel_path, exclude_patterns):
                            continue
                        collected_paths.append(rel_path)
                        if len(collected_paths) >= _FILE_WALK_MAX_FILES:
                            break
    except OSError:
        return []

    _FILE_WALK_CACHE[cache_key] = (now_monotonic, collected_paths)
    if len(_FILE_WALK_CACHE) > _FILE_WALK_CACHE_MAX:
        _FILE_WALK_CACHE.popitem(last=False)
    return collected_paths


def find_matching_files(prefix: str, limit: int = 15, exclude_patterns: Sequence[str] = ()) -> list[str]:
    """Walk the workspace pruning ignored directories and return matching relative paths.

    exclude_patterns carries the primer exclusion fnmatch filters
    (caching.primer_exclude_patterns): excluded files are never suggested and
    excluded directories are pruned from the walk entirely.
    """
    normalized_prefix = prefix.lstrip("./")
    lower_prefix = normalized_prefix.lower()
    has_path_sep = "/" in normalized_prefix or os.sep in normalized_prefix

    # When the prefix names directories, descend straight into that
    # subtree instead of walking the whole workspace from the root.
    walk_root = "."
    prefix_parts = [part for part in normalized_prefix.replace("\\", "/").split("/") if part and part != ".."]
    if prefix_parts and all((Path(walk_root) / part).is_dir() for part in prefix_parts[:-1]):
        walk_root = str(Path(walk_root).joinpath(*prefix_parts[:-1]))

    workspace_files = _walk_workspace_files(walk_root, exclude_patterns)
    candidates: list[str] = []
    max_candidates = limit * 6
    for rel_path in workspace_files:
        lower_rel_path = rel_path.lower()
        if has_path_sep:
            target_to_match = lower_rel_path
        else:
            slash_pos = lower_rel_path.rfind("/")
            target_to_match = lower_rel_path[slash_pos + 1 :] if slash_pos != -1 else lower_rel_path
        if target_to_match.startswith(lower_prefix) or (lower_prefix and lower_prefix in lower_rel_path):
            candidates.append(rel_path)
            if len(candidates) >= max_candidates:
                break

    candidates.sort(
        key=lambda candidate_path: (not candidate_path.lower().startswith(lower_prefix), len(candidate_path))
    )
    return candidates[:limit]
