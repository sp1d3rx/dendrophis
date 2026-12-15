"""Shared UI-agnostic helpers used by both Textual TUI and ANSI frontends."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from dendrophis.memory.project import is_excluded_from_primer

MAX_PREVIEW_CHARS = 20_000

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


def find_matching_files(prefix: str, limit: int = 15, exclude_patterns: Sequence[str] = ()) -> list[str]:
    """Walk the workspace pruning ignored directories and return matching relative paths.

    exclude_patterns carries the primer exclusion fnmatch filters
    (caching.primer_exclude_patterns): excluded files are never suggested and
    excluded directories are pruned from the walk entirely.
    """
    normalized_prefix = prefix.lstrip("./")
    lower_prefix = normalized_prefix.lower()
    has_path_sep = "/" in normalized_prefix or os.sep in normalized_prefix

    candidates: list[str] = []
    max_candidates = limit * 6
    try:
        # When the prefix names directories, descend straight into that
        # subtree instead of walking the whole workspace from the root —
        # a "dendrophis/..." prefix otherwise enumerates every unrelated
        # top-level directory before reaching the match.
        walk_root = "."
        prefix_parts = [part for part in normalized_prefix.replace("\\", "/").split("/") if part and part != ".."]
        if prefix_parts and all((Path(walk_root) / part).is_dir() for part in prefix_parts[:-1]):
            walk_root = str(Path(walk_root).joinpath(*prefix_parts[:-1]))
        for root_dir, dir_names, file_names in os.walk(walk_root):
            rel_root = "" if root_dir == "." else root_dir.removeprefix("./").removeprefix(".\\")

            def _keep_directory(directory_name: str, parent_relative: str = rel_root) -> bool:
                if directory_name in _EXCLUDED_DIRS or directory_name.startswith(".git"):
                    return False
                directory_relative = f"{parent_relative}/{directory_name}" if parent_relative else directory_name
                # Never descend into directories the user excluded from the
                # primer (e.g. tests/*): their contents are not suggestible.
                return not (exclude_patterns and is_excluded_from_primer(directory_relative, exclude_patterns))

            dir_names[:] = [directory_name for directory_name in dir_names if _keep_directory(directory_name)]
            for file_name in file_names:
                rel_path = f"{rel_root}/{file_name}" if rel_root else file_name
                if exclude_patterns and is_excluded_from_primer(rel_path, exclude_patterns):
                    continue
                target_to_match = rel_path.lower() if has_path_sep else file_name.lower()
                if target_to_match.startswith(lower_prefix) or (lower_prefix and lower_prefix in rel_path.lower()):
                    candidates.append(rel_path)
                    if len(candidates) >= max_candidates:
                        break
            if len(candidates) >= max_candidates:
                break
    except OSError:
        return []

    candidates.sort(
        key=lambda candidate_path: (not candidate_path.lower().startswith(lower_prefix), len(candidate_path))
    )
    return candidates[:limit]
