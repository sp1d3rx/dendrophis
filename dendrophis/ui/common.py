"""Shared UI-agnostic helpers used by both Textual TUI and ANSI frontends."""

from __future__ import annotations

import os
from pathlib import Path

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


def find_matching_files(prefix: str, limit: int = 15) -> list[str]:
    """Walk the workspace pruning ignored directories and return matching relative paths."""
    normalized_prefix = prefix.lstrip("./")
    lower_prefix = normalized_prefix.lower()
    has_path_sep = "/" in normalized_prefix or os.sep in normalized_prefix

    candidates: list[str] = []
    max_candidates = limit * 6
    try:
        for root_dir, dir_names, file_names in os.walk("."):
            dir_names[:] = [
                directory_name
                for directory_name in dir_names
                if directory_name not in _EXCLUDED_DIRS and not directory_name.startswith(".git")
            ]
            rel_root = "" if root_dir == "." else root_dir.removeprefix("./").removeprefix(".\\")
            for file_name in file_names:
                rel_path = f"{rel_root}/{file_name}" if rel_root else file_name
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
