"""Project primer — captures project understanding for reuse across sessions."""

from __future__ import annotations

import configparser
import contextlib
import fnmatch
import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from dendrophis.utils import _hash_content

logger = logging.getLogger(__name__)

_PRIMER_DIR = Path.home() / ".config" / "dendrophis" / "primers"


def _resolve_git_dir(root: Path) -> Path | None:
    """Resolve `.git` directory, supporting worktrees/submodules where `.git` is a gitfile."""
    dot_git = root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        try:
            first_line = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            if first_line.startswith("gitdir:"):
                gitdir_raw = first_line.partition(":")[2].strip()
                resolved_gitdir = (root / gitdir_raw).resolve()
                if (resolved_gitdir / "commondir").is_file():
                    common_rel = (resolved_gitdir / "commondir").read_text(encoding="utf-8").strip()
                    return (resolved_gitdir / common_rel).resolve()
                return resolved_gitdir
        except Exception as gitfile_error:
            logger.debug("Failed to resolve gitfile at %s: %s", dot_git, gitfile_error)
    return None


def _normalize_remote_url(raw_url: str) -> str:
    url = raw_url.strip()
    for prefix in ("https://", "http://", "git@", "ssh://"):
        if url.startswith(prefix):
            url = url[len(prefix) :]
    return url.replace(":", "/").removesuffix(".git")


def _project_id(root: Path) -> str:
    """Derive a stable identifier for a project root.

    Uses the git remote `origin` URL if available (falling back to the first remote),
    otherwise hashes the absolute path.
    """
    git_dir = _resolve_git_dir(root)
    if git_dir is not None:
        head = git_dir / "HEAD"
        if head.exists():
            config_path = git_dir / "config"
            if config_path.exists():
                try:
                    parser = configparser.ConfigParser()
                    parser.read(config_path, encoding="utf-8")
                    if parser.has_section('remote "origin"') and parser.has_option('remote "origin"', "url"):
                        return _normalize_remote_url(parser.get('remote "origin"', "url"))
                    for section_name in parser.sections():
                        if section_name.startswith("remote ") and parser.has_option(section_name, "url"):
                            return _normalize_remote_url(parser.get(section_name, "url"))
                except Exception as parse_error:
                    logger.debug("Failed to parse git config at %s: %s", config_path, parse_error)
        return f"local:{root.resolve()}"

    raw = str(root.resolve()).encode()
    return f"anon:{hashlib.sha256(raw).hexdigest()[:12]}"


def _hash_file(path: Path) -> str | None:
    """Hash a file on disk directly from raw bytes. Returns None if unreadable."""
    try:
        with path.open("rb") as file_handle:
            return hashlib.file_digest(file_handle, "sha256").hexdigest()
    except OSError:
        return None


@dataclass
class FileEntry:
    """A tracked file in the project primer."""

    path: str
    content_hash: str
    language: str = ""
    summary: str = ""
    size_bytes: int = 0
    mtime_ns: int = 0
    # Cached structural evidence (function/class signatures for Python).
    # Derived locally from the file's own content, so it is invalidated by
    # the same content_hash gate as the summary — no LLM involved.
    structure: str = ""


@dataclass
class ProjectPrimer:
    """Serialisable project understanding snapshot."""

    project_id: str
    project_root: str
    project_name: str = ""
    created_at: str = ""
    updated_at: str = ""
    turn_count: int = 0

    key_directories: list[str] = field(default_factory=list)
    key_files: list[FileEntry] = field(default_factory=list)

    understanding: str = ""

    _stale_files: set[str] = field(default_factory=set, repr=False)
    _pending_hashes: dict[str, str] = field(default_factory=dict, repr=False)
    _pending_stats: dict[str, tuple[int, int]] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        primer_data = asdict(self)
        primer_data["key_files"] = [asdict(entry) for entry in self.key_files]
        primer_data.pop("_stale_files", None)
        primer_data.pop("_pending_hashes", None)
        primer_data.pop("_pending_stats", None)
        return primer_data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectPrimer:
        payload = dict(data)
        file_entries = [FileEntry(**entry) for entry in payload.pop("key_files", [])]
        payload.pop("_stale_files", None)
        payload.pop("_pending_hashes", None)
        payload.pop("_pending_stats", None)
        # Tolerate keys from older primer schemas (e.g. the removed
        # "patterns"/"tech_stack" fields) so existing JSONs still load.
        known_fields = {field.name for field in fields(cls)}
        for unknown_key in payload.keys() - known_fields:
            payload.pop(unknown_key)
        primer = cls(**payload)
        primer.key_files = file_entries
        return primer

    def verify_files(self, root: Path) -> list[str]:
        """Re-hash tracked files whose mtime/size changed and return stale paths.

        Files that no longer exist on disk are untracked entirely instead of
        being marked stale. Changed files keep their last verified
        ``content_hash`` until ``mark_fresh()`` / ``mark_all_fresh()`` advances
        it, so repeated ``verify_files()`` calls or reloads never lose
        staleness before a summary is refreshed.
        """
        changed: list[str] = []
        deleted_paths: set[str] = set()
        for entry in self.key_files:
            full_path = root / entry.path
            try:
                stat_info = full_path.stat()
            except OSError:
                if not full_path.exists():
                    deleted_paths.add(entry.path)
                    continue
                changed.append(entry.path)
                self._stale_files.add(entry.path)
                continue

            if entry.mtime_ns > 0 and stat_info.st_mtime_ns == entry.mtime_ns and stat_info.st_size == entry.size_bytes:
                continue

            current_hash = _hash_file(full_path)
            if current_hash is None:
                if not full_path.exists():
                    deleted_paths.add(entry.path)
                    continue
                changed.append(entry.path)
                self._stale_files.add(entry.path)
            else:
                if current_hash != entry.content_hash:
                    changed.append(entry.path)
                    self._stale_files.add(entry.path)
                    self._pending_hashes[entry.path] = current_hash
                    self._pending_stats[entry.path] = (stat_info.st_mtime_ns, stat_info.st_size)
                    entry.mtime_ns = 0
                else:
                    entry.mtime_ns = stat_info.st_mtime_ns
                    entry.size_bytes = stat_info.st_size
                    self._stale_files.discard(entry.path)
                    self._pending_hashes.pop(entry.path, None)
                    self._pending_stats.pop(entry.path, None)
        if deleted_paths:
            self.key_files = [file_entry for file_entry in self.key_files if file_entry.path not in deleted_paths]
            self._stale_files.difference_update(deleted_paths)
            for deleted_path in deleted_paths:
                self._pending_hashes.pop(deleted_path, None)
                self._pending_stats.pop(deleted_path, None)
        return changed

    def observed_hash(self, path: str) -> str | None:
        """Return the latest disk hash observed for ``path``, pending or verified."""
        pending_hash = self._pending_hashes.get(path)
        if pending_hash is not None:
            return pending_hash
        for entry in self.key_files:
            if entry.path == path:
                return entry.content_hash
        return None

    def has_stale_files(self) -> bool:
        return len(self._stale_files) > 0

    def stale_file_paths(self) -> list[str]:
        return sorted(self._stale_files)

    def mark_fresh(self, path: str) -> None:
        """Mark a file as refreshed and advance its verified hash and stat metadata."""
        self._stale_files.discard(path)
        pending_hash = self._pending_hashes.pop(path, None)
        pending_stat = self._pending_stats.pop(path, None)
        if pending_hash is None and pending_stat is None:
            return
        for entry in self.key_files:
            if entry.path == path:
                if pending_hash is not None:
                    entry.content_hash = pending_hash
                if pending_stat is not None:
                    entry.mtime_ns, entry.size_bytes = pending_stat
                break

    def mark_all_fresh(self) -> None:
        for stale_path in list(self._stale_files | self._pending_hashes.keys()):
            self.mark_fresh(stale_path)
        self._stale_files.clear()
        self._pending_hashes.clear()
        self._pending_stats.clear()

    def add_file(
        self,
        path: str,
        content: str,
        summary: str = "",
        structure: str = "",
        *,
        mtime_ns: int = 0,
    ) -> None:
        """Add or update a tracked file."""
        ext = Path(path).suffix.lstrip(".")
        lang = _EXTENSION_MAP.get(ext, ext)
        entry = FileEntry(
            path=path,
            content_hash=_hash_content(content),
            language=lang,
            summary=summary,
            size_bytes=len(content.encode()),
            mtime_ns=mtime_ns,
            structure=structure,
        )
        self._stale_files.discard(path)
        self._pending_hashes.pop(path, None)
        self._pending_stats.pop(path, None)
        for existing_index, existing_entry in enumerate(self.key_files):
            if existing_entry.path == path:
                # Preserve the scout summary when content is unchanged so the
                # hash-gated refresh can skip the file; a changed hash means
                # the old summary is stale and gets regenerated. Same rule
                # for cached structure evidence.
                if existing_entry.content_hash == entry.content_hash:
                    entry.summary = existing_entry.summary or summary
                    entry.structure = existing_entry.structure or structure
                self.key_files[existing_index] = entry
                return
        self.key_files.append(entry)

    def remove_file(self, path: str) -> None:
        self.key_files = [file_entry for file_entry in self.key_files if file_entry.path != path]
        self._stale_files.discard(path)
        self._pending_hashes.pop(path, None)
        self._pending_stats.pop(path, None)


_EXTENSION_MAP = {
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "tsx": "typescript-react",
    "jsx": "javascript-react",
    "rs": "rust",
    "go": "go",
    "java": "java",
    "kt": "kotlin",
    "swift": "swift",
    "rb": "ruby",
    "php": "php",
    "c": "c",
    "cpp": "cpp",
    "h": "c-header",
    "hpp": "cpp-header",
    "cs": "csharp",
    "scala": "scala",
    "r": "r",
    "m": "objective-c",
    "mm": "objective-cpp",
    "sh": "shell",
    "bash": "shell",
    "zsh": "shell",
    "fish": "shell",
    "ps1": "powershell",
    "sql": "sql",
    "html": "html",
    "css": "css",
    "scss": "scss",
    "less": "less",
    "json": "json",
    "yaml": "yaml",
    "yml": "yaml",
    "toml": "toml",
    "xml": "xml",
    "md": "markdown",
    "rst": "restructuredtext",
    "tex": "latex",
    "dockerfile": "dockerfile",
    "tf": "terraform",
    "proto": "protobuf",
}


def _primer_path(project_id: str) -> Path:
    """Return the filesystem path for a given project ID."""
    safe = project_id.replace("/", "_").replace(":", "_").replace("\\", "_")
    return _PRIMER_DIR / f"{safe}.primer.json"


def save_primer(primer: ProjectPrimer) -> Path:
    """Persist a primer atomically to disk. Returns the path written."""
    _PRIMER_DIR.mkdir(parents=True, exist_ok=True)
    path = _primer_path(primer.project_id)
    primer_data = primer.to_dict()
    serialized = json.dumps(primer_data, indent=2, ensure_ascii=False)
    fd_num, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=_PRIMER_DIR)
    try:
        with os.fdopen(fd_num, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(serialized)
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise
    return path


# Files that are never meaningful primer material: transient tool artifacts,
# scratch dumps, and editor/OS noise. Applied at track time and pruned from
# primers on load.
_PRIMER_EXCLUDED_NAME_PATTERNS = (
    "tmp_*",
    "temp_*",
    "*.swp",
    "*.swo",
    "*~",
    ".DS_Store",
    "Thumbs.db",
    "*-findings.md",  # local review/audit notes, gitignored
)

_PRIMER_EXCLUDED_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", "node_modules"})


def _matches_any_pattern(relative_path: str, patterns: tuple[str, ...] | list[str]) -> bool:
    """fnmatch a project-relative posix path against patterns.

    A pattern matches when it matches the full relative path or just the
    basename, so noise patterns like ``tmp_*`` catch files at any depth while
    path-shaped patterns like ``tests/*`` or ``*/tests/*`` target subtrees.
    Note fnmatch ``*`` crosses ``/`` boundaries, so ``tests/*`` also matches
    nested paths beneath a top-level ``tests/`` directory. A pattern with a
    leading ``*/`` also matches at the project root (``*/.fingerprint/*``
    catches ``.fingerprint/x``), since plain fnmatch would require at least
    one leading directory segment.
    """
    if not patterns:
        return False
    normalized = relative_path.replace("\\", "/")
    basename = normalized.rpartition("/")[2]
    for pattern in patterns:
        if fnmatch.fnmatchcase(normalized, pattern) or fnmatch.fnmatchcase(basename, pattern):
            return True
        # A leading "*/" means any depth INCLUDING the project root: also test
        # the path as if it sat one directory deeper, so "*/.fingerprint/*"
        # catches a root-level ".fingerprint/x" (fnmatch alone requires at
        # least one leading segment for the "*/" to consume).
        if pattern.startswith("*/") and fnmatch.fnmatchcase(f"any/{normalized}", pattern):
            return True
    return False


def is_excluded_from_primer(relative_path: str, extra_patterns: Sequence[str] = ()) -> bool:
    """Return True if a project-relative path is temporary/noise and should
    never enter (or should be pruned from) the primer.

    extra_patterns carries user/configured fnmatch filters (e.g. the
    caching.primer_exclude_patterns config list, which defaults to test
    directories) layered on top of the built-in noise patterns.
    """
    path = Path(relative_path)
    if any(part in _PRIMER_EXCLUDED_DIR_NAMES for part in path.parts):
        return True
    return _matches_any_pattern(relative_path, _PRIMER_EXCLUDED_NAME_PATTERNS) or _matches_any_pattern(
        relative_path, extra_patterns
    )


def load_primer(project_id: str, extra_exclude_patterns: Sequence[str] = ()) -> ProjectPrimer | None:
    """Load a primer from disk. Returns None if not found or corrupt.

    Temporary/noise entries (see is_excluded_from_primer) are pruned on load
    and the cleaned primer is persisted back, so stale junk self-heals.
    extra_exclude_patterns carries user/configured fnmatch filters so newly
    excluded subtrees (e.g. tests) prune from existing primers too.
    """
    path = _primer_path(project_id)
    if not path.exists():
        return None
    try:
        raw_data = json.loads(path.read_text())
        primer = ProjectPrimer.from_dict(raw_data)
    except Exception as exc:
        logger.debug("Failed to load primer from %s: %s", path, exc)
        return None

    excluded_entries = [
        entry for entry in primer.key_files if is_excluded_from_primer(entry.path, extra_exclude_patterns)
    ]
    if excluded_entries:
        for entry in excluded_entries:
            primer.remove_file(entry.path)
        save_primer(primer)
        logger.info("Pruned %d excluded/temporary file(s) from primer %s", len(excluded_entries), project_id)
    return primer


def delete_primer(project_id: str) -> bool:
    """Delete a primer file. Returns True if it existed."""
    path = _primer_path(project_id)
    if path.exists():
        path.unlink()
        return True
    return False


def list_primers() -> list[tuple[str, str, str]]:
    """Return (project_id, project_name, updated_at) for all saved primers."""
    if not _PRIMER_DIR.exists():
        return []
    results: list[tuple[str, str, str]] = []
    sorted_files = sorted(
        _PRIMER_DIR.glob("*.primer.json"),
        key=lambda primer_path: primer_path.stat().st_mtime,
        reverse=True,
    )
    for primer_file in sorted_files:
        try:
            primer_data = json.loads(primer_file.read_text())
            results.append(
                (
                    primer_data.get("project_id", "?"),
                    primer_data.get("project_name", primer_data.get("project_id", "?")),
                    primer_data.get("updated_at", ""),
                )
            )
        except Exception as exc:
            logger.debug("Skipping unreadable primer file %s: %s", primer_file, exc)
            continue
    return results


def detect_project_root(path: str | Path | None = None) -> Path | None:
    """Walk up from *path* (or CWD) to find a git root, or return the directory itself."""
    start = Path(path or Path.cwd()).resolve()
    if not start.is_dir():
        start = start.parent

    for candidate in [start, *list(start.parents)]:
        if (candidate / ".git").exists():
            return candidate

    return start
