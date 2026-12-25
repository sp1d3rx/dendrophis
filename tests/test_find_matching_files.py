"""Tests for the shared workspace file-walk helper used by @-autocomplete."""

from __future__ import annotations

import pytest

from dendrophis.config.schema import DEFAULT_PRIMER_EXCLUDE_PATTERNS
from dendrophis.ui.common import find_matching_files

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_ui,
]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A fake project tree; the helper walks the CWD, so chdir into it."""
    project_root = tmp_path / "proj"
    (project_root / "src").mkdir(parents=True)
    (project_root / "tests").mkdir()
    (project_root / "node_modules" / "pkg").mkdir(parents=True)
    (project_root / "src" / "app.py").write_text("")
    (project_root / "src" / "helper.py").write_text("")
    (project_root / "tests" / "test_app.py").write_text("")
    (project_root / "conftest.py").write_text("")
    (project_root / "main.py").write_text("")
    (project_root / "node_modules" / "pkg" / "index.js").write_text("")
    monkeypatch.chdir(project_root)
    return project_root


def test_prefix_descends_into_named_subdirectory(workspace):
    """A directory prefix walks that subtree instead of the whole workspace."""
    matches = find_matching_files("src/")
    assert matches == ["src/app.py", "src/helper.py"]


def test_excluded_dirs_and_files_are_filtered(workspace):
    """Primer exclusion patterns keep tests/ and test files out of suggestions."""
    matches = find_matching_files("", limit=50, exclude_patterns=DEFAULT_PRIMER_EXCLUDE_PATTERNS)
    assert "main.py" in matches
    assert "conftest.py" not in matches
    assert not any(matched.startswith("tests/") for matched in matches)
    assert not any(matched.startswith("node_modules/") for matched in matches)


def test_without_patterns_only_hardcoded_noise_is_pruned(workspace):
    """No exclude patterns: test files still appear, noise directories never do."""
    matches = find_matching_files("", limit=50)
    assert "conftest.py" in matches
    assert "tests/test_app.py" in matches
    assert not any(matched.startswith("node_modules/") for matched in matches)


def test_substring_matches_are_ranked_after_prefix_matches(workspace):
    """The helper's fuzzy substring fallback still works and ranks last."""
    matches = find_matching_files("app", limit=10)
    assert matches[0] == "src/app.py"
    assert "tests/test_app.py" in matches
