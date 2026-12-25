"""PrimerScreen interaction tests: autocomplete worker, exclude-pattern editing,
and DataTable row untracking.

Regression coverage for the @work decorator misuse where the decorated method was
accessed via ``self`` (plain function, no worker semantics) and crashed keystrokes.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from textual.app import App
from textual.coordinate import Coordinate
from textual.widgets import Button, DataTable, Input, Label

import dendrophis.memory.project as project_module
from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.ui.screens.primer_screen import PrimerScreen
from dendrophis.ui.widgets.input_bar import FileAutocomplete

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_memory,
    pytest.mark.subsystem_primer,
    pytest.mark.subsystem_ui,
]


class _FakeSession:
    """Minimal session stand-in for PrimerScreen composition and Save."""

    def __init__(self) -> None:
        self.config = DendrophisConfig()
        self.config_loader = ConfigLoader(Path("config.yaml"), {}, self.config)
        self.untracked_paths: list[str] = []
        self.reload_called = False

    def track_file(self, path: str) -> bool:
        return True

    def untrack_file(self, path: str) -> bool:
        self.untracked_paths.append(path)
        # Mirror PrimerManager.untrack_file: remove the entry from the on-disk
        # primer so the screen's post-untrack refresh reflects the removal.
        root = project_module.detect_project_root()
        if root is None:
            return False
        primer = project_module.load_primer(project_module._project_id(root))
        if primer is None:
            return False
        primer.remove_file(path)
        project_module.save_primer(primer)
        return True

    def reload_config(self) -> None:
        self.reload_called = True


class _TestApp(App[None]):
    pass


@pytest.fixture
def fake_session() -> _FakeSession:
    return _FakeSession()


@pytest.fixture
def project_workspace(tmp_path, monkeypatch):
    """Fake project tree with a real on-disk primer dir; chdir into it."""
    project_root = tmp_path / "proj"
    (project_root / "src").mkdir(parents=True)
    (project_root / "tests").mkdir()
    (project_root / "src" / "app.py").write_text("")
    (project_root / "src" / "helper.py").write_text("")
    (project_root / "tests" / "test_app.py").write_text("")
    monkeypatch.chdir(project_root)
    # detect_project_root walks up looking for .git; without this it would find
    # the real repo root above the tmp dir and the screen would load the wrong
    # project's primer.
    monkeypatch.setattr(
        "dendrophis.ui.screens.primer_screen.detect_project_root", lambda *a, **k: project_root.resolve()
    )
    # The fake session's untrack_file resolves the root through this module.
    monkeypatch.setattr(project_module, "detect_project_root", lambda *a, **k: project_root.resolve())

    primer_dir = tmp_path / "primers"
    primer_dir.mkdir()
    monkeypatch.setattr(project_module, "_PRIMER_DIR", primer_dir)
    return project_root


async def test_autocomplete_worker_runs_on_keystroke(fake_session, project_workspace) -> None:
    """Typing in the add-field launches the worker (no AttributeError) and shows matches."""
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        add_input = screen.query_one("#add-input", Input)
        add_input.value = "src"
        # Input.Changed fires from on_input_changed -> _update_autocomplete -> worker.
        add_input.post_message(Input.Changed(add_input, "src"))
        # Let the event dispatch and the worker thread (to_thread walk) finish.
        for _ in range(10):
            await pilot.pause()

        dropdown = screen.query_one(FileAutocomplete)
        assert dropdown.option_count == 2
        assert {str(dropdown.get_option_at_index(i).prompt) for i in range(dropdown.option_count)} == {
            "src/app.py",
            "src/helper.py",
        }


async def test_save_persists_exclude_patterns_and_reloads(fake_session, project_workspace, tmp_path) -> None:
    """Save writes edited patterns to config, reloads the session, prunes the list."""
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        # Pre-populate a tracked primer with a test file and a source file.
        primer = project_module.ProjectPrimer(
            project_id="proj-ui",
            project_root=str(project_workspace),
            project_name="proj",
            key_files=[
                project_module.FileEntry(
                    path="src/app.py",
                    content_hash=project_module._hash_file(project_workspace / "src" / "app.py"),
                    language="python",
                    summary="app",
                ),
                project_module.FileEntry(
                    path="tests/test_app.py",
                    content_hash=project_module._hash_file(project_workspace / "tests" / "test_app.py"),
                    language="python",
                    summary="test",
                ),
            ],
        )
        # Seed the primer under the screen's project id (root = the chdir'd
        # project_workspace; resolve because macOS /var symlinks to /private/var
        # and _project_id hashes the resolved path).
        from dendrophis.memory.project import _project_id

        primer.project_id = _project_id(project_workspace.resolve())
        project_module.save_primer(primer)
        screen._refresh_list()
        await pilot.pause()
        # Default exclude patterns prune tests/ on load; only src/app.py survives.
        assert screen._file_paths == ["src/app.py"]

        # Edit the exclude patterns (remove the tests exclusion) and Save.
        exclude_input = screen.query_one("#exclude-input", Input)
        exclude_input.value = ""
        screen._save_and_close()
        await pilot.pause()

        assert fake_session.config.caching.primer_exclude_patterns == []
        assert fake_session.reload_called
        # The tests/* entry was already pruned (and persisted away) at load with
        # the default patterns, so clearing them does not resurrect it.
        assert screen._file_paths == ["src/app.py"]


async def test_save_without_pattern_change_is_noop(fake_session, project_workspace) -> None:
    """An unchanged patterns field does not touch the config or trigger a reload."""
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        screen._save_and_close()
        await pilot.pause()

        assert not fake_session.reload_called


async def test_untrack_selected_removes_row_and_persists(fake_session, project_workspace) -> None:
    """The Untrack button removes the cursor row via session.untrack_file and refreshes."""
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        from dendrophis.memory.project import FileEntry, ProjectPrimer, _hash_file, _project_id, save_primer

        primer = ProjectPrimer(
            project_id=_project_id(project_workspace.resolve()),
            project_root=str(project_workspace),
            project_name="proj",
            key_files=[
                FileEntry(
                    path="src/app.py",
                    content_hash=_hash_file(project_workspace / "src" / "app.py"),
                    language="python",
                    summary="app",
                ),
                FileEntry(
                    path="src/helper.py",
                    content_hash=_hash_file(project_workspace / "src" / "helper.py"),
                    language="python",
                    summary="helper",
                ),
            ],
        )
        save_primer(primer)
        screen._refresh_list()
        await pilot.pause()
        assert screen._file_paths == ["src/app.py", "src/helper.py"]

        table = screen.query_one("#file-table", DataTable)
        assert table.row_count == 2
        # Move the cursor to the second row and untrack it.
        table.action_cursor_down()
        await pilot.pause()
        screen.query_one("#untrack-btn", Button).press()
        await pilot.pause()

        assert fake_session.untracked_paths == ["src/helper.py"]
        assert screen._file_paths == ["src/app.py"]
        assert table.row_count == 1


async def test_untrack_with_empty_table_is_noop(fake_session, project_workspace) -> None:
    """Untracking with no rows does not crash or call the session."""
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        screen._untrack_selected()
        await pilot.pause()

        assert fake_session.untracked_paths == []


async def test_tokens_column_shows_summary_tokens(fake_session, project_workspace) -> None:
    """The Tokens column counts the stored summary, not the file content."""
    from dendrophis.context.tokenizer import count_tokens
    from dendrophis.memory.project import FileEntry, ProjectPrimer, _hash_file, _project_id, save_primer

    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        app_path = project_workspace / "src" / "app.py"
        app_path.write_text("def main():\n    return 42\n")
        summary = "Application entrypoint module"
        primer = ProjectPrimer(
            project_id=_project_id(project_workspace.resolve()),
            project_root=str(project_workspace),
            project_name="proj",
            key_files=[
                FileEntry(
                    path="src/app.py",
                    content_hash=_hash_file(app_path),
                    language="python",
                    summary=summary,
                ),
            ],
        )
        save_primer(primer)
        screen._refresh_list()
        await pilot.pause()

        table = screen.query_one("#file-table", DataTable)
        displayed = table.get_cell_at(Coordinate(0, 2))
        assert int(displayed.replace(",", "")) == count_tokens(summary)
        # Status line carries the total.
        assert "summary tokens total" in screen.query_one("#status-label", Label).content


async def test_empty_summary_counts_zero_tokens(fake_session, project_workspace) -> None:
    """A file with no stored summary shows 0 tokens instead of crashing."""
    from dendrophis.memory.project import FileEntry, ProjectPrimer, _project_id, save_primer

    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        primer = ProjectPrimer(
            project_id=_project_id(project_workspace.resolve()),
            project_root=str(project_workspace),
            project_name="proj",
            key_files=[
                FileEntry(path="src/app.py", content_hash="stale", language="python", summary=""),
            ],
        )
        save_primer(primer)
        screen._refresh_list()
        await pilot.pause()

        table = screen.query_one("#file-table", DataTable)
        assert table.get_cell_at(Coordinate(0, 2)) == "0"


def _seed_primer(project_workspace, paths_and_summaries):
    """Save a primer with the given (path, summary) entries under the test project."""
    from dendrophis.memory.project import FileEntry, ProjectPrimer, _hash_file, _project_id, save_primer

    entries = [
        FileEntry(
            path=path,
            content_hash=_hash_file(project_workspace / path),
            language="python",
            summary=summary,
        )
        for path, summary in paths_and_summaries
    ]
    save_primer(
        ProjectPrimer(
            project_id=_project_id(project_workspace.resolve()),
            project_root=str(project_workspace),
            project_name="proj",
            key_files=entries,
        )
    )


async def test_click_marks_row_for_removal_and_untrack_applies(fake_session, project_workspace) -> None:
    """Highlighting a row toggles a ✗ marker; Untrack removes all marked rows."""
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        _seed_primer(project_workspace, [("src/app.py", "app"), ("src/helper.py", "helper")])
        screen._refresh_list()
        await pilot.pause()

        table = screen.query_one("#file-table", DataTable)
        assert table.row_count == 2

        # Clicking a row marks it; clicking again unmarks (toggle). Arrow-nav alone
        # does not mark.
        table.post_message(DataTable.RowSelected(table, 1, table.ordered_rows[1].key))
        await pilot.pause()
        assert table.get_cell_at(Coordinate(1, 0)) == "✗ src/helper.py"
        table.post_message(DataTable.RowSelected(table, 1, table.ordered_rows[1].key))
        await pilot.pause()
        assert table.get_cell_at(Coordinate(1, 0)) == "src/helper.py"
        table.post_message(DataTable.RowSelected(table, 1, table.ordered_rows[1].key))
        await pilot.pause()
        assert table.get_cell_at(Coordinate(1, 0)) == "✗ src/helper.py"

        screen.query_one("#untrack-btn", Button).press()
        await pilot.pause()

        assert fake_session.untracked_paths == ["src/helper.py"]
        assert screen._file_paths == ["src/app.py"]
        assert table.row_count == 1


async def test_untrack_without_marks_removes_cursor_row(fake_session, project_workspace) -> None:
    """With nothing marked, Untrack falls back to the cursor row (Del behaviour)."""
    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        _seed_primer(project_workspace, [("src/app.py", "app"), ("src/helper.py", "helper")])
        screen._refresh_list()
        await pilot.pause()

        table = screen.query_one("#file-table", DataTable)
        # Arrow onto the second row without clicking: cursor moves, nothing marked.
        table.action_cursor_down()
        await pilot.pause()
        assert screen._mark_for_removal == set()
        screen._untrack_selected()
        await pilot.pause()

        assert fake_session.untracked_paths == ["src/helper.py"]
        assert screen._file_paths == ["src/app.py"]


async def test_autocomplete_respects_exclude_patterns(fake_session, project_workspace) -> None:
    """Files matching caching.primer_exclude_patterns are never suggested (the
    screen's autocomplete worker must pass the patterns to the shared walk)."""
    from dendrophis.config.schema import DEFAULT_PRIMER_EXCLUDE_PATTERNS

    fake_session.config.caching.primer_exclude_patterns = [*DEFAULT_PRIMER_EXCLUDE_PATTERNS, "*/.fingerprint/*"]
    fingerprint_dir = project_workspace / ".fingerprint"
    fingerprint_dir.mkdir()
    (fingerprint_dir / "app.json").write_text("{}")

    app = _TestApp()
    async with app.run_test(size=(120, 40)) as pilot:
        screen = PrimerScreen(fake_session)
        await app.push_screen(screen)
        await pilot.pause()

        # "app" substring-matches both src/app.py and .fingerprint/app.json.
        add_input = screen.query_one("#add-input", Input)
        add_input.value = "app"
        add_input.post_message(Input.Changed(add_input, "app"))
        for _ in range(10):
            await pilot.pause()

        dropdown = screen.query_one(FileAutocomplete)
        suggested = {str(dropdown.get_option_at_index(index).prompt) for index in range(dropdown.option_count)}
        assert suggested == {"src/app.py"}
