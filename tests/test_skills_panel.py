"""DOM-free tests for SkillsPanel rendering."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dendrophis.skills.manager import SkillManager
from dendrophis.ui.widgets.panels.skills_panel import SkillsPanel

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_session,
    pytest.mark.subsystem_ui,
]


def _build_manager(tmp_path: Path, *skill_files: tuple[str, str]) -> SkillManager:
    """Create a SkillManager loaded with the given (filename, content) pairs."""
    for filename, content in skill_files:
        (tmp_path / filename).write_text(content, encoding="utf-8")
    manager = SkillManager(skills_dir=tmp_path)
    manager.load_skills()
    return manager


def _build_panel(session: MagicMock) -> SkillsPanel:
    return SkillsPanel(session=session, event_bus=MagicMock())


def test_skills_panel_no_manager() -> None:
    session = MagicMock()
    session.skill_manager = None
    assert _build_panel(session).render_value() == "[dim]No skill manager[/dim]"


def test_skills_panel_no_skills(tmp_path: Path) -> None:
    session = MagicMock()
    session.skill_manager = _build_manager(tmp_path)
    assert _build_panel(session).render_value() == f"[dim]No skills found in {tmp_path}[/dim]"


def test_skills_panel_none_active(tmp_path: Path) -> None:
    manager = _build_manager(
        tmp_path,
        ("alpha.md", "---\nname: alpha\ndescription: First\n---\nAlpha body\n"),
        ("beta.md", "---\nname: beta\ndescription: Second\n---\nBeta body\n"),
    )
    session = MagicMock()
    session.skill_manager = manager
    output = _build_panel(session).render_value()
    assert "2 skills, none active" in output
    assert "○[/] alpha" in output
    assert "○[/] beta" in output
    assert "●" not in output


def test_skills_panel_active_first(tmp_path: Path) -> None:
    manager = _build_manager(
        tmp_path,
        ("alpha.md", "---\nname: alpha\ndescription: First\n---\nAlpha body\n"),
        ("zeta.md", "---\nname: zeta\ndescription: Last\n---\nZeta body\n"),
    )
    manager.activate("zeta")
    session = MagicMock()
    session.skill_manager = manager
    output = _build_panel(session).render_value()
    lines = output.splitlines()
    assert lines[0] == "[#a6e3a1]●[/] zeta"
    assert "[#6c7086]○[/] alpha" in output
    # none-active hint must not appear once something is active
    assert "none active" not in output


def test_skills_panel_escapes_markup(tmp_path: Path) -> None:
    manager = _build_manager(
        tmp_path,
        ("weird.md", "---\nname: weird\n---\n---\nBody\n"),
    )
    # Force a skill whose name contains markup-hostile characters via a
    # hand-built manager entry, since frontmatter parsing is lenient.
    from dendrophis.skills.manager import Skill

    manager._all_skills["[bold]x"] = Skill(name="[bold]x", description="", raw_content="---\n---\n")
    session = MagicMock()
    session.skill_manager = manager
    output = _build_panel(session).render_value()
    assert "\\[bold]x" in output
    assert "[bold]" not in output.replace("\\[bold]", "")


def test_skills_panel_registered() -> None:
    from dendrophis.ui.widgets.panels import PanelRegistry

    PanelRegistry.discover()
    panel_class = PanelRegistry.get("skills")
    assert panel_class is SkillsPanel


class _FakeContentOffset:
    def __init__(self, y: int = 0) -> None:
        self.y = y


class _FakeClickEvent:
    """Mimics textual Click.get_content_offset(widget) -> Offset | None."""

    def __init__(self, content_line: int | None) -> None:
        self._content_line = content_line

    def get_content_offset(self, widget) -> _FakeContentOffset | None:
        if self._content_line is None:
            return None
        return _FakeContentOffset(self._content_line)


def _click_panel(panel: SkillsPanel, content_line: int | None) -> SkillsPanel.SkillClicked | None:
    """Drive on_click with a fake event; return the posted SkillClicked, if any."""
    posted_messages: list[SkillsPanel.SkillClicked] = []
    panel.post_message = posted_messages.append  # type: ignore[method-assign]
    panel.on_click(_FakeClickEvent(content_line))
    return posted_messages[0] if posted_messages else None


def test_skills_panel_click_posts_skill_clicked(tmp_path: Path) -> None:
    """Clicking a skill line posts SkillClicked for the screen to handle."""
    manager = _build_manager(
        tmp_path,
        ("alpha.md", "---\nname: alpha\ndescription: First\n---\nAlpha body\n"),
        ("beta.md", "---\nname: beta\ndescription: Second\n---\nBeta body\n"),
    )
    session = MagicMock()
    session.skill_manager = manager

    panel = _build_panel(session)
    panel.render_value()
    # Line 0 = 'none active' hint, line 1 = alpha, line 2 = beta
    clicked = _click_panel(panel, 2)
    assert clicked is not None
    assert clicked.skill_name == "beta"
    # Hint line is not clickable; border clicks (None offset) are ignored.
    assert _click_panel(panel, 0) is None
    assert _click_panel(panel, None) is None

    # A fresh manager in its own dir: hint line 0, single skill line 1.
    session2 = MagicMock()
    only_dir = tmp_path / "only"
    only_dir.mkdir()
    session2.skill_manager = _build_manager(only_dir, ("only.md", "---\nname: only\ndescription: X\n---\n"))
    panel2 = _build_panel(session2)
    panel2.render_value()
    clicked2 = _click_panel(panel2, 1)
    assert clicked2 is not None
    assert clicked2.skill_name == "only"


def test_skills_panel_click_marks_pending_yellow(tmp_path: Path) -> None:
    """Clicking a skill line marks it pending; render shows yellow until settled."""
    manager = _build_manager(
        tmp_path,
        ("alpha.md", "---\nname: alpha\ndescription: First\n---\nAlpha body\n"),
    )
    session = MagicMock()
    session.skill_manager = manager

    panel = _build_panel(session)
    panel.render_value()
    clicked = _click_panel(panel, 1)
    assert clicked is not None
    assert clicked.skill_name == "alpha"
    # Pending: yellow marker while not yet confirmed active.
    assert "[#f9e2af]●[/] alpha" in panel.render_value()
    # Manager now reports active: render shows green and drops the pending mark.
    manager.activate("alpha")
    output = panel.render_value()
    assert "[#a6e3a1]●[/] alpha" in output
    assert "[#f9e2af]" not in output
    assert panel._pending_skill_names == set()


def test_skills_panel_settle_clears_pending(tmp_path: Path) -> None:
    """_settle_pending_activations clears pending markers (failed activation falls back to gray)."""
    manager = _build_manager(
        tmp_path,
        ("alpha.md", "---\nname: alpha\ndescription: First\n---\nAlpha body\n"),
    )
    session = MagicMock()
    session.skill_manager = manager

    panel = _build_panel(session)
    panel.render_value()
    panel._pending_skill_names.add("alpha")
    panel._settle_pending_activations()
    assert panel._pending_skill_names == set()
    output = panel.render_value()
    assert "[#6c7086]○[/] alpha" in output


def test_screen_routes_skill_clicked(monkeypatch) -> None:
    """MainScreenCommands.on_skills_panel_skill_clicked forwards to _execute_slash_command."""
    from dendrophis.ui.screens.main_commands import MainScreenCommands
    from dendrophis.ui.widgets.panels.skills_panel import SkillsPanel

    screen = MainScreenCommands()
    executed: list[str] = []
    monkeypatch.setattr(screen, "_execute_slash_command", executed.append)
    screen.on_skills_panel_skill_clicked(SkillsPanel.SkillClicked(skill_name="caveman"))
    assert executed == ["/caveman"]


def test_session_reset_clears_active_skills(tmp_path: Path) -> None:
    """/clear and /fresh go through Session.reset(), which must deactivate skills."""
    from dendrophis.config.loader import ConfigLoader, ConfigLoadResult
    from dendrophis.config.schema import DendrophisConfig
    from dendrophis.context.manager import ContextManager
    from dendrophis.session.session import Session, SessionStats

    manager = _build_manager(
        tmp_path,
        ("alpha.md", "---\nname: alpha\ndescription: First\n---\nAlpha body\n"),
    )
    assert manager.activate("alpha")

    config = DendrophisConfig()
    config.llm.model = "test-model"
    mock_loader = MagicMock(spec=ConfigLoader)
    mock_loader.config = config
    session = Session(
        config_loader=ConfigLoadResult(loader=mock_loader, system_prompt_source="default"),
        context=ContextManager(config),
        stats=SessionStats(),
        skill_manager=manager,
    )

    session.reset()

    assert not manager.is_active("alpha")
    assert manager.active_skills == {}
