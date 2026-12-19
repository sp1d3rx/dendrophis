"""SkillsPanel — displays discovered skills and which are currently active.

Clicking a skill posts a SkillClicked message; the MainScreen routes it
through _execute_slash_command so activation gets the same visible chat
feedback as typing "/name".
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.markup import escape
from textual.message import Message

from dendrophis.ui.widgets.panels.base import TextPanel

if TYPE_CHECKING:
    from dendrophis.events import EventBus
    from dendrophis.session.session import Session
    from dendrophis.skills.manager import SkillManager


class SkillsPanel(TextPanel):
    """Panel listing all discovered skills, marking active ones.

    Skills are loaded once at startup and activated via slash commands, so
    the panel reads live manager state on a refresh tick instead of
    subscribing to bus events.
    """

    REFRESH_INTERVAL = 2.0

    # Seconds after a click before the pending state settles: activation runs
    # synchronously in the screen's message handler, so one short timer tick
    # is enough to see the result without waiting for the next refresh tick.
    _PENDING_SETTLE_SECONDS = 0.3

    class SkillClicked(Message):
        """Emitted when a skill line is clicked; the screen activates it."""

        def __init__(self, skill_name: str) -> None:
            super().__init__()
            self.skill_name = skill_name

    DEFAULT_CSS = """
    SkillsPanel {
        border: solid #f9e2af;
    }
    SkillsPanel:hover {
        border: solid #89b4fa;
    }
    """

    def __init__(self, session: Session, event_bus: EventBus) -> None:
        super().__init__()
        self._session = session
        self._event_bus = event_bus
        # Skill name per rendered line, indexed in render order; only lines
        # with an entry respond to clicks.
        self._line_skills: list[str | None] = []
        # Skills whose activation was clicked but not yet confirmed on screen;
        # rendered yellow until the settle timer sees the manager state.
        self._pending_skill_names: set[str] = set()

    def on_click(self, event) -> None:
        """Post SkillClicked so the screen runs the visible slash-command path.

        The panel cannot activate skills itself: session.send_message('/x')
        only emits MessageSentEvent, which ChatView does not render, so the
        user would see nothing. The screen's _execute_slash_command adds the
        feedback message to the chat.
        """
        if not self._line_skills:
            return
        # Content-area offset, or None when the click landed in border/padding.
        # The panel is height:auto, so no scroll offset is involved.
        content_offset = event.get_content_offset(self)
        if content_offset is None:
            return
        line_index = content_offset.y
        if 0 <= line_index < len(self._line_skills):
            skill_name = self._line_skills[line_index]
            if skill_name:
                self._pending_skill_names.add(skill_name)
                if self.is_mounted:
                    # Show the pending (yellow) state on the next render, then
                    # settle to the confirmed active/inactive state shortly after.
                    self.update_value()
                    self.set_timer(self._PENDING_SETTLE_SECONDS, self._settle_pending_activations)
                self.post_message(self.SkillClicked(skill_name=skill_name))

    def _settle_pending_activations(self) -> None:
        """Drop pending markers once the screen has run the activation command.

        Activation is synchronous in the screen's SkillClicked handler, so by
        the settle tick the manager either reports the skill active (rendered
        green) or the activation failed (rendered gray); either way the pending
        state is no longer meaningful.
        """
        self._pending_skill_names.clear()
        self.update_value()

    def render_value(self) -> str:
        """Render discovered skills with active ones first."""
        manager: SkillManager | None = getattr(self._session, "skill_manager", None)
        if manager is None:
            return "[dim]No skill manager[/dim]"

        all_skill_names = manager.list_skills()
        if not all_skill_names:
            return f"[dim]No skills found in {escape(str(manager.skills_dir))}[/dim]"

        active_skill_names = [name for name in all_skill_names if manager.is_active(name)]
        active_name_set = set(active_skill_names)
        # Skills confirmed active drop their pending marker; the rest keep it
        # until the settle timer fires.
        self._pending_skill_names -= active_name_set
        inactive_skill_names = [name for name in all_skill_names if name not in active_name_set]

        sorted_active_skill_names = sorted(active_skill_names)
        display_lines: list[str] = []
        self._line_skills = []
        if not active_skill_names:
            display_lines.append(f"[dim]{len(all_skill_names)} skills, none active[/dim]")
            self._line_skills.append(None)
        display_lines.extend(f"[#a6e3a1]●[/] {escape(name)}" for name in sorted_active_skill_names)
        self._line_skills.extend(sorted_active_skill_names)
        for skill_name in inactive_skill_names:
            if skill_name in self._pending_skill_names:
                display_lines.append(f"[#f9e2af]●[/] {escape(skill_name)}")
            else:
                display_lines.append(f"[#6c7086]○[/] {escape(skill_name)}")
            self._line_skills.append(skill_name)
        display_lines.append(f"[dim]{escape(str(manager.skills_dir))}[/dim]")
        self._line_skills.append(None)
        return "\n".join(display_lines)
