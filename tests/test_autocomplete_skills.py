"""Slash-command autocomplete must tolerate SkillManager's list[str] API.

Regression: 680cf56 changed list_skills() to return sorted names, but the
autocomplete mixin still called .items() on it, raising AttributeError on
every "/" keystroke in the TUI.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dendrophis.skills.manager import Skill, SkillManager
from dendrophis.ui.screens.main_autocomplete import MainScreenAutocomplete

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_skills,
    pytest.mark.subsystem_ui,
]


class _SuggestionRecorder:
    def __init__(self) -> None:
        self.suggestions: list[str] = []

    def set_suggestions(self, suggestions: list[str], **kwargs) -> None:
        self.suggestions = list(suggestions)


def _autocomplete_host(skill_manager) -> MainScreenAutocomplete:
    host = MainScreenAutocomplete()
    host._session = SimpleNamespace(  # type: ignore[attr-defined]
        config=SimpleNamespace(caching=SimpleNamespace(pr_enabled=True)),
        _skill_manager=skill_manager,
    )
    return host


def test_slash_autocomplete_lists_skills_with_descriptions() -> None:
    skill_manager = SkillManager.__new__(SkillManager)
    skill_manager._all_skills = {
        "py-style": Skill(
            name="py-style",
            description="Python style guide\nsecond line ignored",
            raw_content="",
        )
    }

    recorder = _SuggestionRecorder()
    host = _autocomplete_host(skill_manager)

    host._complete_commands(recorder, "py")  # type: ignore[arg-type]

    assert "/py-style  — Python style guide" in recorder.suggestions
    # Prefix filtering still applies to skill entries
    assert all(suggestion.startswith("/py") for suggestion in recorder.suggestions)


def test_slash_autocomplete_without_skill_manager_still_works() -> None:
    recorder = _SuggestionRecorder()
    host = _autocomplete_host(None)

    host._complete_commands(recorder, "reca")  # type: ignore[arg-type]

    assert any(suggestion.startswith("/recall") for suggestion in recorder.suggestions)
