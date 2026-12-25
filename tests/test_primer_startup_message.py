"""The new-chat primer startup messages must be concise chat-log lines.

Pins the output of MainScreen._auto_load_primer: one chat-log line reporting
the tracked-file count, plus one line showing the primer file path so the
user can find/inspect it. The per-file manifest dump and the understanding
text are removed from the chat log — the scout's per-file index stays on
disk, and the injected context carries only the thin scout-first directive
(tracking is untouched).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from dendrophis.events import ContextUpdatedEvent
from dendrophis.ui.screens.main import MainScreen

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_primer,
]


class FakeChat:
    """Records every system message the screen posts to the chat log."""

    def __init__(self) -> None:
        self.system_messages: list[str] = []

    def add_system_message(self, content: str) -> None:
        self.system_messages.append(content)


def make_screen(primer_info, injection_result) -> tuple[MainScreen, FakeChat]:
    """Build a MainScreen without Textual internals, stubbing its collaborators."""
    screen = MainScreen.__new__(MainScreen)
    chat = FakeChat()
    screen.query_one = MagicMock(return_value=chat)
    session = MagicMock()
    session.load_project_primer.return_value = primer_info
    session.inject_primer_files.return_value = injection_result
    session.context.token_count = 100
    session.context.token_pct = 0.1
    session.config.caching.pr_enabled = True
    screen._session = session
    screen._event_bus = MagicMock()
    screen._debug_widget = MagicMock()
    screen._show_help = MagicMock()
    return screen, chat


PRIMER_INFO = {
    "project_id": "proj-1",
    "project_name": "boiga",
    "primer_path": "/home/user/.config/dendrophis/primers/proj-1.primer.json",
    "file_count": 42,
    "turn_count": 3,
    "understanding": "Project understanding established at turn 3",
    "summarised_count": 40,
    "stale_count": 0,
    "manifest_tokens": 1200,
}
INJECTION_RESULT = {
    "injected": 1,
    "total": 42,
    "injected_files": [f"module_{index}.py" for index in range(42)],
    "structure_refreshed": 0,
    "omitted_files": 0,
}


def test_auto_load_primer_prints_concise_lines_with_primer_path():
    screen, chat = make_screen(PRIMER_INFO, INJECTION_RESULT)
    screen._auto_load_primer()
    assert len(chat.system_messages) == 2
    count_message, path_message = chat.system_messages
    assert count_message == ("Scout loaded the primer with 42 files tracked, and is tracking new/updated files.")
    assert path_message == f"Primer loaded from: {PRIMER_INFO['primer_path']}"
    # No multi-line junk and no per-file dump in the chat log anymore.
    assert "\n" not in count_message
    assert "Tracked:" not in count_message
    assert "module_0.py" not in count_message
    assert "established at turn" not in count_message


def test_auto_load_primer_keeps_injection_and_panel_refresh():
    screen, _chat = make_screen(PRIMER_INFO, INJECTION_RESULT)
    screen._auto_load_primer()
    screen._session.inject_primer_files.assert_called_once_with()
    published_events = [call.args[0] for call in screen._event_bus.publish.call_args_list]
    assert any(isinstance(event, ContextUpdatedEvent) for event in published_events)


def test_auto_load_primer_without_manifest_still_prints_the_lines():
    no_injection = dict(INJECTION_RESULT, injected=0)
    screen, chat = make_screen(PRIMER_INFO, no_injection)
    screen._auto_load_primer()
    assert len(chat.system_messages) == 2
    assert chat.system_messages[0].startswith("Scout loaded the primer with 42 files tracked")
    assert chat.system_messages[1] == f"Primer loaded from: {PRIMER_INFO['primer_path']}"
    # No injection happened, so no context-refresh event should be published.
    published_events = [call.args[0] for call in screen._event_bus.publish.call_args_list]
    assert not any(isinstance(event, ContextUpdatedEvent) for event in published_events)


def test_auto_load_primer_without_primer_shows_help_and_nothing_in_chat():
    screen, chat = make_screen(None, INJECTION_RESULT)
    screen._auto_load_primer()
    assert chat.system_messages == []
    screen._show_help.assert_called_once_with()
