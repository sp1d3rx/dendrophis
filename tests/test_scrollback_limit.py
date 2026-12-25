"""Tests for ChatView.apply_max_scrollback (config hot-apply of ui.scrollback_limit)."""

from collections import deque

import pytest

from dendrophis.ui.widgets.chat_view import ChatView

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]


class _FakeMessageWidget:
    """Minimal stand-in for a mounted message widget."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.removed = False

    def remove(self) -> None:
        self.removed = True


def _chat_with_messages(count: int, limit: int) -> tuple[ChatView, list[_FakeMessageWidget]]:
    chat_view = ChatView(max_scrollback=limit)
    widgets = [_FakeMessageWidget(f"message-{index}") for index in range(count)]
    chat_view._message_widgets = deque(widgets, maxlen=limit)
    return chat_view, widgets


def test_noop_when_limit_unchanged():
    chat_view, widgets = _chat_with_messages(3, 5)
    chat_view.apply_max_scrollback(5)
    assert not any(widget.removed for widget in widgets)
    assert chat_view.max_scrollback == 5


def test_lowering_limit_evicts_oldest_immediately():
    chat_view, widgets = _chat_with_messages(5, 10)
    chat_view.apply_max_scrollback(2)

    assert chat_view.max_scrollback == 2
    assert [widget.label for widget in widgets if not widget.removed] == ["message-3", "message-4"]
    assert len(chat_view._message_widgets) == 2
    assert chat_view._message_widgets.maxlen == 2


def test_raising_limit_rebuilds_deque_maxlen():
    chat_view, widgets = _chat_with_messages(2, 3)
    chat_view.apply_max_scrollback(100)

    assert chat_view.max_scrollback == 100
    assert not any(widget.removed for widget in widgets)
    assert chat_view._message_widgets.maxlen == 100


def test_limit_is_clamped_to_minimum_one():
    chat_view, _unused_widgets = _chat_with_messages(3, 5)
    chat_view.apply_max_scrollback(0)

    assert chat_view.max_scrollback == 1
    assert len(chat_view._message_widgets) == 1
