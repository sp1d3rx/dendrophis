"""Tests for MemoryViewerScreen search debounce and minimum-length gating."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from textual.widgets import Input

from dendrophis.session.session import Session
from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen


def _build_screen_with_mock_searcher() -> tuple[MemoryViewerScreen, MagicMock]:
    mock_session = MagicMock(spec=Session)
    mock_store = MagicMock()
    mock_embedder = MagicMock()
    mock_embedder.name = "mock"
    mock_store.embedder = mock_embedder
    mock_session.memory_store = mock_store

    searcher = MagicMock()
    searcher.search.return_value = []
    mock_session.memory_searcher = searcher
    return MemoryViewerScreen(mock_session), searcher


class _FakeInput:
    """Minimal stand-in for the search Input widget."""

    id = "memory-search"


class _FakeChanged:
    """Minimal stand-in for Input.Changed."""

    def __init__(self, value: str) -> None:
        self.value = value
        self.input = _FakeInput()


class _FakeSubmitted:
    def __init__(self, value: str) -> None:
        self.value = value
        self.input = _FakeInput()


def test_short_queries_do_not_search():
    """Below MIN_SEARCH_CHARS: no embed/search, recent list shown instead."""
    screen, searcher = _build_screen_with_mock_searcher()
    screen._update_list = MagicMock()

    for query_text in ("s", "sc", "s", "sc ", "abc"):  # 1-3 chars incl. trailing space
        screen.on_input_changed(_FakeChanged(query_text))

    assert searcher.search.call_count == 0
    # Recent list refresh happened for the short input
    assert screen._update_list.call_count == len(("s", "sc", "s", "sc ", "abc"))


def test_long_query_is_debounced_to_one_search():
    """Typing 'scroll' arms one live timer; only the final query is searched."""
    screen, _searcher = _build_screen_with_mock_searcher()
    # Unmounted screen has no status label; stub the query path.
    screen.query_one = lambda selector, expect_type=None: MagicMock()  # type: ignore[method-assign]

    pending: list = []

    def fake_set_timer(delay, callback):
        timer = MagicMock()
        pending.append((delay, callback, timer))
        return timer

    screen.set_timer = fake_set_timer  # type: ignore[method-assign]

    for query_text in ("s", "sc", "scr", "scro", "scrol", "scroll"):
        screen.on_input_changed(_FakeChanged(query_text))

    # Queries >= MIN_SEARCH_CHARS arm a timer ("scro", "scrol", "scroll" are
    # all >= 4 chars); each keystroke stops the previous timer, so only the
    # last one ("scroll") stays live.
    assert len(pending) == 3
    for _superseded_delay, _callback, superseded_timer in pending[:-1]:
        superseded_timer.stop.assert_called_once()
    delay, callback, live_timer = pending[-1]
    live_timer.stop.assert_not_called()  # the live timer was never stopped
    assert delay == MemoryViewerScreen.SEARCH_DEBOUNCE_SECONDS

    # The debounced callback fires _update_list with the final query text.
    list_calls: list[str] = []
    screen._update_list = list_calls.append  # type: ignore[method-assign]
    callback()  # simulate debounce expiry
    assert list_calls == ["scroll"]


def test_submitted_searches_immediately_and_cancels_pending():
    """Enter bypasses the debounce and cancels any pending timer."""
    screen, searcher = _build_screen_with_mock_searcher()

    pending_timers: list[MagicMock] = []

    def fake_set_timer(delay, callback):
        timer = MagicMock()
        pending_timers.append(timer)
        return timer

    screen.set_timer = fake_set_timer  # type: ignore[method-assign]
    screen._update_list = MagicMock()

    screen.on_input_changed(_FakeChanged("scroll"))
    assert len(pending_timers) == 1

    screen.on_input_submitted(_FakeSubmitted("scroll"))
    pending_timers[0].stop.assert_called_once()
    screen._update_list.assert_called_with("scroll")
    # The submitted path calls _update_list directly (mocked), no extra search
    assert searcher.search.call_count == 0


def test_min_length_counts_stripped_text():
    """Whitespace-padded queries are measured after stripping."""
    screen, _searcher = _build_screen_with_mock_searcher()
    screen._update_list = MagicMock()
    pending: list = []
    screen.set_timer = lambda delay, callback: pending.append(callback) or MagicMock()  # type: ignore[method-assign]

    screen.on_input_changed(_FakeChanged("  abc  "))  # 3 chars stripped -> too short
    assert len(pending) == 0

    screen.on_input_changed(_FakeChanged("  abcd  "))  # 4 chars stripped -> searches
    assert len(pending) == 1
