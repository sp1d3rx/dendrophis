"""Tests for MemoryViewerScreen search debounce and minimum-length gating."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from textual.widgets import Input

from dendrophis.session.session import Session
from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_memory,
    pytest.mark.subsystem_session,
    pytest.mark.subsystem_ui,
]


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
    # This test covers timer scheduling only; the unmounted screen has no
    # running app, so stub out the list-refresh work it would trigger.
    screen._update_list = MagicMock()  # type: ignore[method-assign]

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


class TestScopeToggle:
    """Memory viewer defaults to the current project scope; toggle shows all."""

    def test_defaults_to_current_scope(self):
        screen, _searcher = _build_screen_with_mock_searcher()
        assert screen._show_all_scopes is False
        scope_ids = screen._active_scope_project_ids()
        assert scope_ids is not None
        assert "global" in scope_ids

    def test_toggle_switches_to_all_memories(self):
        screen, _searcher = _build_screen_with_mock_searcher()
        screen.action_toggle_scope()  # unmounted: only the flag flips
        assert screen._show_all_scopes is True
        assert screen._active_scope_project_ids() is None
        screen.action_toggle_scope()
        assert screen._show_all_scopes is False
        assert screen._active_scope_project_ids() is not None

    def test_gather_memories_filters_by_scope(self):
        screen, _searcher = _build_screen_with_mock_searcher()
        screen._session.memory_store.list_memories.return_value = []
        screen._show_all_scopes = False

        status_message, scored_memories = screen._gather_memories("")

        call_kwargs = screen._session.memory_store.list_memories.call_args.kwargs
        assert "global" in call_kwargs["project_ids"]
        assert scored_memories == []
        assert "current scope" in status_message

    def test_gather_memories_without_scope_lists_all(self):
        screen, _searcher = _build_screen_with_mock_searcher()
        screen._session.memory_store.list_memories.return_value = []
        screen._show_all_scopes = True

        status_message, _scored = screen._gather_memories("")

        assert screen._session.memory_store.list_memories.call_args.kwargs["project_ids"] is None
        assert "all projects" in status_message


class TestLoadMorePaging:
    """The unfiltered list pages PAGE_SIZE memories at a time."""

    def test_gather_memories_passes_offset(self):
        screen, _searcher = _build_screen_with_mock_searcher()
        screen._session.memory_store.list_memories.return_value = []

        screen._gather_memories("", offset=50)

        call_kwargs = screen._session.memory_store.list_memories.call_args.kwargs
        assert call_kwargs["offset"] == 50
        assert call_kwargs["limit"] == MemoryViewerScreen.PAGE_SIZE

    def test_render_tracks_loaded_count_and_appends(self):
        from unittest.mock import MagicMock

        from dendrophis.memory.models import MemoryEntry
        from dendrophis.ui.screens.memory_viewer import MemoryCard

        screen, _searcher = _build_screen_with_mock_searcher()
        screen._loaded_count = 0
        screen._selected_memory_id = None

        memory_one = MemoryEntry(id="aaa111", content="first", created_at="")
        memory_two = MemoryEntry(id="bbb222", content="second", created_at="")

        list_container = MagicMock()
        status_label = MagicMock()

        # Fresh render resets the count and wipes old cards.
        screen._render_scored_memories(
            list_container, status_label, "Loaded 1 recent memories.", [(1.0, memory_one, "saved")], False
        )
        assert screen._loaded_count == 1
        list_container.remove_children.assert_called_once()

        # Append render keeps existing children and extends the count.
        screen._render_scored_memories(
            list_container,
            status_label,
            "Loaded 1 recent memories.",
            [(1.0, memory_two, "saved")],
            False,
            is_append=True,
        )
        assert screen._loaded_count == 2
        assert list_container.remove_children.call_count == 1
        mounted_widgets = [call.args[0] for call in list_container.mount.call_args_list]
        # Each render mounts its memory cards followed by a "Load more" button.
        assert [isinstance(widget, MemoryCard) for widget in mounted_widgets] == [True, False, True, False]


class TestEscapeDuringEdit:
    """Escape in edit mode cancels the edit instead of discarding it silently."""

    async def test_first_escape_cancels_edit_second_closes(self):
        from textual.app import App, Screen

        from dendrophis.memory.models import MemoryEntry
        from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen

        session_mock = MagicMock()
        stored_memory = MemoryEntry(id="aaa111", content="stored content", created_at="")
        session_mock.memory_store.get_memory.return_value = stored_memory
        session_mock.memory_store.list_memories.return_value = []

        screen = MemoryViewerScreen(session_mock)
        app = App()
        async with app.run_test() as pilot:
            # Mirror the real app: the viewer is always pushed over a base
            # screen, so dismissing it pops to that screen rather than the
            # empty stack.
            app.push_screen(Screen())
            await pilot.pause()
            app.push_screen(screen)
            await pilot.pause()

            screen._show_detail(stored_memory)
            screen._start_edit()
            await pilot.pause()

            edit_panel = screen.query_one("#detail-edit-panel")
            assert not edit_panel.has_class("hidden")

            # Unsaved change, then Escape: the edit is cancelled and the
            # screen stays open showing the stored detail view.
            screen.query_one("#edit-textarea").insert(" unsaved")
            await pilot.press("escape")
            await pilot.pause()

            assert edit_panel.has_class("hidden")  # back to view mode
            assert not screen.query_one("#detail-view-panel").has_class("hidden")
            assert app.screen_stack[-1] is screen  # not dismissed

            # Second Escape closes the modal.
            await pilot.press("escape")
            await pilot.pause()
            assert app.screen_stack[-1] is not screen


class TestDeleteConfirmation:
    """Delete requires two presses; the arm never outlives its memory."""

    async def test_two_press_delete_and_disarm_on_selection_change(self):
        from textual.app import App, Screen

        from dendrophis.memory.models import MemoryEntry
        from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen

        session_mock = MagicMock()
        memory_one = MemoryEntry(id="aaa111", content="first", created_at="")
        memory_two = MemoryEntry(id="bbb222", content="second", created_at="")
        stored = {memory_one.id: memory_one, memory_two.id: memory_two}
        session_mock.memory_store.get_memory.side_effect = lambda memory_id: stored.get(memory_id)
        session_mock.memory_store.list_memories.return_value = []
        session_mock.memory_store.delete_memory.side_effect = lambda memory_id: stored.pop(memory_id, None)

        screen = MemoryViewerScreen(session_mock)
        app = App()
        async with app.run_test() as pilot:
            # Mirror the real app: the viewer is always pushed over a base
            # screen, so dismissing it pops to that screen rather than the
            # empty stack.
            app.push_screen(Screen())
            await pilot.pause()
            app.push_screen(screen)
            await pilot.pause()

            delete_button = screen.query_one("#detail-delete")

            # First press only arms; nothing is deleted yet.
            screen._show_detail(memory_one)
            await pilot.pause()
            delete_button.press()
            await pilot.pause()
            assert delete_button.label == "Sure? Delete?"
            session_mock.memory_store.delete_memory.assert_not_called()

            # Switching selection disarms; pressing once must not delete.
            screen._show_detail(memory_two)
            await pilot.pause()
            assert delete_button.label == "Delete"
            delete_button.press()
            await pilot.pause()
            assert memory_one.id in stored
            assert memory_two.id in stored

            # Two presses on the same memory delete exactly it.
            screen._show_detail(memory_two)
            await pilot.pause()
            delete_button.press()
            await pilot.pause()
            delete_button.press()
            await pilot.pause()
            assert memory_one.id in stored
            assert memory_two.id not in stored
            session_mock.memory_store.delete_memory.assert_called_once_with(memory_two.id)


class TestLongMemoryLayout:
    """Action buttons must stay visible however long the memory content is."""

    async def test_action_buttons_pinned_below_scrollable_content(self):
        """Buttons sit below the content region, which scrolls on its own.

        With a content-driven panel height (the pre-fix layout) a long memory
        pushes the action row below the container's scroll fold; pinning the
        content to 1fr keeps the buttons always visible without scrolling.
        """
        from textual.app import App, Screen
        from textual.widgets import Button

        from dendrophis.memory.models import MemoryEntry
        from dendrophis.ui.screens.memory_viewer import MemoryViewerScreen

        session_mock = MagicMock()
        # Word-wrapping prose so the content region genuinely overflows.
        long_memory = MemoryEntry(id="ccc333", content=("lorem ipsum dolor sit amet " * 200), created_at="")
        session_mock.memory_store.get_memory.return_value = long_memory
        session_mock.memory_store.list_memories.return_value = []

        screen = MemoryViewerScreen(session_mock)
        app = App()
        async with app.run_test(size=(120, 40)) as pilot:
            app.push_screen(Screen())
            await pilot.pause()
            app.push_screen(screen)
            await pilot.pause()

            screen._show_detail(long_memory)
            await pilot.pause()

            detail_container = screen.query_one("#memory-detail-container")
            detail_content = screen.query_one("#detail-content")

            # Sanity: the content really overflows its region. (Static's
            # virtual_size does not track overflow in this Textual version,
            # so measure the wrapped render height directly.)
            wrapped_height = len(list(detail_content.visual.wrap(detail_content.region.width)))
            assert wrapped_height > detail_content.region.height, "test content should overflow"

            # The fix: the content region owns the scrolling, so the action
            # buttons never end up below the container's scroll fold. With
            # the pre-fix content-driven heights these style rules were
            # height:auto and the edit panel had no flex layout.
            assert detail_content.styles.overflow_y == "auto"
            # Explicit fraction heights (not content-driven auto) are the fix.
            height_style = detail_content.styles.height
            assert (height_style.value, str(height_style.unit)) == (1.0, "Unit.FRACTION")
            assert screen.query_one("#detail-view-panel").styles.height is not None

            # The action row is fully visible without scrolling the container.
            for button_id in ("detail-edit", "detail-delete"):
                button = screen.query_one(f"#{button_id}", Button)
                assert (
                    button.region.y + button.region.height <= detail_container.region.y + detail_container.region.height
                )
                assert detail_container.scroll_offset.y == 0

            # And the edit panel's textarea flexes the same way: save/cancel
            # stay visible for long memories too.
            screen._start_edit()
            await pilot.pause()
            edit_panel = screen.query_one("#detail-edit-panel")
            textarea = screen.query_one("#edit-textarea")
            save_button = screen.query_one("#edit-save", Button)
            assert edit_panel.region.height == detail_container.region.height
            assert textarea.region.height < edit_panel.region.height  # slack left for tags + buttons
            assert save_button.region.y + save_button.region.height <= edit_panel.region.y + edit_panel.region.height
