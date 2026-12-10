"""Tests for the ModelSwitcherScreen modal."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from dendrophis.llm.client import ModelInfo
from dendrophis.ui.screens.model_switcher import ModelSwitcherScreen


def _make_model(model_id: str, context_window: int = 131072) -> ModelInfo:
    return ModelInfo(id=model_id, context_window=context_window, owned_by="test")


def _make_session(active_model_id: str, models: list[ModelInfo]) -> SimpleNamespace:
    return SimpleNamespace(
        models=models,
        models_are_fallback=False,
        config=SimpleNamespace(llm=SimpleNamespace(model=active_model_id)),
        fetch_models=None,
    )


def _text_models(session: SimpleNamespace) -> list[ModelInfo]:
    """Mirror of the switcher's text-generation filter (what on_mount caches)."""
    return [model_info for model_info in session.models if model_info.is_text_generation]


def _make_screen(session: SimpleNamespace, checkbox_value: bool = False) -> ModelSwitcherScreen:
    """Build a switcher with stubbed query_one so _update_list runs without a live DOM."""
    screen = ModelSwitcherScreen(session)  # type: ignore[arg-type]
    # on_mount populates the cache from session.models; replicate that here
    # so the list-building logic can run without a live DOM.
    screen._all_models = _text_models(session)

    option_list = MagicMock()
    status_label = MagicMock()
    checkbox = MagicMock()
    checkbox.value = checkbox_value

    def _query_one(selector, expect_type=None):
        if selector == "#model-list":
            return option_list
        if selector == "#switcher-status":
            return status_label
        if selector == "#clear-context":
            return checkbox
        raise AssertionError(f"unexpected selector {selector}")

    screen.query_one = _query_one  # type: ignore[method-assign]
    screen._stub_option_list = option_list  # type: ignore[attr-defined]
    screen._stub_status = status_label  # type: ignore[attr-defined]
    return screen


@pytest.mark.asyncio
async def test_switcher_sorts_current_first_and_omits_option_ids() -> None:
    """Active model sorts to the top, gets the badge, and no Option carries an id."""
    models = [_make_model("alpha-model"), _make_model("beta-model")]
    session = _make_session(active_model_id="beta-model", models=models)
    screen = _make_screen(session)

    screen._update_list("")  # type: ignore[attr-defined]

    added_options: list[Option] = [
        call.kwargs.get("option", call.args[0])
        for call in screen._stub_option_list.add_option.call_args_list  # type: ignore[attr-defined]
    ]
    assert len(added_options) == 2

    def _rendered_text(option: Option) -> str:
        console = Console(record=True, width=200)
        console.print(option.prompt)
        return console.export_text()

    # Current model sorted first, badged, and highlighted.
    first_text = _rendered_text(added_options[0])
    assert "beta-model" in first_text
    assert "current" in first_text
    assert "alpha-model" in _rendered_text(added_options[1])
    assert "current" not in _rendered_text(added_options[1])
    assert screen._stub_option_list.highlighted == 0  # type: ignore[attr-defined]
    # Model ids contain characters Textual rejects as DOM ids: never pass them.
    assert all(option.id is None for option in added_options)


@pytest.mark.asyncio
async def test_switcher_empty_state_on_no_match() -> None:
    """Zero search results updates the status label instead of staying blank."""
    models = [_make_model("alpha-model")]
    session = _make_session(active_model_id="alpha-model", models=models)
    screen = _make_screen(session)

    screen._update_list("zzz-no-such-model")  # type: ignore[attr-defined]

    assert screen._stub_option_list.add_option.call_count == 0  # type: ignore[attr-defined]
    status_message = screen._stub_status.update.call_args.args[0]  # type: ignore[attr-defined]
    assert "No text models match" in status_message


@pytest.mark.asyncio
async def test_switcher_selection_resolves_by_index_and_skips_active() -> None:
    """Selection resolves via the index-mapped visible list; selecting the active
    model dismisses without a switch event."""
    models = [_make_model("alpha-model"), _make_model("beta-model")]
    session = _make_session(active_model_id="alpha-model", models=models)
    screen = _make_screen(session)
    screen._update_list("")  # type: ignore[attr-defined]

    dismissed: list = []
    screen.dismiss = lambda result=None: dismissed.append(result)  # type: ignore[method-assign]

    # Index 1 -> beta-model (not active) -> dismiss with (model_id, clear).
    screen.on_option_list_option_selected(
        OptionList.OptionSelected(screen, Option(""), 1)  # type: ignore[arg-type]
    )
    assert dismissed == [("beta-model", False)]

    # Index 0 -> already-active model -> no switch event, dismiss with None.
    dismissed.clear()
    screen.on_option_list_option_selected(
        OptionList.OptionSelected(screen, Option(""), 0)  # type: ignore[arg-type]
    )
    assert dismissed == [None]
