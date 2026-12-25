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

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_session,
    pytest.mark.subsystem_ui,
]


def _make_model(model_id: str, context_window: int = 131072) -> ModelInfo:
    return ModelInfo(id=model_id, context_window=context_window, owned_by="test")


def _make_session(
    active_model_id: str,
    models: list[ModelInfo],
    favorite_models: list[str] | None = None,
) -> SimpleNamespace:
    llm_config = SimpleNamespace(model=active_model_id, favorite_models=list(favorite_models or []))

    def _toggle_favorite(model_id: str) -> bool:
        if model_id in llm_config.favorite_models:
            llm_config.favorite_models.remove(model_id)
            return False
        llm_config.favorite_models.append(model_id)
        return True

    return SimpleNamespace(
        models=models,
        models_are_fallback=False,
        config=SimpleNamespace(llm=llm_config),
        fetch_models=None,
        toggle_favorite_model=_toggle_favorite,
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
    option_list.highlighted = None
    status_label = MagicMock()
    checkbox = MagicMock()
    checkbox.value = checkbox_value
    search_input = MagicMock()
    search_input.value = ""
    favorite_button = MagicMock()
    favorite_button.label = "Favorite"
    favorite_button.disabled = False
    switch_button = MagicMock()
    switch_button.disabled = False

    def _query_one(selector, expect_type=None):
        if selector == "#model-list":
            return option_list
        if selector == "#switcher-status":
            return status_label
        if selector == "#clear-context":
            return checkbox
        if selector == "#model-search":
            return search_input
        if selector == "#favorite-model-btn":
            return favorite_button
        if selector == "#switch-model-btn":
            return switch_button
        raise AssertionError(f"unexpected selector {selector}")

    screen.query_one = _query_one  # type: ignore[method-assign]
    screen._stub_option_list = option_list  # type: ignore[attr-defined]
    screen._stub_status = status_label  # type: ignore[attr-defined]
    screen._stub_favorite_btn = favorite_button  # type: ignore[attr-defined]
    screen._stub_switch_btn = switch_button  # type: ignore[attr-defined]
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
async def test_switcher_clicking_option_only_highlights_and_switch_button_commits() -> None:
    """Clicking a model only highlights it; Switch commits the selection (skipping active)."""
    models = [_make_model("alpha-model"), _make_model("beta-model")]
    session = _make_session(active_model_id="alpha-model", models=models, favorite_models=["beta-model"])
    screen = _make_screen(session)
    screen._update_list("")  # type: ignore[attr-defined]

    dismissed: list = []
    screen.dismiss = lambda result=None: dismissed.append(result)  # type: ignore[method-assign]

    # Clicking index 1 (beta-model) highlights it and updates Favorite -> Unfavorite without switching.
    screen.on_option_list_option_selected(
        OptionList.OptionSelected(screen, Option(""), 1)  # type: ignore[arg-type]
    )
    assert dismissed == []
    assert screen._stub_option_list.highlighted == 1  # type: ignore[attr-defined]
    assert screen._stub_favorite_btn.label == "Unfavorite"  # type: ignore[attr-defined]

    # Clicking Switch commits the highlighted model.
    screen.action_switch_model()
    assert dismissed == [("beta-model", False)]

    # Highlighting index 0 (already-active model) updates button to Favorite and Switch dismisses None.
    dismissed.clear()
    screen.on_option_list_option_selected(
        OptionList.OptionSelected(screen, Option(""), 0)  # type: ignore[arg-type]
    )
    assert dismissed == []
    assert screen._stub_favorite_btn.label == "Favorite"  # type: ignore[attr-defined]
    screen.action_switch_model()
    assert dismissed == [None]


def _rendered_text(option: Option) -> str:
    console = Console(record=True, width=200)
    console.print(option.prompt)
    return console.export_text()


@pytest.mark.asyncio
async def test_switcher_sorts_favorites_after_current_with_star() -> None:
    """Order is current -> favorites -> rest; favorites carry a star badge."""
    models = [_make_model("alpha-model"), _make_model("beta-model"), _make_model("zeta-model")]
    session = _make_session(active_model_id="zeta-model", models=models, favorite_models=["beta-model"])
    screen = _make_screen(session)

    screen._update_list("")  # type: ignore[attr-defined]

    added_options: list[Option] = [call.args[0] for call in screen._stub_option_list.add_option.call_args_list]  # type: ignore[attr-defined]
    rendered = [_rendered_text(option) for option in added_options]
    assert "zeta-model" in rendered[0]  # current first
    assert "beta-model" in rendered[1]  # favorite second
    assert "★" in rendered[1]
    assert "alpha-model" in rendered[2]  # non-favorite last
    assert "★" not in rendered[0]
    assert "★" not in rendered[2]


@pytest.mark.asyncio
async def test_switcher_toggle_favorite_keeps_highlight_on_model() -> None:
    """ctrl+f toggles via the session and re-highlights the same model after reorder."""
    models = [_make_model("alpha-model"), _make_model("beta-model"), _make_model("zeta-model")]
    session = _make_session(active_model_id="alpha-model", models=models)
    screen = _make_screen(session)
    screen._update_list("")  # type: ignore[attr-defined]

    # Highlight beta-model (index 1 in alpha/beta/zeta order) and favorite it.
    screen._stub_option_list.highlighted = 1  # type: ignore[attr-defined]
    screen.action_toggle_favorite()  # type: ignore[attr-defined]

    assert session.config.llm.favorite_models == ["beta-model"]
    # Rebuilt order: alpha (current), beta (favorite), zeta — beta keeps highlight.
    assert [model.id for model in screen._visible_models] == ["alpha-model", "beta-model", "zeta-model"]  # type: ignore[attr-defined]
    assert screen._stub_option_list.highlighted == 1  # type: ignore[attr-defined]
    assert screen._stub_favorite_btn.label == "Unfavorite"  # type: ignore[attr-defined]
    status_message = screen._stub_status.update.call_args.args[0]  # type: ignore[attr-defined]
    assert "Added beta-model to favorites" in status_message

    # Toggling again removes the favorite; alphabetical rest order keeps
    # beta at index 1, but the star badge is gone.
    screen.action_toggle_favorite()  # type: ignore[attr-defined]
    assert session.config.llm.favorite_models == []
    assert screen._stub_favorite_btn.label == "Favorite"  # type: ignore[attr-defined]
    status_message = screen._stub_status.update.call_args.args[0]  # type: ignore[attr-defined]
    assert "Removed beta-model from favorites" in status_message


@pytest.mark.asyncio
async def test_switcher_toggle_favorite_noop_without_highlight() -> None:
    """No highlighted option (empty list) -> toggle is a no-op."""
    session = _make_session(active_model_id="alpha-model", models=[_make_model("alpha-model")])
    screen = _make_screen(session)
    screen._update_list("zzz-no-such-model")  # type: ignore[attr-defined]

    screen._stub_option_list.highlighted = None  # type: ignore[attr-defined]
    screen.action_toggle_favorite()  # type: ignore[attr-defined]
    assert session.config.llm.favorite_models == []


def test_favorite_models_config_roundtrip() -> None:
    """favorite_models defaults empty and coerces from YAML list or comma string."""
    from dendrophis.config.schema import LLMConfig

    assert LLMConfig().favorite_models == []
    assert LLMConfig.from_dict({"favorite_models": ["a/b", "c-d"]}).favorite_models == ["a/b", "c-d"]
    assert LLMConfig.from_dict({"favorite_models": "a/b, c-d"}).favorite_models == ["a/b", "c-d"]


def test_session_toggle_favorite_model_persists() -> None:
    """Session.toggle_favorite_model mutates config and persists via set_llm_value."""
    from dendrophis.config.schema import DendrophisConfig
    from dendrophis.session.session import Session

    persisted: list[tuple[str, list[str]]] = []
    session = Session.__new__(Session)
    session.config = DendrophisConfig()
    session.config_loader = SimpleNamespace(  # type: ignore[assignment]
        set_llm_value=lambda key, value: persisted.append((key, list(value)))
    )

    assert session.toggle_favorite_model("openai/gpt-5") is True
    assert session.config.llm.favorite_models == ["openai/gpt-5"]
    assert session.toggle_favorite_model("anthropic/claude") is True
    assert session.toggle_favorite_model("openai/gpt-5") is False
    assert session.config.llm.favorite_models == ["anthropic/claude"]
    assert persisted == [
        ("favorite_models", ["openai/gpt-5"]),
        ("favorite_models", ["openai/gpt-5", "anthropic/claude"]),
        ("favorite_models", ["anthropic/claude"]),
    ]
