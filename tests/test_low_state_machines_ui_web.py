"""Ring-2 regression tests for Batch 15 Low-severity TUI, ANSI & Web state machines (#74-#82)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from textual.app import App
from textual.widgets import Input, Label, OptionList

from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import AuthFailedEvent
from dendrophis.ui.ansi.styles import AnsiMarkdownStreamer
from dendrophis.ui.app import DendrophisApp
from dendrophis.ui.screens.model_switcher import ModelSwitcherScreen
from dendrophis.ui.screens.session_picker import SessionPickerScreen
from dendrophis.web.bridge import EventBridge

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
    pytest.mark.subsystem_web,
]


class _BareApp(App[None]):
    pass


def test_dendrophis_app_debug_screen_cleanup_and_auth_prompt_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    """#74: DebugLogScreen dismiss callback clears ref; burst AuthFailedEvent pushes only one prompt."""
    app = DendrophisApp.__new__(DendrophisApp)
    app._debug_log_screen = None
    app._auth_prompt_open = False
    app._session = SimpleNamespace(config=DendrophisConfig(), fetch_models=MagicMock())
    monkeypatch.setattr(DendrophisApp, "screen_stack", property(lambda _self: []))
    pushed_screens: list[tuple[object, object]] = []
    scheduled_callbacks: list[object] = []

    app.push_screen = lambda screen, callback=None: pushed_screens.append((screen, callback))  # type: ignore[method-assign]
    app.call_later = lambda callback, *_args: scheduled_callbacks.append(callback)  # type: ignore[method-assign]

    # Toggle open attaches dismiss callback that clears _debug_log_screen.
    app.action_toggle_debug_log()
    assert app._debug_log_screen is not None
    debug_screen, dismiss_callback = pushed_screens.pop()
    assert app._debug_log_screen is debug_screen
    dismiss_callback(None)
    assert app._debug_log_screen is None

    # Burst 401s schedule two callbacks but push only one ApiKeyPromptScreen.
    app._on_auth_failed(AuthFailedEvent(url="http://localhost:9/v1"))
    app._on_auth_failed(AuthFailedEvent(url="http://localhost:9/v1"))
    assert len(scheduled_callbacks) == 2
    for callback in scheduled_callbacks:
        callback()
    assert len(pushed_screens) == 1
    assert app._auth_prompt_open is True


@pytest.mark.asyncio
async def test_model_switcher_and_session_picker_preserve_loading_and_highlight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#75: loading status is preserved while fetching; highlight survives list rebuilds."""
    first_model = SimpleNamespace(
        id="alpha/model-one",
        is_text_generation=True,
        context_window=32768,
        cost_per_1m=0.0,
        supports_tools=True,
    )
    second_model = SimpleNamespace(
        id="beta/model-two",
        is_text_generation=True,
        context_window=65536,
        cost_per_1m=1.0,
        supports_tools=True,
    )
    session_mock = SimpleNamespace(
        config=DendrophisConfig(),
        session_id="sess-1",
        models=[first_model, second_model],
        models_are_fallback=False,
        fetch_models=MagicMock(),
        toggle_favorite_model=MagicMock(return_value=True),
    )
    fake_sessions = [
        {
            "session_id": "aaa11111",
            "path": "/tmp/a.json",
            "model": "m1",
            "preview": "one",
            "timestamp": "",
            "message_count": 1,
            "fork_name": "",
        },
        {
            "session_id": "bbb22222",
            "path": "/tmp/b.json",
            "model": "m2",
            "preview": "two",
            "timestamp": "",
            "message_count": 2,
            "fork_name": "",
        },
    ]
    fake_sessions_dir = tmp_path / ".config" / "dendrophis" / "sessions"
    fake_sessions_dir.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda _cls: tmp_path))
    monkeypatch.setattr("dendrophis.ui.screens.session_picker._scan_session_files", lambda _directory: fake_sessions)

    app = _BareApp()
    async with app.run_test(size=(100, 30)) as pilot:
        switcher = ModelSwitcherScreen(session_mock)
        await app.push_screen(switcher)
        await pilot.pause()

        # While loading, filtering to zero matches must NOT overwrite "Fetching models...".
        switcher._is_loading = True
        status_label = switcher.query_one("#switcher-status", Label)
        status_label.update("Fetching models from API...")
        switcher.query_one("#model-search", Input).value = "zzzz-nonexistent"
        switcher._update_list("zzzz-nonexistent")
        assert "Fetching models" in str(status_label.render())
        switcher._is_loading = False

        # SessionPicker preserves highlighted session path across _update_list() and _load_sessions().
        picker = SessionPickerScreen(session_mock)
        await app.push_screen(picker)
        for _step in range(5):
            await pilot.pause()

        picker._update_list("", keep_session_path="/tmp/b.json")
        option_list = picker.query_one("#session-list", OptionList)
        assert option_list.highlighted == 1
        assert picker._highlighted_session_path() == "/tmp/b.json"

        await picker._load_sessions()
        assert option_list.highlighted == 1
        assert picker._highlighted_session_path() == "/tmp/b.json"


def test_ansi_markdown_streamer_flush_reset_and_live_prefixes() -> None:
    """#76: flush() resets _line_prefix_resolved; inline `code` and #hashtag stream before newline."""
    streamer = AnsiMarkdownStreamer(enabled=True)

    hashtag_chunk = streamer.feed("#hashtag works ")
    assert "#hashtag works " in hashtag_chunk
    assert streamer.flush() == ""
    assert streamer._line_prefix_resolved is False

    inline_code_chunk = streamer.feed("`cmd` done")
    assert "cmd" in inline_code_chunk
    assert streamer._line_prefix_resolved is True
    assert streamer.flush() == ""
    assert streamer._line_prefix_resolved is False

    # True headings and code fences still defer until newline and format properly.
    assert streamer.feed("# Heading") == ""
    assert "Heading" in streamer.flush()
    assert streamer._line_prefix_resolved is False


def test_event_bridge_loop_binding_ignores_closed_loop() -> None:
    """#82: EventBridge binds/resolves loops under lock and ignores closed loops safely."""
    bridge = EventBridge()
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()

    bridge._bind_loop(closed_loop)
    assert bridge._loop is None

    # Force a stale closed loop directly and confirm _resolve_target_loop clears it and dispatch stays safe.
    bridge._loop = closed_loop
    assert bridge._resolve_target_loop() is None
    assert bridge._loop is None
    bridge._dispatch_message('{"type":"THOUGHT_LOG","payload":{}}')


def test_app_js_low_state_machine_invariants() -> None:
    """#77-#81: verify frontend tooltip, graph, sysinfo, tuning rollback, and theme cleanup guards."""
    app_js = Path("dendrophis/web/static/app.js").read_text(encoding="utf-8")
    index_html = Path("dendrophis/web/static/index.html").read_text(encoding="utf-8")

    # #77 disconnected tooltip target guard
    assert "!targetEl.isConnected" in app_js
    # #78 deduplicated dendrophis-core root & hidden simulation stop
    assert "agentItem.id !== 'dendrophis-core'" in app_js
    assert "if (subagentSimulation) subagentSimulation.stop();" in app_js
    # #79 sysinfo in-flight guard, unavailable stop, visibility wake-up
    assert "let sysinfoPollInFlight = false;" in app_js
    assert "function stopSysInfoPolling()" in app_js
    assert "document.addEventListener('visibilitychange'" in app_js
    # #80 optimistic quick-setting rollback & sequence
    assert "const quickSettingSeq = { temperature: 0, reasoning_effort: 0 };" in app_js
    assert "applyRollbackIfLatest();" in app_js
    # #81 clear inline theme CSS variables on switches
    assert "function clearInlineThemeVars()" in app_js
    assert "THEME_CONTROLLED_CSS_VARS" in app_js
    # cache-bust bumped
    assert "/static/app.js?v=2.0.24" in index_html
