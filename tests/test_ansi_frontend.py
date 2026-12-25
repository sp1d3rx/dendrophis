"""Tests for the scrollback-native ANSI terminal frontend."""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from dendrophis.cli import build_parser
from dendrophis.config.loader import ConfigLoader
from dendrophis.events import (
    DoneEvent,
    EditApprovalEvent,
    EditProposalEvent,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    ReasoningDeltaEvent,
    TextDeltaEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
    ToolExecutionStartedEvent,
    ToolResultEvent,
    TurnResult,
    UsageEvent,
)
from dendrophis.tools.builtins.filesystem.glob import GlobTool
from dendrophis.tools.builtins.filesystem.read import ReadTool
from dendrophis.ui.ansi.app import SLASH_COMMAND_SPECS, AnsiApp
from dendrophis.ui.ansi.input_reader import AnsiInputReader, resolve_at_file_references
from dendrophis.ui.ansi.stream_filter import _StreamTagFilter
from dendrophis.ui.ansi.styles import (
    BOLD,
    CYAN,
    RESET,
    AnsiMarkdownStreamer,
    format_ansi_tool_result_meta,
    format_ansi_tool_summary,
    parse_bash_tool_result,
    truncate_ansi_line,
)

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_cli,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_session,
    pytest.mark.subsystem_tools,
    pytest.mark.subsystem_ui,
]


def _make_config_loader(tmp_path: Path) -> ConfigLoader:
    config_file = tmp_path / "dendrophis.yaml"
    memory_db = tmp_path / "memory.db"
    config_file.write_text(
        f'llm:\n  base_url: "http://127.0.0.1:9/v1"\n  api_key: "test-key"\n  model: "test-ansi-model"\n'
        f'ui:\n  mode: ansi\ncaching:\n  enabled: false\n  pr_enabled: false\nmemory_db: "{memory_db}"\n',
        encoding="utf-8",
    )
    return ConfigLoader.load(config_path=str(config_file))


def test_cli_ansi_and_tui_flags() -> None:
    parser = build_parser()
    parsed_ansi = parser.parse_args(["--ansi"])
    assert parsed_ansi.ansi is True
    assert parsed_ansi.tui is False

    parsed_tui = parser.parse_args(["--tui"])
    assert parsed_tui.tui is True
    assert parsed_tui.ansi is False


def test_stream_tag_filter_splits_think_and_strips_tool_tags() -> None:
    tag_filter = _StreamTagFilter()
    chunks: list[tuple[str, str]] = []
    raw_pieces = (
        "<thi",
        "nk>plan step 1",
        "</th",
        "ink>Hello ",
        '<tool_call>{"name":"read"}</tool_call>world',
    )
    for raw_piece in raw_pieces:
        chunks.extend(tag_filter.feed(raw_piece))
    chunks.extend(tag_filter.flush())

    reasoning_text = "".join(piece_text for kind, piece_text in chunks if kind == "reasoning")
    visible_text = "".join(piece_text for kind, piece_text in chunks if kind == "text")
    assert reasoning_text == "plan step 1"
    assert visible_text == "Hello world"


def test_stream_tag_filter_preserves_backtick_tags_and_unclosed_prose_tags() -> None:
    # 1. Tags inside inline `code` and ```fenced``` blocks must never be stripped or treated as thinking
    code_filter = _StreamTagFilter()
    code_chunks: list[tuple[str, str]] = []
    for delta_part in ("Mentions `<tool", "_call>` and `<think>not thought</think>`\n```xml\n<tool_call>\n```"):
        code_chunks.extend(code_filter.feed(delta_part))
    code_chunks.extend(code_filter.flush())
    assert all(kind == "text" for kind, _ in code_chunks)
    rendered_code_prose = "".join(piece_text for _, piece_text in code_chunks)
    assert "`<tool_call>`" in rendered_code_prose
    assert "`<think>not thought</think>`" in rendered_code_prose
    assert "```xml\n<tool_call>\n```" in rendered_code_prose

    # 2. Unclosed <tool_call> in plain prose must NOT silently drop trailing text on flush()
    prose_filter = _StreamTagFilter()
    prose_chunks = prose_filter.feed("If the model emits an unclosed <tool_call> in prose, keep this.")
    prose_chunks.extend(prose_filter.flush())
    assert "".join(piece_text for _, piece_text in prose_chunks) == (
        "If the model emits an unclosed <tool_call> in prose, keep this."
    )

    # 3. Truncated actual JSON tool-call payload at stream end IS still suppressed
    truncated_call_filter = _StreamTagFilter()
    trunc_chunks = truncated_call_filter.feed('Let me read it.<tool_call>{"name": "read", "arguments": {')
    trunc_chunks.extend(truncated_call_filter.flush())
    assert "".join(piece_text for _, piece_text in trunc_chunks) == "Let me read it."

    # 4. Lone trailing '<' is preserved while multi-char partial tag prefix '<thi' is stripped
    lt_filter = _StreamTagFilter()
    lt_chunks = lt_filter.feed("x <") + lt_filter.flush()
    assert "".join(piece_text for _, piece_text in lt_chunks) == "x <"


def test_slash_command_registry_drives_dispatch_help_and_completion(tmp_path: Path) -> None:
    loader = _make_config_loader(tmp_path)
    help_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=help_buffer,
        history_path=tmp_path / "ansi_history",
    )
    try:
        completions = set(ansi_app._slash_command_completions())
        ansi_app._cmd_help("")
        help_output = help_buffer.getvalue()

        for spec in SLASH_COMMAND_SPECS:
            assert hasattr(ansi_app, spec.handler_name)
            assert f"/{spec.name}" in completions
            assert spec.usage in help_output
    finally:
        ansi_app._events.unsubscribe_all()
        ansi_app._event_bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_tool_result_meta_matches_real_builtin_tool_schemas(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target_file = tmp_path / "sample.txt"
    target_file.write_text("line one\nline two\nline three\n", encoding="utf-8")

    read_output = json.dumps(await ReadTool().execute(file_path="sample.txt"))
    assert format_ansi_tool_result_meta("read", read_output) == "[1-3] (3 lines)"

    glob_output = json.dumps(await GlobTool().execute(pattern="*.txt"))
    assert format_ansi_tool_result_meta("glob", glob_output) == "(1 file)"

    exit_code, stderr_text = parse_bash_tool_result('{"stdout": "ok", "stderr": "warn", "returncode": 2}')
    assert exit_code == 2
    assert stderr_text == "warn"
    assert parse_bash_tool_result('{"returncode": "1"}')[0] == 1
    assert parse_bash_tool_result('{"returncode": true}')[0] == 0


def test_format_ansi_tool_summary_and_result_meta() -> None:
    assert format_ansi_tool_summary("bash", '{"command": "pytest -q"}') == "pytest -q"
    ripgrep_summary = format_ansi_tool_summary("ripgrep", '{"pattern": "AnsiApp", "path": "dendrophis"}')
    assert ripgrep_summary == "AnsiApp in dendrophis"

    read_meta = format_ansi_tool_result_meta("read", '{"showing_lines": "1-207", "total_lines": 207}')
    assert read_meta == "[1-207] (207 lines)"
    assert format_ansi_tool_result_meta("glob", '{"files": ["README.md"], "count": 1}') == "(1 file)"
    assert format_ansi_tool_result_meta("edit", '{"changes": "+4/-2"}') == "(+4/-2)"
    assert format_ansi_tool_result_meta("search_memory", '{"count": 2}') == "(2 hits)"


def test_ansi_markdown_streamer_styles_headings_bullets_bold_code_and_preserves_math_stars() -> None:
    streamer = AnsiMarkdownStreamer(enabled=True)
    pieces = [
        "## Summary\n",
        "- **What**: Python agent with `--ansi` and 2 * 3 * 4 math\n",
        "```python\n",
        "x = 1 ** 2\n",
        "```\n",
    ]
    rendered = "".join(streamer.feed(piece) for piece in pieces) + streamer.flush()
    assert f"{BOLD}{CYAN}Summary" in rendered
    assert f"{CYAN}•{RESET} " in rendered
    assert f"{BOLD}What" in rendered
    assert f"{CYAN}--ansi" in rendered
    assert "2 * 3 * 4 math" in rendered
    assert "**What**" not in rendered
    assert "x = 1 ** 2" in rendered

    truncated = truncate_ansi_line(f"{CYAN}hello world{RESET}", 7)
    assert truncated == f"{CYAN}hello …{RESET}"


@pytest.mark.asyncio
async def test_input_reader_multiline_continuations_and_fences(tmp_path: Path) -> None:
    queued_lines = iter(["first line\\", "second line", '"""start block', "middle line", 'end block"""'])
    reader = AnsiInputReader(
        input_fn=lambda _prompt: next(queued_lines),
        history_path=tmp_path / "history",
    )
    backslash_joined = await reader.read_prompt("> ")
    assert backslash_joined == "first line\nsecond line"

    fenced_block = await reader.read_prompt("> ")
    assert fenced_block == "start block\nmiddle line\nend block"


def test_completer_returns_bare_matches_and_unique_trailing_space(tmp_path: Path) -> None:
    """Regression: matches must be bare (no trailing space) so repeated Tab lists all
    options; only a unique completion gets the trailing space."""
    reader = AnsiInputReader(
        commands_provider=lambda: ["/help", "/status", "/sessions"],
        history_path=tmp_path / "history",
    )
    # Force the readline-less path: completer falls back to the passed text.
    reader._readline_module = None

    # Multiple matches: bare, cycleable.
    assert reader._complete_token("/s", 0) == "/status"
    assert reader._complete_token("/s", 1) == "/sessions"
    assert reader._complete_token("/s", 2) is None
    assert reader.ghost_suffix == ""

    # Unique match: trailing space appended, ghost suffix tracks the remainder.
    reader._complete_token("/he", 0)
    assert reader._complete_token("/he", 0) == "/help "
    assert reader.ghost_suffix == "lp"


def test_resolve_at_file_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("hello context", encoding="utf-8")

    resolved = resolve_at_file_references("Please inspect @notes.txt and @missing.txt")
    assert resolved == [Path("notes.txt")]


@pytest.mark.asyncio
async def test_startup_info_completes_before_first_prompt(tmp_path: Path) -> None:
    """Regression: startup info output must finish before the first prompt,
    otherwise writes to stdout stomp the readline prompt line."""
    loader = _make_config_loader(tmp_path)
    event_log: list[str] = []

    def scripted_input(_prompt: str) -> str:
        event_log.append("prompt")
        return "/quit"

    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=scripted_input,
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )
    ansi_app._session.fetch_models = lambda: asyncio.sleep(0)  # type: ignore[method-assign]

    async def slow_startup_info() -> None:
        await asyncio.sleep(0.02)
        event_log.append("startup_info")

    ansi_app._show_startup_info = slow_startup_info  # type: ignore[method-assign]
    try:
        await ansi_app.run_async()
    finally:
        ansi_app._events.unsubscribe_all()
        ansi_app._event_bus.shutdown(wait=False)

    assert event_log == ["startup_info", "prompt"]


@pytest.mark.asyncio
async def test_sigint_at_prompt_requires_second_press_to_exit(tmp_path: Path) -> None:
    """Ctrl+C at the prompt: first press warns, second press exits."""
    import signal as signal_module

    loader = _make_config_loader(tmp_path)
    captured_handler: dict[str, Any] = {}
    prompt_ready = asyncio.Event()

    def scripted_input(_prompt: str) -> str:
        prompt_ready.set()
        return ""

    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=scripted_input,
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )
    ansi_app._session.fetch_models = lambda: asyncio.sleep(0)  # type: ignore[method-assign]
    ansi_app._show_startup_info = lambda: asyncio.sleep(0)  # type: ignore[method-assign]

    running_loop = asyncio.get_running_loop()
    original_add_signal = running_loop.add_signal_handler

    def add_signal_handler_capturing(signal_number: int, callback: Any) -> None:
        if signal_number == signal_module.SIGINT:
            captured_handler["callback"] = callback
        original_add_signal(signal_number, callback)

    running_loop.add_signal_handler = add_signal_handler_capturing  # type: ignore[method-assign]
    try:
        run_task = asyncio.create_task(ansi_app.run_async())
        await prompt_ready.wait()
        await asyncio.sleep(0)  # let the app reach the blocking prompt read

        sigint_callback = captured_handler["callback"]
        sigint_callback()  # first Ctrl+C: warn + arm
        assert not ansi_app._should_exit
        assert "Press Ctrl+C twice" in output_buffer.getvalue()

        sigint_callback()  # second Ctrl+C: exit
        await asyncio.wait_for(run_task, timeout=5)
        assert ansi_app._should_exit
        assert "Exiting" in output_buffer.getvalue()
    finally:
        running_loop.add_signal_handler = original_add_signal  # type: ignore[method-assign]
        ansi_app._events.unsubscribe_all()
        ansi_app._event_bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_ansi_app_collapsed_thoughts_default_and_thoughts_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sample_file = tmp_path / "context_note.txt"
    sample_file.write_text("important file note", encoding="utf-8")

    loader = _make_config_loader(tmp_path)
    assert loader.config.ui.mode == "ansi"

    scripted_inputs = iter(
        [
            "Explain @context_note.txt",
            "/thoughts",
            "Second turn with full thoughts",
            "/clear",
            "/quit",
        ]
    )
    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: next(scripted_inputs),
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )

    call_number = 0

    async def fake_stream_chat(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        nonlocal call_number
        call_number += 1
        if call_number == 1:
            yield ReasoningDeltaEvent(delta="\n\nHidden chain of thought details\n\n\n")
            yield TextDeltaEvent(delta="\n\n\n- **Note**: `important file note`.\n")
        else:
            yield ReasoningDeltaEvent(delta="\nVisible chain of thought details\n\n\n\n")
            yield TextDeltaEvent(delta="\n\nSecond answer.\n")
        yield UsageEvent(prompt_tokens=120, completion_tokens=18)
        yield DoneEvent(finish_reason="stop")
        yield TurnResult(
            text="Done",
            reasoning="Thought",
            tool_calls=[],
            finish_reason="stop",
        )

    ansi_app._session.llm.stream_chat = fake_stream_chat  # type: ignore[method-assign]
    ansi_app._session.fetch_models = lambda: asyncio.sleep(0)  # type: ignore[method-assign]

    await ansi_app.run_async()

    rendered_output = output_buffer.getvalue()
    # Turn 1: collapsed by default — detailed thought text is NOT dumped into scrollback
    assert "Hidden chain of thought details" not in rendered_output
    assert "💭 Thought (" in rendered_output
    # Inline markdown styled (no raw **Note**)
    assert "**Note**" not in rendered_output
    assert "important file note" in rendered_output
    # /thoughts toggled full mode for Turn 2 — detailed thought IS shown without 4-newline wall
    assert "Thought output: full." in rendered_output
    assert "💭 " in rendered_output
    assert "Visible chain of thought details" in rendered_output
    assert "\n\n\n\n" not in rendered_output
    assert "120 in / 18 out" in rendered_output


class _FakeTTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_ansi_tty_overwrites_transient_tool_line(tmp_path: Path) -> None:
    loader = _make_config_loader(tmp_path)
    tty_buffer = _FakeTTYBuffer()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=tty_buffer,
        history_path=tmp_path / "ansi_history",
    )
    try:
        ansi_app._on_tool_execution_started(
            ToolExecutionStartedEvent(tool_name="read", arguments='{"file_path": "README.md"}')
        )
        ansi_app._on_tool_result(
            ToolResultEvent(
                tool_call_id="call_read_1",
                name="read",
                content='{"showing_lines": "1-207", "total_lines": 207}',
                arguments='{"file_path": "README.md"}',
            )
        )
        raw_tty = tty_buffer.getvalue()
        assert "\r\x1b[2K" in raw_tty
        assert "✓" in raw_tty
        assert "[1-207] (207 lines)" in raw_tty
    finally:
        ansi_app._events.unsubscribe_all()
        ansi_app._event_bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_ansi_app_interactive_approvals_and_multiple_choice(tmp_path: Path) -> None:
    loader = _make_config_loader(tmp_path)
    answers = iter(["y", "n", "2"])
    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: next(answers),
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )
    bus = ansi_app._event_bus
    bus.set_event_loop(asyncio.get_running_loop())

    tool_responses: list[ToolConfirmationResponseEvent] = []
    edit_responses: list[EditApprovalEvent] = []
    choice_responses: list[MultipleChoiceResponseEvent] = []
    bus.subscribe(ToolConfirmationResponseEvent, tool_responses.append)
    bus.subscribe(EditApprovalEvent, edit_responses.append)
    bus.subscribe(MultipleChoiceResponseEvent, choice_responses.append)

    try:
        await ansi_app._on_tool_confirmation_request(
            ToolConfirmationRequestEvent(
                request_id="req-tool-1",
                tool_name="bash",
                arguments='{"command": "git status"}',
                reason="bash requires confirmation",
            )
        )
        await ansi_app._on_edit_proposal(
            EditProposalEvent(
                request_id="req-edit-1",
                file_path="example.py",
                diff="--- a/example.py\n+++ b/example.py\n+x = 1\n",
                new_content="x = 1\n",
            )
        )
        await ansi_app._on_multiple_choice_request(
            MultipleChoiceRequestEvent(
                request_id="req-mc-1",
                question="Choose target mode:",
                options=["tui", "ansi", "web"],
            )
        )
        await asyncio.sleep(0)

        assert len(tool_responses) == 1
        assert tool_responses[0].approved is True
        assert len(edit_responses) == 1
        assert edit_responses[0].approved is False
        assert len(choice_responses) == 1
        assert choice_responses[0].selected_option == "ansi"
    finally:
        await ansi_app._shutdown()


@pytest.mark.asyncio
async def test_ansi_app_write_append_python_exec_approvals(tmp_path: Path) -> None:
    """The three proposal handlers not covered above still publish via the shared flow."""
    loader = _make_config_loader(tmp_path)
    answers = iter(["y", "n", "y"])
    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: next(answers),
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )
    bus = ansi_app._event_bus
    bus.set_event_loop(asyncio.get_running_loop())

    write_responses: list[Any] = []
    append_responses: list[Any] = []
    exec_responses: list[Any] = []
    from dendrophis.events import AppendApprovalEvent, PythonExecApprovalEvent, WriteApprovalEvent

    bus.subscribe(WriteApprovalEvent, write_responses.append)
    bus.subscribe(AppendApprovalEvent, append_responses.append)
    bus.subscribe(PythonExecApprovalEvent, exec_responses.append)

    from dendrophis.events import AppendProposalEvent, PythonExecProposalEvent, WriteProposalEvent

    try:
        await ansi_app._on_write_proposal(
            WriteProposalEvent(request_id="req-write-1", file_path="new_file.py", content="x = 1\n")
        )
        await ansi_app._on_append_proposal(
            AppendProposalEvent(request_id="req-append-1", file_path="new_file.py", content="y = 2\n")
        )
        await ansi_app._on_python_exec_proposal(PythonExecProposalEvent(request_id="req-exec-1", code="print('hi')\n"))
        await asyncio.sleep(0)

        assert [event.approved for event in write_responses] == [True]
        assert [event.approved for event in append_responses] == [False]
        assert [event.approved for event in exec_responses] == [True]
        rendered = output_buffer.getvalue()
        assert "new_file.py" in rendered
        assert "print('hi')" in rendered
    finally:
        await ansi_app._shutdown()


def test_ansi_proposal_handlers_share_one_approval_flow() -> None:
    """Structural guard: the proposal handlers must not re-grow duplicated boilerplate."""
    import inspect

    from dendrophis.ui.ansi.app import AnsiApp

    for handler_name in (
        "_on_edit_proposal",
        "_on_write_proposal",
        "_on_append_proposal",
        "_on_python_exec_proposal",
    ):
        handler_source = inspect.getsource(getattr(AnsiApp, handler_name))
        assert "_request_approval" in handler_source, f"{handler_name} does not use the shared approval helper"
        assert "_approval_lock" not in handler_source, f"{handler_name} still takes the lock directly"
        assert "read_line" not in handler_source, f"{handler_name} still reads the answer directly"


def test_ansi_identical_parallel_tool_calls_pair_on_call_id(tmp_path: Path) -> None:
    """Two identical concurrent calls must not pop each other's in-flight entries.

    Name+argument string matching is ambiguous under parallel identical calls;
    tool_call_id pairing disambiguates them deterministically.
    """
    loader = _make_config_loader(tmp_path)
    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )
    try:
        ansi_app._on_tool_execution_started(
            ToolExecutionStartedEvent(
                tool_name="read",
                arguments='{"file_path": "README.md"}',
                tool_call_id="call_a",
            )
        )
        ansi_app._on_tool_execution_started(
            ToolExecutionStartedEvent(
                tool_name="read",
                arguments='{"file_path": "README.md"}',
                tool_call_id="call_b",
            )
        )
        ansi_app._on_tool_result(
            ToolResultEvent(
                tool_call_id="call_b",
                name="read",
                content="second result",
                arguments='{"file_path": "README.md"}',
            )
        )
        # Only call_a remains in flight after call_b's result lands.
        # (arg summaries are the formatted form, e.g. "README.md", not raw JSON)
        assert len(ansi_app._in_flight_tools) == 1
        assert ansi_app._in_flight_tools[0][2] == "call_a"
    finally:
        pass  # no shutdown needed; handlers are synchronous here


@pytest.mark.asyncio
async def test_ansi_recall_command_registered_and_forces_association(tmp_path: Path) -> None:
    """/recall must exist in the ANSI registry and reach Session.recall_memory."""
    from dendrophis.ui.ansi.commands import _COMMAND_LOOKUP

    assert "recall" in _COMMAND_LOOKUP, "/recall missing from ANSI slash registry"

    loader = _make_config_loader(tmp_path)
    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )
    recall_calls: list[str] = []

    class _SurfacedAssociation:
        memory_summary = "sticky latch regression"
        memory_content = "scroll-follow latch fix"

    class _RecallSession:
        association_generator = object()  # non-None gate check

        def recall_memory(self, trigger: str = "") -> _SurfacedAssociation | None:
            recall_calls.append(trigger)
            return _SurfacedAssociation()

    ansi_app._session = _RecallSession()  # type: ignore[assignment]
    try:
        await ansi_app._handle_slash_command("/recall some hint")
        assert recall_calls == ["some hint"]
        assert "sticky latch regression" in output_buffer.getvalue()
        await ansi_app._handle_slash_command("/recall")
        # Empty hint passes through raw; the orchestrator resolves it to the last user message.
        assert recall_calls == ["some hint", ""]
    finally:
        ansi_app._events.unsubscribe_all()
        ansi_app._event_bus.shutdown(wait=False)


def test_session_recall_memory_returns_surfaced_association() -> None:
    """Session.recall_memory must return the association so frontends can render it."""
    import inspect

    from dendrophis.session.session import Session

    return_annotation = inspect.signature(Session.recall_memory).return_annotation
    assert return_annotation not in (None, "None"), "recall_memory must return the surfaced association"


def test_tool_confirmation_preview_extracts_bash_and_python_bodies() -> None:
    """Preview extraction is a pure function: bash command / python code surface raw, others pretty JSON."""
    from dendrophis.ui.ansi.app import tool_confirmation_preview

    body, lexer = tool_confirmation_preview("bash", '{"command": "ls -la"}')
    assert body == "ls -la"
    assert lexer == "bash"

    body, lexer = tool_confirmation_preview("execute_code", '{"code": "print(1)"}')
    assert body == "print(1)"
    assert lexer == "python"

    body, lexer = tool_confirmation_preview("read", '{"file_path": "x.py"}')
    assert lexer == "json"
    assert '"file_path"' in body  # pretty-printed, not raw

    body, lexer = tool_confirmation_preview("read", "not json at all")
    assert body == "not json at all"  # malformed JSON falls back to the raw arguments
    assert lexer == "json"


def test_ansi_stream_state_owns_stream_flags(tmp_path: Path) -> None:
    """Streaming render state lives in one _StreamState object, not loose app flags."""
    from dendrophis.ui.ansi.app import AnsiApp, _StreamMode, _StreamState

    loader = _make_config_loader(tmp_path)
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=io.StringIO(),
        history_path=tmp_path / "ansi_history",
    )
    assert isinstance(ansi_app._stream_state, _StreamState)
    assert ansi_app._stream_state.mode is _StreamMode.IDLE
    # The old loose flags must be gone, not duplicated alongside the state object.
    for retired_flag in ("_stream_mode", "_had_activity_before_text", "_pending_reasoning_newlines"):
        assert not hasattr(ansi_app, retired_flag), f"{retired_flag} still lives on the app"


def test_ansi_tool_result_without_call_id_falls_back_to_string_match(tmp_path: Path) -> None:
    """Legacy emitters without tool_call_id still pop the newest matching entry."""
    loader = _make_config_loader(tmp_path)
    output_buffer = io.StringIO()
    ansi_app = AnsiApp(
        config_loader=loader,
        input_fn=lambda _prompt: "/quit",
        output_stream=output_buffer,
        history_path=tmp_path / "ansi_history",
    )
    ansi_app._on_tool_execution_started(ToolExecutionStartedEvent(tool_name="bash", arguments='{"command": "ls"}'))
    ansi_app._on_tool_result(ToolResultEvent(tool_call_id="", name="bash", content="ok", arguments='{"command": "ls"}'))
    assert ansi_app._in_flight_tools == []


def test_ansi_markdown_streamer_handles_bold_after_math_star_and_nested_code() -> None:
    """Streaming bold after a single '*' or wrapping inline `code` must not emit raw '**'."""
    streamer = AnsiMarkdownStreamer(enabled=True)
    streamed_chunks = [
        "Compute 2 * 3 and ",
        "**bold ",
        "label**",
        " plus ",
        "**outer `code` ",
        "inner**",
        "\n",
    ]
    rendered = "".join(streamer.feed(chunk) for chunk in streamed_chunks) + streamer.flush()
    assert "2 * 3" in rendered
    assert f"{BOLD}bold label{RESET}" in rendered
    assert f"{BOLD}outer {CYAN}code{RESET} inner{RESET}" in rendered
    assert "**" not in rendered
