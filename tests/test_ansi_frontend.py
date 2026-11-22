"""Tests for the scrollback-native ANSI terminal frontend."""

from __future__ import annotations

import asyncio
import io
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
    TurnResult,
    UsageEvent,
)
from dendrophis.ui.ansi.app import AnsiApp, _StreamTagFilter
from dendrophis.ui.ansi.input_reader import AnsiInputReader, resolve_at_file_references
from dendrophis.ui.ansi.styles import format_ansi_tool_summary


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


def test_format_ansi_tool_summary() -> None:
    assert format_ansi_tool_summary("bash", '{"command": "pytest -q"}') == "pytest -q"
    ripgrep_summary = format_ansi_tool_summary("ripgrep", '{"pattern": "AnsiApp", "path": "dendrophis"}')
    assert ripgrep_summary == "AnsiApp in dendrophis"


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


def test_resolve_at_file_references(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    sample_file = tmp_path / "notes.txt"
    sample_file.write_text("hello context", encoding="utf-8")

    resolved = resolve_at_file_references("Please inspect @notes.txt and @missing.txt")
    assert resolved == [Path("notes.txt")]


@pytest.mark.asyncio
async def test_ansi_app_repl_streaming_commands_and_file_attach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sample_file = tmp_path / "context_note.txt"
    sample_file.write_text("important file note", encoding="utf-8")

    loader = _make_config_loader(tmp_path)
    assert loader.config.ui.mode == "ansi"

    scripted_inputs = iter(
        [
            "/help",
            "/status",
            "Explain @context_note.txt",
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

    async def fake_stream_chat(*_args: Any, **_kwargs: Any) -> AsyncIterator[Any]:
        yield ReasoningDeltaEvent(delta="Checking attached file...")
        yield TextDeltaEvent(delta="The note says: important file note.")
        yield UsageEvent(prompt_tokens=120, completion_tokens=18)
        yield DoneEvent(finish_reason="stop")
        yield TurnResult(
            text="The note says: important file note.",
            reasoning="Checking attached file...",
            tool_calls=[],
            finish_reason="stop",
        )

    ansi_app._session.llm.stream_chat = fake_stream_chat  # type: ignore[method-assign]
    ansi_app._session.fetch_models = lambda: asyncio.sleep(0)  # type: ignore[method-assign]

    await ansi_app.run_async()

    rendered_output = output_buffer.getvalue()
    assert "Dendrophis" in rendered_output
    assert "/status" in rendered_output
    assert "Attached @context_note.txt" in rendered_output
    assert "Checking attached file..." in rendered_output
    assert "The note says: important file note." in rendered_output
    assert "120 in / 18 out" in rendered_output
    assert "Context cleared" in rendered_output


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
