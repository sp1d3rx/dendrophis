"""Tests for tool arguments formatting in UI components."""

from __future__ import annotations

import json

import pytest

from dendrophis.ui.widgets.chat.formatting import _format_tool_args

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_tools,
    pytest.mark.subsystem_ui,
]


def test_format_tool_args_bash() -> None:
    arguments_json = json.dumps({"command": "pytest tests/"})
    formatted_result = _format_tool_args("bash", arguments_json)
    assert "[cyan]pytest tests/[/cyan]" in formatted_result


def test_format_tool_args_search_memory_with_query_and_tags() -> None:
    arguments_json = json.dumps({"query": "architectural conventions", "tags": ["architecture", "design"]})
    formatted_result = _format_tool_args("search_memory", arguments_json)
    assert "[cyan]architectural conventions[/cyan]" in formatted_result
    assert "[dim](architecture, design)[/dim]" in formatted_result


def test_format_tool_args_search_memory_tags_only() -> None:
    arguments_json = json.dumps({"tags": ["convention"]})
    formatted_result = _format_tool_args("search_memory", arguments_json)
    assert "[dim](convention)[/dim]" in formatted_result


def test_format_tool_args_search_memory_empty_query() -> None:
    arguments_json = json.dumps({"query": "", "tag": "project-rule"})
    formatted_result = _format_tool_args("search_memory", arguments_json)
    assert "[dim](project-rule)[/dim]" in formatted_result


def test_format_tool_args_search_memory_limit_only() -> None:
    arguments_json = json.dumps({"limit": 5})
    formatted_result = _format_tool_args("search_memory", arguments_json)
    assert "[dim]limit: 5[/dim]" in formatted_result


def test_format_tool_args_read_file() -> None:
    arguments_json = json.dumps({"file_path": "dendrophis/ui/widgets/chat_view.py", "offset": 1, "limit": 100})
    formatted_result = _format_tool_args("read_file", arguments_json)
    assert "chat_view.py" in formatted_result
    assert "[1:100]" in formatted_result


def test_format_tool_args_unknown_tool_key_value_fallback() -> None:
    arguments_json = json.dumps({"custom_key": "custom_value", "number_setting": 42})
    formatted_result = _format_tool_args("unknown_custom_tool", arguments_json)
    assert "[dim]custom_key=[/dim][cyan]custom_value[/cyan]" in formatted_result
    assert "[dim]number_setting=[/dim][cyan]42[/cyan]" in formatted_result


def test_format_tool_args_empty_arguments() -> None:
    formatted_result = _format_tool_args("search_memory", "")
    assert formatted_result == ""
    formatted_result_empty_object = _format_tool_args("search_memory", "{}")
    assert formatted_result_empty_object == ""


def test_format_tool_args_escapes_json_array_brackets() -> None:
    """Raw [ in a value derails Textual's markup parser and leaks closing tags."""
    arguments_json = json.dumps({"files": ["dendrophis/session/primer.py", "dendrophis/memory/project.py"]})
    formatted_result = _format_tool_args("save_memory", arguments_json)
    assert "\\[" in formatted_result
    # Every bracket inside the styled value must be escaped so the parser
    # never mistakes value content for a tag.
    value_segment = formatted_result.split("[cyan]", 1)[1].rsplit("[/cyan]", 1)[0]
    assert "[" not in value_segment.replace("\\[", "")
    assert "]" not in value_segment.replace("\\]", "")


def test_format_tool_args_trailing_backslash_does_not_swallow_close_tag() -> None:
    """A value ending in backslash would escape the following '[', leaking the tag."""
    arguments_json = json.dumps({"command": "echo hi\\"})
    formatted_result = _format_tool_args("bash", arguments_json)
    assert formatted_result.endswith("[/cyan]")
    # The backslash must not sit directly before the closing tag's bracket.
    assert "\\[" not in formatted_result.split("[/cyan]")[-1]
    closing_tag_index = formatted_result.index("[/cyan]")
    assert formatted_result[closing_tag_index - 1] != "\\"
