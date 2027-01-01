"""Tests for shared Web/TUI permission presets."""

from __future__ import annotations

from dendrophis.permissions.presets import (
    PERMISSION_PRESETS,
    resolve_preset_decisions,
    serialize_presets,
)
from dendrophis.tools.bash_sandbox import CommandCategory

_SAMPLE_TOOLS = [
    "read",
    "list_dir",
    "glob",
    "ripgrep",
    "write",
    "edit",
    "edit_function",
    "append",
    "patch",
    "execute_code",
    "bash",
    "delete_memory",
    "invoke_subagent",
    "subagents",
    "kill_subagent",
    "search_memory",
]

_ALL_CATEGORIES = [category.value for category in CommandCategory]


def test_allow_all_allows_everything_except_system_destructive() -> None:
    tool_decisions, category_decisions = resolve_preset_decisions("allow_all", _SAMPLE_TOOLS, _ALL_CATEGORIES)
    assert all(decision == "allow" for decision in tool_decisions.values())
    assert category_decisions["system_destructive"] == "deny"
    assert all(
        decision == "auto"
        for category_name, decision in category_decisions.items()
        if category_name != "system_destructive"
    )


def test_subagent_first_blocks_direct_edits_and_keeps_view_and_subagent_tools() -> None:
    tool_decisions, category_decisions = resolve_preset_decisions("subagent_first", _SAMPLE_TOOLS, _ALL_CATEGORIES)
    for blocked_tool in ("write", "edit", "edit_function", "append", "patch", "execute_code"):
        assert tool_decisions[blocked_tool] == "deny"
    for allowed_tool in ("read", "list_dir", "glob", "ripgrep", "invoke_subagent", "subagents", "kill_subagent"):
        assert tool_decisions[allowed_tool] == "allow"
    assert tool_decisions["delete_memory"] == "confirm"
    assert category_decisions["system_destructive"] == "deny"
    assert category_decisions["filesystem_write"] == "deny"
    assert category_decisions["filesystem_delete"] == "deny"
    assert category_decisions["filesystem_permission"] == "deny"
    assert category_decisions["filesystem_read"] == "auto"
    assert category_decisions["git"] == "auto"
    assert category_decisions["environment"] == "auto"


def test_balanced_confirms_bash_and_delete_memory() -> None:
    tool_decisions, category_decisions = resolve_preset_decisions("balanced", _SAMPLE_TOOLS, _ALL_CATEGORIES)
    assert tool_decisions["bash"] == "confirm"
    assert tool_decisions["delete_memory"] == "confirm"
    assert tool_decisions["read"] == "allow"
    assert tool_decisions["write"] == "allow"
    assert category_decisions["filesystem_read"] == "auto"
    assert category_decisions["system_destructive"] == "deny"


def test_serialize_presets_matches_tuple() -> None:
    serialized = serialize_presets()
    assert [entry["id"] for entry in serialized] == [preset.preset_id for preset in PERMISSION_PRESETS]
    assert all(entry["label"] and entry["description"] for entry in serialized)
