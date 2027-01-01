"""Built-in permission presets shared by Web and TUI settings screens."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PermissionPreset:
    """Declarative mapping for a one-click permission preset."""

    preset_id: str
    label: str
    description: str
    default_tool: str
    tool_overrides: dict[str, str] = field(default_factory=dict)
    default_category: str = "confirm"
    category_overrides: dict[str, str] = field(default_factory=dict)


PERMISSION_PRESETS: tuple[PermissionPreset, ...] = (
    PermissionPreset(
        preset_id="allow_all",
        label="Allow All",
        description="Auto-approve all tools and bash categories except system_destructive (kept denied).",
        default_tool="allow",
        tool_overrides={},
        default_category="auto",
        category_overrides={
            "system_destructive": "deny",
        },
    ),
    PermissionPreset(
        preset_id="subagent_first",
        label="Subagent-First",
        description=(
            "Deny direct edit/write/exec tools for the orchestrator so edits go through subagents; "
            "keep viewing, search, subagent, memory, and read-only bash commands allowed."
        ),
        default_tool="allow",
        tool_overrides={
            "write": "deny",
            "edit": "deny",
            "edit_function": "deny",
            "append": "deny",
            "patch": "deny",
            "execute_code": "deny",
            "delete_memory": "confirm",
        },
        default_category="confirm",
        category_overrides={
            "filesystem_read": "auto",
            "git": "auto",
            "environment": "auto",
            "system_destructive": "deny",
            "filesystem_write": "deny",
            "filesystem_delete": "deny",
            "filesystem_permission": "deny",
        },
    ),
    PermissionPreset(
        preset_id="balanced",
        label="Balanced",
        description="Allow read/search/edit tools; confirm bash and delete_memory; deny system_destructive.",
        default_tool="allow",
        tool_overrides={
            "bash": "confirm",
            "delete_memory": "confirm",
        },
        default_category="confirm",
        category_overrides={
            "filesystem_read": "auto",
            "system_destructive": "deny",
        },
    ),
)

PERMISSION_PRESETS_BY_ID: dict[str, PermissionPreset] = {preset.preset_id: preset for preset in PERMISSION_PRESETS}


def resolve_preset_decisions(
    preset_id: str,
    tool_names: list[str],
    category_names: list[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Expand a preset into effective per-tool and per-category decision maps."""
    preset = PERMISSION_PRESETS_BY_ID[preset_id]
    tool_decisions = {tool_name: preset.tool_overrides.get(tool_name, preset.default_tool) for tool_name in tool_names}
    category_decisions = {
        category_name: preset.category_overrides.get(category_name, preset.default_category)
        for category_name in category_names
    }
    return tool_decisions, category_decisions


def serialize_presets() -> list[dict[str, Any]]:
    """Return JSON-serializable preset definitions for the web settings UI."""
    return [
        {
            "id": preset.preset_id,
            "label": preset.label,
            "description": preset.description,
            "default_tool": preset.default_tool,
            "tool_overrides": dict(preset.tool_overrides),
            "default_category": preset.default_category,
            "category_overrides": dict(preset.category_overrides),
        }
        for preset in PERMISSION_PRESETS
    ]
