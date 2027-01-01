"""Settings UI schema — single source of truth for field definitions, coercion rules, and layout.

This module captures what the settings UI needs to know about each configuration field:
- Where it lives in the nested config dict (key_path)
- What widget type to use (INPUT, SELECT, SWITCH, SLIDER, TEXT_LIST)
- What options are available (for SELECT widgets)
- How to coerce the widget's string value back to a typed config value

The schema drives both form generation (which widgets to create) and serialization
(how to parse widget values back into the raw config dict).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from enum import Enum
from typing import Any


class WidgetKind(Enum):
    """Widget type for a configuration field."""

    INPUT = "input"  # Text input (string)
    PASSWORD = "password"  # Masked text input (secrets like API keys)
    SELECT = "select"  # Dropdown select (string value)
    SWITCH = "switch"  # Toggle switch (bool value)
    SLIDER = "slider"  # Numeric slider (int value)
    TEXT_LIST = "text_list"  # Comma-separated text list
    CHECKBOX_GRID = "checkbox_grid"  # Grid of checkboxes (one boolean per registry entry)
    COLOR_INPUT = "color_input"  # Hex color input with live swatch preview and picker modal


@dataclasses.dataclass(frozen=True)
class FieldSpec:
    """Specification for a single configuration field."""

    key_path: tuple[str, ...]  # Path in nested config dict, e.g. ("llm", "max_tokens")
    label: str  # Display label
    widget: WidgetKind  # Widget type to use
    options: tuple[tuple[str, str], ...] = ()  # Display/value pairs for SELECT
    parse: Callable[[str], Any] | None = None  # String -> typed value (None = keep as string)

    @property
    def widget_id(self) -> str:
        """Unique widget ID derived from key path."""
        return "_".join(self.key_path)


@dataclasses.dataclass(frozen=True)
class GroupSpec:
    """A named group of fields with optional column layout."""

    title: str  # Group title shown in UI
    fields: list[FieldSpec]  # Fields in this group
    columns: int = 1  # Number of layout columns (1 or 2)

    def iterate_fields(self) -> list[FieldSpec]:
        """Flatten fields if nested (for future expansion)."""
        return self.fields


@dataclasses.dataclass(frozen=True)
class TabSpec:
    """A top-level tab in the settings screen."""

    id: str  # Tab identifier (used in TabbedContent)
    title: str  # Display title
    groups: list[GroupSpec]  # Groups shown in this tab


def parse_int(value: str) -> int | None:
    """Parse string to int, return None if empty."""
    value = value.strip()
    return int(value) if value else None


def parse_float(value: str) -> float | None:
    """Parse string to float, return None if empty."""
    value = value.strip()
    return float(value) if value else None


def parse_bool(value: str) -> bool:
    """Parse string to bool (Select widget returns "True"/"False")."""
    return value.strip() == "True"


def parse_comma_list(value: str) -> list[str]:
    """Parse comma-separated string to list."""
    if not value.strip():
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_str_no_none(value: str) -> str | None:
    """Parse string, returning None for 'None' sentinel."""
    return None if value.strip() == "None" else (value if value else None)


SETTINGS_SCHEMA: list[TabSpec] = [
    TabSpec(
        id="tab-llm",
        title="LLM",
        groups=[
            GroupSpec(
                title="API Connection & Model",
                columns=2,
                fields=[
                    FieldSpec(("llm", "base_url"), "Base URL", WidgetKind.INPUT),
                    FieldSpec(("llm", "api_key"), "API Key", WidgetKind.PASSWORD),
                    FieldSpec(("llm", "model"), "Model", WidgetKind.INPUT),
                    FieldSpec(("llm", "code_writer_model"), "Code Writer Model Override", WidgetKind.INPUT),
                    FieldSpec(("llm", "code_reviewer_model"), "Code Reviewer Model Override", WidgetKind.INPUT),
                ],
            ),
            GroupSpec(
                title="Reasoning & Tooling",
                columns=2,
                fields=[
                    FieldSpec(
                        ("llm", "reasoning_effort"),
                        "Reasoning Effort",
                        WidgetKind.SELECT,
                        options=(
                            ("Default", "None"),
                            ("low", "low"),
                            ("medium", "medium"),
                            ("high", "high"),
                            ("xhigh", "xhigh"),
                            ("none (off)", "none"),
                        ),
                        parse=parse_str_no_none,
                    ),
                    FieldSpec(
                        ("llm", "thinking_start_mode"),
                        "Thinking Start Mode",
                        WidgetKind.SELECT,
                        options=(("Auto-detect", "None"), ("Text", "text"), ("Thinking", "thinking")),
                        parse=parse_str_no_none,
                    ),
                    FieldSpec(
                        ("llm", "preserve_reasoning"),
                        "Preserve Reasoning in Context",
                        WidgetKind.SELECT,
                        options=(("Always", "always"), ("Current Turn Only", "current"), ("Never", "never")),
                    ),
                    FieldSpec(
                        ("llm", "tool_mode"),
                        "Tool Format Mode",
                        WidgetKind.SELECT,
                        options=(("Auto-detect", "auto"), ("Native", "native"), ("XML injection", "xml")),
                    ),
                    FieldSpec(
                        ("llm", "use_responses_api"),
                        "Use Responses API",
                        WidgetKind.SELECT,
                        options=(("Default (None)", "None"), ("True", "True"), ("False", "False")),
                    ),
                    FieldSpec(
                        ("llm", "continuation_nudge"),
                        "Continuation Nudge",
                        WidgetKind.SELECT,
                        options=(("Disabled", "False"), ("Enabled", "True")),
                        parse=parse_bool,
                    ),
                ],
            ),
            GroupSpec(
                title="Generation Parameters",
                columns=2,
                fields=[
                    FieldSpec(("llm", "max_tokens"), "Max Tokens", WidgetKind.INPUT, parse=parse_int),
                    FieldSpec(("llm", "temperature"), "Temperature", WidgetKind.INPUT, parse=parse_float),
                    FieldSpec(("llm", "top_k"), "Top K (optional)", WidgetKind.INPUT, parse=parse_int),
                    FieldSpec(("llm", "top_p"), "Top P (optional)", WidgetKind.INPUT, parse=parse_float),
                    FieldSpec(("llm", "min_p"), "Min P (optional)", WidgetKind.INPUT, parse=parse_float),
                    FieldSpec(("llm", "context_limit"), "Context Limit", WidgetKind.SLIDER),
                    FieldSpec(("llm", "timeout"), "Timeout", WidgetKind.INPUT, parse=parse_float),
                    FieldSpec(
                        ("llm", "repetition_penalty"),
                        "Repetition Penalty (optional)",
                        WidgetKind.INPUT,
                        parse=parse_float,
                    ),
                    FieldSpec(
                        ("llm", "compaction_threshold"),
                        "Compaction Threshold",
                        WidgetKind.INPUT,
                        parse=parse_float,
                    ),
                ],
            ),
            GroupSpec(
                title="Penalties & Sequences",
                columns=2,
                fields=[
                    FieldSpec(("llm", "presence_penalty"), "Presence Penalty", WidgetKind.INPUT, parse=parse_float),
                    FieldSpec(("llm", "frequency_penalty"), "Frequency Penalty", WidgetKind.INPUT, parse=parse_float),
                    FieldSpec(
                        ("llm", "stop"),
                        "Stop Sequences (comma-separated)",
                        WidgetKind.TEXT_LIST,
                        parse=parse_comma_list,
                    ),
                    FieldSpec(("llm", "prompt_cache_key"), "Prompt Cache Key Override", WidgetKind.INPUT),
                ],
            ),
            GroupSpec(
                title="Visual VLM Optimizations (Opt-in)",
                columns=2,
                fields=[
                    FieldSpec(
                        ("llm", "visual_system_prompt"),
                        "Visual System Prompt",
                        WidgetKind.SELECT,
                        options=(("Disabled", "False"), ("Enabled", "True")),
                        parse=parse_bool,
                    ),
                    FieldSpec(
                        ("llm", "visual_compaction"),
                        "Visual Compaction",
                        WidgetKind.SELECT,
                        options=(("Disabled", "False"), ("Enabled", "True")),
                        parse=parse_bool,
                    ),
                    FieldSpec(
                        ("llm", "visual_tool_results"),
                        "Visual Tool Results",
                        WidgetKind.SELECT,
                        options=(("Disabled", "False"), ("Enabled", "True")),
                        parse=parse_bool,
                    ),
                    FieldSpec(
                        ("llm", "visual_user_prompts"),
                        "Visual User Prompts",
                        WidgetKind.SELECT,
                        options=(("Disabled", "False"), ("Enabled", "True")),
                        parse=parse_bool,
                    ),
                    FieldSpec(
                        ("llm", "visual_threshold_chars"), "Visual Threshold (chars)", WidgetKind.INPUT, parse=parse_int
                    ),
                ],
            ),
        ],
    ),
    TabSpec(
        id="tab-ui",
        title="UI & Panels",
        groups=[
            GroupSpec(
                title="General UI Layout",
                columns=2,
                fields=[
                    FieldSpec(
                        ("ui", "mode"),
                        "Interface Mode",
                        WidgetKind.SELECT,
                        options=(("Textual TUI", "tui"), ("ANSI Scrollback", "ansi")),
                    ),
                    # ui.theme is set via the /theme picker (validated against
                    # available themes); raw YAML editing remains as fallback.
                    FieldSpec(("ui", "scrollback_limit"), "Scrollback Limit", WidgetKind.INPUT, parse=parse_int),
                    FieldSpec(
                        ("ui", "sidebar", "position"),
                        "Sidebar Position",
                        WidgetKind.SELECT,
                        options=(("Left", "left"), ("Right", "right"), ("Disabled", "disabled")),
                    ),
                    FieldSpec(("ui", "sidebar", "width"), "Sidebar Width", WidgetKind.INPUT, parse=parse_int),
                ],
            ),
            GroupSpec(
                title="Sidebar Panels",
                columns=1,  # Rendered as a checkbox grid (one per registered panel)
                fields=[
                    FieldSpec(("ui", "sidebar", "panels"), "Sidebar Panels", WidgetKind.CHECKBOX_GRID),
                ],
            ),
            GroupSpec(
                title="UI Custom Colors",
                columns=2,
                fields=[
                    FieldSpec(("ui", "colors", "primary"), "Primary Color", WidgetKind.COLOR_INPUT),
                    FieldSpec(("ui", "colors", "secondary"), "Secondary Color", WidgetKind.COLOR_INPUT),
                    FieldSpec(("ui", "colors", "success"), "Success Color", WidgetKind.COLOR_INPUT),
                    FieldSpec(("ui", "colors", "warning"), "Warning Color", WidgetKind.COLOR_INPUT),
                    FieldSpec(("ui", "colors", "danger"), "Danger Color", WidgetKind.COLOR_INPUT),
                    FieldSpec(("ui", "colors", "surface"), "Surface Color", WidgetKind.COLOR_INPUT),
                    FieldSpec(("ui", "colors", "text"), "Text Color", WidgetKind.COLOR_INPUT),
                    FieldSpec(("ui", "colors", "neutral"), "Neutral Color", WidgetKind.COLOR_INPUT),
                ],
            ),
        ],
    ),
    TabSpec(
        id="tab-caching",
        title="Caching",
        groups=[
            GroupSpec(
                title="Cache Control Toggles",
                columns=2,
                fields=[
                    FieldSpec(("caching", "enabled"), "Enabled", WidgetKind.SWITCH),
                    FieldSpec(("caching", "tier1_system_prompt"), "Cache System Prompt", WidgetKind.SWITCH),
                    FieldSpec(("caching", "tier1_tool_definitions"), "Cache Tools", WidgetKind.SWITCH),
                    FieldSpec(("caching", "tier2_file_blocks"), "Cache Files", WidgetKind.SWITCH),
                    FieldSpec(("caching", "tier2_project_understanding"), "Cache Project Context", WidgetKind.SWITCH),
                    FieldSpec(("caching", "tier3_on_compaction"), "Cache on Compaction Checkpoint", WidgetKind.SWITCH),
                    FieldSpec(("caching", "pr_enabled"), "Primer Feature Enabled", WidgetKind.SWITCH),
                ],
            ),
            GroupSpec(
                title="Stable Thresholds",
                columns=2,
                fields=[
                    FieldSpec(
                        ("caching", "tier2_file_blocks_stable_turns"),
                        "File Caching Stable Turns",
                        WidgetKind.INPUT,
                        parse=parse_int,
                    ),
                    FieldSpec(
                        ("caching", "tier2_project_understanding_min_turns"),
                        "Project Context Min Turns",
                        WidgetKind.INPUT,
                        parse=parse_int,
                    ),
                ],
            ),
        ],
    ),
    TabSpec(
        id="tab-general-tools",
        title="General & Tools",
        groups=[
            GroupSpec(
                title="Root Config Paths",
                columns=2,
                fields=[
                    FieldSpec(("memory_db",), "Memory DB Path", WidgetKind.INPUT),
                    FieldSpec(("debug_log",), "Debug Log Path", WidgetKind.INPUT),
                    FieldSpec(
                        ("sessions", "session_retention_days"),
                        "Session Retention (days, 0 = keep forever)",
                        WidgetKind.INPUT,
                        parse=parse_int,
                    ),
                ],
            ),
            GroupSpec(
                title="Subagents",
                columns=2,
                fields=[
                    FieldSpec(
                        ("subagents", "orchestrator_mode"),
                        "Orchestrator Mode (delegate via subagents)",
                        WidgetKind.SWITCH,
                    ),
                    FieldSpec(
                        ("subagents", "reasoning_effort"),
                        "Subagent Reasoning Effort",
                        WidgetKind.SELECT,
                        options=[
                            ("Inherit Main Model", "None"),
                            ("Low (Recommended)", "low"),
                            ("Medium", "medium"),
                            ("High", "high"),
                            ("None (Disabled)", "none"),
                        ],
                    ),
                    FieldSpec(
                        ("subagents", "background"),
                        "Background Concurrency (0 = synchronous)",
                        WidgetKind.INPUT,
                        parse=parse_int,
                    ),
                    FieldSpec(
                        ("subagents", "timeout"),
                        "Synchronous Timeout (seconds, 0 = none)",
                        WidgetKind.INPUT,
                        parse=parse_float,
                    ),
                    FieldSpec(
                        ("subagents", "orchestrator_prompt"),
                        "Orchestrator Prompt Addendum (appended when Orchestrator Mode is on)",
                        WidgetKind.INPUT,
                    ),
                ],
            ),
            GroupSpec(
                title="Memory Embeddings (OpenAI-compatible)",
                columns=2,
                fields=[
                    FieldSpec(("memory", "base_url"), "Embeddings Base URL", WidgetKind.INPUT),
                    FieldSpec(("memory", "api_key"), "Embeddings API Key", WidgetKind.PASSWORD),
                    FieldSpec(("memory", "model"), "Embedding Model", WidgetKind.INPUT),
                    FieldSpec(("memory", "dimension"), "Embedding Dimension", WidgetKind.INPUT, parse=parse_int),
                    FieldSpec(
                        ("memory", "association_min_interval"),
                        "Association Min Interval (turns)",
                        WidgetKind.INPUT,
                        parse=parse_int,
                    ),
                    FieldSpec(
                        ("memory", "association_max_interval"),
                        "Association Max Interval (turns)",
                        WidgetKind.INPUT,
                        parse=parse_int,
                    ),
                ],
            ),
            GroupSpec(
                title="Tools Execution Limits",
                columns=2,
                fields=[
                    FieldSpec(
                        ("tools", "max_consecutive_failures"),
                        "Max Consecutive Failures",
                        WidgetKind.INPUT,
                        parse=parse_int,
                    ),
                    FieldSpec(("tools", "parallel_tools"), "Allow Parallel Execution", WidgetKind.SWITCH),
                    FieldSpec(
                        ("tools", "os_sandbox"),
                        "OS Kernel Sandbox (Seatbelt / bwrap)",
                        WidgetKind.SWITCH,
                    ),
                ],
            ),
        ],
    ),
    TabSpec(
        id="tab-permissions",
        title="Permissions",
        groups=[
            # Note: per-tool and per-bash-category permission selects are dynamic
            # (generated from the runtime tool registry and CommandCategory enum)
            # and are built by the screen, not the schema. Only the static global
            # limits live here.
            GroupSpec(
                title="Global Permission Limits",
                columns=2,
                fields=[
                    FieldSpec(
                        ("permissions", "allowed_tools"),
                        "Allowed Tools",
                        WidgetKind.INPUT,
                        parse=parse_comma_list,
                    ),
                    FieldSpec(
                        ("permissions", "bash", "allowed_categories"),
                        "Allowed Bash Categories",
                        WidgetKind.INPUT,
                        parse=parse_comma_list,
                    ),
                ],
            ),
        ],
    ),
]


def get_field_by_id(schema: list[TabSpec], widget_id: str) -> FieldSpec | None:
    """Find a field spec by its widget ID."""
    for tab in schema:
        for group in tab.groups:
            for field in group.fields:
                if field.widget_id == widget_id:
                    return field
    return None


def iter_fields(schema: list[TabSpec]):
    """Iterate over all fields in the schema."""
    for tab in schema:
        for group in tab.groups:
            yield from group.fields
