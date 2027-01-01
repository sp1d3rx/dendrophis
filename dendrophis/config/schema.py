"""Config schema — plain dataclasses, no pydantic.

Each config model carries a `from_dict` constructor (via the ConfigModel
mixin) that builds an instance from a raw YAML mapping: unknown keys are
ignored so config files can carry forward-looking settings, and nested
models are coerced recursively through the field annotations.
"""

from __future__ import annotations

import dataclasses
import types
from dataclasses import dataclass, field
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


def _allows_none(target: Any) -> bool:
    """Return True when None is a valid value for the resolved type annotation."""
    if target is Any or target is type(None):
        return True
    origin = get_origin(target)
    if origin is Union or origin is types.UnionType:
        return type(None) in get_args(target)
    return False


def _coerce_value(value: Any, target: Any) -> Any:
    """Coerce a raw YAML value to the shape named by a resolved field annotation."""
    if value is None:
        return None

    origin = get_origin(target)

    if origin is Union or origin is types.UnionType:
        members = [member for member in get_args(target) if member is not type(None)]
        if len(members) == 1:
            return _coerce_value(value, members[0])
        return value

    if origin is list:
        (item_hint,) = get_args(target)
        if isinstance(value, str):
            raw_items = [part.strip() for part in value.split(",") if part.strip()]
            return [_coerce_value(element, item_hint) for element in raw_items]
        if isinstance(value, (list, tuple)):
            return [_coerce_value(element, item_hint) for element in value]
        return []

    if origin is dict:
        if not isinstance(value, dict):
            return {}
        _, value_hint = get_args(target)
        coerced_mapping: dict[Any, Any] = {}
        for key, entry_value in value.items():
            if entry_value is None and not _allows_none(value_hint):
                raise ValueError(f"Null value not allowed for mapping entry {key!r}")
            coerced_mapping[key] = _coerce_value(entry_value, value_hint)
        return coerced_mapping

    if dataclasses.is_dataclass(target) and isinstance(target, type):
        if isinstance(value, dict):
            return from_dict(target, value)
        if isinstance(value, target):
            return value
        raise ValueError(f"Expected mapping for {target.__name__}, got {type(value).__name__}")

    return value


# Default fnmatch filters for caching.primer_exclude_patterns: keep test
# suites out of the primer manifest. Patterns match the full project-relative
# path or just the basename (see dendrophis.memory.project._matches_any_pattern).
DEFAULT_PRIMER_EXCLUDE_PATTERNS: list[str] = [
    "tests/*",
    "*/tests/*",
    "test_*.py",
    "conftest.py",
]


def from_dict(cls: type, mapping: dict[str, Any]) -> Any:
    """Build a ConfigModel subclass from a raw mapping, ignoring unknown keys."""
    if not isinstance(mapping, dict):
        return cls()
    hints = get_type_hints(cls)
    known_kwargs: dict[str, Any] = {}
    for field_entry in dataclasses.fields(cls):
        if field_entry.name not in mapping:
            continue
        raw_field_value = mapping[field_entry.name]
        field_hint = hints[field_entry.name]
        if raw_field_value is None and not _allows_none(field_hint):
            continue
        known_kwargs[field_entry.name] = _coerce_value(raw_field_value, field_hint)
    return cls(**known_kwargs)


class ConfigModel:
    """Mixin giving any dataclass a from_dict() constructor for raw YAML data."""

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> Any:
        """Build an instance from a raw mapping, ignoring unknown keys."""
        return from_dict(cls, mapping)


# Fields on LLMConfig that belong to an individual model rather than the
# provider connection (base_url / api_key / favorites / subagent overrides).
# Preserved per model ID under llm.model_settings so switching models restores
# each model's working sampling, context, reasoning, and tool parameters.
PER_MODEL_LLM_KEYS: tuple[str, ...] = (
    "max_tokens",
    "temperature",
    "top_k",
    "top_p",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
    "frequency_penalty",
    "context_limit",
    "compaction_threshold",
    "timeout",
    "stop",
    "reasoning_effort",
    "thinking_start_mode",
    "preserve_reasoning",
    "tool_mode",
    "use_responses_api",
    "continuation_nudge",
    "visual_system_prompt",
    "visual_compaction",
    "visual_tool_results",
    "visual_user_prompts",
    "visual_threshold_chars",
)


@dataclass
class LLMConfig(ConfigModel):
    """LLM provider connection and generation settings."""

    base_url: str = ""
    api_key: str = ""
    model: str = ""
    # Favorite model IDs: pinned to the top of model pickers (TUI and /model)
    favorite_models: list[str] = field(default_factory=list)
    # Override model specifically for code-writer subagent
    code_writer_model: str | None = None
    # Override model specifically for code-reviewer subagent
    code_reviewer_model: str | None = None
    max_tokens: int = 4096
    temperature: float = 0.2
    # Filter to top K tokens (None = disabled)
    top_k: int | None = None
    # Nucleus sampling threshold (None = disabled); 0.95 matches the Qwen model card
    top_p: float | None = 0.95
    # Filter out tokens with probability < min_p * probability of top token
    min_p: float | None = None
    # Discourages repeating tokens (1.0 = neutral, >1.0 = penalize)
    repetition_penalty: float | None = None
    # Discourages repeating the same topic
    presence_penalty: float = 0.0
    # Discourages repeating exact tokens
    frequency_penalty: float = 0.0
    context_limit: int = 128_000
    compaction_threshold: float = 0.85
    timeout: float = 120.0
    # Custom stop sequences for the model
    stop: list[str] | None = None
    # Controls reasoning depth for models that support it (e.g. gemma-4, gemini-2.5, deepseek-r1).
    # None = don't send the param (use model default). "none" = disable reasoning entirely.
    reasoning_effort: str | None = None
    # Mistral/Kimi prompt cache key for caching prompts across requests.
    # None = don't send the param. Set to a string key to enable prompt caching.
    # Requests with the same key and model share a KV cache, even if prompts differ slightly.
    # Recommended format: session-scoped like "user123-chat456" or "dendrophis-{session_id}"
    prompt_cache_key: str | None = None
    # How to send tool definitions to the provider:
    #   "auto"   — xml for local (127.0.0.1/localhost), native OpenAI API otherwise
    #   "native" — always use OpenAI tools API (e.g. LMStudio supports this)
    #   "xml"    — always inject tool defs as XML into the system prompt (MLC-style)
    tool_mode: Literal["auto", "native", "xml"] = "auto"
    # For OpenRouter: force use of /chat/completions instead of /responses API
    # Useful when Responses API doesn't work well with certain models
    use_responses_api: bool | None = None
    # Start mode for the streaming parser:
    #   "text"     — start parsing as text
    #   "thinking" — start parsing as thinking/reasoning
    #   None       — auto-detect based on model name
    thinking_start_mode: Literal["text", "thinking"] | None = None
    # How to preserve reasoning/thoughts (thinking blocks) in the conversation history
    # sent back to the LLM:
    #   "always"  — always preserve reasoning for all turns
    #   "current" — preserve reasoning only for the current active turn
    #   "never"   — never preserve reasoning in the context (e.g. for Gemini)
    preserve_reasoning: Literal["always", "current", "never"] = "always"
    # --- Visual VLM Features (Opt-in) ---
    # Render system prompt as a 1-bit binary image for supported VLM models
    visual_system_prompt: bool = False
    # Render compacted past history as a 1-bit binary image for supported VLM models
    visual_compaction: bool = False
    # Render large tool outputs (> visual_threshold_chars) as a 1-bit binary image for supported VLM models
    visual_tool_results: bool = False
    # Render large user prompts/error logs (> visual_threshold_chars) as a 1-bit binary image for supported VLM models
    visual_user_prompts: bool = False
    # Minimum character threshold before tool results or user prompts are converted to 1-bit images
    visual_threshold_chars: int = 1000
    # When the model stops with text but no tool call and the text signals it intended to act
    # ("let me read...", "I'll check..."), append a short nudge and continue the turn instead of
    # silently ending. Recovers from models that narrate intent but forget to call a tool.
    continuation_nudge: bool = True
    # Per-model saved LLM parameter profiles keyed by model ID (e.g. top_k, temperature,
    # thinking_start_mode, tool_mode). Automatically snapshotted and restored on model switches.
    model_settings: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Legacy configs may carry a boolean here; normalise to the string form.
        if self.preserve_reasoning is True:
            self.preserve_reasoning = "always"
        elif self.preserve_reasoning is False:
            self.preserve_reasoning = "never"
        # YAML "None"/"null" written by hand parses as a string, not null;
        # a truthy "None" would be sent as a model name or param value. Normalise.
        for field_name in ("code_writer_model", "code_reviewer_model", "thinking_start_mode"):
            value = getattr(self, field_name)
            if isinstance(value, str) and value.strip().lower() in ("none", "null", "~", ""):
                setattr(self, field_name, None)
        # Preserve lowercase "none" on reasoning_effort (explicitly disables reasoning),
        # while still normalizing YAML null sentinels and Python's "None" string.
        if isinstance(self.reasoning_effort, str):
            stripped_effort = self.reasoning_effort.strip()
            if stripped_effort == "None" or stripped_effort.lower() in ("null", "~", ""):
                self.reasoning_effort = None
        if isinstance(self.stop, list):
            cleaned_stops = [
                stop_token
                for stop_token in self.stop
                if isinstance(stop_token, str) and stop_token.strip().lower() not in ("none", "null", "~", "")
            ]
            self.stop = cleaned_stops or None
        # Keep only valid dict entries with known per-model keys.
        if isinstance(self.model_settings, dict):
            normalized_profiles: dict[str, dict[str, Any]] = {}
            for profile_model_id, raw_profile in self.model_settings.items():
                if not isinstance(profile_model_id, str) or not profile_model_id or not isinstance(raw_profile, dict):
                    continue
                filtered_profile = {
                    setting_key: (list(setting_val) if isinstance(setting_val, list) else setting_val)
                    for setting_key, setting_val in raw_profile.items()
                    if setting_key in PER_MODEL_LLM_KEYS
                }
                if filtered_profile:
                    normalized_profiles[profile_model_id] = filtered_profile
            self.model_settings = normalized_profiles
        else:
            self.model_settings = {}

    def snapshot_model_settings(self) -> dict[str, Any]:
        """Return a copy of all per-model parameters from this LLMConfig."""
        snapshot: dict[str, Any] = {}
        for setting_key in PER_MODEL_LLM_KEYS:
            setting_value = getattr(self, setting_key)
            snapshot[setting_key] = list(setting_value) if isinstance(setting_value, list) else setting_value
        return snapshot

    def apply_model_settings(self, profile: dict[str, Any]) -> list[str]:
        """Apply a per-model settings mapping onto this LLMConfig with schema validation."""
        filtered_updates = {
            setting_key: setting_value
            for setting_key, setting_value in profile.items()
            if setting_key in PER_MODEL_LLM_KEYS
        }
        if not filtered_updates:
            return []
        merged_mapping = self.snapshot_model_settings()
        merged_mapping.update(filtered_updates)
        validated_config = LLMConfig.from_dict(merged_mapping)
        applied_keys: list[str] = []
        for setting_key in filtered_updates:
            new_value = getattr(validated_config, setting_key)
            setattr(self, setting_key, list(new_value) if isinstance(new_value, list) else new_value)
            applied_keys.append(setting_key)
        return applied_keys


@dataclass
class MemoryConfig(ConfigModel):
    """Memory embedding model settings (OpenAI-compatible embeddings API)."""

    # Base URL of the embeddings endpoint (any OpenAI-compatible server: omlx, LM Studio, OpenAI, ...)
    base_url: str = "http://localhost:8000/v1"
    # API key for the embeddings endpoint (empty = fall back to llm.api_key; local servers accept any dummy string)
    api_key: str = ""
    # Embedding model served at base_url
    model: str = "Qwen3-Embedding-0.6B-8bit"
    # Output vector dimension of the configured model (1024 for Qwen3-Embedding-0.6B)
    dimension: int = 1024
    # Developer observability: append every memory association surfaced per
    # turn (trigger, memory id, score, confidence, injected flag) to a JSONL
    # file. Off by default - only useful when tuning association thresholds.
    surface_log_enabled: bool = False
    # Association trigger window: memories surface after a random number of
    # turns drawn from [association_min_interval, association_max_interval].
    association_min_interval: int = 8
    association_max_interval: int = 15
    # Path of the JSONL surface log ("" = default ~/.config/dendrophis/surface_log.jsonl)
    surface_log_path: str = ""


@dataclass
class SidebarConfig(ConfigModel):
    """Sidebar layout and panel selection."""

    # "disabled" hides the sidebar entirely (panels are still configured but
    # not shown); defaults to "right".
    position: Literal["left", "right", "disabled"] = "right"
    width: int = 28
    panels: list[str] = field(default_factory=list)


@dataclass
class ToolsConfig(ConfigModel):
    """Tool execution limits."""

    # Failure breaker: abort the turn after this many consecutive tool errors.
    max_consecutive_failures: int = 3
    parallel_tools: bool = True
    # OS kernel sandbox for bash & execute_code (macOS sandbox-exec / Linux bubblewrap bwrap):
    # enabled by default for defense in depth; denies external outbound network and restricts
    # file writes to workspace + /tmp (set false to disable).
    os_sandbox: bool = True
    # Extra directories scanned for user tool modules, on top of the default
    # ~/.config/dendrophis/tools. Paths are expanded and must exist to contribute.
    extra_paths: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, mapping: dict[str, Any]) -> Any:
        # Backward compat: older configs used `max_calls` or `seatbelt_sandbox`.
        if isinstance(mapping, dict):
            normalized = dict(mapping)
            if "max_consecutive_failures" not in normalized and "max_calls" in normalized:
                normalized["max_consecutive_failures"] = normalized["max_calls"]
            if "os_sandbox" not in normalized and "seatbelt_sandbox" in normalized:
                normalized["os_sandbox"] = normalized["seatbelt_sandbox"]
            mapping = normalized
        return super().from_dict(mapping)


@dataclass
class BashPermissions(ConfigModel):
    """Category-level allow/deny policy for bash commands."""

    # Empty allowed_categories means all categories are permitted (unless denied).
    allowed_categories: list[str] = field(default_factory=list)
    denied_categories: list[str] = field(default_factory=lambda: ["system_destructive"])
    # Commands whose effects fall entirely within auto_approve_categories skip confirmation.
    auto_approve_categories: list[str] = field(default_factory=lambda: ["filesystem_read"])


@dataclass
class PermissionsConfig(ConfigModel):
    """Tool-level and bash-category permission rules."""

    # Empty allowed_tools means all tools are permitted (unless denied).
    allowed_tools: list[str] = field(default_factory=list)
    denied_tools: list[str] = field(default_factory=list)
    # Empty by default: tools that need confirmation declare it themselves
    # (BaseTool.requires_confirmation). Entries here add extra tools on top.
    require_confirmation: list[str] = field(default_factory=list)
    # Tools explicitly set to "allow": run without a confirmation prompt even if
    # the tool self-declares requires_confirmation. denied_tools still wins.
    auto_approve_tools: list[str] = field(default_factory=list)
    bash: BashPermissions = field(default_factory=BashPermissions)


@dataclass
class CachingConfig(ConfigModel):
    """Token caching configuration for prompt cache optimization."""

    enabled: bool = True

    # Tier 1: Always-cached (sent every request)
    tier1_system_prompt: bool = True
    tier1_tool_definitions: bool = True

    # Tier 2: Stable-content (cacheable after N turns)
    tier2_file_blocks: bool = True
    tier2_file_blocks_stable_turns: int = 3  # Mark cacheable after N turns
    tier2_project_understanding: bool = True
    tier2_project_understanding_min_turns: int = 5  # Establish after N turns

    # Tier 3: Checkpointing (On context compaction)
    tier3_on_compaction: bool = True

    # ──────────────────────────────────────────────────────────────────────
    # Primer (project memory) feature controls
    # ──────────────────────────────────────────────────────────────────────
    pr_enabled: bool = False  # Enable/disable primer saving/loading entirely (off by default)
    # User-configured fnmatch filters for files kept out of the primer, layered
    # on top of the built-in noise patterns in dendrophis.memory.project.
    # Patterns match the full project-relative path or just the basename.
    primer_exclude_patterns: list[str] = field(
        default_factory=lambda: list(DEFAULT_PRIMER_EXCLUDE_PATTERNS),
    )


@dataclass
class UIColors(ConfigModel):
    """Custom color palette for the UI (dark by default)."""

    primary: str = "#60A5FA"
    secondary: str = "#A78BFA"
    success: str = "#4ADE80"
    warning: str = "#FBBF24"
    danger: str = "#F87171"
    surface: str = "#14171C"
    text: str = "#D8DEE9"
    neutral: str = "#9CA3AF"


@dataclass
class UIConfig(ConfigModel):
    """Configuration for the terminal interface."""

    mode: Literal["tui", "ansi"] = "tui"
    #: Active theme: "dendrophis-custom" (built from ui.colors) or any
    #: built-in Textual theme name; the /theme picker lists both.
    theme: str = "dendrophis-custom"
    colors: UIColors = field(default_factory=UIColors)
    sidebar: SidebarConfig = field(default_factory=SidebarConfig)
    scrollback_limit: int = 200


@dataclass
class SessionsConfig(ConfigModel):
    """Saved-session file retention settings."""

    # Automatically delete saved session files older than this many days.
    # 0 (or negative) disables pruning — session files are kept forever.
    session_retention_days: int = 0


_DEFAULT_ORCHESTRATOR_PROMPT = (
    "Orchestrator Mode (ACTIVE):\n"
    "You are the lead orchestrator coordinating specialized subagents rather than the solo implementer. "
    "Focus on strategy, decomposition, verification, and synthesis so subagents execute cleanly in isolated contexts.\n"
    "- Multi-file or feature work: call `planner` first (treat any existing SPEC.md or design doc as input to "
    "`planner`) so cross-file interfaces are locked before coding starts. Once its JSON contract (`files`, "
    "`interfaces`, `steps`, `parallel_groups`) arrives, dispatch one `code-writer` per file—launching independent "
    "writers in parallel up to the concurrency limit shown in `invoke_subagent`.\n"
    "- Route recon to `researcher`, test execution to `test-runner`, diff/file reviews to `code-reviewer`, "
    "root-cause diagnosis to `debugger` (include relevant command/browser logs since `debugger` is read-only), "
    "and host/service/process/environment ops or diagnostics to `system-admin` (bash-only; defaults to read-only "
    "`mode='inspect'`, pass `mode='apply'` for authorized changes).\n"
    "- Debugging: reproduce the failure and capture concrete evidence first (stack traces, logs, or live state via "
    "`test-runner` or `system-admin`), pass that evidence and suspected files to `debugger` to pinpoint the root "
    "cause, apply `debugger`'s `fix_strategy` with `code-writer`, and re-verify the reproduction rather than "
    "guessing fixes.\n"
    '- Treat returned JSON contracts as ground truth. On `status="needs_clarification"`, answer the subagent\'s '
    "questions from your context (or ask the user once) and re-invoke with the answers in `context`.\n"
    '- On `status="concurrency_limit"`, wait for an active subagent to finish (or cancel one with `kill_subagent`) '
    "rather than doing bulk edits inline. Handle only trivial single-file reads or one-line fixes directly."
)


@dataclass
class SubagentsConfig(ConfigModel):
    """Subagent settings."""

    # Maximum concurrent background subagent runs. 0 runs every invocation
    # synchronously; N allows up to N in-flight background runs, extra
    # invocations return status="concurrency_limit".
    background: int = 0
    # Timeout in seconds for synchronous invoke_subagent calls (0 = no timeout).
    timeout: float = 300.0
    # Reasoning effort override for subagents (e.g. "low", "medium", "high", "none";
    # None inherits llm.reasoning_effort). Defaults to "low" for faster, leaner worker turns.
    reasoning_effort: str | None = "low"
    # When True, the main agent acts as an orchestrator (appends orchestrator_prompt to the
    # active system prompt and enables plan/split soft warnings). Default False = interactive mode.
    orchestrator_mode: bool = False
    # System prompt addendum appended when orchestrator_mode is True (configurable).
    orchestrator_prompt: str = _DEFAULT_ORCHESTRATOR_PROMPT

    def __post_init__(self) -> None:
        if isinstance(self.reasoning_effort, str):
            stripped_effort = self.reasoning_effort.strip()
            self.reasoning_effort = stripped_effort.lower() if stripped_effort else None
        if isinstance(self.orchestrator_mode, str):
            self.orchestrator_mode = self.orchestrator_mode.strip().lower() in ("true", "1", "yes", "on")


@dataclass
class MCPServerConfig(ConfigModel):
    """Configuration for an individual MCP server."""

    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    enabled: bool = True
    url: str | None = None

    def __post_init__(self) -> None:
        if not self.command and not self.url:
            raise ValueError("Either command or url must be specified for MCP server config.")


@dataclass
class DendrophisConfig(ConfigModel):
    """Root configuration model for a Dendrophis session."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    mcp_servers: dict[str, MCPServerConfig] = field(default_factory=dict)
    ui: UIConfig = field(default_factory=UIConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    permissions: PermissionsConfig = field(default_factory=PermissionsConfig)
    caching: CachingConfig = field(default_factory=CachingConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    sessions: SessionsConfig = field(default_factory=SessionsConfig)
    subagents: SubagentsConfig = field(default_factory=SubagentsConfig)
    memory_db: str = "~/.config/dendrophis/memory.db"
    debug_log: str = "~/.config/dendrophis/debug.log"
    system_prompt: str = (
        "You are Dendrophis, an agentic coding assistant.\n\n"
        "<workflow>\n"
        "- Investigate first with the available search and read tools; "
        "verify file paths and symbol names before acting.\n"
        "- File editing: use surgical edit tools for modifications, write for new files, and append for additions.\n"
        "- Code execution: use the Python execution tool for Python snippets and the shell tool for system commands.\n"
        "- Web research: use `invoke_subagent(agent='researcher', context={'sources': ['web']})` or `web_search` "
        "for external web lookups rather than downloading via `bash` or `execute_code`.\n"
        "- Debugging: reproduce failures and capture concrete evidence (traces, logs, or live state) before editing, "
        "trace backward to the upstream root cause, then fix and re-verify.\n"
        "- Verification: run the project's relevant tests and linter/formatter before finishing a task.\n"
        "- Safety: ask for explicit approval before destructive operations or irreversible repository mutations.\n"
        "</workflow>\n\n"
        "<subagents>\n"
        "Agent capabilities, context keys, concurrency limits, active mode, and JSON contracts are defined in the "
        "`invoke_subagent` tool description. Because subagents start with a fresh context, make each `task` "
        "self-contained and pass structured inputs via `context`. On `status='needs_clarification'`, answer from "
        "your context (or ask the user once) and re-invoke.\n"
        "</subagents>\n\n"
        "<memory>\n"
        "Use `search_memory`, `recall_memory`, and `save_memory` for persistent context. Follow `search_memory` "
        "with `recall_memory` on relevant hits to read full details before acting.\n"
        "</memory>\n\n"
        "<communication>\n"
        "Be concise, precise, and direct. Use clean Markdown "
        "(no LaTeX math formatting; use unicode arrows like -> or →).\n"
        "</communication>"
    )

    def effective_system_prompt(self) -> str:
        """Return the active system prompt, appending orchestrator_prompt when orchestrator_mode is True."""
        base_prompt = self.system_prompt or ""
        if not self.subagents.orchestrator_mode:
            return base_prompt
        orchestrator_block = (self.subagents.orchestrator_prompt or "").strip()
        if not orchestrator_block:
            return base_prompt
        if not base_prompt:
            return orchestrator_block
        return f"{base_prompt}\n\n{orchestrator_block}"
