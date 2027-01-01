"""Default config YAML template (written on first run)."""

from __future__ import annotations

DEFAULT_CONFIG_YAML = """\
llm:
  # --- Connection Settings ---
  # Base URL of the OpenAI-compatible API endpoint
  # (e.g., http://localhost:11434/v1, http://localhost:1234/v1, https://api.openai.com/v1)
  base_url: ""
  # API key used for authentication (optional for local servers; or set DENDROPHIS_API_KEY)
  api_key: ""
  # Maximum network request timeout in seconds
  timeout: 120.0

  # --- Model Selection ---
  # The primary LLM used for standard chat and agentic reasoning (picked on first run)
  model: ""
  # The model dedicated to the code-writer subagent for executing code changes (null = fallback to default)
  code_writer_model: null
  # The model dedicated to the code-reviewer subagent for reviewing diffs (null = fallback to default)
  code_reviewer_model: null

  # --- Context & Compaction ---
  # Maximum context window limit in tokens
  context_limit: 128000
  # Compress history when token usage exceeds this fraction of the context limit (e.g., 0.85 = 85%)
  compaction_threshold: 0.85

  # --- Generation & Sampling ---
  # Maximum tokens the model is allowed to generate per response
  max_tokens: 65536
  # Sampling temperature (lower is more deterministic, higher is more creative)
  temperature: 0.2
  # Limit sampling to the top K most likely tokens (null = disabled)
  top_k: null
  # Nucleus sampling threshold (null = disabled); 0.95 matches the Qwen model card
  top_p: 0.95
  # Reasoning depth for thinking models (e.g., low, medium, high, or none to disable)
  reasoning_effort: null
  # How the streaming parser starts ("text" for standard models, "thinking" for thinking models, null = auto)
  thinking_start_mode: null
  # How to preserve reasoning/thoughts in context: "always" (all turns), "current" (current turn only), or "never"
  preserve_reasoning: "always"
  # Mistral/Kimi prompt cache key (set to enable prompt caching for supported models)
  # Run `dendrophis --calibrate MODEL` to check if your model supports it
  # Requests with the same key and model share a KV cache, even if prompts differ slightly.
  prompt_cache_key: null

  # --- Tool Configuration ---
  # Format to send tools: "auto" (XML for local, native otherwise), "native" (OpenAI API), or "xml"
  tool_mode: "auto"

  # --- Visual VLM Features (Opt-in) ---
  # Render system prompt as a 1-bit binary image for supported VLM models
  visual_system_prompt: false
  # Render compacted past history as a 1-bit binary image for supported VLM models
  visual_compaction: false
  # Render large tool outputs (> visual_threshold_chars) as a 1-bit binary image for supported VLM models
  visual_tool_results: false
  # Render large user prompts/error logs (> visual_threshold_chars) as a 1-bit binary image for supported VLM models
  visual_user_prompts: false
  # Minimum character threshold before tool results or user prompts are converted to 1-bit images
  visual_threshold_chars: 1000

ui:
  # Terminal interface mode: "tui" (full-screen Textual) or "ansi" (scrollback-native ANSI)
  mode: tui
  theme: dendrophis-custom # "dendrophis-custom" uses the colors below; or a built-in theme name (/theme picks)
  colors:
    primary: "#60A5FA"
    secondary: "#A78BFA"
    success: "#4ADE80"
    warning: "#FBBF24"
    danger: "#F87171"
    surface: "#14171C"
    text: "#D8DEE9"
    neutral: "#9CA3AF"
  # Maximum message widgets kept in the chat log (oldest evicted past this cap; hot-applies on config reload)
  scrollback_limit: 200
  sidebar:
    # left | right | disabled (hides the sidebar entirely)
    position: right
    width: 28
    panels:
      - model
      - status
      - primer
      - tokens
      - speed
      - context
      - temperature
      - cache
      - cost
      - sysinfo
      - reasoning
      - mcp_status
      - memory_association
      # - debug  # live threads/tasks/widgets/token counts; enable when diagnosing sluggishness

tools:
  max_consecutive_failures: 3
  parallel_tools: true
  # OS kernel sandbox for bash & execute_code (macOS sandbox-exec / Linux bubblewrap `bwrap`)
  # Enabled by default for defense in depth: denies external outbound network; restricts writes to workspace + /tmp
  os_sandbox: true

subagents:
  # Default false = interactive mode (work directly, call subagents on demand).
  # Set true to run the main agent as an orchestrator (planner -> parallel code-writers).
  # Tip: pair orchestrator_mode: true with background: 3 and the "Subagent-First" preset in Settings -> Permissions.
  orchestrator_mode: false
  # Maximum concurrent background subagents (0 = synchronous, one at a time)
  background: 0
  # Timeout in seconds for synchronous invoke_subagent calls (0 = no timeout)
  timeout: 300.0
  # Reasoning effort for subagents ("low", "medium", "high", "none", or null to inherit llm.reasoning_effort)
  reasoning_effort: low

permissions:
  # Tools blocked entirely (empty = none blocked). Deny always wins.
  denied_tools: []
  # Tools that require user confirmation before running (empty = none listed)
  require_confirmation:
    - bash
    - delete_memory
  # Tools set to "allow": auto-accepted without a confirmation prompt, even if
  # the tool itself declares requires_confirmation
  auto_approve_tools: []
  # Strict allowlist: if non-empty, any tool NOT listed here is denied
  allowed_tools: []
  # A tool listed in none of the above defaults to "confirm" (fail-safe).
  bash:
    # Categories blocked outright — never executed regardless of confirmation
    denied_categories:
      - system_destructive
    # Categories that skip the confirmation prompt (trusted read-only ops)
    auto_approve_categories:
      - filesystem_read
    # Categories explicitly allowed (empty = all non-denied categories are allowed)
    allowed_categories: []

caching:
  enabled: true
  # Tier 1: Always-cached (sent every request)
  tier1_system_prompt: true
  tier1_tool_definitions: true
  # Tier 2: Stable-content (cacheable after N turns)
  tier2_file_blocks: true
  tier2_file_blocks_stable_turns: 3
  tier2_project_understanding: true
  tier2_project_understanding_min_turns: 5
  # ──────────────────────────────────────────────────────────────────────
  # Primer (project memory) feature controls
  # ──────────────────────────────────────────────────────────────────────
  pr_enabled: false  # Enable/disable primer saving/loading entirely
  # fnmatch filters for files kept out of the primer (match full relative path or basename)
  primer_exclude_patterns:
    - "tests/*"
    - "*/tests/*"
    - "test_*.py"
    - "conftest.py"

memory:
  # --- Memory Embedding Model (OpenAI-compatible embeddings API) ---
  # Base URL of the embeddings endpoint (e.g. omlx serve, LM Studio, OpenAI)
  base_url: "http://localhost:8000/v1"
  # API key for the embeddings endpoint (empty = fall back to llm.api_key; local servers accept any dummy string)
  api_key: ""
  # Embedding model served at base_url
  model: "Qwen3-Embedding-0.6B-8bit"
  # Output vector dimension of the configured model (1024 for Qwen3-Embedding-0.6B)
  dimension: 1024
  # "This reminds me of..." associations surface after a random number of turns
  # drawn from this inclusive window (0 or an inverted pair falls back to 8..15)
  association_min_interval: 8
  association_max_interval: 15

memory_db: "~/.config/dendrophis/memory.db"
"""
