"""Single source of truth for invokable subagent metadata, contracts, and tool descriptions."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SubagentSpec:
    """Canonical metadata for one invokable subagent."""

    name: str
    capability: str
    summary: str
    context_keys: tuple[str, ...]
    result_keys: tuple[str, ...]


SUBAGENT_CATALOG: tuple[SubagentSpec, ...] = (
    SubagentSpec(
        name="code-writer",
        capability="modifies files",
        summary=(
            "focused file implementation/refactor; runs tools without approval prompts, so scope tightly; "
            "pass write target(s) in files and read-only paths or wildcards (e.g. '*.md', 'js/world.js') in "
            "readonly_references (never write-locked; '*.md'/'*.markdown'/'*.rst'/'*.txt' are read-only by default "
            "unless task asks to edit them); receives locked planner interfaces automatically when a plan exists"
        ),
        context_keys=("files", "readonly_references", "patterns", "constraints"),
        result_keys=("changes", "summary", "diff_summary", "verification"),
    ),
    SubagentSpec(
        name="researcher",
        capability="read-only",
        summary=(
            "single-topic recon across files, memory, codebase, and opt-in web "
            "(add 'web' to context.sources for isolated web search + provenance-locked page fetch; "
            "always inspect search_meta)"
        ),
        context_keys=("patterns", "path", "include", "files", "sources", "depth"),
        result_keys=("query", "findings", "synthesis", "gaps", "confidence", "search_meta"),
    ),
    SubagentSpec(
        name="planner",
        capability="read-only",
        summary=(
            "returns plans only — never writes files; auto-reads files in context; "
            "treat SPEC.md/design docs as input to planner, not a replacement"
        ),
        context_keys=("constraints", "files"),
        result_keys=("files", "interfaces", "steps", "parallel_groups", "estimated_cost", "risks"),
    ),
    SubagentSpec(
        name="debugger",
        capability="read-only with file/search tools",
        summary=(
            "root-cause diagnosis; auto-reads files in files/artifacts and can inspect additional source files "
            "(no shell/browser tools — pass command/browser logs yourself)"
        ),
        context_keys=("error", "files", "artifacts"),
        result_keys=(
            "root_cause",
            "location",
            "reproduction",
            "analysis",
            "fix_strategy",
            "confidence",
            "related_issues",
        ),
    ),
    SubagentSpec(
        name="test-runner",
        capability="executes tests",
        summary=(
            "run test suites or verification commands without editing code "
            "(auto-detects pytest/JS syntax/npm/smoke_test.py; pass context={'command': '...'} for custom runners)"
        ),
        context_keys=("target", "files", "command", "options"),
        result_keys=("summary", "failures", "raw_output", "artifacts", "recommendations"),
    ),
    SubagentSpec(
        name="code-reviewer",
        capability="read-only",
        summary="review diffs or files for bugs, robustness, and style",
        context_keys=("diff", "files", "focus"),
        result_keys=("approval", "summary", "issues", "hettinger_notes", "greybeard_notes"),
    ),
    SubagentSpec(
        name="system-admin",
        capability="bash-only ops",
        summary=(
            "host/service/process/port/environment diagnostics and minimal reversible ops strictly via bash "
            "(defaults to context={'mode': 'inspect'} read-only; pass mode='apply' for authorized changes)"
        ),
        context_keys=("mode", "target", "constraints", "allow_sudo"),
        result_keys=("summary", "commands_run", "findings", "changes_made", "verification", "recommendations"),
    ),
)

SUBAGENT_RESULT_CONTRACTS: dict[str, tuple[str, ...]] = {spec.name: spec.result_keys for spec in SUBAGENT_CATALOG}


def render_invoke_tool_description(*, orchestrator_mode: bool, max_concurrent: int | None) -> str:
    """Build the invoke_subagent tool description from the canonical catalog.

    Keeps the text static with respect to runtime counts so Tier 1 tool
    definition prompt caching remains intact.
    """
    mode_header = (
        "ORCHESTRATOR MODE ACTIVE: Delegate by default — run planner first for multi-file features, "
        "then launch one code-writer per file (parallel up to the concurrency limit); use researcher for recon, "
        "test-runner for tests, code-reviewer for diffs, debugger for failures, "
        "and system-admin for bash ops/diagnostics. "
        "Calling code-writer before planner (or with 3+ files when parallel) returns a one-time bypassable warning. "
        if orchestrator_mode
        else (
            "Interactive mode: invoke a specialized subagent on demand when a task benefits from isolated context "
            "or parallel execution (skip delegation for trivial single-file reads or 1-line edits). "
        )
    )
    if max_concurrent is not None and max_concurrent > 0:
        concurrency_note = (
            f"You can launch up to {max_concurrent} subagents at once in the background "
            "(returns a run_id immediately and delivers the JSON contract later as a system message). "
            f"When independent steps are ready, emit up to {max_concurrent} invoke_subagent calls in the same turn. "
            "At max concurrency, returns status='concurrency_limit' (wait or use kill_subagent)."
        )
    else:
        concurrency_note = "Runs synchronously (subagents.background is 0; one subagent at a time)."

    agent_entries = ", ".join(
        f"{spec.name} ({spec.capability}; {spec.summary}; returns {'/'.join(spec.result_keys)})"
        for spec in SUBAGENT_CATALOG
    )
    return (
        f"{mode_header}"
        "Subagents start in a fresh context (no chat history): make 'task' self-contained and pass structured "
        "inputs via 'context'. All subagents return a structured JSON contract; on failure status='failure' with "
        "{'error': '...', ...}; when blocked on missing info status='needs_clarification' with "
        "clarification=['...'] addressed to the orchestrator. "
        f"Agents: {agent_entries}. "
        f"{concurrency_note}"
    )
