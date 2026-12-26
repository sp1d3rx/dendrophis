"""PrimerManager — project context priming for sessions.

Responsibilities:
- Save project primers (file snapshots + scout-generated summaries)
- Load project primers
- Inject the primer manifest (summaries, not full file contents) into context
- Track/untrack files for primer
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import enum
import json
import logging
import os
import re
import subprocess
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dendrophis.context.tokenizer import count_tokens
from dendrophis.events.protocol import IEventBus
from dendrophis.events.types import ScoutProgressEvent, ToolExecutionFinishedEvent
from dendrophis.memory.project import (
    _EXTENSION_MAP,
    FileEntry,
    ProjectPrimer,
    _hash_file,
    _primer_path,
    _project_id,
    detect_project_root,
    is_excluded_from_primer,
    load_primer,
    save_primer,
)

if TYPE_CHECKING:
    from dendrophis.caching.understanding import UnderstandingPhaseDetector
    from dendrophis.context.manager import ContextManager
    from dendrophis.subagents import SubagentExecutor

logger = logging.getLogger(__name__)


def _tool_arguments_as_dict(raw_arguments: str | None) -> dict[str, Any]:
    """Parse tool call arguments JSON, tolerating malformed payloads."""
    try:
        parsed_arguments = json.loads(raw_arguments) if raw_arguments else {}
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed_arguments if isinstance(parsed_arguments, dict) else {}


def _extract_declared_paths(arguments: dict[str, Any], param_specs: tuple[str, ...]) -> list[str]:
    """Collect file paths from tool arguments using the tool's declared param specs.

    A spec is a top-level key ("file_path") or a list-item spec ("edits[].file_path")
    meaning each item of the "edits" list has a "file_path" field.
    """
    collected: list[str] = []
    for spec in param_specs:
        if "[]." in spec:
            list_field, _, item_field = spec.partition("[].")
            field_items = arguments.get(list_field) or []
            if not isinstance(field_items, list):
                continue
            collected.extend(
                item[item_field]
                for item in field_items
                if isinstance(item, dict) and isinstance(item.get(item_field), str) and item[item_field].strip()
            )
        else:
            value = arguments.get(spec)
            if isinstance(value, str) and value.strip():
                collected.append(value)
    return collected


def mutation_paths_from_tool_call(tool: Any, raw_arguments: str | None) -> list[str] | None:
    """Extract mutated file paths from a finished mutating tool call.

    Driven entirely by the tool's self-declared metadata: ``file_path_params``
    says where the mutated paths live in the arguments (top-level keys or
    ``list[].key`` item specs). Returns None for non-mutating tools or when
    no paths were declared. Never raises.
    """
    if not getattr(tool, "mutates_files", False):
        return None
    arguments = _tool_arguments_as_dict(raw_arguments)
    param_specs = getattr(tool, "file_path_params", ("file_path",))
    candidate_paths = _extract_declared_paths(arguments, tuple(param_specs))
    return candidate_paths or None


# Marker prefix for the legacy injected primer manifest/pointer. Kept only so
# re-injection can sweep old primer messages out of the main agent's context.
_MANIFEST_PREFIX = "[Primer: project manifest"
# The thin scout-first directive is the ONLY primer context injected into the
# main agent: the scout owns file selection end to end. The agent asks the
# scout (ask_scout tool) which files a task needs before it changes anything.
_SCOUT_DIRECTIVE_PREFIX = "[Scout directive"
_SCOUT_DIRECTIVE_TEXT = (
    "[Scout directive: the scout owns file selection for this project. Before "
    "changing any files, ask the scout (ask_scout tool) which files the task "
    "needs — it is the authority on which files to touch. Read those files in "
    "full with the read tool, then edit.]"
)


# Per-file content cap when feeding evidence to the scout subagent.
_SCOUT_CONTENT_CAP = 12000
# Structure evidence cap (analyze_functions-style YAML per file).
_SCOUT_STRUCTURE_CAP = 4000
# Hard cap on a single stored scout summary (chars). Summaries are now rich
# (purpose, key symbols, dependencies, notable behavior) and the scout answers
# file-selection questions from them alone, so the cap is generous; the total
# primer token budget below is the binding constraint on aggregate size.
_SUMMARY_CAP = 1200
# Hard token budget for the STORED primer payload the scout works from:
# understanding + every per-file summary + every structure block. Enforced
# before every manager-initiated save, so growing summaries can never push
# the scout's working set past this.
_PRIMER_TOKEN_BUDGET = 16000
# Floor for proportional summary shrinkage: no summary is trimmed below this
# many chars while dropping whole entries is still an option.
_SUMMARY_FLOOR_CHARS = 120
# Total character budget for the manifest body (summaries + fallback
# structure blocks). Large projects (e.g. a Django install with hundreds of
# tracked files) exceed this easily; entries beyond the budget are listed by
# path only, and the overflow count is reported so the UI/scout can react.
# Raised from 24000 to sit above the worst-case stored payload: with the
# primer capped at _PRIMER_TOKEN_BUDGET tokens (~64k chars), the rendered
# manifest must be able to carry all of it. This is a rendering backstop —
# the token budget is the binding constraint.
_MANIFEST_BUDGET_CHARS = 60000
# Scout refresh chunking: stale files are sent to the scout in bounded batches
# so a session that touched dozens of files never produces one giant prompt /
# one long LLM call. Each chunk is persisted independently, so partial
# progress survives cancellation or mid-loop failure.
_SCOUT_CHUNK_MAX_FILES = 10
_SCOUT_CHUNK_MAX_EVIDENCE_CHARS = 48000
# Bounded full-repo scan on save: scout tracks the whole project, not just
# files the session touched. Deterministic walk order, capped file count and
# per-file size keep the save bounded on huge repos.
_REPO_SCAN_MAX_FILES = 400
_REPO_SCAN_MAX_FILE_BYTES = 512 * 1024
_REPO_SCAN_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "dist",
        "build",
        ".tox",
        ".nox",
        ".idea",
        ".vscode",
        "target",
        "vendor",
        "node_modules",
        "__pycache__",
    }
)
# Extensionless files that are still meaningful primer material.
_REPO_SCAN_EXTRA_NAMES = frozenset({"Dockerfile", "Makefile", "LICENSE", "CHANGELOG"})


def _structure_evidence_for_file(path: str, source_text: str) -> str:
    """Derive cached structural evidence for a file (Python and Rust, LLM-free)."""
    try:
        if path.endswith(".py"):
            return _python_structure_evidence(source_text)[:_SCOUT_STRUCTURE_CAP]
        if path.endswith(".rs"):
            return _rust_structure_evidence(source_text)[:_SCOUT_STRUCTURE_CAP]
    except Exception as structure_error:
        logger.debug("Structure evidence failed for %s: %s", path, structure_error)
    return ""


def _primer_stored_token_count(primer: ProjectPrimer) -> int:
    """Token count of the stored primer payload the scout works from.

    Covers everything persisted for the scout's benefit: the project
    understanding narrative, every per-file summary, and every cached
    structure block. File contents themselves are never stored, so they are
    not counted.
    """
    total_tokens = count_tokens(primer.understanding)
    for file_entry in primer.key_files:
        total_tokens += count_tokens(file_entry.summary) + count_tokens(file_entry.structure)
    return total_tokens


def _enforce_primer_token_budget(primer: ProjectPrimer) -> dict[str, int]:
    """Shrink the stored primer payload to stay under _PRIMER_TOKEN_BUDGET tokens.

    Allocation strategy (the documented choice):

    1. Structure evidence goes first, but only for entries that already have a
       scout summary — the summary supersedes the signature dump, and structure
       is re-derived locally for free whenever the scout needs it.
    2. Any remaining overflow is absorbed by shrinking every summary
       proportionally toward _SUMMARY_FLOOR_CHARS, so no file loses its place
       in the index: the scout answers 'which files exist / what does X do'
       from the summaries alone, and a trimmed summary still beats a missing
       one. Token counts are not linear in chars, so after the proportional
       pass the longest summaries are shaved by 10% at a time until the
       payload fits or every summary sits at the floor.
    3. If the project is so large that even floor-sized summaries overflow,
       the least informative entries are dropped first — entries with neither
       summary nor structure, then the shortest summaries.

    Mutates the primer in place. Returns {'dropped': int, 'trimmed': int}.
    """
    stats = {"dropped": 0, "trimmed": 0}
    total_tokens = _primer_stored_token_count(primer)
    if total_tokens < _PRIMER_TOKEN_BUDGET:
        return stats

    # Pass 1: drop structure that a summary already supersedes.
    for file_entry in primer.key_files:
        if file_entry.summary and file_entry.structure:
            file_entry.structure = ""
    total_tokens = _primer_stored_token_count(primer)
    if total_tokens < _PRIMER_TOKEN_BUDGET:
        return stats

    # Pass 2: proportional shrink of every summary toward the floor.
    fixed_tokens = count_tokens(primer.understanding) + sum(
        count_tokens(file_entry.structure) for file_entry in primer.key_files
    )
    summary_tokens = sum(count_tokens(file_entry.summary) for file_entry in primer.key_files if file_entry.summary)
    if summary_tokens > 0:
        available_tokens = max(0, _PRIMER_TOKEN_BUDGET - fixed_tokens)
        scale = min(1.0, available_tokens / summary_tokens)
        for file_entry in primer.key_files:
            if not file_entry.summary:
                continue
            target_chars = max(_SUMMARY_FLOOR_CHARS, int(len(file_entry.summary) * scale))
            if target_chars < len(file_entry.summary):
                file_entry.summary = file_entry.summary[:target_chars].rstrip()
                stats["trimmed"] += 1
        total_tokens = _primer_stored_token_count(primer)

    # Shave the longest summaries until the payload fits or all sit at the floor.
    while total_tokens >= _PRIMER_TOKEN_BUDGET:
        shrinkable_entries = [
            file_entry
            for file_entry in primer.key_files
            if file_entry.summary and len(file_entry.summary) > _SUMMARY_FLOOR_CHARS
        ]
        if not shrinkable_entries:
            break
        longest_entry = max(shrinkable_entries, key=lambda file_entry: len(file_entry.summary))
        longest_entry.summary = longest_entry.summary[
            : max(_SUMMARY_FLOOR_CHARS, int(len(longest_entry.summary) * 0.9))
        ].rstrip()
        total_tokens = _primer_stored_token_count(primer)

    # Pass 3: still over — drop the least informative entries.
    while total_tokens >= _PRIMER_TOKEN_BUDGET and primer.key_files:
        drop_candidates = sorted(
            primer.key_files,
            key=lambda file_entry: (
                bool(file_entry.summary),
                bool(file_entry.structure),
                len(file_entry.summary),
            ),
        )
        victim = drop_candidates[0]
        primer.key_files.remove(victim)
        stats["dropped"] += 1
        total_tokens = _primer_stored_token_count(primer)

    return stats


def _save_primer_within_budget(primer: ProjectPrimer) -> Path:
    """Enforce the stored-primer token budget, then persist.

    Every manager-initiated save goes through here so no write path — scout
    summary refresh, structure re-derivation, tracking, untracking — can push
    the scout's working set past _PRIMER_TOKEN_BUDGET tokens.
    """
    shrink_stats = _enforce_primer_token_budget(primer)
    if shrink_stats["dropped"] or shrink_stats["trimmed"]:
        logger.debug(
            "Primer token budget enforced: dropped %d, trimmed %d entr(ies)",
            shrink_stats["dropped"],
            shrink_stats["trimmed"],
        )
    return save_primer(primer)


def _python_structure_evidence(source_text: str) -> str:
    """Build compact structural evidence for a Python file via AST.

    Returns a YAML-free plain-text listing of classes, functions, signatures,
    and module docstring — free (no LLM) grounding for the scout summaries.
    """
    try:
        parsed_tree = ast.parse(source_text)
    except SyntaxError:
        return ""

    structure_lines: list[str] = []
    module_docstring = ast.get_docstring(parsed_tree)
    if module_docstring:
        first_doc_line = module_docstring.strip().splitlines()[0]
        structure_lines.append(f"module docstring: {first_doc_line}")

    for tree_node in ast.walk(parsed_tree):
        if isinstance(tree_node, ast.ClassDef):
            base_names = [base.id if isinstance(base, ast.Name) else ast.unparse(base) for base in tree_node.bases]
            base_suffix = f"({', '.join(base_names)})" if base_names else ""
            class_doc = ast.get_docstring(tree_node)
            doc_suffix = f" — {class_doc.strip().splitlines()[0]}" if class_doc else ""
            structure_lines.append(f"class {tree_node.name}{base_suffix}: L{tree_node.lineno}{doc_suffix}")
            for method_node in tree_node.body:
                if isinstance(method_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    signature = _format_signature(method_node)
                    method_doc = ast.get_docstring(method_node)
                    method_doc_suffix = f" — {method_doc.strip().splitlines()[0]}" if method_doc else ""
                    structure_lines.append(
                        f"  {signature}: L{method_node.lineno}-{method_node.end_lineno}{method_doc_suffix}"
                    )
        elif isinstance(tree_node, (ast.FunctionDef, ast.AsyncFunctionDef)) and tree_node.col_offset == 0:
            signature = _format_signature(tree_node)
            function_doc = ast.get_docstring(tree_node)
            doc_suffix = f" — {function_doc.strip().splitlines()[0]}" if function_doc else ""
            structure_lines.append(f"{signature}: L{tree_node.lineno}-{tree_node.end_lineno}{doc_suffix}")

    return "\n".join(structure_lines)[:_SCOUT_STRUCTURE_CAP]


def _render_argument(argument_node: ast.arg) -> str:
    """Render one function argument with its annotation, if present."""
    rendered = argument_node.arg
    if argument_node.annotation is not None:
        rendered += f": {ast.unparse(argument_node.annotation)}"
    return rendered


def _format_signature(function_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Render a function signature (name, args, returns) without the 'def' keyword."""
    try:
        arguments_node = function_node.args
        argument_parts: list[str] = [
            _render_argument(argument_node) for argument_node in [*arguments_node.posonlyargs, *arguments_node.args]
        ]
        if arguments_node.vararg:
            argument_parts.append(f"*{_render_argument(arguments_node.vararg)}")
        if arguments_node.kwonlyargs:
            argument_parts.append("*")
            argument_parts.extend(_render_argument(argument_node) for argument_node in arguments_node.kwonlyargs)
        if arguments_node.kwarg:
            argument_parts.append(f"**{_render_argument(arguments_node.kwarg)}")
        return_annotation = ""
        if function_node.returns is not None:
            return_annotation = f" -> {ast.unparse(function_node.returns)}"
        async_prefix = "async " if isinstance(function_node, ast.AsyncFunctionDef) else ""
        return f"{async_prefix}def {function_node.name}({', '.join(argument_parts)}){return_annotation}"
    except Exception:
        return f"def {function_node.name}(...)"


# ── Rust structural evidence ────────────────────────────────────────────────

_RUST_USE_RE = re.compile(r"^(?:pub\s+)?use\s+(.+)$")
_RUST_MOD_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?mod\s+(\w+)\b")
_RUST_FN_RE = re.compile(
    r"^(?:(?:pub(?:\([^)]*\))?\s+|async\s+|unsafe\s+|extern\s+(?:\"[^\"]*\"\s+|'\w+\s+)?|const\s+|default\s+)*)(fn\s+.*)$"
)
_RUST_STRUCT_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(struct\s+\w+\b.*)$")
_RUST_ENUM_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(enum\s+\w+\b.*)$")
_RUST_TRAIT_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(trait\s+\w+\b.*)$")
_RUST_IMPL_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(impl\b.*)$")
_RUST_MACRO_RULES_RE = re.compile(r"^macro_rules!\s*(\w+)")
_RUST_STRUCT_FIELD_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(\w+)\s*:\s*([^;{}]+?)\s*,?$")
_RUST_ENUM_VARIANT_RE = re.compile(r"^(\w+)\s*(?:\(|=|\{|,|$)")
_RUST_FN_PREFIX_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+|unsafe\s+|extern\s+(?:\"[^\"]*\"\s+|'\w+\s+)?|const\s+|default\s+)+"
)


def _structure_eligible(path: str) -> bool:
    """True when a tracked file path can yield cached structural evidence."""
    return path.endswith((".py", ".rs"))


def _strip_rust_comments(raw_line: str, block_comment_depth: int | bool) -> tuple[str, int]:
    """Strip line and nested block comments from one Rust source line.

    Skips over string and raw-string literals so comment markers inside them
    are not mistaken for comments. Returns (code_without_comments,
    remaining_block_comment_depth).
    """
    code_chars: list[str] = []
    depth = int(block_comment_depth)
    index = 0
    line_length = len(raw_line)
    while index < line_length:
        if depth > 0:
            open_pos = raw_line.find("/*", index)
            close_pos = raw_line.find("*/", index)
            if open_pos == -1 and close_pos == -1:
                return "".join(code_chars), depth
            if open_pos != -1 and (close_pos == -1 or open_pos < close_pos):
                depth += 1
                index = open_pos + 2
            else:
                depth -= 1
                index = close_pos + 2
            continue
        char = raw_line[index]
        if char == "/" and index + 1 < line_length:
            next_char = raw_line[index + 1]
            if next_char == "/":
                break
            if next_char == "*":
                depth = 1
                index += 2
                continue
        if char == '"':
            code_chars.append(char)
            index += 1
            while index < line_length:
                code_chars.append(raw_line[index])
                if raw_line[index] == "\\" and index + 1 < line_length:
                    index += 1
                    code_chars.append(raw_line[index])
                elif raw_line[index] == '"':
                    index += 1
                    break
                index += 1
            continue
        if char == "r" and index + 1 < line_length and raw_line[index + 1] in '"#':
            hash_count = 0
            probe_index = index + 1
            while probe_index < line_length and raw_line[probe_index] == "#":
                hash_count += 1
                probe_index += 1
            if probe_index < line_length and raw_line[probe_index] == '"':
                terminator = '"' + "#" * hash_count
                code_chars.append("r" + "#" * hash_count + '"')
                index = probe_index + 1
                while index < line_length:
                    if raw_line.startswith(terminator, index):
                        code_chars.append(terminator)
                        index += len(terminator)
                        break
                    code_chars.append(raw_line[index])
                    index += 1
                continue
        code_chars.append(char)
        index += 1
    return "".join(code_chars), depth


def _rust_fn_label(signature_text: str) -> str:
    """Strip visibility/unsafe/extern/const prefixes from a fn signature.

    Keeps ``async`` (mirroring the Python evidence, which keeps ``async def``)
    and the full signature text including generics and lifetimes.
    """
    label = signature_text.strip()
    while True:
        stripped_prefix = _RUST_FN_PREFIX_RE.sub("", label, count=1)
        if stripped_prefix == label:
            return label
        label = stripped_prefix


def _rust_impl_label(header_text: str) -> str:
    """Render an impl header as its target type, stripping the generic list."""
    body = header_text[len("impl") :].strip()
    if body.startswith("<"):
        angle_depth = 0
        for char_index, char in enumerate(body):
            if char == "<":
                angle_depth += 1
            elif char == ">":
                angle_depth -= 1
            if angle_depth == 0:
                body = body[char_index + 1 :].strip()
                break
    return body


def _rust_item_label(kind: str, joined_text: str) -> str:
    """Render the evidence label for a (possibly multi-line) Rust item."""
    if kind == "use":
        match = _RUST_USE_RE.match(joined_text)
        path_text = match.group(1) if match else joined_text
        path_text = " ".join(path_text.split()).rstrip(";").strip()
        path_text = path_text.replace("{ ", "{").replace(" }", "}").replace(",}", "}")
        return f"use {path_text}"
    if kind == "mod":
        match = _RUST_MOD_RE.match(joined_text)
        return f"mod {match.group(1)}" if match else joined_text
    if kind == "fn":
        signature = joined_text.split("{", 1)[0].split(";", 1)[0]
        signature = " ".join(signature.split())
        signature = signature.replace("( ", "(").replace(" )", ")").replace(",)", ")")
        return _rust_fn_label(signature)
    if kind == "impl":
        header = joined_text.split("{", 1)[0]
        return f"impl {_rust_impl_label(header)}"
    if kind == "struct":
        match = _RUST_STRUCT_RE.match(joined_text)
        name_part = match.group(1) if match else joined_text
        cut_index = len(name_part)
        for delimiter in ("{", "("):
            delimiter_index = name_part.find(delimiter)
            if delimiter_index != -1:
                cut_index = min(cut_index, delimiter_index)
        return name_part[:cut_index].strip()
    if kind == "enum":
        match = _RUST_ENUM_RE.match(joined_text)
        return (match.group(1) if match else joined_text).split("{", 1)[0].strip()
    if kind == "trait":
        match = _RUST_TRAIT_RE.match(joined_text)
        return (match.group(1) if match else joined_text).split("{", 1)[0].strip()
    return joined_text


def _rust_structure_evidence(source_text: str) -> str:
    """Build compact structural evidence for a Rust file via a line scanner.

    Mirrors the Python evidence shape: one plain-text line per item with a
    ``: L<line>`` suffix (``: L<start>-<end>`` for block items), two-space
    indentation for members (struct fields, enum variants, trait/impl
    methods), and `` — <doc>`` for ``///`` doc comments. Handles visibility,
    generics, lifetimes, ``#[...]`` attributes, ``macro_rules!``, and
    multi-line signatures. Never raises: unparseable input yields whatever
    items were recognized before the problem.
    """
    structure_lines: list[str] = []
    module_doc_lines: list[str] = []
    pending_doc: str | None = None
    block_comment_depth = 0
    current_depth = 0
    block_stack: list[dict[str, Any]] = []
    pending_item: dict[str, Any] | None = None

    for line_number, raw_line in enumerate(source_text.splitlines(), start=1):
        # Doc comments must be inspected on the raw line: the comment stripper
        # below would otherwise eat /// and //! like any other line comment.
        if block_comment_depth == 0:
            raw_stripped = raw_line.strip()
            if raw_stripped.startswith("///"):
                pending_doc = raw_stripped[3:].strip()
                continue
            if raw_stripped.startswith("//!"):
                module_doc_lines.append(raw_stripped[3:].strip())
                continue
        code, block_comment_depth = _strip_rust_comments(raw_line, block_comment_depth)
        stripped = code.strip()
        if not stripped:
            continue
        if stripped.startswith("#[") or stripped.startswith("#!["):
            continue

        if pending_item is None:
            item_kind: str | None = None
            if _RUST_USE_RE.match(stripped):
                item_kind = "use"
            elif _RUST_MOD_RE.match(stripped):
                item_kind = "mod"
            elif _RUST_FN_RE.match(stripped):
                item_kind = "fn"
            elif _RUST_STRUCT_RE.match(stripped):
                item_kind = "struct"
            elif _RUST_ENUM_RE.match(stripped):
                item_kind = "enum"
            elif _RUST_TRAIT_RE.match(stripped):
                item_kind = "trait"
            elif _RUST_IMPL_RE.match(stripped):
                item_kind = "impl"
            if item_kind is None:
                macro_match = _RUST_MACRO_RULES_RE.match(stripped)
                if macro_match:
                    doc_suffix = f" — {pending_doc}" if pending_doc else ""
                    structure_lines.append(f"macro {macro_match.group(1)}: L{line_number}{doc_suffix}")
                    pending_doc = None
                else:
                    top_block = block_stack[-1] if block_stack else None
                    if top_block is not None and current_depth >= top_block["depth"]:
                        if top_block["kind"] == "struct":
                            field_match = _RUST_STRUCT_FIELD_RE.match(stripped)
                            if field_match:
                                field_doc_suffix = f" — {pending_doc}" if pending_doc else ""
                                structure_lines.append(
                                    f"  {field_match.group(1)}: {field_match.group(2)}: "
                                    f"L{line_number}{field_doc_suffix}"
                                )
                                pending_doc = None
                                continue
                        elif top_block["kind"] == "enum":
                            variant_match = _RUST_ENUM_VARIANT_RE.match(stripped)
                            if variant_match:
                                variant_doc_suffix = f" — {pending_doc}" if pending_doc else ""
                                structure_lines.append(
                                    f"  {variant_match.group(1)}: L{line_number}{variant_doc_suffix}"
                                )
                                pending_doc = None
                                # Fall through: struct-variant bodies contain braces.
                # Unconsumed doc comments do not attach to later unrelated items.
                pending_doc = None
                # Shared brace tracking for macro bodies and plain code lines.
                current_depth += stripped.count("{") - stripped.count("}")
                while block_stack and block_stack[-1]["depth"] > current_depth:
                    finished_block = block_stack.pop()
                    if finished_block["line_index"] is not None:
                        start_line = finished_block["start_line"]
                        structure_lines[finished_block["line_index"]] = structure_lines[
                            finished_block["line_index"]
                        ].replace(f": L{start_line}", f": L{start_line}-{line_number}", 1)
                continue
            pending_item = {
                "kind": item_kind,
                "parts": [stripped],
                "start_line": line_number,
                "indent": "  " * current_depth,
            }
        else:
            pending_item["parts"].append(stripped)

        joined = " ".join(pending_item["parts"])
        opens = joined.count("{")
        closes = joined.count("}")
        if pending_item["kind"] == "use":
            # A use item ends at its semicolon; braces inside are path syntax.
            if joined.endswith(";"):
                label = _rust_item_label("use", joined)
                doc_suffix = f" — {pending_doc}" if pending_doc else ""
                structure_lines.append(f"{pending_item['indent']}{label}: L{pending_item['start_line']}{doc_suffix}")
                pending_doc = None
                pending_item = None
            continue
        if joined.endswith(";") and opens == 0:
            label = _rust_item_label(pending_item["kind"], joined)
            doc_suffix = f" — {pending_doc}" if pending_doc else ""
            structure_lines.append(f"{pending_item['indent']}{label}: L{pending_item['start_line']}{doc_suffix}")
            pending_doc = None
            pending_item = None
        elif opens > 0:
            kind = pending_item["kind"]
            start_line = pending_item["start_line"]
            label = _rust_item_label(kind, joined)
            doc_suffix = f" — {pending_doc}" if pending_doc else ""
            line_index = len(structure_lines)
            structure_lines.append(f"{pending_item['indent']}{label}: L{start_line}{doc_suffix}")
            pending_doc = None
            pending_item = None
            depth_before = current_depth
            current_depth += opens - closes
            if current_depth > depth_before:
                block_stack.append(
                    {
                        "kind": kind,
                        "start_line": start_line,
                        "line_index": line_index,
                        "depth": current_depth,
                    }
                )

    if module_doc_lines:
        structure_lines.insert(0, f"module docstring: {module_doc_lines[0]}")
    return "\n".join(structure_lines)[:_SCOUT_STRUCTURE_CAP]


def _iter_repo_scan_files(root: Path) -> list[str]:
    """Deterministic, bounded candidate list for the full-repo scan.

    Walks the project root pruning hidden and heavy directories, keeps only
    known text extensions (plus a few extensionless staples) and files under
    the per-file size cap. Returns project-relative posix paths in sorted
    order, capped at _REPO_SCAN_MAX_FILES.
    """
    candidates: list[str] = []
    for dir_path, dir_names, file_names in os.walk(root):
        dir_names[:] = sorted(
            dir_name for dir_name in dir_names if not dir_name.startswith(".") and dir_name not in _REPO_SCAN_SKIP_DIRS
        )
        for file_name in sorted(file_names):
            if len(candidates) >= _REPO_SCAN_MAX_FILES:
                return candidates
            if file_name not in _REPO_SCAN_EXTRA_NAMES and Path(file_name).suffix.lstrip(".") not in _EXTENSION_MAP:
                continue
            full_path = Path(dir_path) / file_name
            try:
                if full_path.stat().st_size > _REPO_SCAN_MAX_FILE_BYTES:
                    continue
            except OSError:
                continue
            candidates.append(str(full_path.relative_to(root)))
    return candidates


def _git_tracked_files(root: Path) -> list[str]:
    """List the project's git-tracked files, bounded by the repo-scan caps.

    Returns project-relative posix paths in git index order, capped at
    _REPO_SCAN_MAX_FILES and skipping files over _REPO_SCAN_MAX_FILE_BYTES.
    Returns an empty list when git is unavailable — no .git at the root,
    git not installed, or ``git ls-files`` fails — so callers can seed an
    empty primer without error handling.
    """
    if not (root / ".git").exists():
        return []
    try:
        completed = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=root,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if completed.returncode != 0:
        return []
    tracked_files: list[str] = []
    for raw_path in completed.stdout.decode("utf-8", errors="replace").split("\0"):
        if not raw_path:
            continue
        if len(tracked_files) >= _REPO_SCAN_MAX_FILES:
            break
        full_path = root / raw_path
        try:
            if not full_path.is_file() or full_path.stat().st_size > _REPO_SCAN_MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        tracked_files.append(raw_path)
    return tracked_files


class _PrimerCaptureState(enum.Enum):
    """Explicit auto-capture lifecycle state for PrimerManager."""

    ARMED = "armed"
    CAPTURED = "captured"
    CLOSED = "closed"


class PrimerManager:
    """Manages project primer creation, loading, and scout-directive injection.

    Project primers capture the state of a project's files at a point in time.
    The primer stores per-file summaries (generated by the scout subagent in
    the background); the scout owns file selection and answers ask_scout
    queries. The main agent's context carries only a thin scout-first
    directive — no manifest, no primer data.
    """

    def __init__(
        self,
        context: ContextManager,
        understanding_detector: UnderstandingPhaseDetector,
        debug_logger: Callable[[str], None] | None = None,
        subagent_executor: SubagentExecutor | None = None,
        scout_refresh_done_callback: Callable[[], None] | None = None,
        event_bus: IEventBus | None = None,
        saver: Callable[[list[str] | None], str | None] | None = None,
        tool_registry: Any | None = None,
        exclude_patterns: Sequence[str] | None = None,
    ) -> None:
        self._context = context
        self._understanding_detector = understanding_detector
        self._debug_logger = debug_logger
        self._subagent_executor = subagent_executor
        # Configured fnmatch filters (caching.primer_exclude_patterns) layered
        # on the built-in noise patterns; injected by SessionFactory so every
        # capture path and load-primer prune honors them.
        self._exclude_patterns: tuple[str, ...] = tuple(exclude_patterns or ())
        # Invoked after a background scout refresh completes (success or
        # failure) so the UI can refresh primer state. Set by the factory.
        self._scout_refresh_done_callback = scout_refresh_done_callback
        # Background scout refresh task handle (cancelled on session shutdown).
        self._scout_refresh_task: asyncio.Task | None = None
        # Auto-save wiring: when an event bus is provided, the manager
        # subscribes to ToolExecutionFinishedEvent and auto-saves the primer
        # on the first successful file mutation (driven by the tool's
        # self-declared mutates_files/file_path_params metadata — no central
        # list of mutating tool names). The saver callback and tool registry
        # are injected by SessionFactory; without a bus the manager stays
        # inert (tests, bus-less sessions).
        self._event_bus = event_bus
        self._saver = saver
        self._tool_registry = tool_registry
        self._capture_state: _PrimerCaptureState = _PrimerCaptureState.ARMED
        self._auto_save_subscription: Any | None = None
        if event_bus is not None:
            self._auto_save_subscription = event_bus.subscribe(
                ToolExecutionFinishedEvent, self._on_tool_execution_finished
            )

    @property
    def _primer_captured(self) -> bool:
        return self._capture_state == _PrimerCaptureState.CAPTURED

    @_primer_captured.setter
    def _primer_captured(self, value: bool) -> None:
        if self._capture_state == _PrimerCaptureState.CLOSED:
            return
        self._capture_state = _PrimerCaptureState.CAPTURED if value else _PrimerCaptureState.ARMED

    def _on_tool_execution_finished(self, event: ToolExecutionFinishedEvent) -> None:
        """Auto-save the primer on the first successful file mutation.

        Called on the bus thread for every finished tool execution. Latches
        ``CAPTURED`` up front so a failing saver is swallowed and never retried
        on every subsequent tool call (see ``test_primer_auto_save.py``).
        """
        if self._capture_state != _PrimerCaptureState.ARMED or not event.mutates_files or not event.success:
            return
        self._capture_state = _PrimerCaptureState.CAPTURED
        tool_instance = self._tool_registry.get(event.tool_name) if self._tool_registry else None
        candidate_paths = (
            mutation_paths_from_tool_call(tool_instance, event.arguments) if tool_instance is not None else None
        )
        try:
            if self._saver is not None:
                self._saver(candidate_paths)
        except Exception as save_error:
            self._log(f"Auto save_primer on mutation failed: {save_error}")

    def reset_capture_flag(self) -> None:
        """Allow automatic primer capture again for a newly cleared or loaded session."""
        if self._capture_state != _PrimerCaptureState.CLOSED:
            self._capture_state = _PrimerCaptureState.ARMED

    def close(self) -> None:
        """Transition to CLOSED and unsubscribe from the event bus. Safe to call multiple times."""
        self._capture_state = _PrimerCaptureState.CLOSED
        if self._auto_save_subscription is not None:
            self._auto_save_subscription.unsubscribe()
            self._auto_save_subscription = None

    async def cancel_scout_refresh(self) -> None:
        """Cancel any in-flight background scout refresh. Safe to call anytime."""
        scout_task = self._scout_refresh_task
        self._scout_refresh_task = None
        if scout_task is not None and not scout_task.done():
            scout_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await scout_task

    def _log(self, message: str) -> None:
        """Log a debug message if logger is configured."""
        if self._debug_logger:
            self._debug_logger(message)

    def save_project_primer(self, extra_files: list[str] | None = None) -> str | None:
        """Capture current project understanding as a primer file.

        Scans the conversation context for file references and creates a primer
        that can be reloaded in future sessions. Existing tracked files and
        scout summaries are preserved (merged by path) so re-saves never lose
        previously captured understanding.

        Args:
            extra_files: Optional explicit file paths (relative to the project
                root or absolute) to track, e.g. passed by the save_primer tool
                when the model kicks off a primer save.

        Returns:
            The project ID if successful, None otherwise.
        """
        try:
            root = detect_project_root()
            if root is None:
                return None

            project_id = _project_id(root)
            now_iso = datetime.now().isoformat()
            existing_primer = load_primer(project_id, self._exclude_patterns)
            if existing_primer is not None:
                primer = existing_primer
                primer.project_root = str(root)
                primer.project_name = root.name
                primer.updated_at = now_iso
                primer.turn_count = self._context.get_turn_count()
            else:
                primer = ProjectPrimer(
                    project_id=project_id,
                    project_root=str(root),
                    project_name=root.name,
                    created_at=now_iso,
                    updated_at=now_iso,
                    turn_count=self._context.get_turn_count(),
                )

            # Scan top-level dirs (dedupe: re-saves must not accumulate duplicates)
            for entry in sorted(root.iterdir(), key=lambda entry_path: (not entry_path.is_dir(), entry_path.name)):
                if entry.is_dir() and not entry.name.startswith(".") and entry.name not in primer.key_directories:
                    primer.key_directories.append(entry.name)

            resolved_root = root.resolve()

            # Helper: resolve a path to relative-to-root, or None if outside root
            def _resolve_path(file_path_str: str) -> str | None:
                try:
                    candidate_path = Path(file_path_str)
                    if not candidate_path.exists() or not candidate_path.is_file():
                        return None
                    resolved_candidate = candidate_path.resolve()
                    return str(resolved_candidate.relative_to(resolved_root))
                except (ValueError, OSError):
                    return None

            seen_paths: set[str] = set()
            existing_by_path = {entry.path: entry for entry in primer.key_files}

            # Helper: capture a file into the primer with cached structure evidence.
            def _capture_file(relative_path: str) -> None:
                if relative_path in seen_paths:
                    return
                seen_paths.add(relative_path)
                if is_excluded_from_primer(relative_path, self._exclude_patterns):
                    self._log(f"Skipped excluded file during primer save: {relative_path}")
                    return
                full_file_path = resolved_root / relative_path
                try:
                    stat_info = full_file_path.stat()
                    existing_entry = existing_by_path.get(relative_path)
                    if (
                        existing_entry is not None
                        and existing_entry.mtime_ns > 0
                        and existing_entry.mtime_ns == stat_info.st_mtime_ns
                        and existing_entry.size_bytes == stat_info.st_size
                        and (not _structure_eligible(relative_path) or existing_entry.structure)
                    ):
                        return
                    text = full_file_path.read_text(encoding="utf-8", errors="replace")
                    if (
                        existing_entry is not None
                        and existing_entry.content_hash == _hash_file(full_file_path)
                        and (not _structure_eligible(relative_path) or existing_entry.structure)
                    ):
                        existing_entry.mtime_ns = stat_info.st_mtime_ns
                        existing_entry.size_bytes = stat_info.st_size
                        return
                    primer.add_file(
                        relative_path,
                        text,
                        structure=_structure_evidence_for_file(relative_path, text),
                        mtime_ns=stat_info.st_mtime_ns,
                    )
                except OSError as read_error:
                    self._log(f"Skipping unreadable primer file {relative_path}: {read_error}")

            # Path 0: Empty-primer git seed — when the index is empty and the
            # project is git-backed, seed from `git ls-files` so an empty
            # primer auto-populates on first use with no manual save. Bounded
            # by the repo-scan caps (400 files, 512 KB per file); the token
            # budget is enforced by _save_primer_within_budget below. Git-
            # unavailable projects keep the empty primer (no error).
            if not primer.key_files:
                for relative_path in _git_tracked_files(resolved_root):
                    _capture_file(relative_path)

            # Path 1: [File: ...] markers in user/assistant messages (from @file autocomplete)
            # Scan full-fidelity transcript when available so pruned/compacted reads are retained.
            scan_messages = getattr(self._context, "transcript", None) or self._context.messages
            for message in scan_messages:
                content = message.get("content", "")
                role = message.get("role", "")

                if isinstance(content, str):
                    for line in content.splitlines():
                        # Note: user messages carry a "[timestamp] " prefix (make_user_message),
                        # so the marker is not necessarily at line start.
                        marker_index = line.find("[File: ")
                        closing_index = line.find("]", marker_index) if marker_index != -1 else -1
                        if marker_index != -1 and closing_index != -1:
                            file_path_str = line[marker_index + 7 : closing_index]
                            relative_path = _resolve_path(file_path_str)
                            if relative_path:
                                _capture_file(relative_path)

                # Path 2: Tool result messages from the `read` tool
                if role == "tool" and message.get("name") == "read":
                    try:
                        result_data = json.loads(content) if isinstance(content, str) else content
                        if isinstance(result_data, dict):
                            file_path_str = result_data.get("path", "")
                            if file_path_str:
                                relative_path = _resolve_path(file_path_str)
                                if relative_path:
                                    _capture_file(relative_path)
                    except (json.JSONDecodeError, TypeError):
                        pass

            # Path 3: Explicit files passed by the caller (e.g. the save_primer tool).
            # Resolve relative paths against the project root first, then CWD, always
            # enforcing containment inside resolved_root and canonical relative paths.
            for extra_file in extra_files or []:
                candidate_path = Path(extra_file)
                relative_path: str | None = None
                if candidate_path.is_absolute():
                    relative_path = _resolve_path(str(candidate_path))
                else:
                    relative_path = _resolve_path(str(resolved_root / candidate_path))
                    if relative_path is None:
                        relative_path = _resolve_path(str(candidate_path))
                if relative_path:
                    _capture_file(relative_path)

            # Path 4: Bounded full-repo scan — scout tracks the whole project,
            # not just files the session touched. _capture_file dedupes against
            # existing entries (mtime/hash fast path), so unchanged files cost
            # a stat, not a re-read.
            for relative_path in _iter_repo_scan_files(resolved_root):
                _capture_file(relative_path)

            if self._understanding_detector.is_established():
                primer.understanding = (
                    f"Project understanding established at turn "
                    f"{self._understanding_detector.get_understanding_checkpoint_turn()}"
                )

            _save_primer_within_budget(primer)
            self._log(f"Project primer saved: {primer.project_id}")
            self._schedule_scout_refresh(project_id)
            return primer.project_id

        except Exception as exc:
            self._log(f"Failed to save project primer: {exc}")
            return None

    # ── Scout refresh (background summaries) ────────────────────────────────

    async def _run_superseded_scout_refresh(self, prior_task: asyncio.Task | None, project_id: str) -> dict[str, Any]:
        """Wait for any cancelled previous refresh to unwind before running the replacement."""
        if prior_task is not None and not prior_task.done():
            prior_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await prior_task
        return await self.refresh_primer_summaries(project_id)

    def _schedule_scout_refresh(self, project_id: str) -> None:
        """Fire-and-forget a background scout refresh if a running loop exists.

        Serializes superseding refreshes by awaiting cancellation of the prior
        task so two refreshes never race on the same primer file.
        """
        if self._capture_state == _PrimerCaptureState.CLOSED or self._subagent_executor is None:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._log("Scout refresh skipped: no running event loop")
            return
        prior_task = self._scout_refresh_task
        task = running_loop.create_task(self._run_superseded_scout_refresh(prior_task, project_id))
        self._scout_refresh_task = task
        task.add_done_callback(self._on_scout_refresh_done)

    def _on_scout_refresh_done(self, task: asyncio.Task) -> None:
        """Observe the scout refresh outcome so failures are logged, not swallowed."""
        if self._scout_refresh_task is task:
            self._scout_refresh_task = None
        if task.cancelled() or self._capture_state == _PrimerCaptureState.CLOSED:
            return
        exception = task.exception()
        if exception is not None:
            self._log(f"Scout refresh failed: {exception}")
        if self._scout_refresh_done_callback is not None:
            self._scout_refresh_done_callback()

    @staticmethod
    def _chunk_stale_entries(stale_entries: list[FileEntry]) -> list[list[FileEntry]]:
        """Split stale entries into bounded batches for the scout.

        Bounded by both file count and estimated evidence characters so a
        batch of very large files cannot blow the per-call prompt size.
        Per-entry evidence size is estimated from the stored size (capped at
        the content cap) plus the cached structure length.
        """
        chunks: list[list[FileEntry]] = []
        current_chunk: list[FileEntry] = []
        current_chars = 0
        for file_entry in stale_entries:
            entry_chars = min(file_entry.size_bytes, _SCOUT_CONTENT_CAP) + len(file_entry.structure)
            if current_chunk and (
                len(current_chunk) >= _SCOUT_CHUNK_MAX_FILES
                or current_chars + entry_chars > _SCOUT_CHUNK_MAX_EVIDENCE_CHARS
            ):
                chunks.append(current_chunk)
                current_chunk = []
                current_chars = 0
            current_chunk.append(file_entry)
            current_chars += entry_chars
        if current_chunk:
            chunks.append(current_chunk)
        return chunks

    def _publish_scout_progress(self, primer: ProjectPrimer, new_hashes_by_path: dict[str, str]) -> None:
        """Emit ScoutProgressEvent so the UI counter advances as files are summarised.

        The background refresh only republishes full primer state when it
        finishes (via the done callback), so without this the primer panel sits
        at '0/N scouting…' for the whole run. Publishing after every file gives
        live '1/N', '2/N', … progress. No-op without an event bus (tests,
        bus-less sessions).
        """
        if self._event_bus is None:
            return
        summarised_count = sum(1 for file_entry in primer.key_files if file_entry.summary)
        stale_count = sum(
            1
            for file_entry in primer.key_files
            if not file_entry.summary
            or file_entry.content_hash != new_hashes_by_path.get(file_entry.path, file_entry.content_hash)
        )
        self._event_bus.publish(
            ScoutProgressEvent(
                project_id=primer.project_id,
                file_count=len(primer.key_files),
                summarised_count=summarised_count,
                stale_count=stale_count,
            )
        )

    async def refresh_primer_summaries(self, project_id: str) -> dict[str, Any]:
        """Run the scout subagent over stale/un-summarized primer files.

        Hash-gated: only files whose content changed since the last save (or
        that lack a summary) are sent to the scout. Stale files are processed
        in bounded chunks (see _chunk_stale_entries); each chunk is merged and
        persisted independently, so partial progress survives cancellation or
        a mid-loop failure. Only files that actually received a summary are
        marked fresh — silently skipped files stay stale for a later cycle.

        Returns:
            Dict with 'scouted' (count), 'skipped' (count), 'chunks' (invocation
            count), and 'error' if any chunk failed.
        """
        result: dict[str, Any] = {"scouted": 0, "skipped": 0, "chunks": 0}
        try:
            root = detect_project_root()
            if root is None:
                result["error"] = "no project root"
                return result

            primer = load_primer(project_id, self._exclude_patterns)
            if primer is None:
                result["error"] = "primer not found"
                return result

            # Re-hash against disk to find files that changed since last save.
            # verify_files keeps each changed entry's last verified content_hash
            # intact until mark_fresh() advances it after a new summary lands,
            # so saving after chunk 1 never marks chunk 2's failed files fresh.
            changed_paths = set(primer.verify_files(root))
            new_hashes_by_path = {
                file_entry.path: primer.observed_hash(file_entry.path) or file_entry.content_hash
                for file_entry in primer.key_files
            }

            stale_entries: list[FileEntry] = [
                file_entry
                for file_entry in primer.key_files
                if not file_entry.summary or file_entry.path in changed_paths
            ]

            result["skipped"] = len(primer.key_files) - len(stale_entries)
            if not stale_entries:
                primer.mark_all_fresh()
                return result

            for chunk in self._chunk_stale_entries(stale_entries):
                result["chunks"] += 1
                file_evidence = self._gather_scout_evidence(root, chunk)

                invocation = await self._subagent_executor.execute(
                    agent="scout",
                    payload={
                        "project_name": primer.project_name,
                        "project_root": str(root),
                        # Cumulative: each chunk sees the narrative updated by
                        # earlier chunks ("update if stale" per the prompt).
                        "prior_understanding": primer.understanding,
                        "files": file_evidence,
                    },
                    context={"path": str(root), "depth": "quick"},
                )
                if not invocation.success or invocation.response is None:
                    # Keep going: one bad chunk (e.g. a transient endpoint
                    # error) should not discard summaries the other chunks
                    # produced. The last error is reported in the result.
                    result["error"] = invocation.error or "scout invocation failed"
                    self._log(f"Scout chunk {result['chunks']} failed: {result['error']}")
                    continue

                scout_result = invocation.response.result or {}
                summary_by_path = {
                    str(file_item.get("path", "")): str(file_item.get("summary", ""))
                    for file_item in scout_result.get("files", [])
                    if isinstance(file_item, dict)
                }

                chunk_scouted = 0
                for file_entry in chunk:
                    new_summary = summary_by_path.get(file_entry.path, "").strip()
                    if new_summary:
                        file_entry.summary = new_summary[:_SUMMARY_CAP]
                        if file_entry.path in new_hashes_by_path:
                            file_entry.content_hash = new_hashes_by_path[file_entry.path]
                        primer.mark_fresh(file_entry.path)
                        chunk_scouted += 1
                        result["scouted"] += 1
                        # Advance the UI progress counter after every file,
                        # not just when the whole refresh finishes.
                        self._publish_scout_progress(primer, new_hashes_by_path)

                understanding_text = str(scout_result.get("understanding", "")).strip()
                if understanding_text:
                    primer.understanding = understanding_text

                # Persist after every chunk so cancellation (a new save
                # supersedes this refresh) or a later chunk failure keeps the
                # summaries already produced.
                primer.updated_at = datetime.now().isoformat()
                _save_primer_within_budget(primer)
                self._log(f"Scout chunk {result['chunks']}: summarized {chunk_scouted} of {len(chunk)} file(s)")

            if result["scouted"] == 0 and "error" not in result:
                # The scout answered but summarized nothing: nothing was
                # marked fresh, so the files stay stale for the next cycle.
                result["error"] = "scout returned no usable summaries"
            return result

        except Exception as exc:
            result["error"] = str(exc)
            self._log(f"Scout refresh failed: {exc}")
            return result

    def _gather_scout_evidence(self, root: Path, stale_entries: list[FileEntry]) -> list[dict[str, Any]]:
        """Build per-file evidence (content + structure) for the scout prompt."""
        file_evidence: list[dict[str, Any]] = []
        for file_entry in stale_entries:
            full_path = root / file_entry.path
            evidence: dict[str, Any] = {"path": file_entry.path, "language": file_entry.language}
            try:
                if not full_path.is_file():
                    evidence["content"] = ""
                    evidence["structure"] = ""
                    file_evidence.append(evidence)
                    continue
                source_text = full_path.read_text(encoding="utf-8", errors="replace")
                evidence["content"] = source_text[:_SCOUT_CONTENT_CAP]
                evidence["structure"] = _structure_evidence_for_file(file_entry.path, source_text)
            except OSError as read_error:
                self._log(f"Scout evidence unreadable for {file_entry.path}: {read_error}")
                evidence["content"] = ""
                evidence["structure"] = ""
            file_evidence.append(evidence)
        return file_evidence

    def load_project_primer(self) -> dict[str, Any] | None:
        """Load the project primer for the current working directory.

        Returns:
            Dict with primer info (project_id, project_name, file_count, etc.)
            or None if no primer exists.
        """
        try:
            root = detect_project_root()
            if root is None:
                return None

            primer = load_primer(_project_id(root), self._exclude_patterns)
            seeded_now = False
            if (primer is None or not primer.key_files) and (root / ".git").exists():
                # Empty (or missing) primer on a git-backed project: auto-seed
                # from git so first use needs no manual save. Non-git projects
                # keep the empty primer (no error). The seed save schedules its
                # own scout refresh, so the load-time check below skips it.
                self.save_project_primer()
                primer = load_primer(_project_id(root), self._exclude_patterns)
                seeded_now = True
            if primer is None:
                return None

            changed_paths = primer.verify_files(root)  # detects stale files without advancing hashes

            # Self-healing scout refresh: the background refresh is only
            # scheduled on save, so a session that exits before the refresh
            # completes (e.g. the first run that seeds the primer) leaves the
            # remaining files un-summarised, and later launches never
            # re-trigger it because the primer is no longer empty. Re-schedule
            # on load whenever entries lack a summary or went stale.
            if not seeded_now and primer.key_files:
                unsummarised_count = sum(1 for file_entry in primer.key_files if not file_entry.summary)
                if unsummarised_count or changed_paths:
                    self._schedule_scout_refresh(primer.project_id)

            manifest_text, _ = self._build_manifest_text(primer)
            return {
                "project_id": primer.project_id,
                "project_name": primer.project_name,
                "primer_path": str(_primer_path(primer.project_id)),
                "file_count": len(primer.key_files),
                "turn_count": primer.turn_count,
                "understanding": primer.understanding,
                "summarised_count": sum(1 for file_entry in primer.key_files if file_entry.summary),
                "stale_count": len(changed_paths),
                "manifest_tokens": count_tokens(manifest_text),
            }

        except Exception as exc:
            self._log(f"Failed to load project primer: {exc}")
            return None

    def inject_primer_files(self) -> dict[str, Any]:
        """Inject the thin scout-first directive into the agent's context.

        The main agent carries no primer data: the scout owns file selection
        end to end. The only injected message is a directive telling the agent
        to consult the scout (ask_scout tool) before changing any files — the
        scout answers which files a task needs from its stored per-file
        summaries, and the agent reads those files in full with the read tool.

        Before injecting, stale entries (content hash changed or missing
        structure evidence) are refreshed locally: structure evidence is
        re-derived from disk with no LLM involvement, and the new hashes are
        persisted so the refresh is hash-gated like the scout summaries.
        Stale scout *summaries* are NOT regenerated here (that costs an LLM
        call and happens on the next background scout refresh).

        The directive is placed in the stable system prefix (right after the
        system prompt) so prompt caching can reuse it across turns, and
        re-injection replaces the previous copy in place instead of stacking
        duplicates. Legacy manifest/pointer messages from older builds are
        swept out on every injection.

        Returns:
            Dict with 'injected' (1 if the directive was placed, else 0),
            'total' (file count), 'injected_files' (tracked paths, for UI
            display), 'structure_refreshed' (count of locally re-derived
            entries), and 'omitted_files' (always 0 — the manifest is no
            longer injected).
        """
        result: dict[str, Any] = {
            "injected": 0,
            "total": 0,
            "injected_files": [],
            "structure_refreshed": 0,
            "omitted_files": 0,
        }

        try:
            root = detect_project_root()
            if root is None:
                return result

            primer = load_primer(_project_id(root), self._exclude_patterns)
            if primer is None:
                return result

            result["total"] = len(primer.key_files)
            if not primer.key_files:
                return result

            # Refresh stale structural evidence locally before injection so
            # the scout never answers from structure data of an old revision.
            result["structure_refreshed"] = self._refresh_structure_evidence(root, primer)

            # The main agent carries no primer data: inject only the thin
            # scout-first directive. Sweep any previous directive copy
            # (idempotent re-injection, e.g. after /clear) and any legacy
            # manifest/pointer message left by older builds, then place the
            # fresh directive in the stable system prefix.
            # remove_messages_with_prefix rebases the context's turn/file-block
            # indexes; any role counts, because pre-fix builds injected the
            # manifest as a user message.
            removed_count = self._context.remove_messages_with_prefix(_MANIFEST_PREFIX)
            removed_count += self._context.remove_messages_with_prefix(_SCOUT_DIRECTIVE_PREFIX)
            if removed_count:
                self._context.recalculate_tokens()
            self._context.insert_system_after_prompt(_SCOUT_DIRECTIVE_TEXT)

            result["injected"] = 1
            result["injected_files"] = [file_entry.path for file_entry in primer.key_files]
            return result

        except Exception as exc:
            self._log(f"Failed to inject primer files: {exc}")
            return result

    def _build_manifest_text(self, primer: ProjectPrimer) -> tuple[str, int]:
        """Build the primer manifest text without context side effects.

        Uses cached summaries and structure evidence as-is (no disk
        re-derivation), so it is safe to call for size estimates.

        Returns:
            Tuple of (manifest_text, omitted_count).
        """
        manifest_lines = [
            f"{_MANIFEST_PREFIX} for {primer.project_name} — summaries of tracked files. "
            "Use the read tool to inspect any file in full.]"
        ]
        if primer.understanding:
            manifest_lines.append(f"Understanding: {primer.understanding}")
        manifest_lines.append("Tracked files:")

        # Budget the manifest body so large projects (a Django install can
        # track hundreds of files) cannot blow up every session's context.
        # Entries that fit get their summary (or fallback structure); the
        # rest are listed by path only, with an overflow note.
        budget_remaining = _MANIFEST_BUDGET_CHARS
        omitted_count = 0
        for file_entry in primer.key_files:
            if file_entry.summary:
                entry_text = f"- {file_entry.path}: {file_entry.summary}"
                fits = len(entry_text) <= budget_remaining
                if fits:
                    budget_remaining -= len(entry_text)
            else:
                # No scout summary yet: include cached structure evidence
                # as a cheap fallback so the model still knows what the
                # file contains. Summarised files stay one line — the
                # summary supersedes the signature dump, keeping the
                # manifest small once the scout has run.
                entry_text = f"- {file_entry.path}: (no summary yet)"
                structure_text = file_entry.structure or ""
                candidate_text = f"{entry_text}\n{structure_text}" if structure_text else entry_text
                fits = len(candidate_text) <= budget_remaining
                if fits:
                    entry_text = candidate_text
                    budget_remaining -= len(entry_text)
            if not fits:
                omitted_count += 1
                entry_text = f"- {file_entry.path}"
            manifest_lines.append(entry_text)

        if omitted_count:
            manifest_lines.append(
                f"({omitted_count} further tracked file(s) omitted to keep the manifest "
                "within budget — read them on demand.)"
            )

        return "\n".join(manifest_lines), omitted_count

    def _refresh_structure_evidence(self, root: Path, primer: ProjectPrimer) -> int:
        """Re-derive structure evidence locally for stale or evidence-less entries.

        LLM-free: reads each file from disk and rebuilds the structural
        evidence (Python and Rust). Files whose content hash changed since the
        cached evidence were derived also get their hash updated and are
        persisted, so repeated injections are hash-gated no-ops.

        Returns the number of entries refreshed.
        """
        refreshed = 0
        hash_changed = False
        for file_entry in primer.key_files:
            full_path = root / file_entry.path
            # Only structural-language files (.py/.rs) yield structural
            # evidence; other files always have structure == "" and must not
            # be re-read every time.
            evidence_is_missing = _structure_eligible(file_entry.path) and not file_entry.structure
            try:
                stat_info = full_path.stat()
            except OSError:
                stat_info = None

            if (
                stat_info is not None
                and not evidence_is_missing
                and file_entry.mtime_ns > 0
                and stat_info.st_mtime_ns == file_entry.mtime_ns
                and stat_info.st_size == file_entry.size_bytes
            ):
                continue

            try:
                current_hash = _hash_file(full_path)
            except OSError:
                current_hash = None
            hash_is_stale = current_hash is None or current_hash != file_entry.content_hash
            if not hash_is_stale and not evidence_is_missing:
                if stat_info is not None:
                    file_entry.mtime_ns = stat_info.st_mtime_ns
                    file_entry.size_bytes = stat_info.st_size
                continue
            if current_hash is None:
                # Unreadable or deleted: drop stale evidence rather than
                # presenting structure data for a file that is not there.
                file_entry.structure = ""
                hash_changed = True
                refreshed += 1
                continue
            source_text = full_path.read_text(encoding="utf-8", errors="replace")
            file_entry.structure = _structure_evidence_for_file(file_entry.path, source_text)
            if hash_is_stale:
                # Only advance content_hash/mtime_ns when no summary exists yet.
                # If a summary is present, keep both content_hash stale and
                # mtime_ns == 0 so subsequent fast-paths still detect the change
                # and trigger scout re-summarization.
                if not file_entry.summary:
                    file_entry.content_hash = current_hash
                    if stat_info is not None:
                        file_entry.mtime_ns = stat_info.st_mtime_ns
                        file_entry.size_bytes = stat_info.st_size
                else:
                    file_entry.mtime_ns = 0
                hash_changed = True
            elif stat_info is not None:
                file_entry.mtime_ns = stat_info.st_mtime_ns
                file_entry.size_bytes = stat_info.st_size
            refreshed += 1
        if refreshed and hash_changed:
            try:
                _save_primer_within_budget(primer)
            except Exception as save_error:
                self._log(f"Failed to persist refreshed structure evidence: {save_error}")
        return refreshed

    def track_file(self, path: str) -> bool:
        """Add a file to the project primer.

        Args:
            path: Path to the file (relative to project root).

        Returns:
            True on success, False otherwise (including excluded temp/noise paths).
        """
        try:
            root = detect_project_root()
            if root is None:
                return False

            primer = load_primer(_project_id(root), self._exclude_patterns)
            if primer is None:
                return False

            if is_excluded_from_primer(path, self._exclude_patterns):
                self._log(f"Refused to track excluded temporary/noise file: {path}")
                return False

            resolved_root = root.resolve()
            resolved_target = (root / path).resolve()
            if not resolved_target.is_relative_to(resolved_root) or not resolved_target.is_file():
                return False

            relative_target = str(resolved_target.relative_to(resolved_root))
            if is_excluded_from_primer(relative_target, self._exclude_patterns):
                self._log(f"Refused to track excluded temporary/noise file: {relative_target}")
                return False
            stat_info = resolved_target.stat()
            text = resolved_target.read_text(encoding="utf-8", errors="replace")
            primer.add_file(
                relative_target,
                text,
                structure=_structure_evidence_for_file(relative_target, text),
                mtime_ns=stat_info.st_mtime_ns,
            )
            primer.mark_fresh(relative_target)
            _save_primer_within_budget(primer)
            self._log(f"Tracked file: {relative_target}")
            return True

        except Exception as exc:
            self._log(f"Failed to track file {path}: {exc}")
            return False

    def untrack_file(self, path: str) -> bool:
        """Remove a file from the project primer.

        Args:
            path: Path to the file (relative to project root).

        Returns:
            True on success, False otherwise.
        """
        try:
            root = detect_project_root()
            if root is None:
                return False

            primer = load_primer(_project_id(root), self._exclude_patterns)
            if primer is None:
                return False

            primer.remove_file(path)
            _save_primer_within_budget(primer)
            self._log(f"Untracked file: {path}")
            return True

        except Exception as exc:
            self._log(f"Failed to untrack file {path}: {exc}")
            return False
