"""Context manager — message accumulation, token tracking, compaction trigger."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import pkgutil
from copy import deepcopy
from pathlib import Path
from typing import Any

from dendrophis.caching.file_tracker import FileBlockTracker
from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.tokenizer import count_messages_tokens, count_tokens
from dendrophis.llm.models import (
    make_assistant_message,
    make_tool_result_message,
    make_user_message,
)

# Fixed per-message framing overhead (role, separators) as estimated by the tokenizer.
_MESSAGE_OVERHEAD_TOKENS = 4

# Token-count estimate for the visual-system-prompt rendering path.
_VISUAL_SYSTEM_PROMPT_TOKENS = 310

logger = logging.getLogger(__name__)

# Context-bookkeeping tool policy is derived from BaseTool class metadata
# (reads_files / mutates_files / blanket_invalidates_files), populated dynamically
# from the built-in tool modules via _populate_tool_policy(). This module must
# NOT import dendrophis.tools (its factory pulls session components -> cycle);
# instead it walks the built-ins package with pkgutil and reads class attributes.
_tool_policy_populated = False
_read_tool_names: set[str] = set()
_path_mutating_tool_names: set[str] = set()
_blanket_invalidating_tool_names: set[str] = set()


def _populate_tool_policy() -> None:
    """Fill the dedup-policy name sets from BaseTool class metadata lazily on first use.

    Idempotent: walks dendrophis.tools.builtins, imports each module, and
    collects concrete BaseTool subclasses by their declared flags. Tools that
    add or drop a flag need no change here — adding a tool is a one-file job,
    same as the rest of the declarative tool metadata.
    """
    global _tool_policy_populated
    if _tool_policy_populated:
        return

    from dendrophis.tools.base import BaseTool

    builtins_package = importlib.import_module("dendrophis.tools.builtins")
    for module_info in pkgutil.walk_packages(builtins_package.__path__, f"{builtins_package.__name__}."):
        try:
            tool_module = importlib.import_module(module_info.name)
        except ImportError as import_error:  # pragma: no cover - broken optional dep
            logger.warning("Skipping tool module %s for policy scan: %s", module_info.name, import_error)
            continue
        for attribute_name in dir(tool_module):
            candidate = getattr(tool_module, attribute_name)
            if not isinstance(candidate, type) or not issubclass(candidate, BaseTool):
                continue
            if candidate.__module__ != tool_module.__name__ or getattr(candidate, "__abstractmethods__", None):
                continue
            canonical_name = _canonical_tool_name(candidate)
            if candidate.reads_files:
                _read_tool_names.add(canonical_name)
            elif candidate.mutates_files:
                _path_mutating_tool_names.add(canonical_name)
            elif candidate.blanket_invalidates_files:
                _blanket_invalidating_tool_names.add(canonical_name)
    _tool_policy_populated = True


def _canonical_tool_name(tool_class: type) -> str:
    """Canonical tool name for policy bookkeeping.

    ``name`` is usually an instance property, so read the class-level
    annotation default when one exists and fall back to instantiating
    stateless tools (their ``__init__`` defaults cover dependency-injected
    fields). Unresolvable names are skipped.
    """
    declared_name = getattr(tool_class, "_declared_name", None)
    if isinstance(declared_name, str) and declared_name:
        return declared_name
    try:
        return tool_class().name
    except Exception:  # pragma: no cover - exotic DI requirements
        return ""


def __getattr__(attribute_name: str) -> Any:
    """Lazily populate tool-policy sets when accessed directly as module attributes."""
    if attribute_name == "_READ_TOOL_NAMES":
        _populate_tool_policy()
        return _read_tool_names
    if attribute_name == "_PATH_MUTATING_TOOL_NAMES":
        _populate_tool_policy()
        return _path_mutating_tool_names
    if attribute_name == "_BLANKET_INVALIDATING_TOOL_NAMES":
        _populate_tool_policy()
        return _blanket_invalidating_tool_names
    raise AttributeError(f"module {__name__!r} has no attribute {attribute_name!r}")


# Cap on the read-dedup hash caches to prevent unbounded growth.
_READ_HASH_CACHE_LIMIT = 500


def _reject_synthetic_tool_name(name: str) -> None:
    """Reject 9-char hex strings used as tool names.

    Such IDs are hashed placeholders leaking from tool-call processing; a real
    tool name can never look like this, so its presence indicates an upstream bug.
    """
    if len(name) == 9 and all(character in "0123456789abcdef" for character in name):
        raise ValueError(f"Tool name cannot be hashed ID: {name}. This indicates a bug in tool call processing.")


def _file_fence(path: str, content: str) -> str:
    """Wrap file content in a markdown fenced block with path header."""
    suffix = Path(path).suffix.lstrip(".")
    lang = suffix or "text"
    return f"[File: {path}]\n```{lang}\n{content}\n```"


def _normalized_dedup_path(path: str) -> str:
    """Canonical form of a path for read-dedup hash keys.

    Resolves symlinks and relative prefixes ("./foo.py", absolute paths to the
    same file) so a read tracked under one spelling still matches invalidation
    and re-reads issued under another. Non-existent paths keep their absolute
    form via strict=False.
    """
    return str(Path(path).resolve())


def _merge_nudge_exchange(triplet: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Merge a continuation-nudge exchange (assistant, user nudge, assistant).

    Returns the merged assistant message, or None when the triplet is not a
    nudge exchange or merging would produce an empty assistant turn the API
    may reject. The pre-nudge turn has no tool calls (that's what triggered
    the nudge), so the post-nudge turn's tool_calls/reasoning are the ones
    to keep.
    """
    before, nudge, last = triplet[-3], triplet[-2], triplet[-1]
    if last.get("role") != "assistant" or nudge.get("role") != "user" or before.get("role") != "assistant":
        return None
    before_content = before.get("content") or ""
    last_content = last.get("content") or ""
    merged_content = (before_content + "\n\n" + last_content).strip()
    if not merged_content and not last.get("tool_calls"):
        return None
    merged: dict[str, Any] = {"role": "assistant", "content": merged_content or None}
    if last.get("tool_calls"):
        merged["tool_calls"] = last["tool_calls"]
    if last.get("reasoning_content"):
        merged["reasoning_content"] = last["reasoning_content"]
    elif before.get("reasoning_content"):
        merged["reasoning_content"] = before["reasoning_content"]
    return merged


class ContextManager:
    """Owns the conversation message list and token bookkeeping."""

    MAX_FILE_BYTES = 200_000

    def __init__(
        self,
        config: DendrophisConfig,
    ) -> None:
        self._config = config
        self.messages: list[dict[str, Any]] = []
        # Full-fidelity record of everything appended, captured before any
        # lossy transform (read-dedup stubs, pruning, compaction) touches the
        # LLM working set above. Display, export, and persistence read from
        # this list, so scroll-back and session files keep original content
        # while the model still receives the compacted view. Mirrored as deep
        # copies: prune()/compact() mutate working-set dicts in place.
        self.transcript: list[dict[str, Any]] = []
        self.token_count: int = 0
        self._system_prompt = config.effective_system_prompt()
        self._turn_count: int = 0  # Incremented each time user sends a message
        self._turn_to_index: dict[int, int] = {0: 0}  # Turn 0 is system prompt
        # File tracking for Phase 2 caching
        self._file_tracker = FileBlockTracker(_stable_threshold=config.caching.tier2_file_blocks_stable_turns)
        # Dedup: track SHA256 hashes of read contents (skip identical read results per file path).
        # Both dicts double as FIFO caches: insertion order decides which entry is evicted
        # first when the cap is exceeded.
        self._read_file_hashes: dict[str, str] = {}
        self._raw_read_hashes: dict[str, None] = {}
        # Watermark for compactor.prune() so repeated calls above the threshold
        # skip already-pruned prefix messages instead of re-scanning the history.
        self._last_pruned_index: int = 0
        self._last_pruned_anchor: dict[str, Any] | None = None
        self._init_system()

    def _init_system(self) -> None:
        if self._system_prompt:
            system_content = self._system_prompt
            msg: dict[str, Any] = {"role": "system", "content": system_content}
            self.messages = [msg]
            self.transcript = [deepcopy(msg)]
            if self._config.llm.visual_system_prompt:
                # Visual rendering ignores text length; use the fixed estimate.
                self.token_count = _VISUAL_SYSTEM_PROMPT_TOKENS
            else:
                self.token_count = count_tokens(system_content)

    def update_system_prompt_caching(self, caching_enabled: bool) -> None:
        """Update cache_control markers after the active model's caching support is known.

        When caching is disabled or unsupported by the active model, strips
        ``cache_control`` from every message in ``self.messages`` so stale
        markers from a prior caching model are never sent to a non-caching one.
        """
        if not self.messages:
            return

        if not caching_enabled:
            for message in self.messages:
                if isinstance(message, dict):
                    message.pop("cache_control", None)
            return

        system_msg = self.messages[0]
        if system_msg.get("role") != "system":
            return

        if self._config.caching.tier1_system_prompt:
            system_msg["cache_control"] = {"type": "ephemeral"}
        else:
            system_msg.pop("cache_control", None)

    # ── Appenders ──────────────────────────────────────────────────────────────

    def _record_message(self, message: dict[str, Any], content_tokens: int, insert_index: int | None = None) -> None:
        """Place a message into context and account for its tokens in one place.

        Every message added to the conversation goes through this so the token-count
        invariant (content tokens + fixed per-message overhead) cannot drift between
        append sites.
        """
        if insert_index is None:
            self.messages.append(message)
        else:
            self.messages.insert(insert_index, message)
        self.token_count += content_tokens + _MESSAGE_OVERHEAD_TOKENS

    def _mirror_to_transcript(self, message: dict[str, Any], insert_index: int | None = None) -> None:
        """Append a deep copy of a message to the full-fidelity transcript.

        The copy is mandatory: prune()/compact()/tail-shrinking mutate the
        LLM working-set dicts in place, and the transcript must keep the
        original content for display and persistence.
        """
        mirrored = deepcopy(message)
        if insert_index is None:
            self.transcript.append(mirrored)
        else:
            self.transcript.insert(min(insert_index, len(self.transcript)), mirrored)

    def append_user(self, text: str, images: list[str] | tuple[str, ...] | None = None) -> None:
        msg = make_user_message(text, images)
        # Image blocks have no textual tokens; charge the same flat estimate
        # the tokenizer uses for image_url blocks.
        self._record_message(msg, count_tokens(text) + 310 * len(images or ()))
        self._mirror_to_transcript(msg)
        self._turn_count += 1
        self._turn_to_index[self._turn_count] = len(self.messages) - 1

    def append_system(self, text: str) -> None:
        """Append a system message (e.g., for memory associations)."""
        msg: dict[str, Any] = {"role": "system", "content": text}
        self._record_message(msg, count_tokens(text))
        self._mirror_to_transcript(msg)

    def append_system_working_only(self, text: str) -> None:
        """Append a synthetic system message to the LLM working set without polluting transcript."""
        msg: dict[str, Any] = {"role": "system", "content": text}
        self._record_message(msg, count_tokens(text))

    def pop_last_user(self) -> bool:
        """Remove the trailing user message (e.g. a failed continuation nudge) and keep indexes synced."""
        if not self.messages or self.messages[-1].get("role") != "user":
            return False
        popped_message = self.messages.pop()
        if (
            self.transcript
            and self.transcript[-1].get("role") == "user"
            and self.transcript[-1].get("content") == popped_message.get("content")
        ):
            self.transcript.pop()
        if self._turn_count > 0:
            self._turn_to_index.pop(self._turn_count, None)
            self._turn_count -= 1
        self.reset_prune_watermark()
        self.recalculate_tokens()
        return True

    def insert_system_after_prompt(self, text: str) -> None:
        """Insert a stable system message right after the system prompt (index 1).

        Used for content that belongs to the cacheable prefix (e.g. the primer
        manifest): placing it early keeps it stable across turns so prompt
        caching can reuse it. Any stored positional index (turn map, file
        blocks) is rebased afterwards — never let raw list indexes escape this
        class without a rebase.
        """
        msg: dict[str, Any] = {"role": "system", "content": text}
        insert_index = 1 if self.messages and self.messages[0].get("role") == "system" else 0
        self._record_message(msg, count_tokens(text), insert_index=insert_index)
        self._mirror_to_transcript(msg, insert_index=insert_index)
        # Insertion at `insert_index` shifted every later position by one.
        for turn_number in range(self._turn_count, 0, -1):
            self._turn_to_index[turn_number] += 1
        self._file_tracker.shift_message_indexes(removed_count=0, inserted_count=1)
        self.reset_prune_watermark()

    def remove_messages_with_prefix(self, prefix: str) -> int:
        """Remove every message whose string content starts with `prefix`.

        Returns the number of messages removed. Used for idempotent re-injection
        of prefixed blocks (e.g. the primer manifest). Rebases the turn map and
        file-block indexes; token counts must be recomputed by the caller via
        recalculate_tokens().
        """
        removed_indices = [
            message_index
            for message_index, message in enumerate(self.messages)
            if isinstance(message.get("content"), str) and message["content"].startswith(prefix)
        ]
        if not removed_indices:
            return 0
        removal_set = set(removed_indices)
        self.messages = [
            message for message_index, message in enumerate(self.messages) if message_index not in removal_set
        ]
        self.transcript = [
            message
            for message in self.transcript
            if not (isinstance(message.get("content"), str) and message["content"].startswith(prefix))
        ]
        self._rebuild_indexes_after_removal(removal_set)
        self.recalculate_tokens()
        return len(removed_indices)

    def _rebuild_indexes_after_removal(self, removed_indices: set[int]) -> None:
        """Rebase the turn map and file-block indexes after messages were removed.

        Turn 0 keeps pointing at the current head (the system prompt in the
        normal case); turn numbers are reassigned to surviving user messages so
        no stale positional index escapes into long-lived state.
        """
        rebuilt_turn_map: dict[int, int] = {0: 0}
        surviving_turn_count = 0
        for message_index, message in enumerate(self.messages):
            if message.get("role") == "user":
                surviving_turn_count += 1
                rebuilt_turn_map[surviving_turn_count] = message_index
        self._turn_count = surviving_turn_count
        self._turn_to_index = rebuilt_turn_map

        for file_block in self._file_tracker.all_file_blocks():
            if file_block.message_index < 0:
                continue
            if file_block.message_index in removed_indices:
                file_block.message_index = -1
                file_block.cached = False
                continue
            removals_before = sum(1 for removed_index in removed_indices if removed_index < file_block.message_index)
            file_block.message_index -= removals_before
        self.reset_prune_watermark()

    def append_assistant(
        self,
        content: str,
        tool_calls: list[dict[str, Any]] | None = None,
        reasoning_content: str | None = None,
    ) -> None:
        assistant_message = make_assistant_message(content, tool_calls, reasoning_content)
        tool_calls_tokens = 0
        if tool_calls:
            for call_entry in tool_calls:
                function_spec = call_entry.get("function", {}) if isinstance(call_entry, dict) else {}
                tool_calls_tokens += count_tokens(str(function_spec.get("name", "")))
                tool_calls_tokens += count_tokens(str(function_spec.get("arguments", "")))
        content_tokens = (
            count_tokens(content) + (count_tokens(reasoning_content) if reasoning_content else 0) + tool_calls_tokens
        )
        self._record_message(assistant_message, content_tokens)
        self._mirror_to_transcript(assistant_message)

    def append_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        """Append a tool result message, maintaining the read-dedup caches.

        Unchanged read results are replaced with a compact stub rather than
        dropped, keeping assistant.tool_calls strictly paired with tool messages.
        """
        _reject_synthetic_tool_name(name)
        # Mirror the original result before read-dedup stubbing replaces it:
        # the transcript keeps full content for display and persistence.
        self._mirror_to_transcript(make_tool_result_message(tool_call_id, name, content))
        self._invalidate_hashes_for_tool_result(name, content)
        if not _tool_policy_populated:
            _populate_tool_policy()
        if name in _read_tool_names:
            content = self._stub_if_unchanged_read(content)
            self._evict_oldest_read_hashes()
        tool_message = make_tool_result_message(tool_call_id, name, content)
        self._record_message(tool_message, count_tokens(content))

    def _invalidate_hashes_for_tool_result(self, tool_name: str, content: str) -> None:
        """Maintain read-dedup caches after a tool result arrives.

        Blanket-invalidating tools (shell, exec, subagents) can touch arbitrary
        paths, so all hashes are cleared. Path-mutating tools drop the hash for
        the mutated path, so reverting a file to an earlier state still returns
        full content on re-read.
        """
        if not _tool_policy_populated:
            _populate_tool_policy()
        if tool_name in _blanket_invalidating_tool_names:
            self._read_file_hashes.clear()
            self._raw_read_hashes.clear()
            return
        if tool_name not in _path_mutating_tool_names:
            return
        try:
            mutation_data = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(mutation_data, dict) or "error" in mutation_data:
            return
        mutated_path = mutation_data.get("path") or mutation_data.get("file_path") or mutation_data.get("file")
        if isinstance(mutated_path, str) and mutated_path:
            self._invalidate_read_hashes_for(_normalized_dedup_path(mutated_path))

    def _invalidate_read_hashes_for(self, path: str) -> None:
        """Drop dedup hashes tracked for one normalized file path and its line-slice variants.

        Callers must pass a _normalized_dedup_path()-canonicalized path; hash
        keys are stored under the same normalization.
        """
        stale_keys = [
            tracked_key
            for tracked_key in self._read_file_hashes
            if tracked_key == path or tracked_key.startswith(f"{path}#")
        ]
        for stale_key in stale_keys:
            self._read_file_hashes.pop(stale_key, None)

    def _evict_oldest_read_hashes(self) -> None:
        """Enforce the cache cap by evicting oldest-inserted entries (FIFO)."""
        while len(self._read_file_hashes) > _READ_HASH_CACHE_LIMIT:
            self._read_file_hashes.pop(next(iter(self._read_file_hashes)), None)
        while len(self._raw_read_hashes) > _READ_HASH_CACHE_LIMIT:
            self._raw_read_hashes.pop(next(iter(self._raw_read_hashes)), None)

    def _stub_if_unchanged_read(self, content: str) -> str:
        """Replace an unchanged read result with a compact stub.

        Path-keyed dedup: identical content for the same path (and same line
        slice) collapses to a stub; changed or first-seen content is tracked and
        returned in full. Error results are never deduped or tracked.
        """
        try:
            result_data = json.loads(content)
        except (json.JSONDecodeError, TypeError):
            return self._stub_if_raw_content_seen(content)
        if not isinstance(result_data, dict):
            return self._stub_if_raw_content_seen(content)
        if "error" in result_data:
            return content

        is_file_payload = result_data.get("type") == "file" or "content" in result_data
        file_content = result_data.get("content", "")
        candidate_path = result_data.get("path") or result_data.get("file")
        if not is_file_payload or not candidate_path or not isinstance(file_content, str):
            return self._stub_if_raw_content_seen(content)

        showing_lines = result_data.get("showing_lines")
        total_lines = result_data.get("total_lines")
        is_partial_slice = bool(showing_lines and total_lines and showing_lines != f"1-{total_lines}")
        normalized_path = _normalized_dedup_path(candidate_path)
        cache_key = f"{normalized_path}#{showing_lines}" if is_partial_slice else normalized_path
        content_hash = hashlib.sha256(file_content.encode(errors="replace")).hexdigest()
        if self._read_file_hashes.get(cache_key) == content_hash:
            return json.dumps({"status": "unchanged_since_last_read", "path": candidate_path})
        self._read_file_hashes[cache_key] = content_hash
        return content

    def _stub_if_raw_content_seen(self, content: str) -> str:
        """Raw-content dedup for read results without a file payload."""
        content_hash = hashlib.sha256(content.encode(errors="replace")).hexdigest()
        if content_hash in self._raw_read_hashes:
            return json.dumps({"status": "unchanged_since_last_read"})
        self._raw_read_hashes[content_hash] = None
        return content

    def append_file(self, path: str, content: str) -> None:
        encoded_bytes = content.encode("utf-8")
        if len(encoded_bytes) > self.MAX_FILE_BYTES:
            content = encoded_bytes[: self.MAX_FILE_BYTES].decode("utf-8", errors="ignore") + "\n... [truncated]"
        text = _file_fence(path, content)

        caching_file_blocks = self._config.caching.enabled and self._config.caching.tier2_file_blocks
        if caching_file_blocks:
            previous_index = self._file_tracker.get_file_message_index(path)
            if previous_index is not None and 0 <= previous_index < len(self.messages):
                self.messages[previous_index].pop("cache_control", None)

        self.append_user(text)

        if caching_file_blocks:
            message_index = len(self.messages) - 1
            self._file_tracker.track_file(path, content, self._turn_count, message_index)

    # ── Sync from API usage ────────────────────────────────────────────────────

    def sync_token_count(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.token_count = prompt_tokens + completion_tokens

    def recalculate_tokens(self) -> None:
        self.token_count = count_messages_tokens(self.messages)

    # ── Compaction check ───────────────────────────────────────────────────────

    @property
    def context_limit(self) -> int:
        return self._config.llm.context_limit

    @property
    def token_pct(self) -> float:
        if self.context_limit == 0:
            return 0.0
        return self.token_count / self.context_limit

    def needs_compaction(self) -> bool:
        return self.token_pct >= self._config.llm.compaction_threshold

    def invalidate_pruned_reads(self, paths: list[str]) -> None:
        """Drop dedup hashes for reads whose results were pruned to stubs.

        A re-read of a pruned file must return full content, not
        'unchanged_since_last_read', since the original is no longer in context.
        Raw-result hashes are cleared too: an identical new result must not be
        deduped to a stub when the original has been pruned away.
        """
        for path in paths:
            self._invalidate_read_hashes_for(path)
            normalized_path = _normalized_dedup_path(path)
            if normalized_path != path:
                self._invalidate_read_hashes_for(normalized_path)
        self._raw_read_hashes.clear()

    def reset_prune_watermark(self) -> None:
        """Reset the compactor.prune() scan watermark after structural context edits."""
        self._last_pruned_index = 0
        self._last_pruned_anchor = None

    def clear_read_hashes(self) -> None:
        """Clear the read dedup set and reset message-index caches after compaction or reload."""
        self._read_file_hashes.clear()
        self._raw_read_hashes.clear()
        self.reset_prune_watermark()
        self._file_tracker = FileBlockTracker(_stable_threshold=self._config.caching.tier2_file_blocks_stable_turns)
        turn_index_map: dict[int, int] = {0: 0}
        turn_counter = 0
        for message_index, message in enumerate(self.messages):
            if message.get("role") == "user":
                turn_counter += 1
                turn_index_map[turn_counter] = message_index
        self._turn_count = turn_counter
        self._turn_to_index = turn_index_map

    # ── Caching (Phase 2) ──────────────────────────────────────────────────────

    def get_turn_count(self) -> int:
        """Return current turn count (incremented each user message)."""
        return self._turn_count

    def update_file_caches(self) -> None:
        """Mark stable files as cacheable and add cache_control to their messages."""
        if not (self._config.caching.enabled and self._config.caching.tier2_file_blocks):
            return

        cacheable_files = self._file_tracker.get_cacheable_files(self._turn_count)
        for file_path in cacheable_files:
            msg_idx = self._file_tracker.get_file_message_index(file_path)
            if msg_idx is not None and 0 <= msg_idx < len(self.messages):
                # Mark file as cached and add cache_control
                msg = self.messages[msg_idx]
                if "cache_control" not in msg:
                    msg["cache_control"] = {"type": "ephemeral"}
                    self._file_tracker.mark_cacheable(file_path)

    def invalidate_file_cache(self, path: str) -> None:
        """Invalidate cache for a specific file (content changed or user signal)."""
        self._file_tracker.invalidate_file(path, current_turn=self._turn_count)
        # Remove cache_control from corresponding message
        msg_idx = self._file_tracker.get_file_message_index(path)
        if msg_idx is not None and 0 <= msg_idx < len(self.messages):
            self.messages[msg_idx].pop("cache_control", None)

    def invalidate_all_file_caches(self) -> None:
        """Invalidate all file caches (user says 'project changed')."""
        self._file_tracker.invalidate_all(current_turn=self._turn_count)
        # Remove cache_control from all messages
        for msg in self.messages:
            if msg.get("role") == "user" and "cache_control" in msg:
                msg.pop("cache_control", None)

    def update_understanding_cache(self, checkpoint_turn: int) -> None:
        """Mark the understanding block as cacheable."""
        if not (self._config.caching.enabled and self._config.caching.tier2_project_understanding):
            return

        idx = self._turn_to_index.get(checkpoint_turn)
        if idx is not None and idx < len(self.messages):
            msg = self.messages[idx]
            # cache_control belongs on user-message boundaries only; never stamp
            # a tool result or assistant turn even if the map is ever stale.
            if msg.get("role") == "user" and "cache_control" not in msg:
                msg["cache_control"] = {"type": "ephemeral"}

    def get_file_tracker(self) -> FileBlockTracker:
        """Get the file block tracker (for testing or advanced usage)."""
        return self._file_tracker

    # ── API serialization ──────────────────────────────────────────────────────

    def get_messages_for_api(self) -> list[dict[str, Any]]:
        if os.environ.get("DENDROPHIS_TOOL_LOG") == "1":
            from dendrophis.utils import _tool_log

            _tool_log("=== CONTEXT MANAGER - GET MESSAGES FOR API ===")
            _tool_log(f"Total messages in context: {len(self.messages)}")
            for message_index, message in enumerate(self.messages):
                role = message.get("role", "unknown")
                content = message.get("content", "")
                tool_calls = message.get("tool_calls")
                _tool_log(f"Message {message_index + 1}: role={role}")
                if content:
                    _tool_log(f"  Content: {content[:50]}{'...' if len(content) > 50 else ''}")
                if tool_calls:
                    _tool_log(f"  Tool calls: {len(tool_calls)}")
                    for call_index, tool_call in enumerate(tool_calls):
                        function_spec = tool_call.get("function", {})
                        _tool_log(f"    Tool {call_index + 1}: {function_spec.get('name')}")

        return list(self.messages)

    def replace_last_assistant(self, content: str) -> bool:
        """Replace the content of the last text-only assistant message.

        Returns True only when an override actually happened. Assistant turns
        carrying tool_calls are never touched: popping them would orphan the
        paired tool-result messages and produce a history the API rejects, so
        such turns are skipped rather than silently corrupted.
        """
        for assistant_message in reversed(self.messages):
            if assistant_message.get("role") != "assistant":
                continue
            if assistant_message.get("tool_calls"):
                continue
            assistant_message["content"] = content
            for transcript_message in reversed(self.transcript):
                if transcript_message.get("role") == "assistant" and not transcript_message.get("tool_calls"):
                    transcript_message["content"] = content
                    break
            self.recalculate_tokens()
            return True
        return False

    @staticmethod
    def _collapse_trailing_nudge(message_list: list[dict[str, Any]]) -> tuple[int, int] | None:
        """Collapse trailing ``[assistant_pre, user_nudge, *system_msgs, assistant_post]``.

        Preserves any intervening system messages (such as memory associations)
        right after the merged assistant turn. Returns ``(pre_index, nudge_index)``
        in the original list when a merge happened, or ``None``.
        """
        if len(message_list) < 3 or message_list[-1].get("role") != "assistant":
            return None
        post_index = len(message_list) - 1
        scan_index = post_index - 1
        while scan_index >= 0 and message_list[scan_index].get("role") == "system":
            scan_index -= 1
        nudge_index = scan_index
        pre_index = nudge_index - 1
        if pre_index < 0:
            return None
        merged = _merge_nudge_exchange([message_list[pre_index], message_list[nudge_index], message_list[post_index]])
        if merged is None:
            return None
        intervening_systems = message_list[nudge_index + 1 : post_index]
        message_list[pre_index:] = [merged, *intervening_systems]
        return (pre_index, nudge_index)

    def merge_last_turns(self) -> None:
        """Collapse a continuation-nudge exchange across messages and transcript.

        Handles optional intervening ``system`` messages (e.g. surfaced memory
        associations) between the nudge and the follow-up assistant turn, and
        rebases positional turn/file-block indexes after removal.
        """
        merge_indices = self._collapse_trailing_nudge(self.messages)
        if merge_indices is None:
            return
        self._collapse_trailing_nudge(self.transcript)
        _pre_index, nudge_index = merge_indices
        self._rebuild_indexes_after_removal({nudge_index, len(self.messages) + 1})

        # Recompute token count from scratch for correctness.
        self.recalculate_tokens()

    def reset(self) -> None:
        self.messages = []
        self.transcript = []
        self.token_count = 0
        self._turn_count = 0
        self._turn_to_index = {0: 0}
        self._file_tracker = FileBlockTracker(_stable_threshold=self._config.caching.tier2_file_blocks_stable_turns)
        self._read_file_hashes = {}
        self._raw_read_hashes = {}
        self.reset_prune_watermark()
        self._init_system()
