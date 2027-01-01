"""ChatOrchestrator - owns the chat turn loop and transient streaming state."""

from __future__ import annotations

import asyncio
import contextlib
import enum
import json
import logging
import re
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from dendrophis.caching.understanding import UnderstandingPhaseDetector
from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import (
    AuthFailedEvent,
    ContextUpdatedEvent,
    ErrorEvent,
    EventBus,
    MemoryAssociationEvent,
    MessageSentEvent,
    ReasoningDeltaEvent,
    StatsUpdatedEvent,
    StreamingFinishedEvent,
    StreamingStartedEvent,
    TextDeltaEvent,
    ToolResultEvent,
    TurnResult,
    UnderstandingStatsUpdatedEvent,
    UsageEvent,
    WaitingForInputEvent,
)
from dendrophis.llm.client import LLMClient, ModelInfo
from dendrophis.llm.compactor import PRUNE_THRESHOLD_PCT, prune
from dendrophis.llm.models import supports_caching_by_id, supports_tools_by_id
from dendrophis.memory.association import MemoryAssociationGenerator
from dendrophis.session.chat_stats import SessionStats
from dendrophis.session.memory_verdicts import _build_verdict_prompt, _parse_memory_verdicts
from dendrophis.session.tools import SessionToolExecutor, is_tool_error
from dendrophis.skills.manager import SkillManager
from dendrophis.tools.executor import ToolResult, tool_call_to_payload
from dendrophis.tools.registry import ToolRegistry
from dendrophis.utils import _tool_log

logger = logging.getLogger(__name__)

# Single-worker executor for ordered background debug-log file appends so
# per-turn logging never blocks Textual's main UI event loop on disk I/O.
_FILE_LOG_EXECUTOR: ThreadPoolExecutor | None = None
_FILE_LOG_LOCK = threading.Lock()


def _get_file_log_executor() -> ThreadPoolExecutor:
    global _FILE_LOG_EXECUTOR
    if _FILE_LOG_EXECUTOR is None:
        with _FILE_LOG_LOCK:
            if _FILE_LOG_EXECUTOR is None:
                _FILE_LOG_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-file-log")
    return _FILE_LOG_EXECUTOR


def _file_log(message: str, log_path: Path) -> None:
    """Write a message to the debug log file."""
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as log_file:
            log_file.write(f"[{timestamp}] {message}\n")
    except OSError as write_error:
        logger.warning("Failed to write debug log: %s", write_error)


# --- Stall-recovery intent detection (see ChatOrchestrator._signals_unfinished_intent) ---
# Action verbs that signal an imminent tool call.
_INTENT_ACTION_VERBS = (
    "read",
    "check",
    "run",
    "open",
    "look",
    "search",
    "execute",
    "inspect",
    "list",
    "find",
    "create",
    "write",
    "edit",
    "fix",
    "update",
    "patch",
    "implement",
    "modify",
    "replace",
    "apply",
    "add",
    "remove",
    "delete",
    "refactor",
    "restore",
    "commit",
    "install",
    "debug",
    "test",
    "review",
    "examine",
    "fetch",
    "load",
    "query",
    "scan",
    "grep",
    "glob",
    "cat",
    "show",
    "lookup",
    "investigate",
    "verify",
    "confirm",
    "try",
)
# Intent intro phrases. The action verb must immediately follow one of these.
# Only the non-redundant forms are kept: "now i'll"/"now i will" are covered by
# "i'll"/"i will", "i'm going to"/"i am going to" by "going to", and "i'll start"
# is dead weight ("start" is not an action verb, so it only ever matched the
# ungrammatical "I'll start <verb>"). Longest alternatives first at shared prefixes.
_INTENT_INTROS = (
    r"i'?ll go ahead and",
    r"let me",
    r"i'?ll",
    r"i will",
    r"going to",
    r"i need to",
    r"i should",
    r"let'?s",
    r"let us",
)
# One compiled pattern instead of 812 per (intro, verb) pair: a single
# alternation with a per-match negative lookahead. The leading \b stops "i'll"
# from matching inside "still"/"will"/"skill". The lookahead suppresses only
# the specific "<verb> back" match at that position, so "I'll read back the
# file, then let me check the config" still triggers via "let me check", and
# "I'll check back later; first I'll check the logs" triggers via the second
# "I'll check" (a whole-pair exclusion would have suppressed both).
_INTENT_RE = re.compile(rf"\b(?:{'|'.join(_INTENT_INTROS)})\s+(?:{'|'.join(_INTENT_ACTION_VERBS)})\b(?!\s+back\b)")

# Gemma 4 frequently narrates an imminent edit/tool call in a standalone trailing
# present-participle line ("Fixing the AttributeError...:" or "Fixing the method
# call now.") and then emits finish_reason="stop" with zero tool calls instead of
# calling the tool. Match only when the final non-empty line starts with an action
# participle AND either hands off with a trailing colon or explicitly says "now",
# keeping false positives on completed summaries ("Fixed ...") at zero.
_PARTICIPLE_ACTION_VERBS = (
    "fixing",
    "updating",
    "editing",
    "patching",
    "writing",
    "running",
    "checking",
    "reading",
    "applying",
    "searching",
    "inspecting",
    "testing",
    "creating",
)
_PARTICIPLE_LEAD_RE = re.compile(rf"^(?:{'|'.join(_PARTICIPLE_ACTION_VERBS)})\b")
_NOW_WORD_RE = re.compile(r"\bnow\b")

# --- Truncated tool-call recovery -------------------------------------------------
# oMLX fails the whole stream with code=incomplete_tool_call when the model's
# tool-call envelope is cut off at end of stream (usually max_tokens) and no
# complete call was produced; the withheld tail is never recovered as content.
_TRUNCATED_TOOL_CALL_MARKERS = ("incomplete_tool_call", "unrecoverable tool call")


def _is_truncated_tool_call_error(message: str) -> bool:
    lowered = message.lower()
    return any(marker in lowered for marker in _TRUNCATED_TOOL_CALL_MARKERS)


class TurnState(enum.Enum):
    """Explicit lifecycle state for ChatOrchestrator turn execution."""

    IDLE = "idle"
    STREAMING = "streaming"
    CANCELLING = "cancelling"
    CLOSED = "closed"


@dataclass
class _CompletionLoopState:
    """Explicit state container for one _run_completion_loop execution."""

    iteration: int = 0
    consecutive_failures: int = 0
    auto_compaction_failures: int = 0
    continuation_nudges: int = 0
    truncation_recoveries: int = 0
    nudge_pending: bool = False


@dataclass
class ChatOrchestrator:
    """Orchestrates the chat session execution turn and LLM completion loops."""

    context: ContextManager
    llm: LLMClient
    stats: SessionStats
    config: DendrophisConfig
    event_bus: EventBus
    understanding_detector: UnderstandingPhaseDetector
    tool_registry: ToolRegistry
    tool_executor_session: SessionToolExecutor
    skill_manager: SkillManager
    compactor: Callable[[Any, Any, bool], Any]
    association_generator: MemoryAssociationGenerator | None = None
    debug_logger: Callable[[str], None] | None = None
    models: list[ModelInfo] = field(default_factory=list)
    models_by_id: dict[str, ModelInfo] = field(default_factory=dict)
    session_id: str = ""
    stream_lock: threading.Lock = field(default_factory=threading.Lock)
    cancel_flag: threading.Event = field(default_factory=threading.Event)
    # Serializes turn-loop auto compaction against manual /compact so two
    # summarization passes never interleave over the same messages.
    compaction_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _turn_state: TurnState = TurnState.IDLE
    # Monotonic timestamp of the last mid-turn StatsUpdatedEvent, so the
    # per-8-token TPS sampling can be time-throttled on very fast models
    # (400+ tok/s would otherwise emit ~50-60 stats events per second and
    # churn every stats-listening panel's full re-render).
    _last_midturn_stats_emit: float = field(default=0.0, repr=False)
    # Strong refs to in-flight post-turn verdict tasks (fire-and-forget; a done
    # callback discards each so the set never grows unbounded).
    _memory_verdict_tasks: set[asyncio.Task] = field(default_factory=set, repr=False)
    # Strong refs to in-flight background-result completion tasks (fire-and-forget;
    # a done callback discards each so the set never grows unbounded).
    _background_completion_tasks: set[asyncio.Task] = field(default_factory=set, repr=False)
    # Queued background results delivered while a turn is streaming; flushed
    # in chronological order after the in-flight assistant message is appended
    # (either before the next tool-loop iteration or at turn end).
    _pending_background_results: list[str] = field(default_factory=list, repr=False)
    # Count of background results delivered but not yet consumed by a loop
    # iteration; a positive count at turn end fires a completion turn.
    _background_results_pending: int = field(default=0, repr=False)
    # User messages that arrived while a turn (or background wakeup) was in flight;
    # drained in FIFO order at turn end so queued UI messages are never dropped.
    _pending_user_messages: list[tuple[str, tuple[str, ...]]] = field(default_factory=list, repr=False)
    # Memories surfaced via association so far this session: (memory_id, summary).
    # Feeds post-turn memory verdicts; _verdict_cursor tracks which entries have
    # already been scheduled so prior turns are never re-graded.
    surfaced_memories: list[tuple[str, str]] = field(default_factory=list)
    _verdict_cursor: int = 0

    def _log(self, message: str) -> None:
        """Log a debug message to file without blocking a running asyncio UI loop."""
        log_path = Path(self.config.debug_log).expanduser()
        if asyncio._get_running_loop() is not None:
            with contextlib.suppress(RuntimeError):
                _get_file_log_executor().submit(_file_log, message, log_path)
                return
        _file_log(message, log_path)

    def _emit(self, event: Any) -> None:
        """Publish an event to the event bus."""
        self.event_bus.publish(event)

    def _surface_association(self, trigger: str) -> MemoryAssociationEvent | None:
        """Force an association now and record it, bypassing the turn interval.

        Used for /recall; mirrors the organic per-turn surfacing path (context
        append, event emit, surface log) so verdicts and panels see it too.
        An empty trigger resolves to the last user message — a meta trigger like
        "recall request" would deterministically match memories *about* memory
        behavior. With no user turns yet, an empty trigger flows through to the
        generator's random-association path.
        Returns None when no generator exists or nothing could be surfaced.
        """
        if self.association_generator is None:
            self._log("Memory recall requested but no association generator is configured")
            return None
        effective_trigger = trigger.strip() or self._last_user_message_text()
        try:
            association = self.association_generator._generate_association(effective_trigger)
        except Exception as association_error:
            self._log(f"Memory recall failed: {association_error}")
            return None
        if association is None:
            self._log("Memory recall found no memories to surface")
            return None
        self._record_surfaced_association(association)
        return association

    async def _surface_association_async(self, trigger: str) -> MemoryAssociationEvent | None:
        """Async variant of _surface_association: run SQLite/embedding off-loop,
        then mutate context and emit events on the event loop thread."""
        if self.association_generator is None:
            self._log("Memory recall requested but no association generator is configured")
            return None
        effective_trigger = trigger.strip() or self._last_user_message_text()
        try:
            association = await asyncio.to_thread(self.association_generator._generate_association, effective_trigger)
        except Exception as association_error:
            self._log(f"Memory recall failed: {association_error}")
            return None
        if association is None:
            self._log("Memory recall found no memories to surface")
            return None
        self._record_surfaced_association(association)
        return association

    def _last_user_message_text(self) -> str:
        """Most recent user message content, for empty /recall triggers."""
        for message in reversed(getattr(self.context, "messages", []) or []):
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str) and content.strip():
                return content
        return ""

    def _record_surfaced_association(self, association: MemoryAssociationEvent) -> None:
        """Single recording path for surfaced memories: context, event, log, session list."""
        summary = association.memory_summary or ""
        self.context.append_system(f"[Memory surfaced (ID: {association.memory_id}): {summary}]")
        self._emit(association)
        self._record_surface(association)
        self.surfaced_memories.append((association.memory_id, summary))

    @property
    def _streaming(self) -> bool:
        return self._turn_state in (TurnState.STREAMING, TurnState.CANCELLING)

    @_streaming.setter
    def _streaming(self, value: bool) -> None:
        with self.stream_lock:
            if self._turn_state == TurnState.CLOSED:
                return
            self._turn_state = TurnState.STREAMING if value else TurnState.IDLE

    def is_streaming(self) -> bool:
        """Check if currently streaming."""
        with self.stream_lock:
            return self._turn_state in (TurnState.STREAMING, TurnState.CANCELLING)

    def request_cancel(self) -> None:
        """Request cooperative cancellation only when a turn is actively streaming."""
        with self.stream_lock:
            if self._turn_state == TurnState.STREAMING:
                self._turn_state = TurnState.CANCELLING
                self.cancel_flag.set()

    def close(self) -> None:
        """Transition orchestrator into terminal CLOSED state and signal cancellation."""
        with self.stream_lock:
            self._turn_state = TurnState.CLOSED
            self._pending_user_messages.clear()
            self.cancel_flag.set()

    def is_caching_enabled(self) -> bool:
        """Return True if caching is enabled in config and supported by active model."""
        return self.config.caching.enabled and supports_caching_by_id(self.config.llm.model)

    def current_model_supports_tools(self) -> bool:
        """Return True if the active model supports tool/function calling."""
        if self.config.llm.tool_mode == "xml":
            return True

        from dendrophis.llm.calibration import ModelOverrideStore

        calibrated = ModelOverrideStore().get(self.config.llm.model)
        if self.config.llm.tool_mode == "native":
            if calibrated is not None:
                return bool(calibrated.supports_tools and "tools" not in calibrated.rejected_params)
            return True

        if calibrated is not None:
            return bool(calibrated.supports_tools or calibrated.tool_mode in ("native", "xml"))

        base_url = self.config.llm.base_url.lower()
        if "127.0.0.1" in base_url or "localhost" in base_url:
            return True

        current_id = self.config.llm.model
        model_info = self.models_by_id.get(current_id)
        if model_info:
            return model_info.supports_tools
        return supports_tools_by_id(current_id)

    def _get_current_model_info(self) -> Any:
        """Return the ModelInfo for the current model, or None if unknown."""
        return self.models_by_id.get(self.config.llm.model)

    @staticmethod
    def _signals_unfinished_intent(text: str) -> bool:
        """Return True if assistant text narrates an action it never took.

        Catches the "now let me read the file..." -> stop stall: the model announces
        intent but produces no tool call. Requires an action verb to immediately
        follow an intent intro phrase, so normal closings like "let me know if you
        need anything else" or "I'll be here if you need me" do NOT trigger a nudge.
        Phrasal closings ("<verb> back") are excluded per match position.
        """
        if not text:
            return False
        stripped_text = text.strip()
        tail = stripped_text.lower()[-200:]
        # Strip trailing punctuation so "let me read the file." still matches.
        tail = tail.rstrip(".!?;: ")
        if _INTENT_RE.search(tail) is not None:
            return True

        # Check for trailing present-participle action announcements ("Fixing ...:"
        # or "Fixing ... now.") seen when Gemma 4 stops right before a tool call.
        last_line = stripped_text.splitlines()[-1].strip()
        last_line_lower = last_line.lower()
        return bool(
            _PARTICIPLE_LEAD_RE.match(last_line_lower)
            and (last_line.endswith(":") or _NOW_WORD_RE.search(last_line_lower) is not None)
        )

    # Minimum seconds between mid-turn StatsUpdatedEvents driven by TPS
    # sampling. TPS values keep updating every 8 tokens internally; only the
    # UI-facing event emission is rate-limited. 0.25s keeps counters and the
    # TPS sparkline lively (~4 Hz) without flooding the event loop.
    _MIDTURN_STATS_INTERVAL = 0.25

    def _emit_midturn_stats_if_due(self) -> None:
        """Emit StatsUpdatedEvent, throttled to _MIDTURN_STATS_INTERVAL."""
        now = time.monotonic()
        if now - self._last_midturn_stats_emit < self._MIDTURN_STATS_INTERVAL:
            return
        self._last_midturn_stats_emit = now
        self._emit(
            StatsUpdatedEvent(
                prompt_tokens=self.stats.prompt_tokens,
                completion_tokens=self.stats.completion_tokens,
                total_cost_usd=self.stats.total_cost_usd,
                tokens_per_sec=self.stats.tokens_per_sec,
                time_to_first_token=self.stats.time_to_first_token,
                cached_tokens=self.stats.cached_tokens,
            )
        )

    async def _emit_stats_periodically(self) -> None:
        """Periodically emit stats events while streaming."""
        while self.is_streaming():
            await asyncio.sleep(1.0)
            if self.is_streaming():
                self._emit(
                    StatsUpdatedEvent(
                        prompt_tokens=self.stats.prompt_tokens,
                        completion_tokens=self.stats.completion_tokens,
                        total_cost_usd=self.stats.total_cost_usd,
                        tokens_per_sec=self.stats.current_tps,
                        time_to_first_token=self.stats.time_to_first_token,
                        cached_tokens=self.stats.cached_tokens,
                    )
                )

    async def compact(self) -> dict[str, Any]:
        """Compact the context by summarizing older messages.

        Serialized by compaction_lock: a manual /compact and a turn-loop auto
        compaction must never summarize the same messages concurrently.

        Active skills survive compaction: their activation message would
        otherwise be folded into the summary, leaving the skill marked active
        in the UI while the model receives no instructions. Old activation
        messages are dropped and one fresh instruction block is appended.
        """
        async with self.compaction_lock:
            compaction_result = await self.compactor(self.context, self.llm, enable_caching=self.is_caching_enabled())
            if compaction_result.get("compacted"):
                if self.understanding_detector is not None:
                    self.understanding_detector.reset()
                self._restore_active_skill_instructions()
            return compaction_result

    def _restore_active_skill_instructions(self) -> None:
        """Re-anchor active skills in context after compaction.

        Removes superseded '[System: Skill ... activated]' messages (any that
        leaked into the kept tail or survived pinning) and appends one fresh
        block built from the skill manager, so the instructions the model
        sees always match the skills the UI shows as active.
        """
        if not self.skill_manager:
            return
        active_skill_names = set(self.skill_manager.active_skills)
        if not active_skill_names:
            return

        retained_messages = [
            message
            for message in self.context.messages
            if not self._is_stale_skill_activation(message, active_skill_names)
        ]
        removed_message_count = len(self.context.messages) - len(retained_messages)
        if removed_message_count:
            self.context.messages = retained_messages
            clear_hashes = getattr(self.context, "clear_read_hashes", None)
            if callable(clear_hashes):
                clear_hashes()
            self.context.recalculate_tokens()

        skill_instruction_block = self.skill_manager.get_instructions()
        if skill_instruction_block:
            anchor_text = f"[System: Active Skills Instructions]\n{skill_instruction_block}"
            working_only = getattr(self.context, "append_system_working_only", None)
            if callable(working_only):
                working_only(anchor_text)
            else:
                self.context.append_system(anchor_text)

    def _record_surface(self, association: MemoryAssociationEvent) -> None:
        """Append one JSONL line per surfaced memory when surface logging is on.

        Developer observability only (memory.surface_log_enabled): records the
        trigger, the memory that surfaced, its score/confidence, and whether
        it was injected into context, so association thresholds can be tuned
        against real turns. Never raises into the turn loop.
        """
        if not self._surface_log_enabled():
            return
        try:
            surface_log_path = self._surface_log_path()
            surface_log_path.parent.mkdir(parents=True, exist_ok=True)
            surface_record = {
                "type": "surface",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "session_id": self.session_id,
                "trigger": association.trigger,
                "memory_id": association.memory_id,
                "memory_summary": association.memory_summary,
                "relevance_score": round(association.relevance_score, 4),
                "confidence": association.confidence,
                "source": association.source,
                "injected": True,
            }
            with surface_log_path.open("a", encoding="utf-8") as surface_log_file:
                surface_log_file.write(json.dumps(surface_record, ensure_ascii=False) + "\n")
        except OSError as surface_log_error:
            self._log(f"Surface log write failed: {surface_log_error}")

    def _surface_log_enabled(self) -> bool:
        """True when surface logging (and the post-turn verdict calls it feeds) is on."""
        return bool(getattr(self.config.memory, "surface_log_enabled", False))

    def _surface_log_path(self) -> Path:
        """Resolve the JSONL surface log path from memory config."""
        return Path(
            getattr(self.config.memory, "surface_log_path", "")
            or (Path.home() / ".config" / "dendrophis" / "surface_log.jsonl")
        ).expanduser()

    def _record_verdict(
        self,
        memory_id: str,
        verdict: str,
        reason: str,
        *,
        session_id: str | None = None,
    ) -> None:
        """Append one JSONL verdict line when surface logging is on. Never raises.

        Second record type of the surface log: the post-turn usefulness verdict
        for one surfaced memory (useful/noise/harmful/unknown + one-line reason).
        """
        if not self._surface_log_enabled():
            return
        try:
            surface_log_path = self._surface_log_path()
            surface_log_path.parent.mkdir(parents=True, exist_ok=True)
            verdict_record = {
                "type": "verdict",
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "session_id": session_id if session_id is not None else self.session_id,
                "memory_id": memory_id,
                "verdict": verdict,
                "reason": reason,
            }
            with surface_log_path.open("a", encoding="utf-8") as surface_log_file:
                surface_log_file.write(json.dumps(verdict_record, ensure_ascii=False) + "\n")
        except OSError as surface_log_error:
            self._log(f"Surface log verdict write failed: {surface_log_error}")

    def _schedule_memory_verdicts(self, user_text: str, surfaced_memories: list[tuple[str, str]]) -> None:
        """Schedule the post-turn usefulness evaluation as a detached task.

        No-op unless surface logging is enabled (default off = zero extra cost),
        memories actually surfaced, and the turn was not cancelled. The verdict
        call runs fire-and-forget after turn finalisation so it can never block
        UI teardown.
        """
        if not surfaced_memories or self.cancel_flag.is_set():
            return
        if not self._surface_log_enabled():
            return
        # Snapshot session_id & surfaced memories so subsequent turns/resets/loads
        # cannot alter what this completed turn records.
        snapshot_session_id = self.session_id
        verdict_task = asyncio.create_task(
            self._evaluate_memory_verdicts(
                user_text,
                list(surfaced_memories),
                session_id=snapshot_session_id,
                check_cancel_flag=False,
            )
        )
        self._memory_verdict_tasks.add(verdict_task)
        verdict_task.add_done_callback(self._memory_verdict_tasks.discard)

    async def _evaluate_memory_verdicts(
        self,
        user_text: str,
        surfaced_memories: list[tuple[str, str]],
        *,
        session_id: str | None = None,
        check_cancel_flag: bool = True,
    ) -> None:
        """Grade surfaced memories with one cheap non-streaming completion.

        Data collection only: verdicts are appended to the surface log as
        'verdict' records; nothing touches memory scores. Task cancellation
        (e.g. on shutdown) exits cleanly; any other failure records 'unknown'.
        """
        if check_cancel_flag and self.cancel_flag.is_set():
            return
        try:
            verdict_prompt = _build_verdict_prompt(user_text, surfaced_memories)
            result = await self.llm.complete([{"role": "user", "content": verdict_prompt}])
            parsed_verdicts = _parse_memory_verdicts(result.text, surfaced_memories)
        except asyncio.CancelledError:
            return
        except Exception as evaluation_error:
            self._log(f"Memory verdict evaluation failed: {evaluation_error}")
            parsed_verdicts = {
                memory_id: ("unknown", "verdict call failed") for memory_id, _summary in surfaced_memories
            }
        for memory_id, (verdict_value, reason) in parsed_verdicts.items():
            self._record_verdict(memory_id, verdict_value, reason, session_id=session_id)

    @staticmethod
    def _is_stale_skill_activation(message: Any, active_skill_names: set[str]) -> bool:
        """True for superseded skill activation or compaction-reanchored skill instruction messages."""
        if not isinstance(message, dict):
            return False
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            return False
        if role == "system" and content.startswith("[System: Active Skills Instructions]"):
            return True
        if role != "user":
            return False
        normalized_content = re.sub(r"^\[\d{4}-\d{2}-\d{2}[^\]]*\]\s*", "", content)
        if not normalized_content.startswith("[System: Skill '"):
            return False
        quoted_skill_name = normalized_content[len("[System: Skill '") :].split("'", 1)[0]
        return quoted_skill_name in active_skill_names

    def _rollback_pending_nudge(self, loop_state: _CompletionLoopState) -> None:
        """Pop the synthetic continuation nudge user message if one is still pending."""
        if not loop_state.nudge_pending:
            return
        loop_state.nudge_pending = False
        pop_user = getattr(self.context, "pop_last_user", None)
        if callable(pop_user):
            pop_user()
        elif self.context.messages and self.context.messages[-1].get("role") == "user":
            self.context.messages.pop()

    async def send_message(self, text: str, images: tuple[str, ...] | list[str] = ()) -> None:
        """Send a user message and orchestrate response streaming and tool execution."""
        if not isinstance(text, str) or (not text and not images):
            self._emit(ErrorEvent(message="Message text must be a non-empty string"))
            return

        # Gate both slash commands and normal turns under stream_lock so /skill
        # or /stop can never mutate context/active_skills mid-stream.
        is_slash_command = text.startswith("/")
        with self.stream_lock:
            if self._turn_state == TurnState.CLOSED:
                self._emit(ErrorEvent(message="Session is closed"))
                return
            if self._turn_state in (TurnState.STREAMING, TurnState.CANCELLING):
                if len(self._pending_user_messages) < 10:
                    self._pending_user_messages.append((text, tuple(images)))
                return
            if not is_slash_command:
                self._turn_state = TurnState.STREAMING
                self.cancel_flag.clear()
                from dendrophis.tools.builtins.timer import get_timer_registry

                active_timers = get_timer_registry()
                if active_timers is not None:
                    active_timers.cancel_on_activity()

        # Handle slash commands for skills
        if is_slash_command:
            command_parts = text[1:].split()
            if not command_parts:
                return
            command_name = command_parts[0].lower()
            argument_parts = command_parts[1:]
            resolved_skill = self.skill_manager.get_skill(command_name) if self.skill_manager else None
            if resolved_skill is not None:
                canonical_skill_name = resolved_skill.name
                self.skill_manager.activate(command_name, args=argument_parts)
                skill_instructions = self.skill_manager.get_instructions()
                intensity_label = f" (intensity: {' '.join(argument_parts)})" if argument_parts else ""
                self.context.append_user(
                    f"[System: Skill '{canonical_skill_name}' activated{intensity_label}]\n{skill_instructions}"
                )
                notification_text = f"Skill '{canonical_skill_name}' activated"
                if argument_parts:
                    notification_text += f" {' '.join(argument_parts)}"
                self._emit(MessageSentEvent(message_text=f"{notification_text}."))
                return
            if command_name in ("stop", "normal"):
                if self.skill_manager:
                    self.skill_manager.active_skills.clear()
                self.context.append_user("[System: Skills deactivated. Returning to normal mode.]")
                self._emit(MessageSentEvent(message_text="Normal mode activated."))
                return
            self._emit(ErrorEvent(message=f"Unknown command: /{command_name}"))
            return

        try:
            try:
                self.context.append_user(text, images=images or None)
            except Exception as context_error:
                self._emit(ErrorEvent(message=f"Failed to add message to context: {context_error!s}"))
                self._emit(WaitingForInputEvent())
                return

            try:
                if self.is_caching_enabled() and self.config.caching.tier2_project_understanding:
                    was_established = self.understanding_detector.is_established()
                    self.understanding_detector.record_user_message(text, self.context.get_turn_count())
                    if not was_established and self.understanding_detector.is_established():
                        self.context.update_understanding_cache(
                            self.understanding_detector.get_understanding_checkpoint_turn()
                        )
                    self._emit(
                        UnderstandingStatsUpdatedEvent(
                            established=self.understanding_detector.is_established(),
                            checkpoint_turn=self.understanding_detector.get_understanding_checkpoint_turn(),
                            min_turns_required=self.understanding_detector.min_turns_before_established,
                            current_turn=self.context.get_turn_count(),
                        )
                    )
            except Exception as understanding_error:
                self._log(f"Understanding detection failed: {understanding_error}")

            self.stats.start_turn()
            self._last_midturn_stats_emit = 0.0
            self._emit(StreamingStartedEvent(user_message=text))

            # Generate memory association off the main loop so SQLite/embeddings do not stall UI
            if self.association_generator is not None:
                try:
                    association = await asyncio.to_thread(self.association_generator.on_turn, text)
                    if association is not None:
                        self._record_surfaced_association(association)
                except Exception as association_error:
                    self._log(f"Memory association failed: {association_error}")

            stats_task = None
            try:
                stats_task = asyncio.create_task(self._emit_stats_periodically())
                await self._run_completion_loop()
            finally:
                if stats_task:
                    try:
                        stats_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await stats_task
                    except Exception as stats_task_error:
                        self._log(f"Failed to cancel stats task: {stats_task_error}")

            # Post-turn usefulness verdicts for newly surfaced memories only:
            # fire-and-forget so turn finalisation and UI teardown are never blocked.
            newly_surfaced_memories = self.surfaced_memories[self._verdict_cursor :]
            self._verdict_cursor = len(self.surfaced_memories)
            self._schedule_memory_verdicts(text, newly_surfaced_memories)

            try:
                if self.is_caching_enabled() and self.config.caching.tier2_file_blocks:
                    self.context.update_file_caches()
            except Exception as cache_error:
                self._log(f"File cache update failed: {cache_error}")

            try:
                self.stats.finish_turn()
                self._emit(
                    StatsUpdatedEvent(
                        prompt_tokens=self.stats.prompt_tokens,
                        completion_tokens=self.stats.completion_tokens,
                        total_cost_usd=self.stats.total_cost_usd,
                        tokens_per_sec=self.stats.tokens_per_sec,
                        time_to_first_token=self.stats.time_to_first_token,
                        cached_tokens=self.stats.cached_tokens,
                    )
                )
                self._emit(StreamingFinishedEvent())
                self._emit(WaitingForInputEvent())
            except Exception as finalise_error:
                self._emit(ErrorEvent(message=f"Failed to finalize turn: {finalise_error!s}"))
        except asyncio.CancelledError:
            self._emit(ErrorEvent(message="Streaming cancelled"))
            self._emit(StreamingFinishedEvent())
            self._emit(WaitingForInputEvent())
            raise
        except Exception as exception:
            self._log(f"Unexpected error: {exception}\n{traceback.format_exc()}")
            self._emit(ErrorEvent(message=f"Unexpected error: {exception}"))
            self._emit(StreamingFinishedEvent())
            self._emit(WaitingForInputEvent())
        finally:
            # Advance verdict cursor even if the turn failed or was cancelled so
            # memories surfaced during an aborted turn are never graded against a later turn.
            self._verdict_cursor = len(self.surfaced_memories)
            with self.stream_lock:
                if self._turn_state != TurnState.CLOSED:
                    self.cancel_flag.clear()
                    self._turn_state = TurnState.IDLE
            self._schedule_pending_background_completion()

    def deliver_background_result(self, message: str) -> None:
        """Inject a background subagent result and fire a completion turn when idle.

        When a turn is actively streaming, queue the message instead of mutating
        context mid-stream — otherwise the in-flight assistant message would be
        appended *after* the background result, burying it before the turn ends.
        Queued results flush in chronological order on the next loop iteration
        or right after the turn finishes.
        """
        if self._turn_state in (TurnState.STREAMING, TurnState.CANCELLING):
            self._pending_background_results.append(message)
            self._background_results_pending += 1
            return
        if self._turn_state == TurnState.CLOSED:
            self.context.append_system(message)
            return
        # Idle path: append immediately and fire the completion turn.
        self.context.append_system(message)
        self._background_results_pending += 1
        self._schedule_pending_background_completion()

    def _flush_pending_background_results(self) -> None:
        """Append any background results queued during streaming into context."""
        if not self._pending_background_results:
            return
        queued = list(self._pending_background_results)
        self._pending_background_results.clear()
        for queued_message in queued:
            self.context.append_system(queued_message)

    def _consume_background_results(self) -> None:
        """Flush queued background results into context and mark them seen."""
        self._flush_pending_background_results()
        self._background_results_pending = 0

    def _schedule_pending_background_completion(self) -> None:
        """Drain queued user messages first, or fire a background completion turn."""
        self._flush_pending_background_results()
        if self._turn_state == TurnState.CLOSED:
            return
        if self._pending_user_messages:
            queued_text, queued_images = self._pending_user_messages.pop(0)
            self._background_results_pending = 0
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._pending_user_messages.insert(0, (queued_text, queued_images))
                return
            user_task = running_loop.create_task(self.send_message(queued_text, images=queued_images))
            self._background_completion_tasks.add(user_task)
            user_task.add_done_callback(self._background_completion_tasks.discard)
            return
        if self._background_results_pending <= 0:
            return
        self._background_results_pending = 0
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            self._log("Background result delivered with no running loop; queued for next turn")
            return
        completion_task = running_loop.create_task(self._run_background_completion())
        self._background_completion_tasks.add(completion_task)
        completion_task.add_done_callback(self._background_completion_tasks.discard)

    async def _run_background_completion(self) -> None:
        """Run the completion loop over an already-injected background result."""
        with self.stream_lock:
            if self._turn_state != TurnState.IDLE:
                return
            self._turn_state = TurnState.STREAMING
            self.cancel_flag.clear()
        try:
            self.stats.start_turn()
            self._last_midturn_stats_emit = 0.0
            self._emit(StreamingStartedEvent(user_message="[background subagent result]"))
            stats_task = None
            try:
                stats_task = asyncio.create_task(self._emit_stats_periodically())
                self._suppress_next_message_sent_event = True
                try:
                    await self._run_completion_loop()
                finally:
                    self._suppress_next_message_sent_event = False
            finally:
                if stats_task:
                    stats_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stats_task
            try:
                self.stats.finish_turn()
                self._emit(
                    StatsUpdatedEvent(
                        prompt_tokens=self.stats.prompt_tokens,
                        completion_tokens=self.stats.completion_tokens,
                        total_cost_usd=self.stats.total_cost_usd,
                        tokens_per_sec=self.stats.tokens_per_sec,
                        time_to_first_token=self.stats.time_to_first_token,
                        cached_tokens=self.stats.cached_tokens,
                    )
                )
                self._emit(StreamingFinishedEvent())
                self._emit(WaitingForInputEvent())
            except Exception as finalise_error:
                self._emit(ErrorEvent(message=f"Failed to finalize background turn: {finalise_error!s}"))
        except asyncio.CancelledError:
            self._emit(ErrorEvent(message="Streaming cancelled"))
            self._emit(StreamingFinishedEvent())
            self._emit(WaitingForInputEvent())
            raise
        except Exception as exception:
            self._log(f"Background completion failed: {exception}\n{traceback.format_exc()}")
            self._emit(ErrorEvent(message=f"Background completion failed: {exception}"))
            self._emit(StreamingFinishedEvent())
            self._emit(WaitingForInputEvent())
        finally:
            with self.stream_lock:
                if self._turn_state != TurnState.CLOSED:
                    self.cancel_flag.clear()
                    self._turn_state = TurnState.IDLE
            self._schedule_pending_background_completion()

    async def _wait_for_cancel_flag(self) -> None:
        """Poll cancel_flag cooperatively so silent streams interrupt immediately."""
        while not self.cancel_flag.is_set():
            await asyncio.sleep(0.05)

    def _finalize_cancelled_stream(
        self,
        loop_state: _CompletionLoopState,
        partial_text: str,
        partial_reasoning: str,
    ) -> None:
        """Cleanly finalize turn state when cancelled mid-stream."""
        self._rollback_pending_nudge(loop_state)
        self.stats.record_segment()
        if partial_text or partial_reasoning:
            self._log(
                f"Cancelling with partial response: "
                f"text_len={len(partial_text)}, "
                f"reasoning_len={len(partial_reasoning)}"
            )
            self.context.append_assistant(partial_text, None, partial_reasoning or None)
            self._emit(TextDeltaEvent(delta=" [response cancelled]"))

    async def _run_completion_loop(self) -> None:
        """Orchestrate the turn loop: stream -> record -> execute tools -> repeat."""
        max_consecutive_failures = self.config.tools.max_consecutive_failures
        max_loop_iterations = max(1, int(getattr(self.config.tools, "max_loop_iterations", 100)))
        max_continuation_nudges = 2
        max_truncation_recoveries = 2
        loop_state = _CompletionLoopState()
        suppress_user_echo = getattr(self, "_suppress_next_message_sent_event", False)
        self._suppress_next_message_sent_event = False
        if not suppress_user_echo:
            user_messages = [
                message["content"]
                for message in self.context.get_messages_for_api()
                if message.get("role") == "user" and message.get("content")
            ]
            if user_messages:
                self._emit(MessageSentEvent(message_text=user_messages[-1]))
        while not self.cancel_flag.is_set():
            loop_state.iteration += 1
            self._consume_background_results()
            if loop_state.iteration > max_loop_iterations:
                self._log(f"ERROR: Exceeded max loop iterations ({max_loop_iterations})")
                self._emit(ErrorEvent(message=f"Exceeded maximum tool-loop iterations ({max_loop_iterations})"))
                return

            # Refresh tool schemas per iteration so mid-turn MCP connects/reloads take effect.
            tools_schema = (
                self.tool_registry.all_schema() if self.tool_registry and self.current_model_supports_tools() else None
            )
            # Deterministic pruning pass first: cheap token recovery (strip
            # historical reasoning traces, collapse old tool outputs to one-line
            # stubs) before paying for an LLM compaction round. Offload large
            # contexts off the UI loop so tiktoken recounts don't stall frames.
            if self.context.token_pct >= PRUNE_THRESHOLD_PCT:
                if self.context.token_count >= 40_000:
                    prune_stats = await asyncio.to_thread(prune, self.context)
                else:
                    prune_stats = prune(self.context)
                if prune_stats["tokens_reclaimed"] > 0:
                    self._emit(
                        ContextUpdatedEvent(
                            token_count=self.context.token_count,
                            token_pct=self.context.token_pct,
                            turn_count=self.context.get_turn_count(),
                        )
                    )

            # Auto-compaction: skip while a continuation nudge is pending so we
            # never compact between the pre-nudge assistant turn and merge_last_turns().
            if (
                not loop_state.nudge_pending
                and self.context.needs_compaction()
                and loop_state.auto_compaction_failures < 3
            ):
                try:
                    await self.compact()
                    loop_state.auto_compaction_failures = 0
                    self._emit(
                        ContextUpdatedEvent(
                            token_count=self.context.token_count,
                            token_pct=self.context.token_pct,
                            turn_count=self.context.get_turn_count(),
                        )
                    )
                except Exception as compaction_error:
                    loop_state.auto_compaction_failures += 1
                    self._emit(ErrorEvent(message=f"Context compaction failed: {compaction_error!s}"))

            self._log(f"_run_completion_loop consecutive_failures={loop_state.consecutive_failures}")
            turn: TurnResult | None = None
            truncated_tool_call_error: str | None = None
            partial_text: str = ""
            partial_reasoning: str = ""

            if self.cancel_flag.is_set():
                self._rollback_pending_nudge(loop_state)
                return

            stream_iterator = self.llm.stream_chat(
                self.context.get_messages_for_api(),
                tools=tools_schema,
                enable_cache_control=self.is_caching_enabled() and self.config.caching.tier1_tool_definitions,
            ).__aiter__()
            cancel_task = asyncio.create_task(self._wait_for_cancel_flag())
            next_event_task: asyncio.Task[Any] | None = None
            try:
                while True:
                    if self.cancel_flag.is_set():
                        self._finalize_cancelled_stream(loop_state, partial_text, partial_reasoning)
                        return
                    next_event_task = asyncio.create_task(stream_iterator.__anext__())
                    done_tasks, _pending_tasks = await asyncio.wait(
                        {next_event_task, cancel_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if cancel_task in done_tasks:
                        self._finalize_cancelled_stream(loop_state, partial_text, partial_reasoning)
                        return
                    try:
                        event = next_event_task.result()
                    except StopAsyncIteration:
                        next_event_task = None
                        break
                    finally:
                        if next_event_task is not None and next_event_task.done():
                            next_event_task = None
                    if self.cancel_flag.is_set():
                        self._finalize_cancelled_stream(loop_state, partial_text, partial_reasoning)
                        return
                    if isinstance(event, TurnResult):
                        turn = event
                    elif isinstance(event, TextDeltaEvent):
                        partial_text += event.delta
                        if self.stats.record_token(event.delta):
                            self._emit_midturn_stats_if_due()
                        self._emit(event)
                    elif isinstance(event, ReasoningDeltaEvent):
                        partial_reasoning += event.delta
                        if self.stats.record_token(event.delta):
                            self._emit_midturn_stats_if_due()
                        self._emit(event)
                    elif isinstance(event, UsageEvent):
                        self.context.sync_token_count(event.prompt_tokens, event.completion_tokens)
                        self._emit(
                            ContextUpdatedEvent(
                                token_count=self.context.token_count,
                                token_pct=self.context.token_pct,
                                turn_count=self.context.get_turn_count(),
                            )
                        )
                        model_info = self._get_current_model_info()
                        if model_info is not None:
                            self.stats.update(
                                event.prompt_tokens,
                                event.completion_tokens,
                                cached=event.cached_tokens,
                                input_cost_per_token=model_info.input_cost_per_token,
                                output_cost_per_token=model_info.output_cost_per_token,
                                cache_read_cost_per_token=model_info.cache_read_cost_per_token,
                            )
                        else:
                            self.stats.update(event.prompt_tokens, event.completion_tokens, 0.0, event.cached_tokens)
                        self.stats.visual_tokens_saved += event.visual_tokens_saved
                        self._emit(event)
                        self._emit(
                            StatsUpdatedEvent(
                                prompt_tokens=self.stats.prompt_tokens,
                                completion_tokens=self.stats.completion_tokens,
                                total_cost_usd=self.stats.total_cost_usd,
                                tokens_per_sec=self.stats.current_tps,
                                time_to_first_token=self.stats.time_to_first_token,
                                cached_tokens=self.stats.cached_tokens,
                            )
                        )
                    elif isinstance(event, (AuthFailedEvent, ErrorEvent)):
                        self._rollback_pending_nudge(loop_state)
                        self._emit(event)
                        if isinstance(event, ErrorEvent) and _is_truncated_tool_call_error(event.message):
                            truncated_tool_call_error = event.message
                            break
                        return
                    else:
                        self._emit(event)
            finally:
                if next_event_task is not None:
                    if not next_event_task.done():
                        next_event_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, Exception):
                        await next_event_task
                if not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await cancel_task
                aclose_method = getattr(stream_iterator, "aclose", None)
                if callable(aclose_method):
                    with contextlib.suppress(Exception):
                        await aclose_method()

            # Close the streaming segment; TPS rolls up delta-observed tokens only
            # (usage counts include unmeasured tool-call argument time, see close_segment).
            self.stats.record_segment()

            if turn is None:
                if (
                    truncated_tool_call_error is not None
                    and loop_state.truncation_recoveries < max_truncation_recoveries
                ):
                    # The server discarded a tool call that was cut off mid-envelope;
                    # nudge the model to retry instead of ending the turn dead.
                    loop_state.truncation_recoveries += 1
                    self._log(
                        f"Truncated tool call recovery #{loop_state.truncation_recoveries}: {truncated_tool_call_error}"
                    )
                    self.context.append_user(
                        "Your last tool call was cut off mid-stream and discarded by the server. "
                        "Retry it now; if it is a large edit, split it into smaller edits."
                    )
                    continue
                return
            loop_state.truncation_recoveries = 0
            self._log(f"Turn complete: finish_reason={turn.finish_reason}, tool_calls={len(turn.tool_calls)}")
            assistant_text = turn.text
            if turn.tool_calls:
                tool_calls_payload = [tool_call_to_payload(tool_call) for tool_call in turn.tool_calls]
            else:
                tool_calls_payload = None
            self.context.append_assistant(assistant_text, tool_calls_payload, turn.reasoning or None)
            # If the previous turn was a nudge, collapse it now that we have the
            # post-nudge assistant turn (removes the nudge user message and merges
            # the two assistant turns into one).
            if loop_state.nudge_pending:
                self.context.merge_last_turns()
                loop_state.nudge_pending = False
            is_tool_finish = bool(turn.tool_calls) and turn.finish_reason in ("tool_calls", "stop")
            if not is_tool_finish:
                # Stall recovery: model stopped with text but no tool call, and the text
                # signals it intended to act ("let me read...", "I'll check..."). Nudge it
                # to follow through instead of silently ending the turn.
                if (
                    self.config.llm.continuation_nudge
                    and turn.finish_reason == "stop"
                    and not turn.tool_calls
                    and loop_state.continuation_nudges < max_continuation_nudges
                    and self._signals_unfinished_intent(turn.text)
                ):
                    loop_state.continuation_nudges += 1
                    loop_state.nudge_pending = True
                    self._log(
                        f"Continuation nudge #{loop_state.continuation_nudges}: "
                        f"model narrated intent without a tool call. Tail: {turn.text[-120:]!r}"
                    )
                    self.context.append_user(
                        "You described an action but did not call a tool. "
                        "Proceed with the tool call now, or state clearly that you are finished."
                    )
                    continue
                # Normal finish — reset the back-to-back nudge chain.
                loop_state.continuation_nudges = 0
                self._log(f"Exiting: finish_reason={turn.finish_reason}, has_tools={bool(turn.tool_calls)}")
                if turn.finish_reason == "length":
                    detail = " before producing any output" if not turn.text and not turn.tool_calls else ""
                    self._emit(
                        ErrorEvent(
                            message=(
                                f"Response truncated: model hit the max_tokens limit{detail}. "
                                "Try increasing max_tokens in dendrophis.yaml."
                            )
                        )
                    )
                return
            # Tool-call turn — a normal turn, so reset the back-to-back nudge chain.
            loop_state.continuation_nudges = 0
            self._log(f"Executing {len(turn.tool_calls)} tool calls")
            _tool_log("=== TOOL EXECUTION START ===", self.session_id)
            _tool_log(f"Session: {self.session_id}", self.session_id)
            _tool_log(f"Model: {self.config.llm.model}", self.session_id)
            _tool_log(f"Executing {len(turn.tool_calls)} tool calls", self.session_id)

            for tool_call in turn.tool_calls:
                self._log(f"  Tool: {tool_call.name}, id={tool_call.id}, args={tool_call.arguments!r}")
                _tool_log(f"  Tool Call: {tool_call.name}(id={tool_call.id})", self.session_id)
                _tool_log(f"    Arguments: {tool_call.arguments!r}", self.session_id)
                if self.debug_logger:
                    self.debug_logger(f"[LLM Tool Call] {tool_call.name}(id={tool_call.id}): {tool_call.arguments}")

            if not self.tool_executor_session:
                _tool_log("No tool executor available - recording fallback tool results", self.session_id)
                for tool_call in turn.tool_calls:
                    fallback_content = json.dumps({"error": "No tool executor available"})
                    self.context.append_tool_result(tool_call.id, tool_call.name, fallback_content)
                return

            _tool_log("Calling SessionToolExecutor.execute()", self.session_id)
            try:
                results = await self.tool_executor_session.execute(turn.tool_calls)
            except asyncio.CancelledError:
                cancelled_payload = json.dumps({"error": "Tool execution cancelled"})
                for tool_call in turn.tool_calls:
                    self.context.append_tool_result(tool_call.id, tool_call.name, cancelled_payload)
                raise
            _tool_log("SessionToolExecutor.execute() completed", self.session_id)
            tool_calls_by_id = {tool_call.id: tool_call for tool_call in turn.tool_calls}

            # Backfill any tool calls omitted by early cancellation so assistant.tool_calls
            # never remain orphaned in context.
            returned_call_ids = {result_item.tool_call_id for result_item in results}
            cancelled_call_ids: set[str] = set()
            if len(returned_call_ids) < len(turn.tool_calls):
                results = list(results)
                for tool_call in turn.tool_calls:
                    if tool_call.id not in returned_call_ids:
                        cancelled_call_ids.add(tool_call.id)
                        results.append(
                            ToolResult(
                                tool_call_id=tool_call.id,
                                name=tool_call.name,
                                content=json.dumps({"error": "Tool execution cancelled"}),
                                success=False,
                            )
                        )

            was_cancelled = self.cancel_flag.is_set() or bool(cancelled_call_ids)

            def _did_result_fail(result_item: Any) -> bool:
                # Duck-typed on purpose: test doubles may return SimpleNamespace results
                # without a ``success`` flag, so fall back to the content predicate.
                success_flag = getattr(result_item, "success", None)
                if success_flag is not None:
                    return not success_flag
                return is_tool_error(result_item.content)

            exceeded_failure_limit = False
            if not was_cancelled:
                if any(_did_result_fail(result_item) for result_item in results):
                    loop_state.consecutive_failures += 1
                    if loop_state.consecutive_failures > max_consecutive_failures:
                        exceeded_failure_limit = True
                else:
                    loop_state.consecutive_failures = 0

            for result_item in results:
                self._log(f"Tool result: {result_item.name}")
                _tool_log(f"Tool Result: {result_item.name}", self.session_id)
                content_preview = result_item.content[:100]
                _tool_log(
                    f"  Content: {content_preview}{'...' if len(result_item.content) > 100 else ''}",
                    self.session_id,
                )

                _tool_log("Appending tool result to context", self.session_id)
                self.context.append_tool_result(result_item.tool_call_id, result_item.name, result_item.content)
                _tool_log("Tool result appended to context", self.session_id)

                tool_call = tool_calls_by_id.get(result_item.tool_call_id)
                description = ""
                arguments = ""
                if tool_call:
                    arguments = tool_call.arguments
                    with contextlib.suppress(Exception):
                        arguments_dict = json.loads(tool_call.arguments)
                        description = arguments_dict.get("description", "")

                _tool_log("Emitting ToolResultEvent", self.session_id)
                reported_failures = (
                    0 if was_cancelled or not _did_result_fail(result_item) else loop_state.consecutive_failures
                )
                self._emit(
                    ToolResultEvent(
                        tool_call_id=result_item.tool_call_id,
                        name=result_item.name,
                        content=result_item.content,
                        description=description,
                        arguments=arguments,
                        consecutive_failures=reported_failures,
                    )
                )
                _tool_log("ToolResultEvent emitted", self.session_id)

            if was_cancelled:
                self._log("Tool execution cancelled; exiting loop cleanly")
                return

            if results and all(
                result_item.name == "sleep_until" and not _did_result_fail(result_item) for result_item in results
            ):
                self._log("sleep_until scheduled; ending turn to wait for timer or subagent wakeup")
                return

            if exceeded_failure_limit:
                self._log(f"ERROR: Exceeded max consecutive failures ({max_consecutive_failures})")
                self._emit(ErrorEvent(message=f"Exceeded maximum consecutive failures ({max_consecutive_failures})"))
                return
            self._log("Tool execution complete, looping back")
