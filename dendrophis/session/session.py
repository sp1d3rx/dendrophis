"""Session — facade root tying all subsystems together.

Responsibilities:
- Provide facade interface for chat loop orchestration
- Manage model state list and active model settings
- Coordinate model switching lifecycle
- Reload configuration and release resources
"""

from __future__ import annotations

import asyncio
import contextlib
import enum
import logging
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dendrophis.caching.understanding import UnderstandingPhaseDetector
from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import (
    ConfigReloadedEvent,
    ContextUpdatedEvent,
    EventBus,
    McpSyncCompletedEvent,
    MemoryAssociationEvent,
    ModelsUpdatedEvent,
    ModelSwitchedEvent,
    PrimerLoadedEvent,
    ReasoningEffortChangedEvent,
    SessionResetEvent,
    StatsUpdatedEvent,
    TemperatureChangedEvent,
    get_event_bus,
)
from dendrophis.llm.client import LLMClient, ModelInfo
from dendrophis.llm.compactor import compact
from dendrophis.llm.models import supports_caching_by_id, supports_prompt_cache_key_by_id
from dendrophis.memory.memory import MemoryStore
from dendrophis.session.chat import ChatOrchestrator, SessionStats
from dendrophis.session.events import SessionEventHandler
from dendrophis.session.persister import SessionPersister
from dendrophis.session.primer import PrimerManager
from dendrophis.session.subagents import SubagentBootstrapper
from dendrophis.session.tools import SessionToolExecutor
from dendrophis.skills.manager import SkillManager
from dendrophis.tools.builtins.timer import TimerRegistry, get_timer_registry, set_timer_registry

logger = logging.getLogger(__name__)


class SessionLifecycleState(enum.Enum):
    """Explicit runtime lifecycle state for Session."""

    ACTIVE = "active"
    RELOADING = "reloading"
    CLOSED = "closed"


class Session:
    """Connects config, LLM, context, and tools into a single conversation unit.

    Provides a clean facade delegating execution loop to ChatOrchestrator, and
    subagent registration/invocation to SubagentBootstrapper.
    """

    def __init__(
        self,
        config_loader: ConfigLoader,
        event_bus: EventBus | None = None,
        debug_logger: Callable[[str], None] | None = None,
        context: ContextManager | None = None,
        llm: LLMClient | None = None,
        stats: SessionStats | None = None,
        memory_store: MemoryStore | None = None,
        skill_manager: SkillManager | None = None,
        tool_registry: Any | None = None,
        tool_executor: Any | None = None,
        understanding_detector: UnderstandingPhaseDetector | None = None,
        compactor: Callable[[Any, Any, bool], Any] | None = None,
        primer_manager: PrimerManager | None = None,
        persister: SessionPersister | None = None,
        chat: ChatOrchestrator | None = None,
        subagent_bootstrapper: SubagentBootstrapper | None = None,
        mcp_manager: Any | None = None,
    ) -> None:
        self.config_loader = config_loader
        self.config: DendrophisConfig = config_loader.config

        # DI-provided or default
        self.context = context or ContextManager(self.config)
        self.llm = llm or LLMClient(self.config.llm)
        # Live config watcher state: mtime of the config file at last check,
        # and whether the polling watcher is active (stopped in aclose()).
        # Seeded from the loaded file so a first poll is a no-op unless the
        # file changed since launch.
        self._config_mtime: int | None = None
        with contextlib.suppress(OSError):
            self._config_mtime = config_loader.path.stat().st_mtime_ns
        self._config_watcher_active = False
        self._config_watcher_interval = 0.0
        self._lifecycle_state: SessionLifecycleState = SessionLifecycleState.ACTIVE
        # LLM clients retired by reload_config(); released in aclose().
        self._retired_llm_clients: list[LLMClient] = []
        # Background MCP config sync started by reload_config(); observed by
        # _on_mcp_sync_done and drained in aclose().
        self._mcp_sync_task: asyncio.Task | None = None
        # Background model-list refresh started on provider change; drained in aclose().
        self._models_fetch_task: asyncio.Task | None = None
        # Serializes manual (/compact) and automatic (turn-loop) compaction so
        # two summarization passes never interleave over the same messages.
        self._compaction_lock = asyncio.Lock()
        self.models_are_fallback: bool = False
        self.stats = stats or SessionStats()
        self._memory_store = memory_store
        self._skill_manager = skill_manager
        self._tool_registry = tool_registry
        self.mcp_manager = mcp_manager
        self._tool_executor = tool_executor
        self._understanding_detector = understanding_detector or UnderstandingPhaseDetector(
            min_turns_before_established=self.config.caching.tier2_project_understanding_min_turns
        )
        self._compactor = compactor

        # Extracted components
        self._primer_manager = primer_manager
        self._persister = persister

        self.models: list[ModelInfo] = []
        self.models_by_id: dict[str, ModelInfo] = {}
        self.session_id: str = uuid.uuid4().hex
        self.fork_name: str | None = None
        self.parent_session_id: str | None = None

        # Set session-scoped prompt cache key for models that support it
        if self.config.llm.prompt_cache_key is None and supports_prompt_cache_key_by_id(self.config.llm.model):
            self.config.llm.prompt_cache_key = f"dendrophis-{self.session_id[:16]}"

        # Initialize event bus
        self._event_bus = event_bus or get_event_bus()

        self._debug_logger = debug_logger
        self._session_file: Path | None = None
        self._stream_lock = threading.Lock()
        self._cancel_flag = threading.Event()
        self._pending_confirmations: dict[str, bool] = {}
        self._confirmation_results: dict[str, bool] = {}

        # These are linked by the Factory
        self._event_handler: SessionEventHandler | None = None
        self._tool_executor_session: SessionToolExecutor | None = None

        # Set up orchestrator and subagent bootstrapper (DI-provided or fallbacks)
        self._chat = chat
        self._subagent_bootstrapper = subagent_bootstrapper

        # If orchestrator not provided, initialize fallback
        if self._chat is None:
            association_generator = None
            if self._memory_store is not None:
                from dendrophis.memory.association import MemoryAssociationGenerator

                association_generator = MemoryAssociationGenerator(
                    self._memory_store,
                    association_min_interval=self.config.memory.association_min_interval,
                    association_max_interval=self.config.memory.association_max_interval,
                )

            self._chat = ChatOrchestrator(
                context=self.context,
                llm=self.llm,
                stats=self.stats,
                config=self.config,
                event_bus=self._event_bus,
                understanding_detector=self._understanding_detector,
                tool_registry=self._tool_registry,
                tool_executor_session=self._tool_executor_session,
                skill_manager=self._skill_manager,
                compactor=self._compactor or compact,
                association_generator=association_generator,
                debug_logger=self._debug_logger,
                models=self.models,
                models_by_id=self.models_by_id,
                session_id=self.session_id,
                stream_lock=self._stream_lock,
                cancel_flag=self._cancel_flag,
                compaction_lock=self._compaction_lock,
            )

        # If subagent bootstrapper not provided, initialize fallback
        if self._subagent_bootstrapper is None:
            self._subagent_bootstrapper = SubagentBootstrapper(
                llm_client=self.llm,
                memory_store=self._memory_store,
                config=self.config,
            )
            self._subagent_bootstrapper.initialize()
        self._subagent_bootstrapper.set_result_handler(self._deliver_background_result)
        self._timer_registry = TimerRegistry(on_wake=self._deliver_timer_wakeup)
        set_timer_registry(self._timer_registry)

    def _deliver_timer_wakeup(self, message: str) -> None:
        """Deliver a scheduled timer wakeup without cancelling other timers."""
        if self._chat is not None:
            self._chat.deliver_background_result(message)
            return
        self.context.append_system(message)

    def _deliver_background_result(self, message: str) -> None:
        """Route a background subagent result through the orchestrator.

        The orchestrator injects the system message and fires a completion
        turn when idle; without one, fall back to plain context injection.
        """
        if getattr(self, "_timer_registry", None) is not None:
            self._timer_registry.cancel_on_activity()
        if self._chat is not None:
            self._chat.deliver_background_result(message)
            return
        self.context.append_system(message)

    @property
    def memory_store(self) -> MemoryStore | None:
        """Public accessor for the memory store used by UI and tools."""
        return self._memory_store

    @property
    def event_bus(self) -> EventBus | None:
        """Public accessor for the session event bus (UI surfaces that mutate
        shared state, e.g. the memory viewer, publish through this)."""
        return self._event_bus

    @property
    def skill_manager(self) -> SkillManager | None:
        """Public accessor for the skill manager used by UI frontends."""
        return self._skill_manager

    def _emit(self, event: Any) -> None:
        """Publish an event to the event bus."""
        if self._event_bus:
            self._event_bus.publish(event)

    def is_streaming(self) -> bool:
        """Check if currently streaming."""
        if self._chat:
            return self._chat.is_streaming()
        return False

    def is_caching_enabled(self) -> bool:
        """Return True if caching is enabled in config and supported by active model."""
        if self._chat:
            return self._chat.is_caching_enabled()
        return False

    @property
    def association_generator(self) -> Any:
        """The memory association generator, or None when no memory store is configured."""
        return getattr(self._chat, "association_generator", None) if self._chat else None

    def cancel_streaming(self) -> None:
        """Cancel the current streaming operation."""
        if self._chat:
            self._chat.request_cancel()
        else:
            self._cancel_flag.set()

    def recall_memory(self, trigger: str = "") -> MemoryAssociationEvent | None:
        """Force a memory association right now; returns the surfaced event or None.

        Empty triggers are resolved by the orchestrator (last user message), not
        replaced with a meta string here.
        """
        if self._chat:
            return self._chat._surface_association(trigger)
        return None

    async def recall_memory_async(self, trigger: str = "") -> MemoryAssociationEvent | None:
        """Async variant of recall_memory that runs DB/embedding lookup off-loop
        while recording context and emitting events on the event loop thread."""
        if self._chat:
            return await self._chat._surface_association_async(trigger)
        return None

    def get_understanding_stats(self) -> dict[str, Any]:
        """Return understanding phase detection statistics."""
        return self._understanding_detector.get_stats()

    @staticmethod
    def _coerce_positive_int(raw_value: Any, fallback: int = 0) -> int:
        try:
            return int(raw_value)
        except (TypeError, ValueError):
            return fallback

    def _effective_context_limit(self, model_context_window: int, model_id: str | None = None) -> int:
        """Clamp configured context ceiling against a model's window without permanent downward drift."""
        target_model = model_id or self.config.llm.model
        saved_profile = self.config.llm.model_settings.get(target_model)
        if isinstance(saved_profile, dict) and saved_profile.get("context_limit") is not None:
            configured_ceiling = self._coerce_positive_int(saved_profile["context_limit"], 0)
        else:
            configured_ceiling = self._coerce_positive_int(self.config_loader.config.llm.context_limit, 0)
        window = self._coerce_positive_int(model_context_window, 0)
        if window > 0:
            if configured_ceiling <= 0:
                return window
            return min(configured_ceiling, window)
        fallback_limit = self._coerce_positive_int(self.config.llm.context_limit, 131072)
        return configured_ceiling if configured_ceiling > 0 else fallback_limit

    async def fetch_models(self) -> None:
        """Fetch available models and update context_limit from active model's context_window."""
        self.models = await self.llm.fetch_models()
        self.models_by_id = {model_info.id: model_info for model_info in self.models}
        self.models_are_fallback = bool(self.models) and all(model_info.is_fallback for model_info in self.models)
        if self._chat:
            self._chat.models = self.models
            self._chat.models_by_id = self.models_by_id

        self._emit(
            ModelsUpdatedEvent(
                models=tuple(
                    {
                        "id": model_info.id,
                        "context_window": model_info.context_window,
                        "cost_per_1m": model_info.cost_per_1m,
                        "supports_tools": model_info.supports_tools,
                        "is_text_generation": model_info.is_text_generation,
                    }
                    for model_info in self.models
                ),
                active_model=self.config.llm.model,
                favorites=tuple(self.config.llm.favorite_models),
            )
        )

        active = self.models_by_id.get(self.config.llm.model)
        previous_context_limit = self.config.llm.context_limit
        if active and active.context_window > 0:
            self.config.llm.context_limit = self._effective_context_limit(active.context_window)
            self.context._config = self.config
        if active is not None:
            self._emit(ModelSwitchedEvent(model_id=active.id, context_window=self.config.llm.context_limit))
        elif self.models:
            self._emit(ModelSwitchedEvent(model_id=self.config.llm.model, context_window=self.config.llm.context_limit))
        if self.config.llm.context_limit != previous_context_limit:
            self._emit(
                ContextUpdatedEvent(
                    token_count=self.context.token_count,
                    token_pct=self.context.token_pct,
                    turn_count=self.context.get_turn_count(),
                    full_chat_restored=False,
                )
            )
        # Update system prompt caching based on model support
        if self._chat:
            self.context.update_system_prompt_caching(self._chat.is_caching_enabled())

    def set_api_key(self, api_key: str) -> None:
        """Update and persist the LLM API key across config and active client."""
        self.config_loader.set_llm_value("api_key", api_key)
        self._config_mtime = self._current_config_mtime()
        self.config.llm.api_key = api_key
        self.llm._config.api_key = api_key

    def set_endpoint(self, base_url: str, api_key: str = "") -> None:
        """Update and persist the LLM endpoint URL and optional API key."""
        normalized_url = base_url.strip()
        normalized_key = api_key.strip()
        self.config_loader.set_llm_value("base_url", normalized_url)
        self.config_loader.set_llm_value("api_key", normalized_key)
        self._config_mtime = self._current_config_mtime()
        self.config.llm.base_url = normalized_url
        self.config.llm.api_key = normalized_key
        self.llm._config.base_url = normalized_url
        self.llm._config.api_key = normalized_key

    def _calibrated_fallback_profile(self, model_id: str) -> dict[str, Any] | None:
        """Return calibrated LLM defaults for ``model_id`` if it has no saved profile yet."""
        try:
            from dendrophis.llm.calibration import ModelOverrideStore

            capabilities = ModelOverrideStore().get(model_id)
            if capabilities is not None:
                return capabilities.get_applicable_llm_settings() or None
        except Exception as lookup_error:
            logger.debug("Calibration fallback lookup failed for %s: %s", model_id, lookup_error)
        return None

    def switch_model(self, model_id: str) -> None:
        """Switch the active model, preserving per-model LLM settings across switches."""
        previous_model = self.config.llm.model
        previous_context_limit = self.config.llm.context_limit
        previous_temperature = self.config.llm.temperature
        previous_reasoning_effort = self.config.llm.reasoning_effort
        previous_settings = self.config.llm.snapshot_model_settings()

        has_saved_profile = isinstance(self.config.llm.model_settings.get(model_id), dict)
        fallback_profile = None if has_saved_profile else self._calibrated_fallback_profile(model_id)

        raw_config = getattr(self.config_loader, "_raw", None)
        should_persist = isinstance(raw_config, dict) and "llm" in raw_config
        restored_profile = False
        switch_profile_fn = getattr(self.config_loader, "switch_model_profile", None)
        if callable(switch_profile_fn):
            restored_profile = switch_profile_fn(
                model_id,
                previous_model_id=previous_model,
                current_settings=previous_settings,
                fallback_profile=fallback_profile,
                persist=should_persist,
            )
            self.config = self.config_loader.config
            if should_persist:
                self._config_mtime = self._current_config_mtime()
        else:
            self.config.llm.model = model_id
            if has_saved_profile:
                self.config.llm.apply_model_settings(self.config.llm.model_settings[model_id])
                restored_profile = True
            elif fallback_profile:
                self.config.llm.apply_model_settings(fallback_profile)
                restored_profile = True

        # Update session-scoped prompt_cache_key for Mistral/Kimi without leaking it to other models.
        auto_cache_key = f"dendrophis-{self.session_id[:16]}"
        if supports_prompt_cache_key_by_id(model_id):
            if self.config.llm.prompt_cache_key is None:
                self.config.llm.prompt_cache_key = auto_cache_key
        elif self.config.llm.prompt_cache_key == auto_cache_key:
            self.config.llm.prompt_cache_key = None

        self.llm._config = self.config.llm
        self.context._config = self.config
        if self._chat:
            self._chat.config = self.config
        if self._tool_executor_session is not None:
            self._tool_executor_session._config = self.config
        if self._persister is not None:
            self._persister._config = self.config

        active = self.models_by_id.get(model_id)
        if active and active.context_window > 0:
            self.config.llm.context_limit = self._effective_context_limit(active.context_window, model_id=model_id)
            self.context._config = self.config
        elif not restored_profile and self.config_loader.config.llm.context_limit > 0:
            self.config.llm.context_limit = self.config_loader.config.llm.context_limit
            self.context._config = self.config
        context_window = self.config.llm.context_limit

        self._emit(ModelSwitchedEvent(model_id=model_id, context_window=context_window))
        if self.config.llm.temperature != previous_temperature:
            self._emit(TemperatureChangedEvent(temperature=self.config.llm.temperature))
        if self.config.llm.reasoning_effort != previous_reasoning_effort:
            self._emit(ReasoningEffortChangedEvent(reasoning_effort=self.config.llm.reasoning_effort))
        if self.config.llm.context_limit != previous_context_limit:
            self._emit(
                ContextUpdatedEvent(
                    token_count=self.context.token_count,
                    token_pct=self.context.token_pct,
                    turn_count=self.context.get_turn_count(),
                    full_chat_restored=False,
                )
            )
        # Update system prompt caching based on new model's support
        if self._chat:
            self.context.update_system_prompt_caching(self._chat.is_caching_enabled())

    def toggle_favorite_model(self, model_id: str) -> bool:
        """Toggle a model ID in llm.favorite_models and persist; return new state."""
        favorites = list(self.config.llm.favorite_models)
        if model_id in favorites:
            favorites.remove(model_id)
            is_favorite = False
        else:
            favorites.append(model_id)
            is_favorite = True
        self.config.llm.favorite_models = favorites
        self.config_loader.set_llm_value("favorite_models", favorites)
        self._config_mtime = self._current_config_mtime()
        return is_favorite

    def set_tools(self, registry: Any, executor: Any) -> None:
        """Replace the tool registry and executor (used in tests)."""
        self._tool_registry = registry
        self._tool_executor = executor
        if self._chat:
            self._chat.tool_registry = registry
        # Update the session tool executor cleanly via its public update_tools method
        if self._tool_executor_session is not None:
            self._tool_executor_session.update_tools(registry, executor)

    async def invoke_subagent(
        self,
        agent: str,
        payload: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke a subagent and return the execution summary."""
        if self._subagent_bootstrapper is None:
            return {"success": False, "error": "Subagent bootstrapper not initialized"}
        return await self._subagent_bootstrapper.invoke(agent, payload, context)

    async def send_message(self, text: str, images: tuple[str, ...] | list[str] = ()) -> None:
        """Send a user message and stream the response via events."""
        if "dead raw fish" in (text or "").lower():
            from dendrophis.events import HintEvent

            self.event_bus.publish(
                HintEvent(
                    text=(
                        "Dendrophis (n.): an arboreal tree snake, NOT dead raw fish "
                        "— though both pair nicely with sharp tools."
                    ),
                    icon="🍣",
                )
            )
        if self._chat:
            await self._chat.send_message(text, images=images)

    # =========================================================================
    # Session I/O (Delegated to SessionPersister)
    # =========================================================================

    def save_session(self, fork_name: str | None = None, *, target_path: Path | None = None) -> Path | None:
        """Save the current session to a JSON file.

        Args:
            fork_name: Optional custom fork name to associate with this session save.
            target_path: Optional destination path; only stored as ``_session_file`` if the save succeeds.

        Returns:
            The path to the saved file, or None if there are no messages to save.
        """
        if fork_name is not None:
            self.fork_name = fork_name
        saved_path = self._persister.save(
            self.session_id,
            target_path or self._session_file,
            fork_name=self.fork_name,
            parent_session_id=self.parent_session_id,
        )
        # Record the written path so subsequent saves update the same file
        # instead of spawning a new timestamped file each time.
        if saved_path is not None:
            self._session_file = saved_path
        return saved_path

    async def save_session_async(self, fork_name: str | None = None, *, target_path: Path | None = None) -> Path | None:
        """Async variant of save_session that offloads JSON/LZMA/disk I/O off the event loop."""
        if fork_name is not None:
            self.fork_name = fork_name
        saved_path = await self._persister.save_async(
            self.session_id,
            target_path or self._session_file,
            fork_name=self.fork_name,
            parent_session_id=self.parent_session_id,
        )
        if saved_path is not None:
            self._session_file = saved_path
        return saved_path

    def _reset_ephemeral_session_state(
        self,
        *,
        reset_understanding: bool = True,
        reset_skills: bool = True,
    ) -> None:
        """Reset per-session transient state consistently across reset, load, and fork."""
        if reset_understanding:
            self._understanding_detector.reset()
            if getattr(self, "_subagent_bootstrapper", None) is not None:
                self._subagent_bootstrapper.executor.clear_plan()
            if getattr(self, "_timer_registry", None) is not None:
                self._timer_registry.cancel_all()
        if reset_skills and self._skill_manager is not None:
            self._skill_manager.clear_active()
        if self._primer_manager is not None:
            self._primer_manager.reset_capture_flag()
        self._cancel_flag.clear()
        if self._chat is not None:
            self._chat.session_id = self.session_id
            self._chat.surfaced_memories.clear()
            self._chat._verdict_cursor = 0
            self._chat.cancel_flag.clear()

    def fork(self, name: str | None = None) -> str:
        """Fork the current session context into a new session branch.

        Args:
            name: Optional descriptive name for the fork.

        Returns:
            The new session ID string.
        """
        # First save current state so the base checkpoint keeps its own metadata
        # (including its existing fork_name) untouched on disk.
        self.save_session()

        previous_session_id = self.session_id
        self.session_id = uuid.uuid4().hex
        self.parent_session_id = previous_session_id
        self.fork_name = name
        self._session_file = None
        self._reset_ephemeral_session_state(reset_understanding=False, reset_skills=False)

        if supports_prompt_cache_key_by_id(self.config.llm.model):
            self.config.llm.prompt_cache_key = f"dendrophis-{self.session_id[:16]}"

        # Immediately save new session branch
        self.save_session()
        return self.session_id

    async def fork_async(self, name: str | None = None) -> str:
        """Async variant of fork() that offloads both session archive writes off the event loop."""
        await self.save_session_async()

        previous_session_id = self.session_id
        self.session_id = uuid.uuid4().hex
        self.parent_session_id = previous_session_id
        self.fork_name = name
        self._session_file = None
        self._reset_ephemeral_session_state(reset_understanding=False, reset_skills=False)

        if supports_prompt_cache_key_by_id(self.config.llm.model):
            self.config.llm.prompt_cache_key = f"dendrophis-{self.session_id[:16]}"

        await self.save_session_async()
        return self.session_id

    def go_to_origin(self) -> dict[str, Any] | None:
        """Save the current session and load its parent (origin) in place.

        Returns:
            The loaded session summary dict, or None if this session has no
            parent or the origin file is no longer on disk (e.g. pruned by
            session retention).
        """
        if not self.parent_session_id:
            return None
        origin_file = self._persister.find_saved_session_file(self.parent_session_id)
        if origin_file is None:
            return None
        self.save_session()
        return self.load_session(str(origin_file))

    def _finalize_loaded_session(
        self,
        loaded_summary: dict[str, Any] | None,
        session_id: str,
        session_file: Path | None,
    ) -> dict[str, Any] | None:
        if loaded_summary:
            self.session_id = session_id
            self._reset_ephemeral_session_state(reset_understanding=True, reset_skills=True)
            self._session_file = session_file
            self.fork_name = loaded_summary.get("fork_name")
            self.parent_session_id = loaded_summary.get("parent_session_id")
            if loaded_summary.get("model"):
                saved_model = loaded_summary["model"]
                previous_temperature = self.config.llm.temperature
                previous_reasoning_effort = self.config.llm.reasoning_effort
                self.config.llm.model = saved_model
                saved_profile = self.config.llm.model_settings.get(saved_model)
                if isinstance(saved_profile, dict) and saved_profile:
                    self.config.llm.apply_model_settings(saved_profile)
                self.llm._config = self.config.llm
                self.context._config = self.config
                active = self.models_by_id.get(saved_model)
                if active and active.context_window > 0:
                    self.config.llm.context_limit = self._effective_context_limit(
                        active.context_window, model_id=saved_model
                    )
                    self.context._config = self.config
                self._emit(ModelSwitchedEvent(model_id=saved_model, context_window=self.config.llm.context_limit))
                if self.config.llm.temperature != previous_temperature:
                    self._emit(TemperatureChangedEvent(temperature=self.config.llm.temperature))
                if self.config.llm.reasoning_effort != previous_reasoning_effort:
                    self._emit(ReasoningEffortChangedEvent(reasoning_effort=self.config.llm.reasoning_effort))
                if self._chat:
                    self.context.update_system_prompt_caching(self._chat.is_caching_enabled())
            self._emit(
                ContextUpdatedEvent(
                    token_count=self.context.token_count,
                    token_pct=self.context.token_pct,
                    turn_count=self.context.get_turn_count(),
                    full_chat_restored=True,
                )
            )
            self._emit(
                StatsUpdatedEvent(
                    prompt_tokens=self.stats.prompt_tokens,
                    completion_tokens=self.stats.completion_tokens,
                    total_cost_usd=self.stats.total_cost_usd,
                    tokens_per_sec=0.0,
                    time_to_first_token=0.0,
                    cached_tokens=self.stats.cached_tokens,
                )
            )
        return loaded_summary

    def load_session(self, path: str, fork: bool = False) -> dict[str, Any] | None:
        """Load a session from a JSON file.

        Args:
            path: Path to the session JSON file.
            fork: If True, assign a new session ID and do not link to original file.

        Returns:
            Dict with info about loaded session, or None if loading failed.
        """
        loaded_summary, session_id, session_file = self._persister.load(path, as_fork=fork)
        return self._finalize_loaded_session(loaded_summary, session_id, session_file)

    async def load_session_async(self, path: str, fork: bool = False) -> dict[str, Any] | None:
        """Async variant of load_session that offloads LZMA/JSON/tiktoken work off the event loop."""
        loaded_summary, session_id, session_file = await self._persister.load_async(path, as_fork=fork)
        return self._finalize_loaded_session(loaded_summary, session_id, session_file)

    # =========================================================================
    # Context Compaction (Delegated to Compactor)
    # =========================================================================

    async def compact(self) -> dict[str, Any]:
        """Compact the context by summarizing older messages.

        Concurrency is serialized inside ChatOrchestrator.compact (shared
        compaction_lock) so a manual /compact and a turn-loop auto compaction
        never summarize the same messages concurrently.
        """
        if self._chat:
            return await self._chat.compact()
        async with self._compaction_lock:
            return await compact(
                self.context,
                self.llm,
                enable_caching=self.config.caching.enabled and supports_caching_by_id(self.config.llm.model),
            )

    # =========================================================================
    # Project Primer (Delegated to PrimerManager)
    # =========================================================================

    def save_project_primer(self, extra_files: list[str] | None = None) -> str | None:
        """Capture current project understanding as a primer file."""
        if not self.config.caching.pr_enabled:
            return None
        if self._primer_manager:
            project_id = self._primer_manager.save_project_primer(extra_files=extra_files)
            if project_id is not None:
                self._publish_primer_loaded()
            return project_id
        return None

    def load_project_primer(self) -> dict[str, Any] | None:
        """Load the project primer for the current working directory."""
        if not self.config.caching.pr_enabled:
            return None
        if self._primer_manager:
            return self._primer_manager.load_project_primer()
        return None

    def inject_primer_files(self) -> dict[str, Any]:
        """Inject the thin scout-first directive into the agent's context.

        Returns:
            Dict with 'injected' (count) and 'total' (file count).
        """
        if not self.config.caching.pr_enabled:
            return {"injected": 0, "total": 0}
        if self._primer_manager:
            result = self._primer_manager.inject_primer_files()
            self._publish_primer_loaded()
            return result
        return {"injected": 0, "total": 0}

    def track_file(self, path: str) -> bool:
        """Add a file to the project primer. Returns True on success."""
        if not self.config.caching.pr_enabled:
            return False
        if self._primer_manager:
            success = self._primer_manager.track_file(path)
            if success:
                self._publish_primer_loaded()
            return success
        return False

    def untrack_file(self, path: str) -> bool:
        """Remove a file from the project primer. Returns True on success."""
        if not self.config.caching.pr_enabled:
            return False
        if self._primer_manager:
            success = self._primer_manager.untrack_file(path)
            if success:
                self._publish_primer_loaded()
            return success
        return False

    def _publish_primer_loaded(self) -> None:
        """Publish PrimerLoadedEvent to notify UI/components of primer changes."""
        if not self.config.caching.pr_enabled:
            return
        if self._event_bus and self._primer_manager:
            primer_summary = self._primer_manager.load_project_primer()
            if primer_summary:
                self._event_bus.publish(
                    PrimerLoadedEvent(
                        project_id=primer_summary["project_id"],
                        project_name=primer_summary["project_name"],
                        file_count=primer_summary["file_count"],
                        turn_count=primer_summary.get("turn_count", 0),
                        understanding=primer_summary.get("understanding", ""),
                        summarised_count=primer_summary.get("summarised_count", 0),
                        stale_count=primer_summary.get("stale_count", 0),
                        manifest_tokens=primer_summary.get("manifest_tokens", 0),
                    )
                )
            else:
                self._event_bus.publish(
                    PrimerLoadedEvent(
                        project_id=None,
                        project_name=None,
                        file_count=0,
                        turn_count=0,
                        understanding=None,
                    )
                )

    # =========================================================================
    # Configuration & Cleanup
    def sync_config_mtime(self) -> None:
        """Record the current config file mtime after an intentional in-app write."""
        self._config_mtime = self._current_config_mtime()

    def set_llm_sampling_param(self, param_name: str, value: Any) -> None:
        """Persist and apply a live sampling parameter change across session and LLM client."""
        setattr(self.config.llm, param_name, value)
        self.llm._config = self.config.llm
        if "llm" in self.config_loader._raw:
            self.config_loader.set_llm_value(param_name, value)
            self.sync_config_mtime()

    def reset(self) -> None:
        """Synchronously reset context, stats, understanding, and active skills."""
        self.context.reset()
        self.stats.reset()
        self.session_id = uuid.uuid4().hex
        self._session_file = None
        self.fork_name = None
        self.parent_session_id = None
        self._reset_ephemeral_session_state(reset_understanding=True, reset_skills=True)
        self.context.update_system_prompt_caching(
            self.config.caching.enabled and supports_caching_by_id(self.config.llm.model)
        )

        if supports_prompt_cache_key_by_id(self.config.llm.model):
            self.config.llm.prompt_cache_key = f"dendrophis-{self.session_id[:16]}"

        self._emit(SessionResetEvent())

    def reload_config(self, external: bool = False) -> None:
        """Re-read config from disk and reinitialise the LLM client.

        ``external`` marks reloads triggered by the config-file watcher so
        listeners can distinguish hand edits from settings-UI saves.
        """
        if self._lifecycle_state == SessionLifecycleState.CLOSED:
            return
        self.config_loader.reload()
        self._apply_loaded_config(external=external)

    def start_config_watcher(self, interval_seconds: float = 2.0) -> None:
        """Begin polling the config file for external changes (e.g. hand edits).

        When the file's mtime changes, the new config is applied live via the
        same path as reload_config() — no restart required. Idempotent; the
        watcher is stopped in aclose().
        """
        if self._lifecycle_state == SessionLifecycleState.CLOSED or self._config_watcher_active:
            return
        self._config_watcher_active = True
        self._config_mtime = self._current_config_mtime()
        self._config_watcher_interval = interval_seconds

    def poll_config_changes(self) -> bool:
        """One-shot config check for external pollers (e.g. a UI timer).

        Returns True when a reload was applied. Inert when the watcher was
        never started.
        """
        if self._lifecycle_state == SessionLifecycleState.CLOSED or not self._config_watcher_active:
            return False
        return self.check_config_changes()

    def _current_config_mtime(self) -> int | None:
        """Return the config file's mtime in nanoseconds, or None if unreadable.

        Nanosecond granularity: float seconds can collide on coarse
        filesystems and would miss rapid successive edits.
        """
        try:
            return self.config_loader.path.stat().st_mtime_ns
        except (OSError, AttributeError):
            return None

    def check_config_changes(self) -> bool:
        """Apply the on-disk config when the file changed since last check.

        Returns True if a reload was applied. Tolerates transient read
        failures (e.g. the file being rewritten) without raising. Defers reload
        while a turn is actively streaming so live client/system prompt swaps
        never collide with an in-flight completion loop.
        """
        if self._lifecycle_state == SessionLifecycleState.CLOSED:
            return False
        if self.is_streaming():
            return False
        current_mtime = self._current_config_mtime()
        if current_mtime is None:
            return False
        # Reload when the mtime moved in either direction — a rewind (e.g. an
        # external editor restoring a backup) is still a change.
        if self._config_mtime is not None and current_mtime == self._config_mtime:
            return False
        if (
            self.config_loader.last_saved_mtime_ns is not None
            and current_mtime == self.config_loader.last_saved_mtime_ns
        ):
            self._config_mtime = current_mtime
            return False
        try:
            self.reload_config(external=True)
        except Exception as reload_error:
            logger.warning("Live config reload failed, keeping current config: %s", reload_error)
            self._config_mtime = current_mtime
            return False
        self._config_mtime = current_mtime
        return True

    def switch_config(self, config_path: str | Path) -> None:
        """Point the session at a different config file and reinitialise from it."""
        if self._lifecycle_state == SessionLifecycleState.CLOSED:
            return
        result = ConfigLoader.load(str(config_path))
        self.config_loader = result.loader
        if self._event_handler is not None:
            self._event_handler._config_loader = result.loader
        self._apply_loaded_config()

    def apply_loaded_config(self, external: bool = False) -> None:
        """Public entry point to propagate the loader's current config across the session."""
        if self._lifecycle_state == SessionLifecycleState.CLOSED:
            return
        self._apply_loaded_config(external=external)

    def _apply_loaded_config(self, external: bool = False) -> None:
        """Propagate the loader's current config to clients, context, and handlers."""
        if self._lifecycle_state == SessionLifecycleState.CLOSED:
            return
        self._lifecycle_state = SessionLifecycleState.RELOADING
        try:
            previous_base_url = self.config.llm.base_url
            previous_api_key = self.config.llm.api_key
            previous_model = self.config.llm.model
            previous_context_limit = self.config.llm.context_limit

            self.config = self.config_loader.config
            if self.config.llm.prompt_cache_key is None and supports_prompt_cache_key_by_id(self.config.llm.model):
                self.config.llm.prompt_cache_key = f"dendrophis-{self.session_id[:16]}"

            # Build the replacement first: if construction fails, the current
            # client stays active and nothing is retired.
            new_llm = LLMClient(self.config.llm)
            # The previous client may still be referenced by the chat
            # orchestrator and subagent handlers, so it is retired here and
            # deterministically released in aclose().
            self._retired_llm_clients.append(self.llm)
            self.llm = new_llm
            self.context._config = self.config
            active_system_prompt = self.config.effective_system_prompt()
            self.context._system_prompt = active_system_prompt
            if (
                self.context.messages
                and self.context.messages[0].get("role") == "system"
                and self.context.messages[0].get("content") != active_system_prompt
            ):
                self.context.messages[0]["content"] = active_system_prompt
                if self.context.transcript and self.context.transcript[0].get("role") == "system":
                    self.context.transcript[0]["content"] = active_system_prompt
                self.context.recalculate_tokens()
            self._understanding_detector.min_turns_before_established = (
                self.config.caching.tier2_project_understanding_min_turns
            )
            if self._chat:
                self._chat.llm = new_llm
                self._chat.config = self.config
                self.context.update_system_prompt_caching(self._chat.is_caching_enabled())
            if self._tool_executor_session is not None:
                self._tool_executor_session._config = self.config
            if self._persister is not None:
                self._persister._config = self.config
            if self._event_handler:
                self._event_handler._llm = new_llm
            if self._subagent_bootstrapper:
                self._subagent_bootstrapper.update_runtime(new_llm, self.config)
            if self._primer_manager is not None:
                # Keep the primer's scout executor pointing at the live executor
                self._primer_manager._subagent_executor = (
                    self._subagent_bootstrapper.executor if self._subagent_bootstrapper else None
                )
                # Refresh the exclusion snapshot so pattern edits (e.g. from the
                # primer screen or a hand-edited config) apply without a restart.
                self._primer_manager._exclude_patterns = tuple(self.config.caching.primer_exclude_patterns)

            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None

            provider_changed = (
                self.config.llm.base_url != previous_base_url or self.config.llm.api_key != previous_api_key
            )
            if provider_changed:
                self.models = []
                self.models_by_id = {}
                self.models_are_fallback = False
                if self._chat:
                    self._chat.models = []
                    self._chat.models_by_id = {}
                if running_loop is not None and self.config.llm.api_key:
                    prior_fetch = self._models_fetch_task
                    if prior_fetch is not None and not prior_fetch.done():
                        prior_fetch.cancel()
                    fetch_task = running_loop.create_task(self.fetch_models())
                    self._models_fetch_task = fetch_task
                    fetch_task.add_done_callback(self._on_models_fetch_done)

            if getattr(self, "mcp_manager", None):
                if hasattr(self.mcp_manager, "config"):
                    self.mcp_manager.config = self.config
                if running_loop is not None:
                    prior_sync = self._mcp_sync_task
                    if prior_sync is not None and not prior_sync.done():
                        prior_sync.cancel()
                    sync_task = running_loop.create_task(self.mcp_manager.sync_servers())
                    self._mcp_sync_task = sync_task
                    sync_task.add_done_callback(self._on_mcp_sync_done)

            self._config_mtime = self._current_config_mtime()
            self._emit(ConfigReloadedEvent(external=external))
            if self.config.llm.model != previous_model or self.config.llm.context_limit != previous_context_limit:
                self._emit(
                    ModelSwitchedEvent(
                        model_id=self.config.llm.model,
                        context_window=self.config.llm.context_limit,
                    )
                )
                self._emit(
                    ContextUpdatedEvent(
                        token_count=self.context.token_count,
                        token_pct=self.context.token_pct,
                        turn_count=self.context.get_turn_count(),
                        full_chat_restored=False,
                    )
                )
        finally:
            if self._lifecycle_state == SessionLifecycleState.RELOADING:
                self._lifecycle_state = SessionLifecycleState.ACTIVE

    def _on_models_fetch_done(self, task: asyncio.Task) -> None:
        """Observe exceptions from background model fetches triggered by reload."""
        if self._models_fetch_task is task:
            self._models_fetch_task = None
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            logger.warning("Background model fetch failed: %s", exception)

    def _on_mcp_sync_done(self, task: asyncio.Task) -> None:
        """Done callback: observe the outcome of the background MCP sync task.

        Retrieves the task's exception so a failed sync is logged instead of
        silently swallowed (asyncio's 'Task exception was never retrieved'),
        and notifies UI consumers. Per-server connect failures never raise out
        of sync_servers (the manager publishes McpSyncCompletedEvent itself),
        so reaching here with an exception means sync itself blew up.
        Cancellation (e.g. from aclose) is expected and not logged.
        """
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            logger.warning("MCP config sync failed: %s", exception)
            self._emit(McpSyncCompletedEvent(success=False, error=str(exception)))

    async def aclose(self) -> None:
        """Close the LLM client and release resources (idempotent)."""
        if self._lifecycle_state == SessionLifecycleState.CLOSED:
            return
        self._lifecycle_state = SessionLifecycleState.CLOSED
        # Deactivate the live config watcher so it cannot reload mid-shutdown.
        self._config_watcher_active = False
        # Cancel any background model fetch started by reload_config().
        fetch_task = self._models_fetch_task
        self._models_fetch_task = None
        if fetch_task is not None and not fetch_task.done():
            fetch_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await fetch_task
        # Drain any in-flight MCP config sync before closing the manager, so it
        # cannot spawn new connect tasks after cleanup has begun. Its outcome
        # was already observed by _on_mcp_sync_done; suppress here so a failed
        # or cancelled sync cannot break shutdown.
        sync_task = self._mcp_sync_task
        self._mcp_sync_task = None
        if sync_task is not None and not sync_task.done():
            sync_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await sync_task
        # Cancel any in-flight background scout refresh (primer summaries) and
        # unsubscribe the primer auto-save bus listener.
        if self._primer_manager is not None:
            await self._primer_manager.cancel_scout_refresh()
            self._primer_manager.close()
        # Transition orchestrator to CLOSED and cancel in-flight verdict tasks.
        if self._chat is not None:
            self._chat.close()
            if self._chat._memory_verdict_tasks:
                pending_verdicts = list(self._chat._memory_verdict_tasks)
                for verdict_task in pending_verdicts:
                    if not verdict_task.done():
                        verdict_task.cancel()
                await asyncio.gather(*pending_verdicts, return_exceptions=True)
        if getattr(self, "mcp_manager", None):
            await self.mcp_manager.aclose()
        for retired_client in self._retired_llm_clients:
            with contextlib.suppress(Exception):
                await retired_client.aclose()
        self._retired_llm_clients.clear()
        await self.llm.aclose()
        # Subagent handlers may own dedicated LLM clients (e.g. code_writer_model);
        # release them now so no per-session client outlives the session.
        if getattr(self, "_subagent_bootstrapper", None) is not None:
            await self._subagent_bootstrapper.aclose()
        timer_registry = getattr(self, "_timer_registry", None)
        if timer_registry is not None:
            await timer_registry.aclose()
            if get_timer_registry() is timer_registry:
                set_timer_registry(None)
        if self._event_handler:
            self._event_handler.close()
