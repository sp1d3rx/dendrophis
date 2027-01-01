"""SubagentBootstrapper - initializes the subagent system and registers execution handlers."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
from collections.abc import Callable
from typing import Any

from dendrophis.config.schema import DendrophisConfig
from dendrophis.llm.client import LLMClient
from dendrophis.memory.memory import MemoryStore
from dendrophis.subagents import SubagentExecutor, get_registry, get_session_executor, set_session_executor
from dendrophis.subagents.background import BackgroundRegistry, set_background_registry
from dendrophis.subagents.handlers import (
    CodeReviewerHandler,
    CodeWriterHandler,
    DebuggerHandler,
    PlannerHandler,
    ResearcherHandler,
    ScoutHandler,
    SystemAdminHandler,
    TestRunnerHandler,
)


class SubagentBootstrapper:
    """Bootstraps subagent handlers and routes invocation calls."""

    def __init__(
        self,
        llm_client: LLMClient,
        memory_store: MemoryStore | None,
        config: DendrophisConfig,
        on_result: Callable[[str], None] | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._owned_subagent_clients: list[LLMClient] = []
        self._retired_close_tasks: set[asyncio.Task[None]] = set()
        self._subagent_llm_client: LLMClient = llm_client
        self._memory_store = memory_store
        self._config = config
        self._on_result = on_result
        self._background: BackgroundRegistry | None = None
        self._executor = SubagentExecutor()
        self._handlers: list[Any] = []
        self._registered_agent_handlers: dict[str, Any] = {}
        self._initialized: bool = False
        self._closed: bool = False

    def _resolve_subagent_llm_client(self, session_llm_client: LLMClient, config: DendrophisConfig) -> LLMClient:
        """Return a subagent LLM client applying config.subagents.reasoning_effort when set."""
        target_effort = getattr(config.subagents, "reasoning_effort", None)
        if target_effort is None:
            return session_llm_client
        base_config = getattr(session_llm_client, "_config", None)
        if base_config is None or not dataclasses.is_dataclass(base_config):
            return session_llm_client
        if getattr(base_config, "reasoning_effort", None) == target_effort:
            return session_llm_client
        subagent_config = dataclasses.replace(base_config, reasoning_effort=target_effort)
        subagent_client = LLMClient(subagent_config)
        self._owned_subagent_clients.append(subagent_client)
        return subagent_client

    def initialize(self) -> None:
        """Register subagent handlers and set global session executor."""
        if self._initialized:
            return
        self._closed = False
        registry = get_registry()
        self._subagent_llm_client = self._resolve_subagent_llm_client(self._llm_client, self._config)

        # Register researcher handler with memory store, LLM client, and config
        researcher = ResearcherHandler(
            memory_store=self._memory_store,
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("researcher", researcher.execute)

        # Register code-writer handler with subagent LLM client and config
        code_writer = CodeWriterHandler(
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("code-writer", code_writer.execute)

        # Register test-runner handler with subagent LLM client and config
        test_runner = TestRunnerHandler(
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("test-runner", test_runner.execute)

        # Register code-reviewer handler with subagent LLM client and config
        code_reviewer = CodeReviewerHandler(
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("code-reviewer", code_reviewer.execute)

        # Register planner handler with subagent LLM client and config
        planner = PlannerHandler(
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("planner", planner.execute)

        # Register debugger handler with subagent LLM client and config
        debugger = DebuggerHandler(
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("debugger", debugger.execute)

        # Register system-admin handler with subagent LLM client and config
        system_admin = SystemAdminHandler(
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("system-admin", system_admin.execute)

        # Register scout handler with subagent LLM client and config
        # (used by PrimerManager for background project-understanding snapshots)
        scout = ScoutHandler(
            llm_client=self._subagent_llm_client,
            config=self._config,
        )
        registry.register_handler("scout", scout.execute)

        # Keep handler instances for deterministic cleanup of
        # LLM clients they created themselves (e.g. dedicated models).
        self._handlers = [
            researcher,
            code_writer,
            test_runner,
            code_reviewer,
            planner,
            debugger,
            system_admin,
            scout,
        ]
        self._registered_agent_handlers = {
            "researcher": researcher.execute,
            "code-writer": code_writer.execute,
            "test-runner": test_runner.execute,
            "code-reviewer": code_reviewer.execute,
            "planner": planner.execute,
            "debugger": debugger.execute,
            "system-admin": system_admin.execute,
            "scout": scout.execute,
        }

        # Register executor globally for tools to access
        self._executor.timeout_seconds = self._config.subagents.timeout
        self._executor.orchestrator_mode = bool(self._config.subagents.orchestrator_mode)
        set_session_executor(self._executor)
        if self._config.subagents.background > 0:
            self._background = BackgroundRegistry(
                self._deliver_result, max_concurrent=self._config.subagents.background
            )
            set_background_registry(self._background)
        self._initialized = True

    def set_result_handler(self, handler: Callable[[str], None]) -> None:
        """Point background result delivery at the parent session's context."""
        self._on_result = handler
        if self._background is not None:
            self._background._on_result = handler

    def _deliver_result(self, message: str) -> None:
        if self._on_result is not None:
            self._on_result(message)

    def update_runtime(self, llm_client: LLMClient, config: DendrophisConfig) -> None:
        """Refresh the shared LLM client and config across all registered subagent handlers."""
        self._llm_client = llm_client
        self._config = config
        previous_clients = list(self._owned_subagent_clients)
        self._owned_subagent_clients.clear()
        self._subagent_llm_client = self._resolve_subagent_llm_client(llm_client, config)
        self._executor.timeout_seconds = config.subagents.timeout
        self._executor.orchestrator_mode = bool(config.subagents.orchestrator_mode)
        if config.subagents.background > 0:
            if self._background is None:
                self._background = BackgroundRegistry(self._deliver_result, max_concurrent=config.subagents.background)
                set_background_registry(self._background)
            else:
                self._background._max_concurrent = max(1, config.subagents.background)
        elif self._background is not None:
            from dendrophis.subagents.background import get_background_registry

            if get_background_registry() is self._background:
                set_background_registry(None)
            self._background = None
        for handler in self._handlers:
            updater = getattr(handler, "update_runtime", None)
            if updater is not None:
                updater(self._subagent_llm_client, config)
                continue
            if hasattr(handler, "_llm_client"):
                handler._llm_client = self._subagent_llm_client
            if hasattr(handler, "_config"):
                handler._config = config
        for old_client in previous_clients:
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                self._owned_subagent_clients.append(old_client)
                continue
            close_task = running_loop.create_task(old_client.aclose())
            self._retired_close_tasks.add(close_task)
            close_task.add_done_callback(self._retired_close_tasks.discard)

    async def aclose(self) -> None:
        """Release LLM clients owned by handlers created in initialize().

        Injected (session-owned) clients are not touched here.
        """
        self._closed = True
        self._initialized = False
        for handler in self._handlers:
            closer = getattr(handler, "aclose", None)
            if closer is not None:
                with contextlib.suppress(Exception):
                    await closer()
        owned_clients = list(self._owned_subagent_clients)
        self._owned_subagent_clients.clear()
        for owned_client in owned_clients:
            with contextlib.suppress(Exception):
                await owned_client.aclose()
        registry = get_registry()
        for agent_name, registered_callable in self._registered_agent_handlers.items():
            agent_def = registry.get(agent_name)
            if agent_def is not None and agent_def.handler == registered_callable:
                registry.unregister_handler(agent_name)
        self._registered_agent_handlers.clear()
        if get_session_executor() is self._executor:
            set_session_executor(None)
        if self._background is not None:
            await self._background.aclose()
            set_background_registry(None)
            self._background = None

    @property
    def executor(self) -> SubagentExecutor:
        """Return the underlying subagent executor instance."""
        return self._executor

    async def invoke(
        self,
        agent: str,
        payload: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Invoke a subagent and return its result execution summary."""
        if self._closed:
            return {
                "success": False,
                "agent": agent,
                "error": "Subagent runtime is closed",
            }
        result = await self._executor.execute(
            agent=agent,
            payload=payload,
            context=context or {},
        )

        has_valid_response = result.response is not None and (
            result.success or result.response.status == "needs_clarification"
        )
        if has_valid_response and result.response is not None:
            response = {
                "success": True,
                "agent": agent,
                "status": result.response.status,
                "result": result.response.result,
            }
            if result.response.clarification:
                response["clarification"] = result.response.clarification
            return response
        failure_payload: dict[str, Any] = {
            "success": False,
            "agent": agent,
            "status": "failure",
            "error": result.error or "Unknown error",
        }
        if result.response and isinstance(result.response.result, dict):
            failure_payload["result"] = result.response.result
        return failure_payload
