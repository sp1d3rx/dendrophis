"""SubagentBootstrapper - initializes the subagent system and registers execution handlers."""

from __future__ import annotations

import contextlib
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
        self._memory_store = memory_store
        self._config = config
        self._on_result = on_result
        self._background: BackgroundRegistry | None = None
        self._executor = SubagentExecutor()
        self._handlers: list[Any] = []
        self._registered_agent_handlers: dict[str, Any] = {}
        self._initialized: bool = False
        self._closed: bool = False

    def initialize(self) -> None:
        """Register subagent handlers and set global session executor."""
        if self._initialized:
            return
        self._closed = False
        registry = get_registry()

        # Register researcher handler with memory store, LLM client, and config
        researcher = ResearcherHandler(
            memory_store=self._memory_store,
            llm_client=self._llm_client,
            config=self._config,
        )
        registry.register_handler("researcher", researcher.execute)

        # Register code-writer handler with session's LLM client and config
        code_writer = CodeWriterHandler(
            llm_client=self._llm_client,
            config=self._config,
        )
        registry.register_handler("code-writer", code_writer.execute)

        # Register test-runner handler with LLM client and config
        test_runner = TestRunnerHandler(
            llm_client=self._llm_client,
            config=self._config,
        )
        registry.register_handler("test-runner", test_runner.execute)

        # Register code-reviewer handler with LLM client and config
        code_reviewer = CodeReviewerHandler(
            llm_client=self._llm_client,
            config=self._config,
        )
        registry.register_handler("code-reviewer", code_reviewer.execute)

        # Register planner handler with LLM client and config
        planner = PlannerHandler(
            llm_client=self._llm_client,
            config=self._config,
        )
        registry.register_handler("planner", planner.execute)

        # Register debugger handler with LLM client and config
        debugger = DebuggerHandler(
            llm_client=self._llm_client,
            config=self._config,
        )
        registry.register_handler("debugger", debugger.execute)

        # Register scout handler with session's LLM client and config
        # (used by PrimerManager for background project-understanding snapshots)
        scout = ScoutHandler(
            llm_client=self._llm_client,
            config=self._config,
        )
        registry.register_handler("scout", scout.execute)

        # Keep handler instances for deterministic cleanup of
        # LLM clients they created themselves (e.g. dedicated models).
        self._handlers = [researcher, code_writer, test_runner, code_reviewer, planner, debugger, scout]
        self._registered_agent_handlers = {
            "researcher": researcher.execute,
            "code-writer": code_writer.execute,
            "test-runner": test_runner.execute,
            "code-reviewer": code_reviewer.execute,
            "planner": planner.execute,
            "debugger": debugger.execute,
            "scout": scout.execute,
        }

        # Register executor globally for tools to access
        self._executor.timeout_seconds = self._config.subagents.timeout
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
        for handler in self._handlers:
            updater = getattr(handler, "update_runtime", None)
            if updater is not None:
                updater(llm_client, config)
                continue
            if hasattr(handler, "_llm_client"):
                handler._llm_client = llm_client
            if hasattr(handler, "_config"):
                handler._config = config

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
        return {
            "success": False,
            "agent": agent,
            "error": result.error or "Unknown error",
        }
