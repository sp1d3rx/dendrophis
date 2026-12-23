"""SubagentBootstrapper - initializes the subagent system and registers execution handlers."""

from __future__ import annotations

import contextlib
from typing import Any

from dendrophis.config.schema import DendrophisConfig
from dendrophis.llm.client import LLMClient
from dendrophis.memory.memory import MemoryStore
from dendrophis.subagents import SubagentExecutor, get_registry, set_session_executor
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
    ) -> None:
        self._llm_client = llm_client
        self._memory_store = memory_store
        self._config = config
        self._executor = SubagentExecutor()
        self._handlers: list[Any] = []

    def initialize(self) -> None:
        """Register subagent handlers and set global session executor."""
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

        # Register executor globally for tools to access
        set_session_executor(self._executor)

    def update_runtime(self, llm_client: LLMClient, config: DendrophisConfig) -> None:
        """Refresh the shared LLM client and config across all registered subagent handlers."""
        self._llm_client = llm_client
        self._config = config
        for handler in self._handlers:
            if hasattr(handler, "_llm_client"):
                handler._llm_client = llm_client
            if hasattr(handler, "_config"):
                handler._config = config
            if hasattr(handler, "_dedicated_llm_client"):
                handler._dedicated_llm_client = None

    async def aclose(self) -> None:
        """Release LLM clients owned by handlers created in initialize().

        Injected (session-owned) clients are not touched here.
        """
        for handler in self._handlers:
            closer = getattr(handler, "aclose", None)
            if closer is not None:
                with contextlib.suppress(Exception):
                    await closer()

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
