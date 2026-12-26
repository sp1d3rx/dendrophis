"""Tool execution logic for Session."""

from __future__ import annotations

import asyncio
import contextlib
import enum
import json
import os
import threading
import uuid
from collections.abc import Callable
from typing import Any, Protocol

from dendrophis.events import (
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolExecutionFinishedEvent,
    ToolExecutionStartedEvent,
)
from dendrophis.permissions import Decision, PermissionPolicy
from dendrophis.tools.bash_sandbox import BashSandbox, is_heredoc_write_pattern
from dendrophis.tools.executor import ToolResult, is_tool_error

# Constants for tool execution timeouts
CONFIRMATION_TIMEOUT = 300.0  # 5 minutes
POLL_INTERVAL = 0.1
# Safety-net timeout for tools that don't declare their own (see BaseTool.execution_timeout).
TOOL_EXECUTION_TIMEOUT = 120.0  # 2 minutes
# Margin added on top of a tool's declared timeout so the tool's own timeout
# (the only one that can kill a stuck subprocess) fires first.
TOOL_TIMEOUT_MARGIN = 15.0

# Alias for backwards compatibility
FallbackToolResult = ToolResult


class ToolLike(Protocol):
    """Protocol for tool objects expected by SessionToolExecutor."""

    @property
    def self_confirming(self) -> bool: ...

    def execution_timeout(self, arguments: dict[str, Any]) -> float | None: ...

    @property
    def silent(self) -> bool: ...

    @silent.setter
    def silent(self, value: bool) -> None: ...


class _ConfirmationOutcome(enum.Enum):
    """Explicit outcome of waiting for a tool confirmation prompt."""

    APPROVED = "approved"
    REJECTED = "rejected"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


class ToolRegistryLike(Protocol):
    """Protocol for tool registry expected by SessionToolExecutor."""

    def get(self, name: str) -> ToolLike | None: ...


class ToolResultLike(Protocol):
    """Protocol for tool results expected by SessionToolExecutor."""

    @property
    def tool_call_id(self) -> str: ...

    @property
    def name(self) -> str: ...

    @property
    def content(self) -> str: ...

    @property
    def success(self) -> bool: ...


class ToolExecutorLike(Protocol):
    """Protocol for tool executors expected by SessionToolExecutor."""

    async def execute(self, tool_call: Any) -> ToolResultLike: ...


# tool_call_to_payload now lives in dendrophis.tools.executor (re-exported above).


class SessionToolExecutor:
    """Handles tool execution with confirmation flow for Session."""

    def __init__(
        self,
        tool_registry: ToolRegistryLike | None,
        tool_executor: ToolExecutorLike | None,
        event_bus: Any | None,
        config: Any,
        pending_confirmations: dict[str, bool],
        confirmation_results: dict[str, bool],
        cancel_flag: threading.Event,
        emit: Callable[[Any], None],
        debug_logger: Callable[[str], None] | None = None,
    ) -> None:
        self._tool_registry = tool_registry
        self._tool_executor = tool_executor
        self._event_bus = event_bus
        self._config = config
        self._pending_confirmations = pending_confirmations
        self._confirmation_results = confirmation_results
        self._cancel_flag = cancel_flag
        self._emit = emit
        self._debug_logger = debug_logger
        self._confirmation_futures: dict[str, asyncio.Future[_ConfirmationOutcome]] = {}
        self._cancel_watcher_task: asyncio.Task | None = None
        self._cancel_watcher_waiters: int = 0

    def respond_to_confirmation(self, request_identifier: str, approved: bool) -> None:
        """Record a confirmation response and wake its waiting coroutine immediately."""
        outcome = _ConfirmationOutcome.APPROVED if approved else _ConfirmationOutcome.REJECTED
        future = self._confirmation_futures.get(request_identifier)
        if future is not None:
            self._confirmation_results.pop(request_identifier, None)
            target_loop = future.get_loop()
            if target_loop.is_closed():
                return
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                running_loop = None
            with contextlib.suppress(RuntimeError):
                if running_loop is target_loop:
                    if not future.done():
                        future.set_result(outcome)
                else:
                    target_loop.call_soon_threadsafe(lambda: future.set_result(outcome) if not future.done() else None)
        elif request_identifier in self._pending_confirmations:
            # Only buffer responses for still-pending requests so late responses
            # arriving after timeout/cancellation never leak in _confirmation_results.
            self._confirmation_results[request_identifier] = approved

    def update_tools(
        self,
        tool_registry: ToolRegistryLike | None,
        tool_executor: ToolExecutorLike | None,
    ) -> None:
        """Update the tool registry and executor dependencies."""
        self._tool_registry = tool_registry
        self._tool_executor = tool_executor

    async def execute(self, tool_calls: list[Any]) -> list[Any]:
        """Execute tool calls with hierarchical confirmation flow."""
        # Log tool execution start
        if os.environ.get("DENDROPHIS_TOOL_LOG") == "1":
            from dendrophis.utils import _tool_log

            _tool_log("=== SESSION TOOL EXECUTOR ===")
            _tool_log(f"Executing {len(tool_calls)} tool calls")
            for call_index, tool_call in enumerate(tool_calls):
                _tool_log(f"  Tool {call_index + 1}: {tool_call.name}(id={tool_call.id})")
                _tool_log(f"    Arguments: {tool_call.arguments!r}")

        policy = PermissionPolicy.from_config(self._config)

        pending_approvals: list[tuple[int, Any, str]] = []
        invalid_tools: list[tuple[int, Any, str]] = []
        approved_tools: list[tuple[int, Any, bool]] = []

        for call_index, tool_call in enumerate(tool_calls):
            if self._cancel_flag.is_set():
                break

            # Validate arguments first before doing any permission or confirmation checks
            error_message = self._validate_tool_arguments(tool_call)
            if error_message is not None:
                invalid_tools.append((call_index, tool_call, error_message))
                continue

            if tool_call.name == "bash":
                self._process_bash_tool(
                    call_index,
                    tool_call,
                    policy,
                    invalid_tools,
                    approved_tools,
                    pending_approvals,
                )
            else:
                self._process_regular_tool(
                    call_index,
                    tool_call,
                    policy,
                    invalid_tools,
                    approved_tools,
                    pending_approvals,
                )

        results_by_index: dict[int, Any] = {}

        # Add invalid tool results first
        for call_index, tool_call, error_message in invalid_tools:
            single_result = self._make_error_result(tool_call, error_message)
            results_by_index[call_index] = single_result

        # Wait for confirmation responses sequentially so UI frontends never stack
        # concurrent confirmation modals or fight over stdin.
        watcher_acquired = False
        if pending_approvals:
            self._ensure_cancel_watcher()
            watcher_acquired = True
        active_request_identifier: str | None = None
        try:
            for call_index, tool_call, reason in pending_approvals:
                if self._cancel_flag.is_set():
                    break

                active_request_identifier = self._emit_confirmation_request(tool_call, reason)
                outcome = await self._wait_for_confirmation(active_request_identifier)
                active_request_identifier = None

                if outcome == _ConfirmationOutcome.CANCELLED:
                    single_result = self._make_error_result(tool_call, "Tool execution cancelled")
                    results_by_index[call_index] = single_result
                    break
                if outcome == _ConfirmationOutcome.TIMED_OUT:
                    single_result = self._make_error_result(tool_call, "Tool execution timed out waiting for approval")
                    results_by_index[call_index] = single_result
                elif outcome == _ConfirmationOutcome.REJECTED:
                    single_result = self._make_error_result(tool_call, "Tool execution rejected by user")
                    results_by_index[call_index] = single_result
                else:
                    approved_tools.append((call_index, tool_call, False))
        except asyncio.CancelledError:
            if active_request_identifier is not None and (
                active_request_identifier in self._confirmation_futures
                or active_request_identifier in self._pending_confirmations
            ):
                self._cancel_pending_confirmation(active_request_identifier)
            raise
        finally:
            if watcher_acquired:
                await self._stop_cancel_watcher()

        # Sort approved tools by original call index to preserve tool call order
        approved_tools.sort(key=lambda approved_item: approved_item[0])

        # Execute all approved tools (unless streaming was cancelled during confirmations)
        if not self._cancel_flag.is_set():
            if self._parallel_tools_enabled() and not self._batch_has_self_confirming(approved_tools):
                # Run the batch concurrently; gather preserves input order so each result
                # maps back to its original call index.
                outcomes = await asyncio.gather(
                    *(self._run_approved_tool(item) for item in approved_tools),
                    return_exceptions=True,
                )
                for (call_index, tool_call, _silent), outcome in zip(approved_tools, outcomes, strict=True):
                    if isinstance(outcome, asyncio.CancelledError):
                        raise outcome
                    if isinstance(outcome, BaseException):
                        single_result = self._make_error_result(tool_call, f"Tool execution crashed: {outcome}")
                    else:
                        single_result = outcome
                    results_by_index[call_index] = single_result
            else:
                for call_index, tool_call, silent in approved_tools:
                    if self._cancel_flag.is_set():
                        break

                    single_result = await self._execute_single_tool(tool_call, silent)
                    results_by_index[call_index] = single_result

        return [results_by_index[call_index] for call_index in range(len(tool_calls)) if call_index in results_by_index]

    def _process_bash_tool(
        self,
        call_index: int,
        tool_call: Any,
        policy: PermissionPolicy,
        invalid_tools: list[tuple[int, Any, str]],
        approved_tools: list[tuple[int, Any, bool]],
        pending_approvals: list[tuple[int, Any, str]],
    ) -> None:
        """Apply permission policy to bash tool calls.

        Only argument parsing is tolerated here. A malformed ``arguments``
        payload is a malformed call, so it is rejected as invalid rather than
        asked for confirmation. Likewise, if the sandbox cannot simulate the
        command we fail closed (reject with a visible error) instead of
        silently falling through to a confirmation prompt for a command that
        was never safety-analyzed.
        """
        try:
            arguments = json.loads(tool_call.arguments) if tool_call.arguments else {}
        except Exception as parse_error:
            invalid_tools.append((call_index, tool_call, f"Invalid arguments format: {parse_error}"))
            return
        if not isinstance(arguments, dict):
            invalid_tools.append((call_index, tool_call, "Invalid arguments format: expected a JSON object"))
            return

        command = arguments.get("command", "")
        if not isinstance(command, str):
            invalid_tools.append((call_index, tool_call, "Invalid arguments format: 'command' must be a string"))
            return

        if is_heredoc_write_pattern(command):
            error_message = (
                "Multi-line/heredoc commands (including inline Python scripts) must not run "
                "through bash: use the 'write' tool for file contents and the 'execute_code' "
                f"tool for Python. Command: {command[:50]}..."
            )
            invalid_tools.append((call_index, tool_call, error_message))
            return

        try:
            simulation = BashSandbox().simulate(command)
        except Exception as simulation_error:
            if self._debug_logger is not None:
                self._debug_logger(f"Bash simulation failed for command {command!r}: {simulation_error!r}")
            invalid_tools.append((call_index, tool_call, f"Bash simulation failed: {simulation_error}"))
            return

        if self._tool_registry is not None:
            bash_tool = self._tool_registry.get(tool_call.name)
            cache_simulation = getattr(bash_tool, "set_precomputed_simulation", None)
            if callable(cache_simulation):
                cache_simulation(command, simulation)
        decision, reason = policy.check_bash(simulation)
        if decision == Decision.DENY:
            invalid_tools.append((call_index, tool_call, f"Blocked by permission policy: {reason}"))
            return
        if decision == Decision.ALLOW:
            approved_tools.append((call_index, tool_call, True))
            return
        # CONFIRM falls through
        self._request_confirmation(call_index, tool_call, pending_approvals, reason)

    def _process_regular_tool(
        self,
        call_index: int,
        tool_call: Any,
        policy: PermissionPolicy,
        invalid_tools: list[tuple[int, Any, str]],
        approved_tools: list[tuple[int, Any, bool]],
        pending_approvals: list[tuple[int, Any, str]],
    ) -> None:
        """Apply permission policy to non-bash tool calls."""
        decision = policy.check_tool(tool_call.name)
        tool_object = self._tool_registry.get(tool_call.name) if self._tool_registry else None
        # Internal tools (permission_controlled=False, e.g. ask_multiple_choice) run
        # their own user interaction — auto-approve them unless explicitly denied.
        if (
            decision != Decision.DENY
            and tool_object is not None
            and not getattr(tool_object, "permission_controlled", True)
        ):
            decision = Decision.ALLOW
        # check_tool is fail-safe: ALLOW only when explicitly allowed
        # (auto_approve_tools / allowed_tools), CONFIRM otherwise — so a tool's
        # self-declared requires_confirmation needs no special-casing here.
        if decision == Decision.DENY:
            invalid_tools.append((call_index, tool_call, f"Tool '{tool_call.name}' is not permitted"))
            return
        if decision == Decision.ALLOW:
            approved_tools.append((call_index, tool_call, True))
            return

        # CONFIRM — skip generic dialog if tool manages its own confirmation
        if tool_object is not None and tool_object.self_confirming:
            approved_tools.append((call_index, tool_call, False))
            return

        self._request_confirmation(call_index, tool_call, pending_approvals, policy.explain_tool(tool_call.name))

    def _request_confirmation(
        self,
        call_index: int,
        tool_call: Any,
        pending_approvals: list[tuple[int, Any, str]],
        reason: str = "",
    ) -> None:
        """Queue a tool call for sequential user confirmation."""
        pending_approvals.append((call_index, tool_call, reason))

    def _emit_confirmation_request(self, tool_call: Any, reason: str = "") -> str:
        """Register and emit one ToolConfirmationRequestEvent."""
        request_identifier = str(uuid.uuid4())
        self._pending_confirmations[request_identifier] = True
        self._confirmation_futures[request_identifier] = asyncio.get_running_loop().create_future()
        self._emit(
            ToolConfirmationRequestEvent(
                request_id=request_identifier,
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                reason=reason,
            )
        )
        return request_identifier

    async def _wait_for_confirmation(self, request_identifier: str) -> _ConfirmationOutcome:
        """Wait for a user confirmation response and return an explicit outcome.

        Woken immediately by respond_to_confirmation (or the cancel watcher) — no polling.
        """
        future = self._confirmation_futures.get(request_identifier)
        if future is None:
            # Response already recorded before we started waiting.
            buffered_decision = self._confirmation_results.pop(request_identifier, None)
            if buffered_decision is True:
                return _ConfirmationOutcome.APPROVED
            if buffered_decision is False:
                return _ConfirmationOutcome.REJECTED
            return _ConfirmationOutcome.CANCELLED if self._cancel_flag.is_set() else _ConfirmationOutcome.TIMED_OUT
        try:
            outcome = await asyncio.wait_for(future, timeout=CONFIRMATION_TIMEOUT)
        except TimeoutError:
            outcome = _ConfirmationOutcome.CANCELLED if self._cancel_flag.is_set() else _ConfirmationOutcome.TIMED_OUT
        except asyncio.CancelledError:
            self._emit(ToolConfirmationCancelledEvent(request_id=request_identifier, reason="cancelled"))
            raise
        finally:
            self._confirmation_futures.pop(request_identifier, None)
            self._pending_confirmations.pop(request_identifier, None)
            self._confirmation_results.pop(request_identifier, None)
        if outcome == _ConfirmationOutcome.CANCELLED:
            self._emit(ToolConfirmationCancelledEvent(request_id=request_identifier, reason="cancelled"))
        elif outcome == _ConfirmationOutcome.TIMED_OUT:
            self._emit(ToolConfirmationCancelledEvent(request_id=request_identifier, reason="timeout"))
        return outcome

    def _cancel_pending_confirmation(self, request_identifier: str) -> None:
        """Clean up one unawaited confirmation request and notify UI listeners."""
        future = self._confirmation_futures.pop(request_identifier, None)
        self._pending_confirmations.pop(request_identifier, None)
        self._confirmation_results.pop(request_identifier, None)
        if future is not None and not future.done():
            future.set_result(_ConfirmationOutcome.CANCELLED)
        self._emit(ToolConfirmationCancelledEvent(request_id=request_identifier, reason="cancelled"))

    def _ensure_cancel_watcher(self) -> None:
        """Start (or ref-count) the shared task resolving pending confirmations on cancel."""
        self._cancel_watcher_waiters += 1
        if self._cancel_watcher_task is None or self._cancel_watcher_task.done():
            self._cancel_watcher_task = asyncio.create_task(self._watch_cancel_flag())

    async def _stop_cancel_watcher(self) -> None:
        """Decrement waiter ref-count and stop the cancel watcher when the last waiter exits."""
        if self._cancel_watcher_waiters > 0:
            self._cancel_watcher_waiters -= 1
        if self._cancel_watcher_waiters > 0:
            return
        watcher = self._cancel_watcher_task
        self._cancel_watcher_task = None
        if watcher is not None and not watcher.done():
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher

    async def _watch_cancel_flag(self) -> None:
        """Mirror the threading cancel flag into pending confirmation futures."""
        while not self._cancel_flag.is_set():
            await asyncio.sleep(POLL_INTERVAL)
        for future in list(self._confirmation_futures.values()):
            if not future.done():
                future.set_result(_ConfirmationOutcome.CANCELLED)

    def _parallel_tools_enabled(self) -> bool:
        """Return the configured parallel-execution switch (default: enabled)."""
        tools_config = getattr(self._config, "tools", None)
        return bool(getattr(tools_config, "parallel_tools", True))

    def _batch_has_self_confirming(self, approved_tools: list[tuple[int, Any, bool]]) -> bool:
        """True if the batch contains a tool that manages its own interactive UI.

        Interactive confirmations and multiple-choice prompts must not overlap,
        so such batches run sequentially.
        """
        if not self._tool_registry:
            return False
        for _call_index, tool_call, _silent in approved_tools:
            tool_instance = self._tool_registry.get(tool_call.name)
            if tool_instance is not None and (
                getattr(tool_instance, "self_confirming", False)
                or not getattr(tool_instance, "permission_controlled", True)
            ):
                return True
        return False

    async def _run_approved_tool(self, item: tuple[int, Any, bool]) -> Any:
        """Execute one approved tool call (concurrent batch path)."""
        _call_index, tool_call, silent = item
        return await self._execute_single_tool(tool_call, silent)

    def _validate_tool_arguments(self, tool_call: Any) -> str | None:
        """Validate that all required parameters are present in tool call arguments.

        Returns an error message string if invalid, or None if valid.
        """
        tool_instance = self._tool_registry.get(tool_call.name) if self._tool_registry else None
        if tool_instance is None:
            if (
                self._tool_registry
                and getattr(self._tool_registry, "is_disabled", None)
                and self._tool_registry.is_disabled(tool_call.name)
            ):
                return f"Tool '{tool_call.name}' is currently disabled and is not available."
            return f"Unknown tool: '{tool_call.name}'"

        try:
            argument_dictionary = json.loads(tool_call.arguments) if tool_call.arguments else {}
        except Exception as argument_parse_error:
            return f"Invalid arguments format: {argument_parse_error}"
        if not isinstance(argument_dictionary, dict):
            return "Invalid arguments format: expected a JSON object"

        if hasattr(tool_instance, "parameters") and isinstance(tool_instance.parameters, dict):
            required_parameters = tool_instance.parameters.get("required", [])
            missing_parameters = [
                parameter_name for parameter_name in required_parameters if parameter_name not in argument_dictionary
            ]
            if missing_parameters:
                missing_parameters_summary = ", ".join(missing_parameters)
                return f"Missing required parameter(s): {missing_parameters_summary}"

        return None

    @staticmethod
    def _make_error_result(tool_call: Any, error_message: str) -> ToolResult:
        """Create an error result object for a tool call."""
        return ToolResult(
            tool_call_id=tool_call.id,
            name=tool_call.name,
            content=json.dumps({"error": error_message}),
            success=False,
        )

    def _resolve_base_timeout(self, tool_call: Any) -> float:
        """Resolve the tool's declared per-call timeout, falling back to the executor default."""
        tool_instance = self._tool_registry.get(tool_call.name) if self._tool_registry else None
        if tool_instance is not None:
            timeout_fn = getattr(tool_instance, "execution_timeout", None)
            if timeout_fn is not None:
                try:
                    call_arguments = json.loads(tool_call.arguments) if tool_call.arguments else {}
                    if not isinstance(call_arguments, dict):
                        call_arguments = {}
                    declared = timeout_fn(call_arguments)
                    if declared is not None:
                        return float(declared)
                except Exception:
                    return TOOL_EXECUTION_TIMEOUT
        return TOOL_EXECUTION_TIMEOUT

    async def _wait_for_cancel_flag(self) -> None:
        """Return once the session cancel flag is set."""
        while not self._cancel_flag.is_set():
            await asyncio.sleep(POLL_INTERVAL)

    async def _execute_single_tool(self, tool_call: Any, silent: bool) -> Any:
        """Execute a single approved tool call."""
        # Emit tool execution started
        description = ""
        try:
            call_arguments = json.loads(tool_call.arguments) if tool_call.arguments else {}
            if isinstance(call_arguments, dict):
                description = str(call_arguments.get("description", ""))
        except Exception:
            description = ""

        self._emit(
            ToolExecutionStartedEvent(
                tool_name=tool_call.name,
                description=description,
                arguments=tool_call.arguments,
                tool_call_index=tool_call.index,
                tool_call_id=getattr(tool_call, "id", "") or "",
            )
        )

        # For self-confirming tools, communicate whether to skip interactive UI
        # and always restore the singleton tool's previous flag afterward.
        silent_tool_instance = None
        previous_silent = False
        if self._tool_registry:
            tool_instance = self._tool_registry.get(tool_call.name)
            if tool_instance is not None and getattr(tool_instance, "self_confirming", False):
                silent_tool_instance = tool_instance
                previous_silent = bool(getattr(tool_instance, "silent", False))
                tool_instance.silent = silent

        # Execute the tool
        start_time = asyncio.get_running_loop().time()
        error_details: str | None = None
        # The tool's declared timeout fires first (it can kill the subprocess);
        # the executor limit is a safety net for tools without one.
        base_timeout = self._resolve_base_timeout(tool_call)
        timeout_limit = base_timeout + TOOL_TIMEOUT_MARGIN
        try:
            if self._tool_executor is None:
                raise ValueError("No tool executor provided")
            if self._cancel_flag.is_set():
                error_details = "Tool execution cancelled"
                single_result = self._make_error_result(tool_call, error_details)
            else:
                execution_task = asyncio.create_task(self._tool_executor.execute(tool_call))
                cancel_task = asyncio.create_task(self._wait_for_cancel_flag())
                try:
                    done_tasks, _pending_tasks = await asyncio.wait(
                        {execution_task, cancel_task},
                        timeout=timeout_limit,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if execution_task in done_tasks:
                        single_result = execution_task.result()
                    elif cancel_task in done_tasks:
                        execution_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await execution_task
                        error_details = "Tool execution cancelled"
                        single_result = self._make_error_result(tool_call, error_details)
                    else:
                        execution_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await execution_task
                        raise TimeoutError
                except asyncio.CancelledError:
                    execution_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await execution_task
                    raise
                finally:
                    if not cancel_task.done():
                        cancel_task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await cancel_task
        except TimeoutError:
            timeout_seconds_integer = int(base_timeout)
            error_details = f"Tool execution timed out after {timeout_seconds_integer} seconds"
            single_result = self._make_error_result(tool_call, error_details)
        except Exception as execution_error:
            error_details = str(execution_error)
            single_result = self._make_error_result(tool_call, f"Execution failed: {execution_error}")
        finally:
            if silent_tool_instance is not None:
                silent_tool_instance.silent = previous_silent

        duration_seconds = max(0.0, asyncio.get_running_loop().time() - start_time)

        # Emit tool execution finished
        execution_succeeded = (
            single_result.success if hasattr(single_result, "success") else not is_tool_error(single_result.content)
        )
        # Carry the tool's self-declared mutation metadata on the event so bus
        # consumers (PrimerManager auto-saves the primer on the first file
        # mutation) can react without a registry lookup or a direct dependency
        # on the executor.
        tool_instance_for_metadata = self._tool_registry.get(tool_call.name) if self._tool_registry else None
        self._emit(
            ToolExecutionFinishedEvent(
                tool_name=tool_call.name,
                success=execution_succeeded,
                tool_call_id=tool_call.id,
                duration_seconds=duration_seconds,
                error_message=error_details,
                arguments=tool_call.arguments or "",
                mutates_files=bool(getattr(tool_instance_for_metadata, "mutates_files", False)),
            )
        )
        return single_result
