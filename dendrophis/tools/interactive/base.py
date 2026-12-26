"""Base class for interactive tools that require human approval."""

from __future__ import annotations

import asyncio
import contextlib
import threading
from typing import TYPE_CHECKING, Any

from dendrophis.events import ToolConfirmationCancelledEvent
from dendrophis.tools.base import BaseTool

if TYPE_CHECKING:
    from dendrophis.events.protocol import IEventBus


class InteractiveBaseTool(BaseTool):
    """Base class handling event-waiting and approval boilerplate for interactive tools."""

    APPROVAL_TIMEOUT_SECONDS = 300.0

    def __init__(
        self,
        event_bus: IEventBus,
        base_tool: BaseTool,
        approval_event_type: type,
        preview_type: str,
    ) -> None:
        super().__init__()
        self._base_tool = base_tool
        self._approval_lock = threading.Lock()
        self._pending_approvals: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Event]] = {}
        self._approval_results: dict[str, bool] = {}
        self._event_bus = event_bus
        self._preview_type = preview_type
        self.silent: bool = False

        self._subscription: Any = self._event_bus.subscribe(approval_event_type, self._handle_approval_event)

    def close(self) -> None:
        """Unsubscribe from the event bus and drop any pending approval state."""
        subscription, self._subscription = self._subscription, None
        if subscription is not None:
            with contextlib.suppress(Exception):
                subscription.unsubscribe()
        with self._approval_lock:
            self._pending_approvals.clear()
            self._approval_results.clear()

    @property
    def self_confirming(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return self._base_tool.name

    @property
    def description(self) -> str:
        return (
            self._base_tool.description
            + f" (Interactive mode: requires human approval via {self._preview_type} preview)"
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return self._base_tool.parameters

    # Delegate declarative policy metadata to the wrapped base tool so factory
    # filtering (order, silent, confirmation, primer auto-save) sees the same
    # behaviour in interactive and non-interactive modes.
    @property
    def order(self) -> int:
        return self._base_tool.order

    @property
    def mutates_files(self) -> bool:
        return self._base_tool.mutates_files

    @property
    def file_path_params(self) -> tuple[str, ...]:
        return self._base_tool.file_path_params

    @property
    def reads_files(self) -> bool:
        return self._base_tool.reads_files

    @property
    def blanket_invalidates_files(self) -> bool:
        return self._base_tool.blanket_invalidates_files

    @property
    def permission_controlled(self) -> bool:
        return self._base_tool.permission_controlled

    def execution_timeout(self, arguments: dict[str, Any]) -> float | None:
        base_timeout = self._base_tool.execution_timeout(arguments)
        if self.silent:
            return base_timeout
        return max(self.APPROVAL_TIMEOUT_SECONDS, base_timeout or 0.0)

    @property
    def requires_confirmation(self) -> bool:
        return self._base_tool.requires_confirmation

    @property
    def silent_in_interactive(self) -> bool:
        return self._base_tool.silent_in_interactive

    @property
    def excluded_from_main_session(self) -> bool:
        return self._base_tool.excluded_from_main_session

    def _handle_approval_event(self, event: Any) -> None:
        """Callback for when an approval event is received from the event bus."""
        with self._approval_lock:
            pending = self._pending_approvals.get(event.request_id)
            if pending is None or event.request_id in self._approval_results:
                return
            target_loop, approval_event = pending
            self._approval_results[event.request_id] = event.approved
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is target_loop:
            approval_event.set()
        elif not target_loop.is_closed():
            with contextlib.suppress(RuntimeError):
                target_loop.call_soon_threadsafe(approval_event.set)

    async def _wait_for_approval(self, request_id: str, proposal_event: Any) -> bool:
        """Publish a proposal event and wait for human approval."""
        approval_event = asyncio.Event()
        running_loop = asyncio.get_running_loop()
        with self._approval_lock:
            self._pending_approvals[request_id] = (running_loop, approval_event)
        self._event_bus.publish(proposal_event)
        try:
            await asyncio.wait_for(approval_event.wait(), timeout=self.APPROVAL_TIMEOUT_SECONDS)
            with self._approval_lock:
                return self._approval_results.pop(request_id, False)
        except TimeoutError:
            self._event_bus.publish(ToolConfirmationCancelledEvent(request_id=request_id, reason="timeout"))
            raise
        except asyncio.CancelledError:
            self._event_bus.publish(ToolConfirmationCancelledEvent(request_id=request_id, reason="cancelled"))
            raise
        finally:
            with self._approval_lock:
                self._pending_approvals.pop(request_id, None)
                self._approval_results.pop(request_id, None)
