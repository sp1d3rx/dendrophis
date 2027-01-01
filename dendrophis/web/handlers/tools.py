"""Tool-call streaming and approval/confirmation wire mapping handlers."""

from __future__ import annotations

from typing import Any

from dendrophis.events.types import (
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    ToolCallDeltaEvent,
    ToolCallDoneEvent,
    ToolConfirmationCancelledEvent,
    ToolConfirmationRequestEvent,
    ToolConfirmationResponseEvent,
)
from dendrophis.web.handlers.context import HandlerContext


def handle_tool_call_delta(context: HandlerContext, event: ToolCallDeltaEvent) -> None:
    if not event.arguments_delta:
        return
    context.broadcast("TOOL_CALL_DELTA", {"index": event.index, "delta": event.arguments_delta})


def handle_tool_call_done(context: HandlerContext, event: ToolCallDoneEvent) -> None:
    tool_call = event.tool_call
    context.broadcast(
        "TOOL_CALL_DONE",
        {
            "index": tool_call.index,
            "id": tool_call.id,
            "name": tool_call.name,
            "arguments": tool_call.arguments,
        },
    )


def handle_approval_response(context: HandlerContext, event: Any) -> None:
    """Bridge Edit/Write/Append/PythonExec approval responses onto the APPROVAL wire type."""
    with context.state_lock:
        context.approvals.pop(event.request_id)
    kind_by_event_type = {
        "EditApprovalEvent": "edit",
        "WriteApprovalEvent": "write",
        "AppendApprovalEvent": "append",
        "PythonExecApprovalEvent": "python_exec",
    }
    context.broadcast(
        "APPROVAL",
        {
            "kind": kind_by_event_type.get(type(event).__name__, "unknown"),
            "phase": "approved" if event.approved else "rejected",
            "request_id": event.request_id,
        },
    )


def handle_tool_confirmation_request(context: HandlerContext, event: ToolConfirmationRequestEvent) -> None:
    with context.state_lock:
        context.approvals.record(
            event.request_id,
            "tool_confirmation",
            tool_name=event.tool_name,
            arguments=event.arguments,
        )
    context.broadcast(
        "APPROVAL",
        {
            "kind": "tool_confirmation",
            "phase": "request",
            "request_id": event.request_id,
            "tool_name": event.tool_name,
            "arguments": event.arguments[:4000],
            "reason": event.reason,
        },
    )


def handle_tool_confirmation_response(context: HandlerContext, event: ToolConfirmationResponseEvent) -> None:
    with context.state_lock:
        context.approvals.pop(event.request_id)
    context.broadcast(
        "APPROVAL",
        {
            "kind": "tool_confirmation",
            "phase": "approved" if event.approved else "rejected",
            "request_id": event.request_id,
        },
    )


def handle_tool_confirmation_cancelled(context: HandlerContext, event: ToolConfirmationCancelledEvent) -> None:
    with context.state_lock:
        context.approvals.pop(event.request_id)
    context.broadcast(
        "APPROVAL",
        {
            "kind": "tool_confirmation",
            "phase": "cancelled",
            "request_id": event.request_id,
            "reason": event.reason,
        },
    )


def handle_multiple_choice_request(context: HandlerContext, event: MultipleChoiceRequestEvent) -> None:
    with context.state_lock:
        context.approvals.record(event.request_id, "multiple_choice")
    context.broadcast(
        "APPROVAL",
        {
            "kind": "multiple_choice",
            "phase": "request",
            "request_id": event.request_id,
            "question": event.question,
            "options": list(event.options),
        },
    )


def handle_multiple_choice_response(context: HandlerContext, event: MultipleChoiceResponseEvent) -> None:
    with context.state_lock:
        context.approvals.pop(event.request_id)
    context.broadcast(
        "APPROVAL",
        {
            "kind": "multiple_choice",
            "phase": "answered",
            "request_id": event.request_id,
            "selected_option": event.selected_option,
        },
    )
