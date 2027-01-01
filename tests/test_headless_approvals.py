"""Regression tests for HeadlessApprovalListener state transitions."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from dendrophis.events.bus import EventBus
from dendrophis.events.types import (
    EditApprovalEvent,
    EditProposalEvent,
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    SendMessageRequest,
    ToolConfirmationCancelledEvent,
)
from dendrophis.headless import HeadlessApprovalListener, HeadlessStdinRouter

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
]


@pytest.mark.asyncio
async def test_web_gate_awaits_answer_without_double_publish() -> None:
    """When web_gate() is True, listener awaits the web answer instead of crashing
    with InvalidStateError and does NOT re-publish the already-published event."""
    bus = EventBus()
    loop = asyncio.get_running_loop()
    bus.set_event_loop(loop)
    approvals_seen: list[EditApprovalEvent] = []
    bus.subscribe(EditApprovalEvent, lambda event: approvals_seen.append(event))

    listener = HeadlessApprovalListener(bus, SimpleNamespace(), web_gate=lambda: True)
    try:
        proposal_task = asyncio.create_task(
            listener._on_edit_proposal(
                EditProposalEvent(request_id="req_web_1", file_path="demo.py", diff="+ok", new_content="ok")
            )
        )
        await asyncio.sleep(0.05)
        assert "req_web_1" in listener._pending_prompts

        bus.publish(EditApprovalEvent(request_id="req_web_1", approved=True))
        await asyncio.wait_for(proposal_task, timeout=1.0)
        await asyncio.sleep(0.05)

        assert len(approvals_seen) == 1
        assert approvals_seen[0].approved is True
        assert "req_web_1" not in listener._pending_prompts
    finally:
        listener.close()
        bus.shutdown()


@pytest.mark.asyncio
async def test_cancel_unblocks_active_web_prompt_and_suppresses_publish() -> None:
    """Cancellation arriving while waiting on web_gate wakes the prompt immediately."""
    bus = EventBus()
    loop = asyncio.get_running_loop()
    bus.set_event_loop(loop)
    responses_seen: list[MultipleChoiceResponseEvent] = []
    bus.subscribe(MultipleChoiceResponseEvent, lambda event: responses_seen.append(event))

    listener = HeadlessApprovalListener(bus, SimpleNamespace(), web_gate=lambda: True)
    try:
        prompt_task = asyncio.create_task(
            listener._on_multiple_choice_request(
                MultipleChoiceRequestEvent(request_id="req_cancel_1", question="Pick?", options=["A", "B"])
            )
        )
        await asyncio.sleep(0.05)
        assert "req_cancel_1" in listener._pending_prompts

        bus.publish(ToolConfirmationCancelledEvent(request_id="req_cancel_1", reason="timeout"))
        await asyncio.wait_for(prompt_task, timeout=1.0)
        await asyncio.sleep(0.05)

        assert responses_seen == []
        assert "req_cancel_1" not in listener._pending_prompts
        assert not listener._approval_lock.locked()
    finally:
        listener.close()
        bus.shutdown()


@pytest.mark.asyncio
async def test_close_cancels_pending_prompt_futures() -> None:
    """close() cancels in-flight prompt futures and clears internal tracking."""
    bus = EventBus()
    loop = asyncio.get_running_loop()
    bus.set_event_loop(loop)
    listener = HeadlessApprovalListener(bus, SimpleNamespace(), web_gate=lambda: True)
    try:
        proposal_task = asyncio.create_task(
            listener._on_edit_proposal(
                EditProposalEvent(request_id="req_close_1", file_path="demo.py", diff="+ok", new_content="ok")
            )
        )
        await asyncio.sleep(0.05)
        assert "req_close_1" in listener._pending_prompts

        listener.close()
        await asyncio.wait_for(proposal_task, timeout=1.0)
        assert listener._pending_prompts == {}
        assert len(listener._cancelled_confirmation_ids) == 0
    finally:
        bus.shutdown()


@pytest.mark.asyncio
async def test_stdin_router_publishes_chat_messages_and_skips_blank_lines() -> None:
    """Idle stdin lines become SendMessageRequest events; blank lines are ignored."""
    bus = EventBus()
    loop = asyncio.get_running_loop()
    bus.set_event_loop(loop)
    received_messages: list[str] = []
    bus.subscribe(SendMessageRequest, lambda event: received_messages.append(event.text))

    router = HeadlessStdinRouter(bus, running_loop=loop)
    try:
        assert router.dispatch_line("   ") is True
        assert router.dispatch_line("  fix the failing test  ") is True
        assert router.dispatch_line(None) is False
        await asyncio.sleep(0.05)

        assert received_messages == ["fix the failing test"]
    finally:
        router.close()
        bus.shutdown()


@pytest.mark.asyncio
async def test_stdin_router_prioritizes_active_approval_prompt() -> None:
    """When an approval prompt is open, stdin answers it before resuming chat dispatch."""
    bus = EventBus()
    loop = asyncio.get_running_loop()
    bus.set_event_loop(loop)
    approvals_seen: list[EditApprovalEvent] = []
    messages_seen: list[str] = []
    bus.subscribe(EditApprovalEvent, lambda event: approvals_seen.append(event))
    bus.subscribe(SendMessageRequest, lambda event: messages_seen.append(event.text))

    router = HeadlessStdinRouter(bus, running_loop=loop)
    listener = HeadlessApprovalListener(bus, SimpleNamespace(), web_gate=lambda: False, stdin_router=router)
    try:
        proposal_task = asyncio.create_task(
            listener._on_edit_proposal(
                EditProposalEvent(request_id="req_stdin_1", file_path="demo.py", diff="+ok", new_content="ok")
            )
        )
        await asyncio.sleep(0.05)

        assert router.dispatch_line("y") is True
        await asyncio.wait_for(proposal_task, timeout=1.0)
        assert router.dispatch_line("next task") is True
        await asyncio.sleep(0.05)

        assert len(approvals_seen) == 1
        assert approvals_seen[0].approved is True
        assert messages_seen == ["next task"]
    finally:
        router.close()
        listener.close()
        bus.shutdown()
