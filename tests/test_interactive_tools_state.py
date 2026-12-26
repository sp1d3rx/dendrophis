"""Ring-2 regression tests for InteractiveBaseTool and InteractivePatchTool state invariants."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from dendrophis.events.bus import EventBus
from dendrophis.events.types import EditApprovalEvent, EditProposalEvent
from dendrophis.tools.interactive.patch import InteractivePatchTool

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_permissions,
    pytest.mark.subsystem_tools,
]


@pytest.mark.asyncio
async def test_interactive_tool_ignores_late_and_duplicate_approvals_and_unsubscribes() -> None:
    """Late approvals must not leak into _approval_results; duplicate approvals keep first decision."""
    bus = EventBus()
    bus.set_event_loop(asyncio.get_running_loop())
    tool = InteractivePatchTool(bus)
    try:
        # Late approval with no pending waiter must be ignored completely.
        tool._handle_approval_event(EditApprovalEvent(request_id="late_req", approved=True))
        assert tool._approval_results == {}

        proposal = EditProposalEvent(request_id="dup_req", file_path="demo.py", diff="+ok", new_content="ok")
        wait_task = asyncio.create_task(tool._wait_for_approval("dup_req", proposal))
        await asyncio.sleep(0.02)

        # First decision wins; second duplicate decision is ignored.
        tool._handle_approval_event(EditApprovalEvent(request_id="dup_req", approved=False))
        tool._handle_approval_event(EditApprovalEvent(request_id="dup_req", approved=True))
        approved = await asyncio.wait_for(wait_task, timeout=1.0)
        assert approved is False
        assert tool._pending_approvals == {}
        assert tool._approval_results == {}

        tool.close()
        assert tool._subscription is None
    finally:
        bus.shutdown(wait=False)


@pytest.mark.asyncio
async def test_interactive_patch_tool_checks_blocked_path_even_when_silent(tmp_path: Path) -> None:
    """silent=True must not bypass is_blocked_path() in InteractivePatchTool."""
    bus = EventBus()
    tool = InteractivePatchTool(bus)
    tool.silent = True
    try:
        result = await tool.execute(
            file_path=str(tmp_path / ".env"),
            edits=[{"search": "A=1", "replace": "A=2"}],
        )
        assert "error" in result
    finally:
        tool.close()
        bus.shutdown(wait=False)
