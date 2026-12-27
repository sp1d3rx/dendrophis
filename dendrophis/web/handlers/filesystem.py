"""Filesystem event handlers: track/untrack requests, tool proposals, and
file created/modified notices.

Proposals register their kind in the ApprovalRegistry (under the state lock)
and surface as APPROVAL packages with a ``phase: proposal`` marker; track and
created/modified go through the shared ``record_file_activity`` helper, while
untrack broadcasts the full (files, details) snapshot itself.
"""

from __future__ import annotations

from dendrophis.events.types import (
    AppendProposalEvent,
    EditProposalEvent,
    FileCreatedEvent,
    FileModifiedEvent,
    PythonExecProposalEvent,
    TrackFileRequest,
    UntrackFileRequest,
    WriteProposalEvent,
)
from dendrophis.web.handlers.context import HandlerContext
from dendrophis.web.handlers.stream import record_file_activity


def handle_track_file(context: HandlerContext, event: TrackFileRequest) -> None:
    record_file_activity(context, event.path, "tracked")


def handle_untrack_file(context: HandlerContext, event: UntrackFileRequest) -> None:
    with context.state_lock:
        files_snapshot, details_snapshot = context.filesystem.untrack(event.path)
    context.broadcast(
        "FILESYSTEM_CHANGE",
        {
            "path": event.path,
            "action": "untracked",
            "files": files_snapshot,
            "details": details_snapshot,
        },
    )


def handle_file_write_proposal(context: HandlerContext, event: WriteProposalEvent) -> None:
    record_file_activity(context, event.file_path, "proposal", tool_name="write")
    with context.state_lock:
        context.approvals.record(event.request_id, "write")
    context.broadcast(
        "APPROVAL",
        {
            "kind": "write",
            "phase": "proposal",
            "request_id": event.request_id,
            "file_path": event.file_path,
            "content": event.content[:4000],
        },
    )


def handle_file_edit_proposal(context: HandlerContext, event: EditProposalEvent) -> None:
    record_file_activity(context, event.file_path, "proposal", diff_text=event.diff, tool_name="edit")
    with context.state_lock:
        context.approvals.record(event.request_id, "edit")
    context.broadcast(
        "APPROVAL",
        {
            "kind": "edit",
            "phase": "proposal",
            "request_id": event.request_id,
            "file_path": event.file_path,
            "diff": event.diff[:4000],
        },
    )


def handle_file_append_proposal(context: HandlerContext, event: AppendProposalEvent) -> None:
    record_file_activity(context, event.file_path, "proposal", tool_name="append")
    with context.state_lock:
        context.approvals.record(event.request_id, "append")
    context.broadcast(
        "APPROVAL",
        {
            "kind": "append",
            "phase": "proposal",
            "request_id": event.request_id,
            "file_path": event.file_path,
            "content": event.content[:4000],
        },
    )


def handle_python_exec_proposal(context: HandlerContext, event: PythonExecProposalEvent) -> None:
    with context.state_lock:
        context.approvals.record(event.request_id, "python_exec")
    context.broadcast(
        "APPROVAL",
        {
            "kind": "python_exec",
            "phase": "proposal",
            "request_id": event.request_id,
            "code": event.code[:4000],
        },
    )


def handle_file_created(context: HandlerContext, event: FileCreatedEvent) -> None:
    record_file_activity(context, event.file_path, "created", tool_name="write")


def handle_file_modified(context: HandlerContext, event: FileModifiedEvent) -> None:
    record_file_activity(context, event.file_path, "modified", diff_text=event.diff, tool_name="edit")
