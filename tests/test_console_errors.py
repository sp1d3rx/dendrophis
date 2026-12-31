"""Tests for browser console-error capture: buffer, bridge ingestion, and tool."""

from __future__ import annotations

import json

from dendrophis import client_errors
from dendrophis.tools.builtins.console_errors import GetConsoleErrorsTool
from dendrophis.web.bridge import EventBridge


def setup_function(_function) -> None:
    client_errors.clear_client_errors()


def test_record_and_recent_client_errors() -> None:
    client_errors.record_client_error("boom", source="app.js", line=12, column=3)
    client_errors.record_client_error("boom two", kind="rejection")
    errors = client_errors.recent_client_errors()
    assert [entry["message"] for entry in errors] == ["boom", "boom two"]
    assert errors[0]["kind"] == "error"
    assert errors[0]["source"] == "app.js"
    assert errors[0]["line"] == 12
    assert errors[1]["kind"] == "rejection"


def test_recent_client_errors_respects_limit() -> None:
    for index in range(5):
        client_errors.record_client_error(f"error {index}")
    errors = client_errors.recent_client_errors(limit=2)
    assert [entry["message"] for entry in errors] == ["error 3", "error 4"]


async def test_bridge_records_client_error_message() -> None:
    bridge = EventBridge()
    payload = json.dumps(
        {
            "type": "client_error",
            "message": "Failed to fetch",
            "source": "app.js",
            "line": 42,
            "column": 7,
            "stack": "Error: Failed to fetch\n    at fetch",
            "kind": "error",
        }
    )
    await bridge.handle_client_message(object(), payload)
    errors = client_errors.recent_client_errors()
    assert len(errors) == 1
    assert errors[0]["message"] == "Failed to fetch"
    assert errors[0]["line"] == 42


async def test_console_errors_tool_returns_buffered_errors() -> None:
    client_errors.record_client_error("first")
    client_errors.record_client_error("second")
    tool = GetConsoleErrorsTool()
    result = await tool.execute()
    assert result["success"] is True
    assert result["count"] == 2
    assert [entry["message"] for entry in result["errors"]] == ["first", "second"]
