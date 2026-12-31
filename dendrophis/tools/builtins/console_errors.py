"""Built-in tool for reading browser console errors reported by the web UI."""

from __future__ import annotations

from typing import Any

from dendrophis import client_errors
from dendrophis.tools.base import BaseTool


class GetConsoleErrorsTool(BaseTool):
    """Return recent browser console errors captured by the web UI."""

    @property
    def name(self) -> str:
        return "get_console_errors"

    @property
    def description(self) -> str:
        return (
            "Return recent browser console errors captured by the web UI "
            "(window errors and unhandled promise rejections). Use this to "
            "diagnose frontend failures such as failed fetches, script errors, "
            "or connection problems reported by the browser."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of recent errors to return (default: 50).",
                    "minimum": 1,
                    "maximum": 100,
                },
            },
        }

    async def execute(self, limit: int = 50) -> dict[str, Any]:
        errors = client_errors.recent_client_errors(limit=limit)
        return {"success": True, "errors": errors, "count": len(errors)}
