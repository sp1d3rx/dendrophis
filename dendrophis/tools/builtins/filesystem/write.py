"""Write tool implementation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from dendrophis.tools.base import BaseTool
from dendrophis.tools.builtins.filesystem.utils import (
    backup_existing_file,
    is_blocked_path,
    remove_backup_file,
    restore_backup_file,
    run_auto_lint,
)


class WriteTool(BaseTool):
    """Write content to a new or existing file."""

    order = 80
    mutates_files = True
    silent_in_interactive = True

    _declared_name = "write"

    @property
    def name(self) -> str:
        return "write"

    @property
    def description(self) -> str:
        return (
            "Write content to a file, creating it if it doesn't exist, or overwriting it if it does. "
            "Provide the FULL file content."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": ("REQUIRED. Relative path to the file to write (relative to CWD/project root)"),
                },
                "content": {
                    "type": "string",
                    "description": (
                        "REQUIRED. The content to write. DO NOT escape double quotes or use escaped characters;"
                        " provide the RAW text exactly as it should appear in the file."
                    ),
                },
            },
            "required": ["file_path", "content"],
        }

    async def execute(self, file_path: str, content: str) -> dict[str, Any]:
        backup_path: Path | None = None
        path = Path(file_path)
        try:
            error_message = is_blocked_path(file_path)
            if error_message:
                return {"error": error_message}

            path.parent.mkdir(parents=True, exist_ok=True)
            backup_path = await asyncio.to_thread(backup_existing_file, path)
            try:
                await asyncio.to_thread(path.write_text, content, encoding="utf-8")
            except Exception:
                await asyncio.to_thread(restore_backup_file, backup_path, path)
                raise

            lint_errors = await asyncio.to_thread(run_auto_lint, file_path)

            result: dict[str, Any] = {
                "success": True,
                "file": str(path),
                "written_bytes": len(content.encode("utf-8")),
            }
            if lint_errors:
                result["lint_errors"] = lint_errors
                result["hint"] = "Code formatted/auto-fixed. Please fix remaining lint/syntax errors."
            return result
        except Exception as error:
            return {"error": str(error)}
        finally:
            await asyncio.to_thread(remove_backup_file, backup_path)
