"""Ripgrep tool implementation."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

from dendrophis.tools.base import BaseTool
from dendrophis.tools.builtins.filesystem.utils import is_blocked_path


class RipgrepTool(BaseTool):
    """Search file contents using ripgrep."""

    order = 20
    reads_files = True

    @property
    def name(self) -> str:
        return "ripgrep"

    @property
    def description(self) -> str:
        return (
            "Search file contents using ripgrep (rg). "
            "PREFERRED over 'bash' for searching code as it is faster and handles common ignore patterns. "
            "Returns matching file paths with line numbers."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "REQUIRED. Regex pattern to search for (e.g., 'class .*:' or 'TODO')",
                },
                "path": {
                    "type": "string",
                    "description": "Directory to search in. Default: current working directory (.)",
                },
                "include": {
                    "type": "string",
                    "description": (
                        "File glob pattern to filter by (e.g., '*.py', '*.{ts,tsx}'). "
                        "Highly recommended for large projects."
                    ),
                },
            },
            "required": ["pattern"],
        }

    async def execute(self, pattern: str, path: str | None = None, include: str | None = None) -> dict[str, Any]:
        try:
            if path is not None:
                error_message = is_blocked_path(path)
                if error_message:
                    return {"error": error_message}

            search_path = Path(path) if path else Path.cwd()
            if not search_path.exists():
                return {"error": f"Path does not exist: {path}"}

            cmd = ["rg", "--json", "--line-number", "--max-count", "5"]
            if include:
                cmd.extend(["-g", include])
            cmd.extend(["-e", pattern, "--", str(search_path)])

            return await asyncio.to_thread(self._run_and_parse, cmd, pattern)
        except subprocess.TimeoutExpired:
            return {"error": "ripgrep timed out after 30 seconds"}
        except FileNotFoundError:
            return {"error": "ripgrep (rg) not found. Install: https://github.com/BurntSushi/ripgrep#installation"}
        except Exception as exception_error:
            return {"error": str(exception_error)}

    @staticmethod
    def _run_and_parse(cmd: list[str], pattern: str) -> dict[str, Any]:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30.0)
        if result.returncode not in (0, 1):
            return {
                "error": f"ripgrep failed (exit code {result.returncode})",
                "stderr": result.stderr[:500],
            }

        current_working_directory = Path.cwd().resolve()
        resolved_path_cache: dict[str, str] = {}
        matches_by_file: dict[str, list[dict[str, Any]]] = {}
        matched_raw_files: set[str] = set()
        max_detailed_files = 20

        for line in result.stdout.splitlines():
            if not line or ('"type":"match"' not in line and '"type": "match"' not in line):
                continue
            try:
                event_payload = json.loads(line)
                if event_payload.get("type") != "match":
                    continue
                match_payload = event_payload["data"]
                raw_file_path = match_payload["path"]["text"]
                matched_raw_files.add(raw_file_path)

                normalized_path = resolved_path_cache.get(raw_file_path)
                if normalized_path is None:
                    if len(matches_by_file) >= max_detailed_files:
                        continue
                    normalized_path = raw_file_path
                    try:
                        file_path_absolute = Path(raw_file_path).resolve()
                        if file_path_absolute.is_relative_to(current_working_directory):
                            normalized_path = str(file_path_absolute.relative_to(current_working_directory))
                    except OSError:
                        pass
                    resolved_path_cache[raw_file_path] = normalized_path

                file_matches = matches_by_file.get(normalized_path)
                if file_matches is None:
                    if len(matches_by_file) >= max_detailed_files:
                        continue
                    file_matches = []
                    matches_by_file[normalized_path] = file_matches
                lines_data = match_payload.get("lines", {})
                file_matches.append(
                    {
                        "line": match_payload["line_number"],
                        "content": lines_data.get("text", "")[:200],
                    }
                )
            except (json.JSONDecodeError, KeyError):
                continue

        matches = [{"file": file_path, "matches": file_matches} for file_path, file_matches in matches_by_file.items()]
        return {
            "pattern": pattern,
            "matches": matches,
            "total_files_matched": len(matched_raw_files),
        }
