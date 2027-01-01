"""Bash tool implementation."""

from __future__ import annotations

import asyncio
import collections
import re
import subprocess
from typing import Any
from urllib.parse import urlparse

from dendrophis.tools.base import BaseTool
from dendrophis.tools.bash_sandbox import BashSandbox, NetworkEffect
from dendrophis.tools.seatbelt import (
    is_os_sandbox_available,
    is_os_sandbox_enabled_in_config,
    wrap_argv_with_os_sandbox,
)

# Matches /dev/null so it can be ignored by the /dev/* block check.
_NULL_REDIRECT = re.compile(r"/dev/null\b")
# Matches actual root /dev or /dev/... references, not relative paths like tests/dev/foo.py.
_DEV_PATH_PATTERN = re.compile(r"(?:^|[\s><=|;&('\"])/dev(?:/|$|\s|['\"])")
_DOWNLOAD_CLI_TOOLS = frozenset({"curl", "wget", "http", "httpie"})
_URL_LITERAL_PATTERN = re.compile(r"https?://[^\s'\"<>)]+", re.IGNORECASE)
_INLINE_HTTP_FETCH_PATTERN = re.compile(
    r"\b(?:urllib\.request|requests\.(?:get|post|request)|httpx\.(?:get|post|Client|AsyncClient)|"
    r"aiohttp|http\.client|fetch\s*\()\b",
    re.IGNORECASE,
)
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_WEB_REDIRECT_GUIDANCE = (
    "Use invoke_subagent(agent='researcher', task='...', context={'sources': ['web']}) "
    "or web_search instead—researcher fetches public web pages in an isolated read-only context."
)


def _is_local_url(raw_url: str) -> bool:
    """Return True if raw_url explicitly targets a loopback/local host."""
    parsed = urlparse(raw_url)
    hostname = (parsed.hostname or "").strip().lower()
    return hostname in _LOCAL_HOSTS


def _check_external_download_command(command: str, effects: list[Any]) -> str | None:
    """Return a helpful redirect message if the bash command attempts an external web download."""
    for effect in effects:
        if isinstance(effect, NetworkEffect) and effect.tool in _DOWNLOAD_CLI_TOOLS:
            candidate_url = (effect.url or "").strip()
            if candidate_url and _is_local_url(candidate_url):
                continue
            urls_in_cmd = _URL_LITERAL_PATTERN.findall(command)
            if urls_in_cmd and all(_is_local_url(found_url) for found_url in urls_in_cmd):
                continue
            return f"External web downloads via '{effect.tool}' are blocked in bash. {_WEB_REDIRECT_GUIDANCE}"

    if _INLINE_HTTP_FETCH_PATTERN.search(command):
        urls_in_cmd = _URL_LITERAL_PATTERN.findall(command)
        if not urls_in_cmd or any(not _is_local_url(found_url) for found_url in urls_in_cmd):
            return f"External web downloads via inline scripts are blocked in bash. {_WEB_REDIRECT_GUIDANCE}"
    return None


class BashTool(BaseTool):
    """Execute a bash command."""

    order = 100
    blanket_invalidates_files = True

    def __init__(self) -> None:
        self._precomputed_simulations: collections.OrderedDict[str, Any] = collections.OrderedDict()

    def set_precomputed_simulation(self, command: str, simulation: Any) -> None:
        """Store a deterministic BashSandbox simulation from the permission layer."""
        if command in self._precomputed_simulations:
            self._precomputed_simulations.move_to_end(command)
        elif len(self._precomputed_simulations) >= 64:
            self._precomputed_simulations.popitem(last=False)
        self._precomputed_simulations[command] = simulation

    _declared_name = "bash"

    @property
    def name(self) -> str:
        return "bash"

    @property
    def description(self) -> str:
        return (
            "Execute a non-interactive bash command. DO NOT run commands that "
            "require user input (like 'vim' or 'top') as they will hang. "
            "Use with caution."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "REQUIRED. The bash command to execute",
                },
                "description": {
                    "type": "string",
                    "description": "REQUIRED. Description of what the command does",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in milliseconds (default 120000)",
                },
                "full_output": {
                    "type": "boolean",
                    "description": (
                        "Optional. True to retrieve full stdout/stderr without truncation (defaults to false)."
                    ),
                },
            },
            "required": ["command", "description"],
        }

    def execution_timeout(self, arguments: dict[str, Any]) -> float | None:
        raw_timeout = arguments.get("timeout") if isinstance(arguments, dict) else None
        timeout_ms = raw_timeout if isinstance(raw_timeout, (int, float)) and raw_timeout > 0 else 120000
        return max(1.0, float(timeout_ms) / 1000.0)

    async def execute(
        self,
        command: str,
        description: str,
        timeout: int = 120000,
        full_output: bool = False,
    ) -> dict[str, Any]:
        try:
            simulation = self._precomputed_simulations.get(command)
            if simulation is None:
                simulation = BashSandbox().simulate(command)
            if simulation.dangerous:
                return {"error": f"Dangerous command blocked: {simulation.reason}"}

            download_redirect = _check_external_download_command(command, simulation.effects)
            if download_redirect is not None:
                return {"error": download_redirect}

            stripped = _NULL_REDIRECT.sub("", command)
            if _DEV_PATH_PATTERN.search(stripped):
                return {
                    "error": (
                        f"Access to /dev blocked in command: {command}. "
                        "Only /dev/null is allowed; redirect stderr with `>/dev/null` "
                        "or write to a temp file instead."
                    )
                }

            effective_timeout = timeout if isinstance(timeout, (int, float)) and timeout > 0 else 120000
            timeout_seconds = effective_timeout / 1000
            use_os_sandbox = is_os_sandbox_enabled_in_config() and is_os_sandbox_available()
            if use_os_sandbox:
                argv = wrap_argv_with_os_sandbox(["/bin/sh", "-c", command])
                result = await asyncio.to_thread(
                    subprocess.run,
                    argv,
                    shell=False,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout_seconds,
                )
            else:
                result = await asyncio.to_thread(
                    subprocess.run,
                    command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=timeout_seconds,
                )

            stdout = result.stdout if result.stdout else ""
            stderr = result.stderr if result.stderr else ""

            if not full_output:
                if len(stdout) > 2000:
                    stdout = stdout[:2000] + "\n... [Output truncated. Set 'full_output': true to get complete output]"
                if len(stderr) > 2000:
                    stderr = stderr[:2000] + "\n... [Output truncated. Set 'full_output': true to get complete output]"

            return {
                "success": result.returncode == 0,
                "returncode": result.returncode,
                "stdout": stdout,
                "stderr": stderr,
                "categories": [effect.category.value for effect in simulation.effects if hasattr(effect, "category")],
            }
        except subprocess.TimeoutExpired:
            return {"error": f"Command timed out after {effective_timeout}ms"}
        except Exception as exception_error:
            return {"error": str(exception_error)}
