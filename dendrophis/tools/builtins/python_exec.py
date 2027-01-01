"""Tool for executing arbitrary Python code in an isolated child process."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dendrophis.tools.base import BaseTool
from dendrophis.tools.seatbelt import (
    is_os_sandbox_available,
    is_os_sandbox_enabled_in_config,
    wrap_argv_with_os_sandbox,
)

OUTPUT_MAX_CHARS = 8_000  # cap for stdout/stderr/exception
LOCAL_VAR_MAX_CHARS = 2_000  # cap per serialized local variable

_NETWORK_CLIENT_MODULES = frozenset(
    {"requests", "httpx", "aiohttp", "urllib3", "pycurl", "http.client", "urllib.request"}
)
_URL_LITERAL_PATTERN = re.compile(r"https?://[^\s'\"<>)]+", re.IGNORECASE)
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "0.0.0.0"})
_EXEC_WEB_REDIRECT_ERROR = (
    "External web downloads via execute_code are blocked. "
    "Use invoke_subagent(agent='researcher', task='...', context={'sources': ['web']}) "
    "or web_search instead—researcher fetches public web pages in an isolated read-only context."
)


def _is_local_url(raw_url: str) -> bool:
    parsed = urlparse(raw_url)
    hostname = (parsed.hostname or "").strip().lower()
    return hostname in _LOCAL_HOSTS


_DOWNLOAD_CLI_BINARIES = frozenset({"curl", "wget", "http", "httpie"})
_SOCKET_OUTBOUND_METHODS = frozenset({"connect", "connect_ex", "create_connection"})


def _matches_network_module(module_name: str) -> bool:
    return module_name in _NETWORK_CLIENT_MODULES or any(
        module_name.startswith(f"{blocked}.") for blocked in _NETWORK_CLIENT_MODULES
    )


def _check_external_download_code(code_string: str) -> str | None:
    """Return a helpful redirect message if Python code attempts non-local web downloads."""
    uses_network_client = False
    uses_socket_import = False
    uses_socket_outbound = False
    uses_subprocess_download = False
    has_dynamic_url_build = False

    try:
        parsed_tree = ast.parse(code_string)
    except SyntaxError:
        return None

    for node in ast.walk(parsed_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _matches_network_module(alias.name):
                    uses_network_client = True
                elif alias.name == "socket":
                    uses_socket_import = True
        elif isinstance(node, ast.ImportFrom):
            base_module = node.module or ""
            if _matches_network_module(base_module):
                uses_network_client = True
            elif base_module == "socket":
                uses_socket_import = True
            elif base_module in ("urllib", "http"):
                for alias in node.names:
                    if _matches_network_module(f"{base_module}.{alias.name}"):
                        uses_network_client = True
        elif isinstance(node, ast.Call):
            func_node = node.func
            # Detect __import__("requests") / importlib.import_module("urllib.request")
            is_dynamic_import = (isinstance(func_node, ast.Name) and func_node.id == "__import__") or (
                isinstance(func_node, ast.Attribute) and func_node.attr == "import_module"
            )
            if is_dynamic_import and node.args:
                first_arg = node.args[0]
                if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                    if _matches_network_module(first_arg.value):
                        uses_network_client = True
                    elif first_arg.value == "socket":
                        uses_socket_import = True
            # Detect socket.create_connection(...) / sock.connect(...) — gated on socket import
            if (isinstance(func_node, ast.Attribute) and func_node.attr in _SOCKET_OUTBOUND_METHODS) or (
                isinstance(func_node, ast.Name) and func_node.id in _SOCKET_OUTBOUND_METHODS
            ):
                uses_socket_outbound = True
            # Detect subprocess.run(["curl", ...]) / os.system("curl ...")
            subprocess_exec_methods = ("run", "Popen", "call", "check_output", "system")
            if isinstance(func_node, ast.Attribute) and func_node.attr in subprocess_exec_methods:
                for call_arg in node.args:
                    if isinstance(call_arg, (ast.List, ast.Tuple)) and call_arg.elts:
                        first_el = call_arg.elts[0]
                        if isinstance(first_el, ast.Constant) and str(first_el.value) in _DOWNLOAD_CLI_BINARIES:
                            uses_subprocess_download = True
                    elif isinstance(call_arg, ast.Constant) and isinstance(call_arg.value, str):
                        first_word = call_arg.value.strip().split(" ", 1)[0]
                        if first_word in _DOWNLOAD_CLI_BINARIES:
                            uses_subprocess_download = True
        elif isinstance(node, (ast.BinOp, ast.JoinedStr)):
            # Detect string concatenation or f-strings building http(s):// URLs dynamically.
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.op, ast.Add)
                and isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, str)
                and "http" in node.left.value.lower()
            ):
                has_dynamic_url_build = True
            elif isinstance(node, ast.JoinedStr):
                for part in node.values:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str) and "http" in part.value.lower():
                        has_dynamic_url_build = True

    effective_socket_outbound = uses_socket_import and uses_socket_outbound
    if not (uses_network_client or effective_socket_outbound or uses_subprocess_download):
        return None

    if has_dynamic_url_build:
        return _EXEC_WEB_REDIRECT_ERROR

    urls_in_code = _URL_LITERAL_PATTERN.findall(code_string)
    if urls_in_code and all(_is_local_url(found_url) for found_url in urls_in_code):
        return None
    local_host_literals = ('"127.0.0.1"', "'127.0.0.1'", '"localhost"', "'localhost'")
    if effective_socket_outbound and not urls_in_code and any(host in code_string for host in local_host_literals):
        return None
    return _EXEC_WEB_REDIRECT_ERROR


_SUBPROCESS_RUNNER = """
import io
import json
import sys
import traceback

result_path = sys.argv[1]
output_max_chars = int(sys.argv[2])
local_var_max_chars = int(sys.argv[3])


def cap_text(text_value, max_chars=output_max_chars):
    if len(text_value) <= max_chars:
        return text_value
    head_len = max_chars * 3 // 4
    tail_len = max_chars - head_len
    return (
        f"{text_value[:head_len]}\\n"
        f"... [middle truncated: {len(text_value) - max_chars} chars elided] ...\\n"
        f"{text_value[-tail_len:]}"
    )


code_string = sys.stdin.read()
stdout_buffer = io.StringIO()
stderr_buffer = io.StringIO()
execution_namespace = {"__builtins__": __builtins__}
initial_keys = set(execution_namespace.keys())

success = False
exception_string = ""

original_stdout = sys.stdout
original_stderr = sys.stderr
try:
    sys.stdout = stdout_buffer
    sys.stderr = stderr_buffer
    exec(code_string, execution_namespace)
    success = True
except (Exception, SystemExit):
    exception_string = traceback.format_exc()
finally:
    sys.stdout = original_stdout
    sys.stderr = original_stderr

serializable_locals = {}
for local_key, local_value in execution_namespace.items():
    if local_key in initial_keys or local_key.startswith("__"):
        continue
    dumped_text = None
    try:
        if isinstance(local_value, str):
            dumped_text = local_value
            stored_value = local_value
        elif isinstance(local_value, (int, float, bool, list, dict, type(None))):
            dumped_text = json.dumps(local_value)
            stored_value = local_value
        else:
            stored_value = str(local_value)
            dumped_text = stored_value
    except (TypeError, OverflowError):
        try:
            stored_value = str(local_value)
            dumped_text = stored_value
        except Exception:
            stored_value = f"<Unrepresentable value: {type(local_value).__name__}>"
            dumped_text = stored_value
    except Exception:
        stored_value = f"<Unrepresentable value: {type(local_value).__name__}>"
        dumped_text = stored_value

    if dumped_text is not None and len(dumped_text) > local_var_max_chars:
        serializable_locals[local_key] = (
            f"<truncated {type(stored_value).__name__}, {len(dumped_text)} chars; "
            f"preview: {dumped_text[:1500]} ...>"
        )
    else:
        serializable_locals[local_key] = stored_value

payload = {
    "success": success,
    "stdout": cap_text(stdout_buffer.getvalue()),
    "stderr": cap_text(stderr_buffer.getvalue()),
    "exception": cap_text(exception_string),
    "local_variables": serializable_locals,
}
if not success and exception_string:
    summary_lines = [line for line in exception_string.strip().splitlines() if line.strip()]
    payload["error"] = summary_lines[-1] if summary_lines else "Code execution failed"

with open(result_path, "w", encoding="utf-8") as result_file:
    json.dump(payload, result_file)
""".strip()


def _cap_text(text: str, max_chars: int = OUTPUT_MAX_CHARS) -> str:
    """Head/tail-cap long output so trailing tracebacks and key lines survive."""
    if len(text) <= max_chars:
        return text
    head = max_chars * 3 // 4
    tail = max_chars - head
    return f"{text[:head]}\n... [middle truncated: {len(text) - max_chars} chars elided] ...\n{text[-tail:]}"


class PythonExecTool(BaseTool):
    """Tool that executes arbitrary Python code and returns output and local variables."""

    blanket_invalidates_files = True
    _declared_name = "execute_code"

    @property
    def name(self) -> str:
        """The unique name of the tool."""
        return "execute_code"

    @property
    def description(self) -> str:
        """A detailed description of what the tool does."""
        return (
            "Execute arbitrary Python code and return the standard output, standard error, and local variables defined."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        """JSON Schema defining the tool's parameters."""
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "The Python code to execute.",
                },
                "description": {
                    "type": "string",
                    "description": "REQUIRED. Description of what the code execution does",
                },
            },
            "required": ["code", "description"],
        }

    async def execute(self, **kwargs: Any) -> dict[str, Any]:
        """Execute the Python code in a cancellable isolated child subprocess."""
        code_string = kwargs.get("code")
        description_string = kwargs.get("description")
        if not code_string:
            raise ValueError("code parameter is required")
        if not description_string:
            raise ValueError("description parameter is required")

        download_redirect = _check_external_download_code(code_string)
        if download_redirect is not None:
            return {
                "success": False,
                "stdout": "",
                "stderr": "",
                "exception": download_redirect,
                "local_variables": {},
                "error": download_redirect,
            }

        file_descriptor, temp_result_path = tempfile.mkstemp(prefix="dendrophis_pyexec_", suffix=".json")
        os.close(file_descriptor)
        result_file_path = Path(temp_result_path)
        process: asyncio.subprocess.Process | None = None
        try:
            exec_argv = [
                sys.executable,
                "-c",
                _SUBPROCESS_RUNNER,
                str(result_file_path),
                str(OUTPUT_MAX_CHARS),
                str(LOCAL_VAR_MAX_CHARS),
            ]
            if is_os_sandbox_enabled_in_config() and is_os_sandbox_available():
                exec_argv = wrap_argv_with_os_sandbox(exec_argv)
            process = await asyncio.create_subprocess_exec(
                *exec_argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            raw_stdout, raw_stderr = await process.communicate(code_string.encode("utf-8"))
        except asyncio.CancelledError:
            if process is not None and process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                with contextlib.suppress(Exception):
                    await process.wait()
            raise
        finally:
            try:
                payload_text = result_file_path.read_text(encoding="utf-8") if result_file_path.exists() else ""
            except OSError:
                payload_text = ""
            with contextlib.suppress(OSError):
                result_file_path.unlink()

        if payload_text:
            try:
                parsed_result = json.loads(payload_text)
                if isinstance(parsed_result, dict):
                    return parsed_result
            except json.JSONDecodeError:
                pass

        decoded_stdout = _cap_text(raw_stdout.decode("utf-8", errors="replace"))
        decoded_stderr = _cap_text(raw_stderr.decode("utf-8", errors="replace"))
        return_code = process.returncode if process is not None else -1
        error_summary = f"Python subprocess exited unexpectedly with code {return_code}"
        return {
            "success": False,
            "stdout": decoded_stdout,
            "stderr": decoded_stderr,
            "exception": decoded_stderr or error_summary,
            "local_variables": {},
            "error": error_summary,
        }


execute_code = PythonExecTool()
