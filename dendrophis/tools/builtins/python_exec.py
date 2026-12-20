"""Tool for executing arbitrary Python code."""

from __future__ import annotations

import asyncio
import io
import json
import sys
import threading
import traceback
from typing import Any

from dendrophis.tools.base import BaseTool

OUTPUT_MAX_CHARS = 8_000  # cap for stdout/stderr/exception
LOCAL_VAR_MAX_CHARS = 2_000  # cap per serialized local variable
_EXEC_LOCK = threading.Lock()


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
        """Execute the Python code off the asyncio event loop."""
        code_string = kwargs.get("code")
        description_string = kwargs.get("description")
        if not code_string:
            raise ValueError("code parameter is required")
        if not description_string:
            raise ValueError("description parameter is required")

        return await asyncio.to_thread(self._execute_sync, code_string)

    @staticmethod
    def _execute_sync(code_string: str) -> dict[str, Any]:
        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        execution_namespace: dict[str, Any] = {"__builtins__": __builtins__}
        initial_keys = set(execution_namespace.keys())

        success = False
        exception_string = ""

        # Serialize stdout/stderr redirection across concurrent thread-pool executions.
        with _EXEC_LOCK:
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

        serializable_locals: dict[str, Any] = {}
        for local_key, local_value in execution_namespace.items():
            if local_key in initial_keys or local_key.startswith("__"):
                continue
            dumped_text: str | None = None
            stored_value: Any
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

            # Cap each local's serialized size using the single serialization above.
            if dumped_text is not None and len(dumped_text) > LOCAL_VAR_MAX_CHARS:
                serializable_locals[local_key] = (
                    f"<truncated {type(stored_value).__name__}, {len(dumped_text)} chars; "
                    f"preview: {dumped_text[:1500]} ...>"
                )
            else:
                serializable_locals[local_key] = stored_value

        result: dict[str, Any] = {
            "success": success,
            "stdout": _cap_text(stdout_buffer.getvalue()),
            "stderr": _cap_text(stderr_buffer.getvalue()),
            "exception": _cap_text(exception_string),
            "local_variables": serializable_locals,
        }
        if not success and exception_string:
            summary_lines = [line for line in exception_string.strip().splitlines() if line.strip()]
            result["error"] = summary_lines[-1] if summary_lines else "Code execution failed"
        return result


execute_code = PythonExecTool()
