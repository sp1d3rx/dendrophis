"""Tool for executing arbitrary Python code."""

from __future__ import annotations

import io
import json
import sys
import traceback
from typing import Any

from dendrophis.tools.base import BaseTool

OUTPUT_MAX_CHARS = 8_000  # cap for stdout/stderr/exception
LOCAL_VAR_MAX_CHARS = 2_000  # cap per serialized local variable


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
        """Execute the Python code."""
        code_string = kwargs.get("code")
        description_string = kwargs.get("description")
        if not code_string:
            raise ValueError("code parameter is required")
        if not description_string:
            raise ValueError("description parameter is required")

        stdout_buffer = io.StringIO()
        stderr_buffer = io.StringIO()
        original_stdout = sys.stdout
        original_stderr = sys.stderr

        execution_namespace: dict[str, Any] = {"__builtins__": __builtins__}
        initial_keys = set(execution_namespace.keys())

        success = False
        exception_string = ""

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
            try:
                if isinstance(local_value, (int, float, str, bool, list, dict, type(None))):
                    json.dumps(local_value)
                    serializable_locals[local_key] = local_value
                else:
                    serializable_locals[local_key] = str(local_value)
            except (TypeError, OverflowError):
                try:
                    serializable_locals[local_key] = str(local_value)
                except Exception:
                    serializable_locals[local_key] = f"<Unrepresentable value: {type(local_value).__name__}>"
            except Exception:
                serializable_locals[local_key] = f"<Unrepresentable value: {type(local_value).__name__}>"

        # Cap each local's serialized size: a local holding a whole file (or a
        # large buffer) must not blow up the conversation context.
        for local_key, local_value in serializable_locals.items():
            dumped = local_value if isinstance(local_value, str) else json.dumps(local_value)
            if len(dumped) > LOCAL_VAR_MAX_CHARS:
                serializable_locals[local_key] = (
                    f"<truncated {type(local_value).__name__}, {len(dumped)} chars; preview: {dumped[:1500]} ...>"
                )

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
