"""Tool for executing arbitrary Python code in an isolated child process."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

from dendrophis.tools.base import BaseTool

OUTPUT_MAX_CHARS = 8_000  # cap for stdout/stderr/exception
LOCAL_VAR_MAX_CHARS = 2_000  # cap per serialized local variable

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

        file_descriptor, temp_result_path = tempfile.mkstemp(prefix="dendrophis_pyexec_", suffix=".json")
        os.close(file_descriptor)
        result_file_path = Path(temp_result_path)
        process: asyncio.subprocess.Process | None = None
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                _SUBPROCESS_RUNNER,
                str(result_file_path),
                str(OUTPUT_MAX_CHARS),
                str(LOCAL_VAR_MAX_CHARS),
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
