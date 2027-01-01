"""Test-runner subagent handler — execute tests, analyze failures, and diagnose root causes."""

from __future__ import annotations

import contextlib
import json
import logging
import re
import shlex
import shutil
from pathlib import Path
from typing import Any

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig
from dendrophis.events import TextDeltaEvent
from dendrophis.llm.client import LLMClient
from dendrophis.subagents.messages import SubagentRequest, SubagentResponse
from dendrophis.tools.builtins.filesystem.bash import BashTool
from dendrophis.tools.builtins.filesystem.read import ReadTool

logger = logging.getLogger(__name__)


class TestRunnerHandler:
    """Handler for test-runner subagent."""

    __test__ = False

    def __init__(
        self,
        bash_tool: BashTool | None = None,
        read_tool: ReadTool | None = None,
        llm_client: LLMClient | None = None,
        config: DendrophisConfig | None = None,
    ) -> None:
        self.bash_tool = bash_tool or BashTool()
        self.read_tool = read_tool or ReadTool()
        self._llm_client = llm_client
        self._owned_llm_clients: set[LLMClient] = set()
        self._config = config
        self._logger = logger

    async def __call__(self, request: SubagentRequest) -> SubagentResponse:
        return await self.execute(request)

    @property
    def llm(self) -> LLMClient | None:
        """Lazily obtain or create LLM client (cached; closed by aclose)."""
        if self._llm_client is not None:
            return self._llm_client

        if self._config is not None:
            self._llm_client = LLMClient(self._config.llm)
            self._owned_llm_clients.add(self._llm_client)
            return self._llm_client

        try:
            config_loader = ConfigLoader.load()
            self._llm_client = LLMClient(config_loader.config.llm)
            self._owned_llm_clients.add(self._llm_client)
            return self._llm_client
        except Exception as exc:
            self._logger.debug("Could not create LLM client from default config: %s", exc)
            return None

    async def aclose(self) -> None:
        """Close LLM clients this handler created itself."""
        clients_to_close = list(self._owned_llm_clients)
        self._owned_llm_clients.clear()
        if self._llm_client in clients_to_close:
            self._llm_client = None
        for client in clients_to_close:
            with contextlib.suppress(Exception):
                await client.aclose()

    @staticmethod
    def _resolve_target(payload: dict[str, Any], context: dict[str, Any]) -> str:
        """Resolve a safe test target path without passing natural-language sentences to pytest."""
        explicit_target = payload.get("target")
        if isinstance(explicit_target, str) and explicit_target.strip():
            return explicit_target.strip()

        context_files = context.get("files") or payload.get("files") or []
        if isinstance(context_files, list):
            for candidate_file in context_files:
                if isinstance(candidate_file, str) and Path(candidate_file).exists():
                    return candidate_file

        raw_task = payload.get("task", "")
        if isinstance(raw_task, str):
            stripped_task = raw_task.strip()
            if stripped_task and " " not in stripped_task and Path(stripped_task).exists():
                return stripped_task

        return "."

    def _resolve_command(self, explicit_command: Any, target: str) -> tuple[str | None, bool]:
        """Resolve the test command and whether target should be appended.

        Returns ``(command, append_target)``. Returns ``(None, False)`` when no
        command was provided and the target has no detectable Python/JS tests.
        """
        if isinstance(explicit_command, str) and explicit_command.strip():
            cleaned_cmd = explicit_command.strip()
            # Multi-word custom commands already carry their own args; only append
            # target for single-token runners (pytest, unittest, etc.).
            append_target = cleaned_cmd in ("pytest", "unittest") or " " not in cleaned_cmd
            return cleaned_cmd, append_target

        target_path = Path(target) if target and target != "." else Path(".")
        if target_path.is_file():
            suffix = target_path.suffix.lower()
            if suffix in (".js", ".mjs", ".cjs") and shutil.which("node"):
                return "node --check", True
            if suffix == ".html":
                target_path = target_path.parent
            elif suffix == ".py":
                return "pytest", True

        if target_path.is_dir():
            has_py_tests = any(target_path.rglob("test_*.py")) or any(target_path.rglob("*_test.py"))
            if has_py_tests:
                return "pytest", True
            smoke_script = target_path / "smoke_test.py"
            if smoke_script.is_file():
                runner = ".venv/bin/python" if Path(".venv/bin/python").exists() else "python3"
                return f"{runner} {shlex.quote(str(smoke_script))}", False
            package_json = target_path / "package.json"
            if package_json.is_file() and shutil.which("npm"):
                return f"npm --prefix {shlex.quote(str(target_path))} test", False
            js_files = sorted(
                path_item
                for pattern in ("*.js", "*.mjs", "*.cjs")
                for path_item in target_path.rglob(pattern)
                if "node_modules" not in path_item.parts
            )
            if js_files and shutil.which("node"):
                quoted_files = " ".join(shlex.quote(str(js_file)) for js_file in js_files)
                return f'for js_file in {quoted_files}; do node --check "$js_file" || exit 1; done', False
            return None, False

        return "pytest", True

    async def execute(self, request: SubagentRequest) -> SubagentResponse:
        """Execute test task."""
        context = request.context or {}
        explicit_command = request.payload.get("command") or context.get("command")
        target = self._resolve_target(request.payload, context)
        raw_options = request.payload.get("options")
        options = raw_options if isinstance(raw_options, dict) else {}
        command, append_target = self._resolve_command(explicit_command, target)
        if command is None:
            return SubagentResponse(
                agent="test-runner",
                task_id=request.task_id,
                status="needs_clarification",
                result={
                    "reason": f"No Python tests, package.json, or JS files detected under '{target}'.",
                },
                clarification=[
                    f"What verification command should test-runner execute for '{target}' "
                    "(pass via context={'command': '...'})?"
                ],
            )

        try:
            test_cmd = self._build_command(command, target if append_target else "", options)

            result = await self.bash_tool.execute(
                command=test_cmd,
                description=f"Run {command} tests on {target}",
                timeout=options.get("timeout", 300000),
                full_output=True,
            )

            if "error" in result and "returncode" not in result:
                return SubagentResponse(
                    agent="test-runner",
                    task_id=request.task_id,
                    status="failure",
                    result={
                        "error": result["error"],
                        "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "error": 0},
                    },
                )

            output = result.get("stdout", "") + "\n" + result.get("stderr", "")
            returncode = result.get("returncode", 1)

            if "pytest" in command:
                parsed = self._parse_pytest_output(output, returncode)
            elif "unittest" in command:
                parsed = self._parse_unittest_output(output, returncode)
            else:
                parsed = self._parse_generic_output(output, returncode)

            if context.get("changed_files"):
                parsed["failures"] = self._categorize_failures(
                    parsed.get("failures", []),
                    context["changed_files"],
                )

            if options.get("coverage"):
                coverage = await self._run_coverage(command, target)
                parsed["coverage"] = coverage

            parsed["recommendations"] = self._generate_recommendations(parsed)

            status = "success" if parsed.get("summary", {}).get("failed", 0) == 0 and returncode == 0 else "failure"

            if status == "failure":
                summary_counts = parsed.get("summary", {})
                failed_count = int(summary_counts.get("failed", 0) or 0)
                error_count = int(summary_counts.get("error", 0) or 0)
                if failed_count or error_count:
                    parsed["error"] = f"{failed_count} test(s) failed, {error_count} error(s)"
                else:
                    parsed["error"] = f"Test command exited with return code {returncode}"
                if parsed.get("failures"):
                    diagnosis = await self._diagnose_failures(parsed, context)
                    if diagnosis:
                        parsed["diagnosis"] = diagnosis

            return SubagentResponse(
                agent="test-runner",
                task_id=request.task_id,
                status=status,
                result=parsed,
            )

        except Exception as test_execution_error:
            self._logger.error("TestRunner execution failed: %s", test_execution_error, exc_info=True)
            return SubagentResponse(
                agent="test-runner",
                task_id=request.task_id,
                status="failure",
                result={
                    "error": str(test_execution_error),
                    "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0},
                },
            )

    async def _diagnose_failures(
        self,
        parsed_results: dict[str, Any],
        context_data: dict[str, Any],
    ) -> str | None:
        """Use LLM to diagnose failure root causes and suggest fixes."""
        client = self.llm
        if client is None:
            return None

        failure_summaries = [
            (
                f"- Test: {failure_item.get('test')}\n"
                f"  Location: {failure_item.get('location')}\n"
                f"  Error: {failure_item.get('error')}"
            )
            for failure_item in parsed_results.get("failures", [])[:5]
        ]

        user_prompt = (
            "Analyze the following test failures and provide a concise diagnosis with root causes "
            "and concrete fix recommendations:\n\n" + "\n\n".join(failure_summaries)
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are Dendrophis TestRunner diagnostic assistant. "
                    "For each failing test, provide 1-2 concise bullets covering: (1) likely root cause grounded "
                    "strictly in the provided output (distinguishing code bugs from environment/config issues), "
                    "(2) affected test and location, and (3) a concrete minimal fix suggestion. "
                    "Keep the full diagnosis brief; never invent stack frames, files, "
                    "or errors not present in the input."
                ),
            },
            {"role": "user", "content": user_prompt},
        ]

        try:
            response_text = ""
            async for event in client.stream_chat(messages):
                if isinstance(event, TextDeltaEvent):
                    response_text += event.delta
            return response_text.strip() if response_text.strip() else None
        except Exception as diagnosis_error:
            self._logger.debug("Diagnosis generation failed: %s", diagnosis_error)
            return None

    def _build_command(self, command: str, target: str, options: dict[str, Any]) -> str:
        """Build test command with options and virtual environment awareness."""
        parts: list[str] = []

        if command == "pytest":
            if shutil.which("uv"):
                parts.extend(["uv", "run", "pytest"])
            else:
                parts.append("pytest")
            parts.append("--tb=short")
            if options.get("verbose"):
                parts.append("-v")
            if options.get("parallel"):
                parts.extend(["-n", "auto"])
            if options.get("coverage"):
                parts.append("--cov")
        elif command == "unittest":
            parts.extend(["python", "-m", "unittest"])
            if options.get("verbose"):
                parts.append("-v")
        else:
            parts.append(command)
            if options.get("verbose") and " " not in command:
                parts.append("-v")

        if target and target != ".":
            parts.append(shlex.quote(target))

        return " ".join(part for part in parts if part)

    def _parse_pytest_output(self, output: str, returncode: int) -> dict[str, Any]:
        """Parse pytest output."""
        summary = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "error": 0}
        failures = []

        passed_match = re.search(r"(\d+) passed", output)
        failed_match = re.search(r"(\d+) failed", output)
        skipped_match = re.search(r"(\d+) skipped", output)
        error_match = re.search(r"(\d+) error", output)

        summary["passed"] = int(passed_match.group(1)) if passed_match else 0
        summary["failed"] = int(failed_match.group(1)) if failed_match else 0
        summary["skipped"] = int(skipped_match.group(1)) if skipped_match else 0
        summary["error"] = int(error_match.group(1)) if error_match else 0
        summary["total"] = sum(summary.values()) - summary["total"]

        failure_pattern = r"FAILED\s+(\S+)\s*-\s*(.+?)(?=\n\n|\nFAILED|\Z)"
        for match in re.finditer(failure_pattern, output, re.DOTALL):
            test_name = match.group(1)
            error_text = match.group(2).strip()
            location = self._extract_location(error_text)

            failures.append(
                {
                    "test": test_name,
                    "error": error_text[:500],
                    "location": location,
                    "category": "unknown",
                }
            )

        error_pattern = r"ERROR\s+(\S+)\s*-\s*(.+?)(?=\n\n|\nERROR|\Z)"
        failures.extend(
            [
                {
                    "test": match.group(1),
                    "error": match.group(2).strip()[:500],
                    "location": self._extract_location(match.group(2)),
                    "category": "env",
                }
                for match in re.finditer(error_pattern, output, re.DOTALL)
            ]
        )

        return {
            "summary": summary,
            "failures": failures,
            "raw_output": output[-5000:] if len(output) > 5000 else output,
            "artifacts": [],
        }

    def _parse_unittest_output(self, output: str, returncode: int) -> dict[str, Any]:
        """Parse unittest output."""
        summary = {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "error": 0}
        failures = []

        ran_match = re.search(r"Ran (\d+) tests? in", output)
        if ran_match:
            summary["total"] = int(ran_match.group(1))

        if "OK" in output:
            summary["passed"] = summary["total"]
        elif "FAIL" in output or returncode != 0:
            fail_match = re.search(r"failures=(\d+)", output)
            error_match = re.search(r"errors=(\d+)", output)
            summary["failed"] = int(fail_match.group(1)) if fail_match else 0
            summary["error"] = int(error_match.group(1)) if error_match else 0
            summary["passed"] = summary["total"] - summary["failed"] - summary["error"]

        fail_pattern = r"(FAIL|ERROR):\s+(\w+)\s*\((\w+)\).*?\n(-+\n)(.+?)(?=\n\n\n|=+)"
        for match in re.finditer(fail_pattern, output, re.DOTALL):
            test_method = match.group(2)
            test_class = match.group(3)
            error_text = match.group(5).strip()

            failures.append(
                {
                    "test": f"{test_class}.{test_method}",
                    "error": error_text[:500],
                    "location": self._extract_location(error_text),
                    "category": "unknown",
                }
            )

        return {
            "summary": summary,
            "failures": failures,
            "raw_output": output[-5000:] if len(output) > 5000 else output,
            "artifacts": [],
        }

    def _parse_generic_output(self, output: str, returncode: int) -> dict[str, Any]:
        """Parse generic test output."""
        return {
            "summary": {
                "total": 0,
                "passed": 0 if returncode != 0 else 1,
                "failed": 1 if returncode != 0 else 0,
                "skipped": 0,
                "error": 0,
            },
            "failures": [],
            "raw_output": output[-5000:] if len(output) > 5000 else output,
            "artifacts": [],
        }

    def _extract_location(self, error_text: str) -> str:
        """Extract file:line from error text."""
        match = re.search(r'File "([^"]+)", line (\d+)', error_text)
        if match:
            return f"{match.group(1)}:{match.group(2)}"
        return ""

    def _categorize_failures(self, failures: list[dict[str, Any]], changed_files: list[str]) -> list[dict[str, Any]]:
        """Categorize failures based on changed files and error patterns."""
        changed_set = set(changed_files)

        for failure in failures:
            error = failure.get("error", "").lower()
            location = failure.get("location", "")
            in_changed = any(changed_file in location for changed_file in changed_set)

            if any(indicator in error for indicator in ("connection", "timeout", "permission", "not found", "module")):
                failure["category"] = "env"
            elif any(indicator in error for indicator in ("race", "deadlock", "timeout", "temporary")):
                failure["category"] = "flaky"
            elif in_changed:
                failure["category"] = "new"
            else:
                failure["category"] = "regression"

        return failures

    async def _run_coverage(self, command: str, target: str) -> dict[str, Any]:
        """Run coverage analysis."""
        try:
            result = await self.bash_tool.execute(
                command="coverage report --format=json",
                description="Get coverage report",
                full_output=True,
            )

            try:
                cov_data = json.loads(result.get("stdout", "{}"))
                return {
                    "overall": cov_data.get("totals", {}).get("percent_covered", 0.0),
                    "by_file": {
                        file_path: file_coverage.get("percent_covered", 0.0)
                        for file_path, file_coverage in cov_data.get("files", {}).items()
                    },
                }
            except json.JSONDecodeError:
                return self._parse_coverage_text(result.get("stdout", ""))

        except Exception as coverage_error:
            self._logger.error("Coverage analysis failed: %s", coverage_error, exc_info=True)
            return {"overall": 0.0, "by_file": {}, "error": str(coverage_error)}

    def _parse_coverage_text(self, output: str) -> dict[str, Any]:
        """Parse text coverage output."""
        overall = 0.0
        by_file = {}

        total_match = re.search(r"TOTAL\s+\d+\s+\d+\s+(\d+)%", output)
        if total_match:
            overall = float(total_match.group(1))

        for line in output.split("\n"):
            parts = line.split()
            if len(parts) >= 4 and parts[0].endswith(".py"):
                with contextlib.suppress(ValueError):
                    by_file[parts[0]] = float(parts[-1].rstrip("%"))

        return {"overall": overall, "by_file": by_file}

    def _generate_recommendations(self, parsed: dict[str, Any]) -> list[str]:
        """Generate recommendations based on test results."""
        recommendations = []
        summary = parsed.get("summary", {})
        failures = parsed.get("failures", [])

        total = summary.get("total", 0)
        failed = summary.get("failed", 0)
        errors = summary.get("error", 0)

        if total == 0:
            recommendations.append("No tests were run. Check test discovery and target path.")
            return recommendations

        if failed == 0 and errors == 0:
            recommendations.append("All tests passed. No action needed.")
            return recommendations

        categories: dict[str, int] = {}
        for failure_entry in failures:
            category_name = failure_entry.get("category", "unknown")
            categories[category_name] = categories.get(category_name, 0) + 1

        if categories.get("env", 0) > 0:
            recommendations.append(
                f"Found {categories['env']} environment-related failure(s). "
                "Check dependencies, permissions, and network."
            )

        if categories.get("flaky", 0) > 0:
            recommendations.append(
                f"Found {categories['flaky']} potentially flaky test(s). "
                "Consider adding retries or investigating race conditions."
            )

        if categories.get("new", 0) > 0:
            recommendations.append(f"Found {categories['new']} new failure(s) in changed code. Review recent changes.")

        if categories.get("regression", 0) > 0:
            recommendations.append(
                f"Found {categories['regression']} regression(s) in unchanged code. Check for side effects."
            )

        if failed > 0 and not recommendations:
            recommendations.append(f"{failed} test(s) failed. Review failure details above.")

        return recommendations
