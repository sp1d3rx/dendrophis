"""Lightweight repeatable evaluation harness for Dendrophis subagents.

Runs read-only golden cases across planner, debugger, code-reviewer, and
researcher using the configured LLM endpoint, validates every response against
``SUBAGENT_RESULT_CONTRACTS``, and reports pass rates across ``--runs N``.

Usage:
    .venv/bin/python -m dendrophis.benchmarks.eval_subagents --runs 2
"""

from __future__ import annotations

import argparse
import asyncio
import time
from dataclasses import dataclass

from dendrophis.config.loader import ConfigLoader
from dendrophis.subagents.executor import validate_subagent_result
from dendrophis.subagents.handlers import (
    CodeReviewerHandler,
    DebuggerHandler,
    PlannerHandler,
    ResearcherHandler,
)
from dendrophis.subagents.messages import SubagentRequest


@dataclass
class EvalOutcome:
    case_name: str
    agent: str
    passed: bool
    elapsed_seconds: float
    detail: str


async def _run_single_pass(pass_index: int) -> list[EvalOutcome]:
    config = ConfigLoader.load().config
    outcomes: list[EvalOutcome] = []

    # 1. Planner: multi-file plan with locked files & interfaces
    planner = PlannerHandler(config=config)
    started = time.monotonic()
    try:
        response = await planner.execute(
            SubagentRequest(
                agent="planner",
                task_id=f"eval-plan-{pass_index}",
                payload={
                    "task": (
                        "Plan a plain browser JS stopwatch app (index.html, style.css, js/timer.js, js/ui.js) "
                        "with start/stop/reset/lap controls and no build step."
                    )
                },
                context={"constraints": {"no_build_step": True}},
            )
        )
        violations = (
            validate_subagent_result("planner", response.result)
            if response.status == "success"
            else [f"status={response.status}"]
        )
        has_files = isinstance(response.result, dict) and bool(response.result.get("files"))
        has_steps = isinstance(response.result, dict) and len(response.result.get("steps") or []) >= 2
        passed = not violations and has_files and has_steps
        detail = "ok" if passed else f"violations={violations}, has_files={has_files}, has_steps={has_steps}"
        outcomes.append(
            EvalOutcome("planner_multifile_contract", "planner", passed, time.monotonic() - started, detail)
        )
    finally:
        await planner.aclose()

    # 2. Debugger: diagnose seeded bug in a real repo file or synthetic traceback
    debugger = DebuggerHandler(config=config)
    started = time.monotonic()
    try:
        response = await debugger.execute(
            SubagentRequest(
                agent="debugger",
                task_id=f"eval-debug-{pass_index}",
                payload={
                    "task": "Canvas stays blank after opening index.html",
                    "error": {
                        "type": "ReferenceError",
                        "message": "initWorld is not defined",
                        "location": "index.html:18",
                    },
                    "artifacts": ["Console: Uncaught ReferenceError: initWorld is not defined at index.html:18"],
                },
            )
        )
        violations = (
            validate_subagent_result("debugger", response.result)
            if response.status == "success"
            else [f"status={response.status}"]
        )
        passed = not violations and bool(response.result.get("root_cause"))
        detail = "ok" if passed else f"violations={violations}"
        outcomes.append(EvalOutcome("debugger_reference_error", "debugger", passed, time.monotonic() - started, detail))
    finally:
        await debugger.aclose()

    # 3. Code-reviewer: catch a seeded silent exception + single-letter variable blocker
    reviewer = CodeReviewerHandler(config=config)
    started = time.monotonic()
    try:
        seeded_diff = (
            "--- a/sample.py\n+++ b/sample.py\n@@ -1,3 +1,8 @@\n"
            "+def load_items(paths):\n"
            "+    for x in paths:\n"
            "+        try:\n"
            "+            open(x).read()\n"
            "+        except Exception:\n"
            "+            pass\n"
        )
        response = await reviewer.execute(
            SubagentRequest(
                agent="code-reviewer",
                task_id=f"eval-review-{pass_index}",
                payload={"task": "Review sample.py diff for blockers.", "diff": seeded_diff},
                context={"diff": seeded_diff},
            )
        )
        violations = (
            validate_subagent_result("code-reviewer", response.result)
            if response.status == "success"
            else [f"status={response.status}"]
        )
        caught_blocker = (
            isinstance(response.result, dict)
            and response.result.get("approval") == "changes_requested"
            and any(
                isinstance(issue, dict) and issue.get("severity") == "blocker"
                for issue in (response.result.get("issues") or [])
            )
        )
        passed = not violations and caught_blocker
        detail = "ok" if passed else f"violations={violations}, approval={response.result.get('approval')}"
        outcomes.append(
            EvalOutcome("code_reviewer_seeded_blocker", "code-reviewer", passed, time.monotonic() - started, detail)
        )
    finally:
        await reviewer.aclose()

    # 4. Researcher: quick file-grounded recon on dendrophis/subagents/catalog.py
    researcher = ResearcherHandler(config=config)
    started = time.monotonic()
    try:
        response = await researcher.execute(
            SubagentRequest(
                agent="researcher",
                task_id=f"eval-research-{pass_index}",
                payload={
                    "query": "List the subagents defined in SUBAGENT_CATALOG",
                    "sources": ["files"],
                    "depth": "quick",
                },
                context={"files": ["dendrophis/subagents/catalog.py"]},
            )
        )
        violations = (
            validate_subagent_result("researcher", response.result)
            if response.status == "success"
            else [f"status={response.status}"]
        )
        synthesis = str(response.result.get("synthesis", "")) if isinstance(response.result, dict) else ""
        grounded = "planner" in synthesis and "code-writer" in synthesis and "debugger" in synthesis
        passed = not violations and grounded
        detail = "ok" if passed else f"violations={violations}, grounded={grounded}"
        outcomes.append(
            EvalOutcome("researcher_catalog_grounding", "researcher", passed, time.monotonic() - started, detail)
        )
    finally:
        await researcher.aclose()

    return outcomes


async def run_eval(runs: int) -> int:
    totals: dict[str, list[bool]] = {}
    for pass_index in range(1, runs + 1):
        print(f"\n=== Eval pass {pass_index}/{runs} ===")
        outcomes = await _run_single_pass(pass_index)
        for outcome in outcomes:
            totals.setdefault(outcome.case_name, []).append(outcome.passed)
            status_mark = "PASS" if outcome.passed else "FAIL"
            print(f"  [{status_mark}] {outcome.case_name} ({outcome.elapsed_seconds:.1f}s) — {outcome.detail}")

    print("\n=== Summary ===")
    all_passed = True
    for case_name, results in totals.items():
        passed_count = sum(1 for item in results if item)
        if passed_count < len(results):
            all_passed = False
        print(f"  {case_name}: {passed_count}/{len(results)} passed")
    return 0 if all_passed else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Run read-only golden evals for Dendrophis subagents.")
    parser.add_argument("--runs", type=int, default=1, help="Number of passes to run (default: 1).")
    parsed_args = parser.parse_args()
    raise SystemExit(asyncio.run(run_eval(max(1, parsed_args.runs))))


if __name__ == "__main__":
    main()
