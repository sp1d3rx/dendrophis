#!/usr/bin/env python3
"""Tiered test runner for dendrophis.

Implements the narrowing ladder from the tier-map design (card t_cb8d3c7c):

  1. Run tier-1 (fast cross-subsystem smoke set, ~5s, all 15 subsystems).
     On failure, rerun the failed node IDs once as a flake guard; if still
     red, go to step 2.
  2. Map each failing file to its subsystem via its pytestmark and run that
     subsystem's tier-2 fallback group. A red group confirms the subsystem;
     all-green groups mean the failure is cross-cutting (event bus, config
     singleton, session factory), so go to step 3.
  3. Run the affected subsystems plus their adjacent groups
     (session/primer/tools/permissions, ui/events, llm/config/context).
     Still green, go to step 4.
  4. Run the full suite for the record; the failure is order-dependent or
     environmental.

Markers are the source of truth: subsystem marks are read straight off the
failing test files, so new tests need no registration in this script.

Usage:
  scripts/run_tiers.py                 # full ladder
  scripts/run_tiers.py --tier1         # tier-1 only
  scripts/run_tiers.py --tier2 ui llm  # specific fallback groups
  scripts/run_tiers.py --tier3         # slow/integration tests
  scripts/run_tiers.py --full          # everything (excludes live-server e2e)
  scripts/run_tiers.py --verify        # check markers against the tier map
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = REPO_ROOT / "tests"
# Needs a live OMLX server on :8000; excluded from every standard run.
E2E_IGNORE = "--ignore=tests/test_code_writer_e2e.py"

# Design §3 step 2: which subsystems to widen into when tier-2 groups are green.
ADJACENCY = {
    "session": ["primer", "tools", "permissions"],
    "primer": ["session"],
    "tools": ["session", "permissions"],
    "permissions": ["tools", "session"],
    "ui": ["events"],
    "events": ["ui"],
    "llm": ["config", "context"],
    "config": ["llm", "context"],
    "context": ["llm", "config"],
}

PYTEST_BASE = ["uv", "run", "pytest"]


def run_pytest(arguments: list[str], label: str) -> tuple[int, str, float]:
    """Run pytest and return (exit code, combined output, wall seconds)."""
    command = PYTEST_BASE + arguments + [E2E_IGNORE]
    print(f"\n=== {label} ===")
    print(f"$ {' '.join(command)}")
    started = time.monotonic()
    completed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
    wall_seconds = time.monotonic() - started
    output = completed.stdout + completed.stderr
    print(output.rstrip())
    print(f"--- {label}: exit {completed.returncode} in {wall_seconds:.1f}s ---")
    return completed.returncode, output, wall_seconds


def parse_failed_nodes(output: str) -> list[str]:
    """Extract failed node IDs from pytest's short summary (-rf)."""
    nodes = []
    for line in output.splitlines():
        if line.startswith("FAILED "):
            node_id = line.split()[1]
            nodes.append(node_id)
    return nodes


def subsystems_of_test_file(test_file: Path) -> list[str]:
    """Read subsystem marks off a test file's pytestmark (markers are truth)."""
    source = test_file.read_text(encoding="utf-8")
    return sorted(set(re.findall(r"pytest\.mark\.subsystem_(\w+)", source)))


def failing_subsystems(failed_nodes: list[str]) -> list[str]:
    subsystems = []
    for node_id in failed_nodes:
        relative_path = node_id.split("::")[0]
        for subsystem in subsystems_of_test_file(REPO_ROOT / relative_path):
            if subsystem not in subsystems:
                subsystems.append(subsystem)
    return subsystems


def group_expression(subsystems: list[str], exclude_tier1: bool) -> str:
    marks = " or ".join(f"subsystem_{name}" for name in subsystems)
    if len(subsystems) > 1:
        marks = f"({marks})"
    if exclude_tier1:
        # Fallback groups skip tier-1 files and function-level tier3 marks
        # (the design keeps the 32s subagent test and the glob test out of groups).
        marks = f"{marks} and not tier1 and not tier3"
    return marks


def run_tier2_groups(subsystems: list[str]) -> dict[str, int]:
    """Run each subsystem's tier-2 fallback group; return {subsystem: exit}."""
    results = {}
    for subsystem in subsystems:
        exit_code, _, _ = run_pytest(
            ["-m", group_expression([subsystem], exclude_tier1=True), "tests/"],
            f"tier-2 group: {subsystem}",
        )
        results[subsystem] = exit_code
    return results


def run_wide_group(subsystems: list[str]) -> int:
    exit_code, _, _ = run_pytest(
        ["-m", group_expression(subsystems, exclude_tier1=True), "tests/"],
        f"tier-2 widened: {'+'.join(subsystems)}",
    )
    return exit_code


def run_full_suite() -> int:
    exit_code, _, wall_seconds = run_pytest(["tests/"], "full suite")
    print(f"full suite finished in {wall_seconds:.1f}s")
    return exit_code


def scan_tier_map() -> dict[str, set[str]]:
    """Build subsystem -> test files from the markers actually on disk."""
    tier_map: dict[str, set[str]] = {}
    for test_file in sorted(TESTS_DIR.glob("test_*.py")):
        for subsystem in subsystems_of_test_file(test_file):
            tier_map.setdefault(subsystem, set()).add(test_file.name)
    return tier_map


def verify_markers() -> int:
    """Check that marker-based collection matches the on-disk pytestmarks.

    Files that contribute no tests (helper scripts) or are excluded by the
    e2e ignore can never appear in collection output, so the expected set is
    intersected with the files that actually collect.
    """
    _, collect_output, _ = run_pytest(["tests/", "--collect-only", "-q"], "collect inventory")
    collectible_files = {
        line.split("::")[0].split("/")[-1]
        for line in collect_output.splitlines()
        if line.startswith("tests/") and "::" in line
    }
    expected = scan_tier_map()
    failures = 0
    for subsystem, expected_files in sorted(expected.items()):
        expected_files &= collectible_files
        exit_code, output, _ = run_pytest(
            ["tests/", "--collect-only", "-q", "-m", f"subsystem_{subsystem}"],
            f"verify: subsystem_{subsystem}",
        )
        collected = {
            line.split("::")[0].split("/")[-1]
            for line in output.splitlines()
            if line.startswith("tests/") and "::" in line
        }
        if exit_code != 0 or collected != expected_files:
            failures += 1
            print(f"MISMATCH {subsystem}: expected {sorted(expected_files)}, collected {sorted(collected)}")
        else:
            print(f"ok subsystem_{subsystem}: {len(expected_files)} files")
    exit_code, output, _ = run_pytest(
        ["tests/", "--collect-only", "-q", "-m", "tier1"], "verify: tier1"
    )
    tier1_files = {
        line.split("::")[0].split("/")[-1]
        for line in output.splitlines()
        if line.startswith("tests/") and "::" in line
    }
    expected_tier1 = {
        test_file.name
        for test_file in TESTS_DIR.glob("test_*.py")
        if "pytest.mark.tier1" in test_file.read_text(encoding="utf-8")
    } & collectible_files
    if exit_code != 0 or tier1_files != expected_tier1:
        failures += 1
        print(f"MISMATCH tier1: expected {sorted(expected_tier1)}, collected {sorted(tier1_files)}")
    else:
        print(f"ok tier1: {len(tier1_files)} files")
    print(f"\nverify: {'FAILED' if failures else 'all markers consistent'} ({failures} mismatches)")
    return 1 if failures else 0


def run_ladder() -> int:
    exit_code, output, wall_seconds = run_pytest(
        ["tests/", "-m", "tier1"], "tier-1 (fast smoke set)"
    )
    if exit_code == 0:
        print(f"\ntier-1 green in {wall_seconds:.1f}s — done.")
        return 0

    failed_nodes = parse_failed_nodes(output)
    print(f"\ntier-1 red: {len(failed_nodes)} failing test(s)")

    # Flake guard: rerun the exact failed node IDs once before narrowing.
    if failed_nodes:
        rerun_code, _, _ = run_pytest(failed_nodes, "tier-1 flake rerun")
        if rerun_code == 0:
            print("\ntier-1 failures did not reproduce on rerun — treating as flaky, green.")
            return 0

    subsystems = failing_subsystems(failed_nodes)
    if not subsystems:
        print("no subsystem markers on failing files — escalating to full suite")
        return run_full_suite()
    print(f"failing files map to subsystems: {', '.join(subsystems)}")

    # Step 2: targeted tier-2 groups.
    group_results = run_tier2_groups(subsystems)
    confirmed = [name for name, code in group_results.items() if code != 0]
    if confirmed:
        print(f"\nconfirmed by tier-2 group(s): {', '.join(confirmed)}")
        print("run that subsystem's files to fix; tier-2 groups are in tests/ marked tier2.")
        return 1
    print("all tier-2 groups green — failure is cross-cutting, widening to adjacent subsystems")

    # Step 3: widen to adjacent subsystems.
    widened = list(subsystems)
    for subsystem in subsystems:
        for neighbor in ADJACENCY.get(subsystem, []):
            if neighbor not in widened:
                widened.append(neighbor)
    if run_wide_group(widened) != 0:
        print(f"\nwidened group red: suspect {', '.join(widened)}")
        return 1
    print("widened group green — escalating to full suite")

    # Step 4: full suite for the record.
    return run_full_suite()


def main() -> int:
    arguments = sys.argv[1:]
    if not arguments:
        return run_ladder()
    if arguments[0] == "--verify":
        return verify_markers()
    if arguments[0] == "--tier1":
        exit_code, _, wall_seconds = run_pytest(["tests/", "-m", "tier1"], "tier-1")
        print(f"tier-1 finished in {wall_seconds:.1f}s")
        return exit_code
    if arguments[0] == "--tier2":
        subsystems = arguments[1:]
        if not subsystems:
            print("usage: run_tiers.py --tier2 <subsystem>...", file=sys.stderr)
            return 2
        return run_wide_group(subsystems)
    if arguments[0] == "--tier3":
        return run_pytest(["tests/", "-m", "tier3"], "tier-3 (slow/integration)")[0]
    if arguments[0] == "--full":
        return run_full_suite()
    print(f"unknown mode: {arguments[0]}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())