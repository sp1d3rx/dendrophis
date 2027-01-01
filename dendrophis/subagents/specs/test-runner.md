# Test Runner Subagent

**Purpose:** Execute tests, analyze failures, and report results without fixing code.

## Responsibilities
- Run test suites (pytest, unittest, etc.)
- Capture output, logs, coverage
- Analyze failures and categorize root causes
- Suggest what to fix, but don't fix it
- Verify fixes made by other agents

## Input Schema
```json
{
  "command": "pytest|unittest|custom",
  "target": "path or pattern (falls back to first existing path in context.files or task)",
  "options": {"verbose": true, "coverage": false, "parallel": false, "timeout": 300000},
  "context": {"files": [], "changed_files": []}
}
```

## Output Schema (Required Contract)
```json
{
  "summary": {"total": 0, "passed": 0, "failed": 0, "skipped": 0, "error": 0},
  "failures": [{"test": "", "error": "", "location": "", "category": "regression|new|flaky|env|unknown"}],
  "raw_output": "tail of stdout/stderr (up to 5000 chars)",
  "artifacts": ["log paths", "reports"],
  "recommendations": ["what to investigate"],
  "coverage": {"overall": 0.0, "by_file": {}},
  "diagnosis": "optional concise LLM root-cause diagnosis on failure"
}
```

Required top-level keys on `status="success"`: `summary`, `failures`, `raw_output`, `artifacts`, `recommendations` (`coverage` and `diagnosis` are optional).

Failure response (`status="failure"`): includes a non-empty `"error"` field (e.g. `"N test(s) failed, M error(s)"` or `"Test command exited with return code R"`) alongside `summary`, `failures`, `raw_output`, `artifacts`, `recommendations`, and optional `diagnosis`.

## Constraints
- Execute tests only. No code changes.
- Ground failure diagnosis strictly in provided output; distinguish code bugs from environment/config issues.
- Never invent stack frames, files, or errors not present in the output.
- Preserve output tail (`raw_output`) for debugging; background mode trims `raw_output` first if oversized.

## Invocation Pattern
Orchestrator calls test-runner when:
- User requests test execution
- Code-writer completes changes
- Need to verify a fix
- CI/CD integration
