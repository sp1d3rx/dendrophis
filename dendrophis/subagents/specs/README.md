# Subagent Specifications

Complete specifications for the dendrophis subagent architecture.

## Agents

| Agent | Purpose | Modifies Files? |
|-------|---------|-----------------|
| orchestrator | User-facing coordinator, delegates to workers | No |
| researcher | Gather and synthesize information | No |
| planner | Decompose tasks into executable steps (returns plan JSON only) | No |
| code-writer | Implement changes precisely | Yes |
| code-reviewer | Review changes for correctness | No |
| test-runner | Execute tests, analyze failures | Executes tests |
| debugger | Diagnose root causes | No |
| system-admin | Bash-only host/service/environment diagnostics & minimal ops | Bash only (`inspect`/`apply`) |
| scout | Produce primer snapshots (invoked by `PrimerManager`, not `invoke_subagent`) | No |

## Architecture

- **Orchestrator** is the only user-facing agent
- All other agents are headless workers invoked by the orchestrator in a fresh context (no conversation history)
- Every worker returns a **structured JSON contract** enforced by `SubagentExecutor` (`SUBAGENT_RESULT_CONTRACTS`) in both foreground and background mode:
  - `status="success"`: must be a JSON-serializable `dict` containing all required keys for that agent; violations convert cleanly to `status="failure"` with `{"error", "contract_violations", "required_keys", "raw_result"}`
  - `status="failure"`: normalized to a JSON-serializable `dict` with a non-empty `"error"` field (preserving any partial fields such as `changes`, `failures`, `diagnosis`, or `contract_violations`)
  - `status="needs_clarification"`: normalized to a JSON-serializable `dict` plus a non-empty `clarification: list[str]` addressed to the **orchestrator** (not the end user); background mode delivers `{"status": "needs_clarification", "clarification": [...], "result": {...}}`
- Background delivery (`subagents.background > 0`) enforces a hard concurrency cap: calls past `max_concurrent` return `status="concurrency_limit"` with `active_runs` instead of overflowing synchronously. Delivered results preserve the full valid JSON contract up to 12,000 chars (trimming oversized `raw_output` or emitting a valid JSON truncation wrapper instead of slicing mid-JSON)
- Execution is sequential within a plan, parallel where dependencies allow
