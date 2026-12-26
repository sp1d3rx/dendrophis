# Scout × colgrep integration plan — 2026-12-25

STATUS: implemented 2026-12-26. scout.py + tests/test_scout_colgrep.py (9 passed, ruff clean), uncommitted. Deviations from plan: top-k 20 / 12 evidence lines / 120-char snippets (not 8), plus manifest narrowing when manifest > 20 files (COLGREP_NARROW_MIN_MANIFEST_FILES). Open questions resolved: background init tasks stored on handler and cancelled in aclose.

## Goal
Scout's "which files does this task need?" query path gains semantic code search
when `colgrep` is installed; identical fallback behavior when it is not.

## Current behavior (baseline)
`ScoutHandler._execute_query` (dendrophis/subagents/handlers/scout.py):
payload `{query, manifest, understanding, project_name}` → LLM with
SCOUT_QUERY_SYSTEM_PROMPT picks files from the per-file-summary manifest →
`{files: [{path, reason}]}`. Evidence is summary text only; no real code search.

## colgrep facts (measured today)
- `colgrep <query> --json -k N` → JSON array of hits: `unit.file`, `unit.line`,
  `unit.qualified_name`, `unit.language`, `unit.code` snippet, `score`, `matches`.
- Warm search on this repo: 0.45s. Cold search (index build): ~33s wall
  (5m25s CPU). Index is incremental and self-managed; `colgrep init` builds it.
- Binary at /opt/homebrew/bin/colgrep; detection = `shutil.which("colgrep")`.

## Design

### 1. Detection (cached)
`shutil.which("colgrep")` once per handler instance, result cached. Absent →
every code path below is skipped and behavior is byte-identical to today.

### 2. Search at query time
In `_execute_query`, before building the LLM prompt:
- `asyncio.create_subprocess_exec(colgrep, query, "--json", "-k", "8")` in the
  project root, stdout captured.
- Timeout 10s. On timeout: spawn fire-and-forget `colgrep init` in the project
  root (background task, result ignored) so the NEXT query is warm; this query
  falls back to manifest-only.
- Non-zero exit, unparseable JSON, or empty list → fallback, no error surfaced.

### 3. Evidence merge
Top hits become evidence lines in the query prompt, above the manifest:

    Semantic search evidence (colgrep, ranked):
    dendrophis/web/static/app.js:6857 resolveApprovalCard — // Approval cards in the running highlight…
    …

The LLM still makes the final selection and writes the one-sentence reasons —
output schema unchanged, but reasons are now grounded in real code locations,
not just summaries. Manifest stays in the prompt (colgrep misses things the
summaries know, e.g. cross-file roles).

### 4. Fallback contract
Any failure (missing binary, timeout, exit code, bad JSON, zero hits) →
current manifest-only path, silently. No new user-visible errors.

### 5. Scope limits
- Query path only. The snapshot path (per-file summaries) is untouched — it
  consumes evidence files, not search.
- No new config key for now (auto-detect, per Derek). Later option:
  `scout.colgrep: auto|on|off` if we ever need to force it off.

## Files to touch
- `dendrophis/subagents/handlers/scout.py` — detection cache, `_colgrep_search`,
  evidence injection in `_build_query_prompt`, background `init` on timeout.
- `tests/test_scout_colgrep.py` (new) — fake binary via monkeypatched
  `shutil.which` + stubbed subprocess: hits merge into prompt; timeout falls
  back and spawns init; absent binary falls back; malformed JSON falls back.

## Open questions
- Background `init` task lifecycle: attach to handler, cancel on aclose, or
  leave detached? (Leaning: store on handler, cancel in aclose.)
- `-k 8` hit cap: enough evidence without bloating the prompt? Snippets capped
  at one line each either way.