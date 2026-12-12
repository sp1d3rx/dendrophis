# EventBus adoption gaps — 2026-12-09

> **Status 2026-12-11:** #1 and #2 resolved same day as this survey (memory + MCP event wiring,
> `tests/test_memory_events.py`, `tests/test_mcp.py`). #4 retired by the new `SkillsPanel`
> (`dendrophis/ui/widgets/panels/skills_panel.py`), which reads live skill-manager state on a
> refresh tick — no bus events needed for display. #3 remains parked deliberately.

Surveyed all `event_bus.publish` / `bind` usage plus callback/wiring points outside the bus.
Hot paths (streaming, tool lifecycle, compaction, config reload, subagents, web bridge) are well-integrated.

## Findings

### 1. Memory events are dead letters (high value, cheap fix)
- `MemorySavedEvent`, `MemoryStatsUpdatedEvent`, `MemorySearchResponse` defined in
  `dendrophis/events/types.py` (lines ~725-764) and consumed by `dendrophis/web/bridge.py:203`,
  but **no producer exists anywhere** in dendrophis/.
- `dendrophis/tools/builtins/memory.py` (save/search/recall/delete) has zero bus references.
- Fix: inject `event_bus` into the memory tools via the factory DI dict (precedent: `TodoManager`
  in `tools/builtins/todo_manager.py`) and publish the existing event types. Alternatively delete
  the dead types — but the web bridge consumer suggests they were intended to be live.

### 2. MCP sync completion invisible (medium value)
- `Session._on_mcp_sync_done` (dendrophis/session/session.py:633) only logs exceptions.
- `ConfigReloadedEvent` is emitted immediately when the config watcher fires, *before* the
  background `sync_servers()` task completes, so `McpStatusPanel` refreshes against pre-sync
  state and never learns the outcome. Failed syncs are not user-visible.
- Fix: publish `McpSyncCompletedEvent` (new type: success flag, error, server/tool counts)
  from the done callback; consume in `mcp_status_panel.py` and `web/bridge.py`.

### 3. Primer wiring uses function pointers, not the bus (low value — deliberate?)
- Module-global `set_session_primer_saver` / `_session_primer_saver` in `dendrophis/session/primer.py`,
  set by the factory; called directly by `SessionToolExecutor` (`dendrophis/session/tools.py:508-513`).
- `primer_manager._scout_refresh_done_callback = session._publish_primer_loaded` wired in
  `dendrophis/session/factory/__init__.py:184`.
- Could become: PrimerManager subscribes to `ToolExecutionFinishedEvent`, filters on tool
  `mutates_files` metadata. Trade-off: loses explicit synchronous call and easy test seams.
  Recommendation: leave unless already touching these files.

### 4. Skills manager has no events (minor) — RESOLVED 2026-12-11
- Zero bus references in `dendrophis/skills/`. Autocomplete reads live state so it functions,
  but skill reloads notify no UI. Worth revisiting only if a skills panel is added.
- Resolution: `SkillsPanel` (sidebar panel id `skills`) renders discovered skills from live
  `session.skill_manager` state on a 2s refresh tick, active-first with markers. No bus events
  required; opt in via `ui.sidebar.panels: [skills]`. Tests: `tests/test_skills_panel.py`.

## Not gaps (verified integrated)
- Config watcher: mtime poll -> `ConfigReloadedEvent` (session.py:631), consumed by app,
  main_events, cache_panel, mcp_status_panel.
- Streaming/stats/tool/confirmation lifecycle: chat.py `_emit`, tools executor, events.py handler.
- Subagent progress: `subagents/executor.py:43` publishes.
- Web bridge: large consumer set, correct pattern.
- Compactor: publishes started/progress/failed/completed.