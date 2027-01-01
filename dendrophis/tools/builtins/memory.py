"""Built-in memory tools: save_memory, search_memory, recall_memory, delete_memory."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dendrophis.events.types import MemorySavedEvent, MemorySearchRequest, MemorySearchResponse
from dendrophis.memory.events import stats_updated_event
from dendrophis.memory.models import MemorySearchResult
from dendrophis.memory.scope import current_project_id, default_scope, scope_for_project
from dendrophis.memory.search import MemorySearcher
from dendrophis.tools.base import BaseTool

if TYPE_CHECKING:
    from dendrophis.events.protocol import IEventBus
    from dendrophis.memory import MemoryStore


DEFAULT_MEMORY_DB = Path.home() / ".config" / "dendrophis" / "memory.db"


class SaveMemoryTool(BaseTool):
    """Save a memory entry for later retrieval."""

    def __init__(self, store: MemoryStore, event_bus: IEventBus | None = None) -> None:
        self._store = store
        # Optional: the factory DI dict always supplies a bus; tests and
        # direct construction may not. Publishing is skipped when absent.
        self._event_bus = event_bus

    @property
    def name(self) -> str:
        return "save_memory"

    @property
    def description(self) -> str:
        return (
            "Save a piece of information to long-term memory. "
            "The memory will be searchable later. "
            "Use this to remember important context, preferences, or facts. "
            "Memories are scoped to the current project by default so they do not "
            "leak into other projects. "
            "Writing searchable memories: lead with the key noun(s) a future search "
            "would use (subsystem, feature), include the date and the decision or "
            "outcome, and avoid saving facts already recorded in the repo (code, "
            "README, commit messages) \u2014 save the reasoning and the current state "
            "instead. Delete memories once they are superseded or the issue is "
            "resolved and verified; a graveyard of closed items drowns out live ones."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "REQUIRED. The text content to remember.",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Tags for categorization. Recommended convention: one tag for the "
                        "subsystem or topic (e.g. 'primer', 'ui', 'config', 'llm-client'), "
                        "plus one for the kind of entry ('bugfix', 'design-decision', "
                        "'preference', 'todo', 'policy'). Tags enable exact filtering when "
                        "semantic search misses, so always include at least the topic tag."
                    ),
                },
                "project_id": {
                    "type": "string",
                    "description": (
                        "Optional scope for this memory. Defaults to the current project "
                        "(auto-detected from the working directory). Pass 'global' for "
                        "cross-project memories such as user preferences that apply everywhere."
                    ),
                },
            },
            "required": ["content"],
        }

    async def execute(self, content: str, tags: list[str] | None = None, project_id: str = "") -> dict[str, Any]:
        try:
            effective_project = project_id if project_id else await asyncio.to_thread(current_project_id)
            entry = await asyncio.to_thread(
                self._store.save_memory,
                content=content,
                tags=tags or [],
                source="auto",
                project_id=effective_project,
            )
            if self._event_bus is not None:
                self._event_bus.publish(
                    MemorySavedEvent(
                        memory_id=entry.id,
                        content=content,
                        tags=list(tags or []),
                        source="auto",
                    )
                )
                stats_event = await asyncio.to_thread(stats_updated_event, self._store)
                if stats_event is not None:
                    self._event_bus.publish(stats_event)
            return {
                "success": True,
                "memory_id": entry.id,
                "project_id": effective_project,
                "content": content[:100] + "..." if len(content) > 100 else content,
            }
        except Exception as memory_error:
            return {"error": f"Failed to save memory: {memory_error}"}


class SearchMemoryTool(BaseTool):
    """Search saved memories by query, tags, or project."""

    def __init__(self, store: MemoryStore, event_bus: IEventBus | None = None) -> None:
        self._store = store
        self._event_bus = event_bus

    @property
    def name(self) -> str:
        return "search_memory"

    @property
    def description(self) -> str:
        return (
            "Search your saved memories for relevant information. "
            "Returns short previews and IDs; always follow up with recall_memory(memory_id) on relevant hits "
            "to load the full memory before acting on or citing it. "
            "By default searches the current project plus global (cross-project) memories."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional search query (natural language or keywords).",
                },
                "tag": {
                    "type": "string",
                    "description": "Optional tag to filter memories by.",
                },
                "project_id": {
                    "type": "string",
                    "description": (
                        "Optional project scope to search. Defaults to the current project "
                        "plus global memories. Pass a specific project ID to search only "
                        "that project, or 'global' for cross-project memories only."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 5).",
                    "minimum": 1,
                    "maximum": 20,
                },
            },
        }

    def _run_search(
        self,
        query: str | None,
        tag: str | None,
        project_id: str | None,
        limit: int,
    ) -> list[MemorySearchResult]:
        scope = scope_for_project(project_id) if project_id else default_scope()
        searcher = MemorySearcher(self._store)
        if not query:
            if tag:
                return searcher.search_by_tag(tag=tag, limit=limit, project_ids=scope)
            if project_id:
                return searcher.search_by_project(project_id=project_id, limit=limit)
            candidates = self._store.list_memories(limit=limit, project_ids=scope)
            return [MemorySearchResult(memory=entry, score=1.0, method="list") for entry in candidates]
        return searcher.search(query=query, limit=limit, tag=tag, project_ids=scope)

    async def execute(
        self,
        query: str | None = None,
        tag: str | None = None,
        project_id: str | None = None,
        limit: int = 5,
    ) -> dict[str, Any]:
        try:
            if self._event_bus is not None:
                # Announce search intent so observability consumers see the
                # request in flight, not just the eventual response.
                self._event_bus.publish(
                    MemorySearchRequest(
                        query=query or tag or "",
                        limit=limit,
                        project_id=project_id,
                        tag=tag,
                    )
                )
            results = await asyncio.to_thread(self._run_search, query, tag, project_id, limit)
            results_payload = [
                {
                    "memory_id": result.memory.id,
                    "project_id": result.memory.project_id,
                    "summary": (
                        result.memory.summary
                        or (
                            result.memory.content[:200] + "..."
                            if len(result.memory.content) > 200
                            else result.memory.content
                        )
                    ),
                    "tags": result.memory.tags,
                    "source": result.memory.source,
                    "score": result.score,
                    "method": result.method,
                }
                for result in results
            ]
            if self._event_bus is not None:
                self._event_bus.publish(
                    MemorySearchResponse(
                        query=query or tag or "",
                        results=results_payload,
                        count=len(results_payload),
                    )
                )
            return {
                "success": True,
                "results": results_payload,
                "count": len(results_payload),
            }
        except Exception as error:
            return {"error": f"Failed to search memory: {error}"}


class DeleteMemoryTool(BaseTool):
    """Delete a memory entry."""

    def __init__(self, store: MemoryStore, event_bus: IEventBus | None = None) -> None:
        self._store = store
        self._event_bus = event_bus

    @property
    def name(self) -> str:
        return "delete_memory"

    @property
    def description(self) -> str:
        return (
            "Delete a previously saved memory entry by ID. This action cannot be undone. "
            "A shortened (unique-prefix) ID is accepted."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "string",
                    "description": "REQUIRED. The ID of the memory entry to delete.",
                },
            },
            "required": ["memory_id"],
        }

    async def execute(self, memory_id: str) -> dict[str, Any]:
        try:
            success = await asyncio.to_thread(self._store.delete_memory, memory_id)
            if success:
                if self._event_bus is not None:
                    stats_event = await asyncio.to_thread(stats_updated_event, self._store)
                    if stats_event is not None:
                        self._event_bus.publish(stats_event)
                return {"success": True, "memory_id": memory_id, "message": "Memory deleted successfully."}
            return {"success": False, "memory_id": memory_id, "message": "Memory not found."}
        except Exception as memory_error:
            return {"error": f"Failed to delete memory: {memory_error}"}


class RecallMemoryTool(BaseTool):
    """Recall/retrieve the full content of a specific memory entry into context."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    @property
    def name(self) -> str:
        return "recall_memory"

    @property
    def description(self) -> str:
        return (
            "Retrieve the full content of a previously saved memory entry. "
            "This brings the memory into my context so I can reference it. "
            "Use this after finding a memory via search to see complete details. "
            "A shortened (unique-prefix) ID is accepted."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "string",
                    "description": "REQUIRED. The ID of the memory entry to display.",
                },
            },
            "required": ["memory_id"],
        }

    async def execute(self, memory_id: str) -> dict[str, Any]:
        try:
            entry = await asyncio.to_thread(self._store.get_memory, memory_id)
            if entry is None:
                return {"success": False, "memory_id": memory_id, "message": "Memory not found."}
            return {
                "success": True,
                "memory_id": entry.id,
                "content": entry.content,
                "tags": entry.tags,
                "source": entry.source,
                "created_at": entry.created_at,
            }
        except Exception as memory_error:
            return {"error": f"Failed to display memory: {memory_error}"}
