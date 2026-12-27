"""Memory REST payload builders extracted from bridge.py (Phase A step 3).

Pure functions of the attached session's MemoryStore; EventBridge delegates
get_memories_payload / get_memory_by_id / delete_memory / update_memory here.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def _memory_store(config_session: Any) -> Any:
    """Resolve the store from either the public or the private session attribute."""
    return getattr(config_session, "memory_store", None) or getattr(config_session, "_memory_store", None)


def memories_payload(config_session: Any, query: str = "", limit: int = 50) -> dict[str, Any]:
    """List or search memories from the attached session's MemoryStore."""
    memory_store = _memory_store(config_session)
    if memory_store is None:
        return {"memories": [], "available": False}
    cleaned_query = query.strip()
    try:
        if cleaned_query:
            if hasattr(memory_store, "list_memories"):
                from dendrophis.memory.search import MemorySearcher

                search_results = MemorySearcher(memory_store).search(query=cleaned_query, limit=limit)
                memories = [
                    {
                        "id": str(getattr(result_item.memory, "id", "") or ""),
                        "content": str(getattr(result_item.memory, "content", "")),
                        "summary": str(getattr(result_item.memory, "summary", "") or ""),
                        "tags": list(getattr(result_item.memory, "tags", []) or []),
                        "source": str(getattr(result_item.memory, "source", "") or ""),
                        "project_id": str(getattr(result_item.memory, "project_id", "") or ""),
                        "session_id": str(getattr(result_item.memory, "session_id", "") or ""),
                        "created_at": str(getattr(result_item.memory, "created_at", "") or ""),
                        "updated_at": str(getattr(result_item.memory, "updated_at", "") or ""),
                        "score": float(getattr(result_item, "score", 0.0) or 0.0),
                    }
                    for result_item in search_results
                ]
            else:
                rows = memory_store.search(cleaned_query, limit=limit)
                memories = [
                    {
                        "id": str(getattr(row, "memory_id", "") or getattr(row, "id", "")),
                        "content": str(getattr(row, "content", "")),
                        "summary": str(getattr(row, "summary", "") or ""),
                        "tags": list(getattr(row, "tags", []) or []),
                        "source": str(getattr(row, "source", "") or ""),
                        "project_id": str(getattr(row, "project_id", "") or ""),
                        "session_id": str(getattr(row, "session_id", "") or ""),
                        "created_at": str(getattr(row, "created_at", "") or ""),
                        "updated_at": str(getattr(row, "updated_at", "") or ""),
                        "score": float(getattr(row, "score", 0.0) or 0.0),
                    }
                    for row in rows
                ]
        else:
            if hasattr(memory_store, "list_memories"):
                rows = memory_store.list_memories(limit=limit, include_embeddings=False)
            elif hasattr(memory_store, "list_recent"):
                rows = memory_store.list_recent(limit=limit)
            else:
                rows = []
            memories = [
                {
                    "id": str(getattr(row, "id", "") or getattr(row, "memory_id", "")),
                    "content": str(getattr(row, "content", "")),
                    "summary": str(getattr(row, "summary", "") or ""),
                    "tags": list(getattr(row, "tags", []) or []),
                    "source": str(getattr(row, "source", "") or ""),
                    "project_id": str(getattr(row, "project_id", "") or ""),
                    "session_id": str(getattr(row, "session_id", "") or ""),
                    "created_at": str(getattr(row, "created_at", "") or ""),
                    "updated_at": str(getattr(row, "updated_at", "") or ""),
                }
                for row in rows
            ]
        return {"memories": memories, "available": True}
    except Exception as memory_error:
        logger.debug("Memory query failed: %s", memory_error)
        return {"memories": [], "available": False, "error": str(memory_error)}


def memory_by_id(config_session: Any, memory_id: str) -> dict[str, Any] | None:
    """Return a single full memory record (without embedding blob) or None."""
    memory_store = _memory_store(config_session)
    if memory_store is None or not memory_id:
        return None
    try:
        if hasattr(memory_store, "get_memory"):
            entry = memory_store.get_memory(memory_id)
            if entry is None:
                return None
            if hasattr(entry, "to_dict"):
                record = entry.to_dict()
                record.pop("embedding_blob", None)
                return record
            return {
                "id": str(getattr(entry, "id", "") or memory_id),
                "content": str(getattr(entry, "content", "")),
                "summary": str(getattr(entry, "summary", "") or ""),
                "tags": list(getattr(entry, "tags", []) or []),
                "source": str(getattr(entry, "source", "") or ""),
                "project_id": str(getattr(entry, "project_id", "") or ""),
                "session_id": str(getattr(entry, "session_id", "") or ""),
                "created_at": str(getattr(entry, "created_at", "") or ""),
                "updated_at": str(getattr(entry, "updated_at", "") or ""),
            }
    except Exception as lookup_error:
        logger.debug("Memory lookup failed for %s: %s", memory_id, lookup_error)
    return None


def delete_memory_record(config_session: Any, memory_id: str) -> str | None:
    """Delete a memory by ID; returns error string or None on success."""
    memory_store = _memory_store(config_session)
    if memory_store is None:
        return "Memory store unavailable."
    if not memory_id:
        return "Missing memory id."
    deleted = memory_store.delete_memory(memory_id)
    if not deleted:
        return f"Memory not found: {memory_id}"
    return None


def update_memory_record(
    config_session: Any,
    memory_id: str,
    *,
    content: str | None = None,
    tags: list[str] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Update a memory's content and/or tags; returns (record, error_message)."""
    memory_store = _memory_store(config_session)
    if memory_store is None:
        return None, "Memory store unavailable."
    if not memory_id:
        return None, "Missing memory id."
    update_fields: dict[str, Any] = {}
    if content is not None:
        cleaned_content = content.strip()
        if not cleaned_content:
            return None, "Memory content cannot be empty."
        update_fields["content"] = cleaned_content
    if tags is not None:
        normalized_tags: list[str] = []
        seen_tags: set[str] = set()
        for raw_tag in tags:
            cleaned_tag = str(raw_tag).strip()
            if cleaned_tag and cleaned_tag not in seen_tags:
                seen_tags.add(cleaned_tag)
                normalized_tags.append(cleaned_tag)
        update_fields["tags"] = normalized_tags
    if not update_fields:
        return None, "No fields to update."
    try:
        updated_entry = memory_store.update_memory(memory_id, **update_fields)
    except ValueError as validation_error:
        return None, str(validation_error)
    except Exception as update_error:
        logger.debug("Memory update failed for %s: %s", memory_id, update_error)
        return None, f"Update failed: {update_error}"
    if updated_entry is None:
        return None, f"Memory not found: {memory_id}"
    if hasattr(updated_entry, "to_dict"):
        record = updated_entry.to_dict()
        record.pop("embedding_blob", None)
        return record, None
    return {
        "id": str(getattr(updated_entry, "id", "") or memory_id),
        "content": str(getattr(updated_entry, "content", "")),
        "summary": str(getattr(updated_entry, "summary", "") or ""),
        "tags": list(getattr(updated_entry, "tags", []) or []),
        "source": str(getattr(updated_entry, "source", "") or ""),
        "project_id": str(getattr(updated_entry, "project_id", "") or ""),
        "session_id": str(getattr(updated_entry, "session_id", "") or ""),
        "created_at": str(getattr(updated_entry, "created_at", "") or ""),
        "updated_at": str(getattr(updated_entry, "updated_at", "") or ""),
    }, None
