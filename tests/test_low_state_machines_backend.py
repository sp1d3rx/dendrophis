"""Ring-2 regression tests for Batch 14 Low-severity backend state machines (#66-#73)."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from dendrophis.config.schema import DendrophisConfig, LLMConfig
from dendrophis.llm.calibration import ModelCapabilities, ModelOverrideStore
from dendrophis.memory.association import MemoryAssociationGenerator
from dendrophis.memory.models import MemoryEntry
from dendrophis.session.primer import _rust_structure_evidence
from dendrophis.session.subagents import SubagentBootstrapper
from dendrophis.skills.manager import ensure_user_skills_dir
from dendrophis.subagents import get_registry, get_session_executor, set_session_executor
from dendrophis.subagents.handlers.code_writer import CodeWriterHandler
from dendrophis.subagents.registry import SubagentRegistry
from dendrophis.tools.registry import ToolRegistry

pytestmark = [
    pytest.mark.tier2,
]


def test_model_override_store_reloads_on_mtime_ns_change(tmp_path: Path) -> None:
    """#66: already-loaded ModelOverrideStore reloads when disk file mtime_ns advances."""
    override_path = tmp_path / "overrides.yaml"
    writer_store = ModelOverrideStore(path=override_path)
    reader_store = ModelOverrideStore(path=override_path)

    writer_store.set(ModelCapabilities(model_id="alpha", context_window=32000))
    writer_store.save()
    loaded_first = reader_store.get("alpha")
    assert loaded_first is not None
    assert loaded_first.context_window == 32000

    # Write a new version from writer_store and bump mtime_ns explicitly for deterministic reload.
    writer_store.set(ModelCapabilities(model_id="alpha", context_window=64000))
    writer_store.save()
    stat_info = override_path.stat()
    os.utime(override_path, ns=(stat_info.st_atime_ns, stat_info.st_mtime_ns + 1_000_000))

    reloaded = reader_store.get("alpha")
    assert reloaded is not None
    assert reloaded.context_window == 64000


def test_rust_structure_evidence_nested_comments_single_line_fn_and_doc_reset() -> None:
    """#67: nested /* /* */ */ comments, single-line fn {}, and orphaned /// doc comments."""
    source_code = "\n".join(
        [
            "/* outer /* nested */ still comment",
            "fn hidden_in_comment() {} */",
            "/// orphaned doc comment",
            "const VALUE: u32 = 1;",
            "fn noop() {}",
            "struct Pair {",
            "    first: u32,",
            "}",
        ]
    )
    evidence = _rust_structure_evidence(source_code)
    assert "hidden_in_comment" not in evidence
    assert "orphaned doc comment" not in evidence
    assert "fn noop(): L5" in evidence
    assert "struct Pair" not in evidence or "Pair: L6-8" in evidence
    assert "first: u32: L7" in evidence


@pytest.mark.asyncio
async def test_subagent_bootstrapper_idempotent_update_runtime_and_aclose() -> None:
    """#68, #69, #71: idempotent init, dedicated client close on update_runtime, registry readiness, teardown."""
    fresh_registry = SubagentRegistry()
    assert fresh_registry.list_registered_agents() == []
    assert fresh_registry.is_ready("researcher") is False
    fresh_registry.register_handler("researcher", lambda _req: None)
    assert fresh_registry.list_registered_agents() == ["researcher"]
    assert fresh_registry.is_ready("researcher") is True
    fresh_registry.unregister_handler("researcher")
    assert fresh_registry.is_ready("researcher") is False

    agents = ["researcher", "code-writer", "test-runner", "code-reviewer", "planner", "debugger", "scout"]
    global_registry = get_registry()
    saved_handlers = {agent_name: global_registry._agents[agent_name].handler for agent_name in agents}
    saved_executor = get_session_executor()

    config = DendrophisConfig(
        llm=LLMConfig(model="base", base_url="http://127.0.0.1:9/v1", api_key="k", code_writer_model="writer")
    )
    session_llm = MagicMock()
    bootstrapper = SubagentBootstrapper(llm_client=session_llm, memory_store=None, config=config)
    try:
        bootstrapper.initialize()
        first_handlers = list(bootstrapper._handlers)
        bootstrapper.initialize()
        assert bootstrapper._handlers == first_handlers
        assert get_session_executor() is bootstrapper.executor

        writer = next(handler for handler in bootstrapper._handlers if isinstance(handler, CodeWriterHandler))
        retired_dedicated = MagicMock()
        retired_dedicated.aclose = AsyncMock()
        writer._dedicated_llm_client = retired_dedicated

        new_config = DendrophisConfig(llm=LLMConfig(model="next", base_url="http://127.0.0.1:9/v1", api_key="k"))
        bootstrapper.update_runtime(llm_client=MagicMock(), config=new_config)
        await asyncio.sleep(0)
        retired_dedicated.aclose.assert_awaited_once()
        assert writer._dedicated_llm_client is None

        await bootstrapper.aclose()
        assert get_session_executor() is None
        closed_result = await bootstrapper.invoke("researcher", {"task": "check"})
        assert closed_result["success"] is False
        assert "closed" in closed_result["error"].lower()
    finally:
        set_session_executor(saved_executor)
        for agent_name, handler in saved_handlers.items():
            if handler is not None:
                global_registry.register_handler(agent_name, handler)
            else:
                global_registry.unregister_handler(agent_name)


def test_tool_registry_overwrite_guard_and_live_schema() -> None:
    """#70: ToolRegistry.add(overwrite=False) preserves built-ins and all_schema() stays live."""
    registry = ToolRegistry()

    class _DynamicTool:
        name = "demo"
        order = 1

        def __init__(self, description: str) -> None:
            self.description = description

        @property
        def schema(self) -> dict[str, object]:
            return {"type": "function", "function": {"name": self.name, "description": self.description}}

    builtin = _DynamicTool("v1")
    duplicate = _DynamicTool("mcp-shadow")
    assert registry.add(builtin) is True
    assert registry.add(duplicate, overwrite=False) is False
    assert registry.get("demo") is builtin

    # Dynamic schema mutation must appear immediately without stale caching.
    assert registry.all_schema()[0]["function"]["description"] == "v1"
    builtin.description = "v2"
    assert registry.all_schema()[0]["function"]["description"] == "v2"


def test_memory_association_retries_after_empty_store_and_resets() -> None:
    """#72: empty-store miss retries next turn instead of sleeping full interval; reset() clears counter."""

    class _MutableMemoryStore:
        def __init__(self) -> None:
            self.entries: list[MemoryEntry] = []

        def list_memories(self, limit: int = 50, project_ids: list[str] | None = None) -> list[MemoryEntry]:
            del limit, project_ids
            return list(self.entries)

    store = _MutableMemoryStore()
    generator = MemoryAssociationGenerator(store, association_min_interval=2, association_max_interval=2)
    generator._searcher.search_semantic = lambda *_args, **_kwargs: []  # type: ignore[method-assign]

    assert generator.on_turn("turn one") is None
    assert generator.on_turn("turn two") is None  # empty store miss

    # Adding a memory surfaces on the very next turn (did not sleep another 2 turns).
    store.entries.append(MemoryEntry(id="mem-1", content="remembered fact", created_at=""))
    event = generator.on_turn("turn three")
    assert event is not None
    assert event.memory_id == "mem-1"
    assert generator._turns_since_last == 0

    generator._turns_since_last = 1
    generator.reset()
    assert generator._turns_since_last == 0


def test_ensure_user_skills_dir_atomic_staging_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#73: mid-copy OSError cleans staging dir and leaves dest nonexistent so retry succeeds."""
    destination = tmp_path / "skills"
    original_copy2 = shutil.copy2

    def _failing_copy2(src, dst, *args, **kwargs):
        del src, dst, args, kwargs
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copy2", _failing_copy2)
    fallback_dir = ensure_user_skills_dir(destination)
    assert fallback_dir != destination
    assert not destination.exists()
    assert list(tmp_path.glob(".skills.staging-*")) == []

    monkeypatch.setattr(shutil, "copy2", original_copy2)
    seeded_dir = ensure_user_skills_dir(destination)
    assert seeded_dir == destination
    assert destination.is_dir()
