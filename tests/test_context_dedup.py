import json

import pytest

from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.manager import ContextManager, _normalized_dedup_path

pytestmark = [
        pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
]


@pytest.mark.tier1
def test_context_manager_file_deduplication() -> None:
    config = DendrophisConfig()
    context = ContextManager(config=config)

    # 1. Read first file: "file1.py" with content "print('hello')"
    result1 = '{"type": "file", "path": "file1.py", "content": "print(\'hello\')"}'
    context.append_tool_result("call1", "read", result1)
    assert len(context.messages) == 2

    # 2. Read second file: "file2.py" with identical content "print('hello')"
    # Since it's a different file path, it should NOT be deduped
    result2 = '{"type": "file", "path": "file2.py", "content": "print(\'hello\')"}'
    context.append_tool_result("call2", "read", result2)
    assert len(context.messages) == 3

    # 3. Read first file: "file1.py" again with unchanged content
    # Must append a compact stub tool message (so call3 is never orphaned) rather than repeating content
    context.append_tool_result("call3", "read", result1)
    assert len(context.messages) == 4
    stub_message = context.messages[-1]
    assert stub_message["role"] == "tool"
    assert stub_message["tool_call_id"] == "call3"
    stub_payload = json.loads(stub_message["content"])
    assert stub_payload == {"status": "unchanged_since_last_read", "path": "file1.py"}
    assert "print('hello')" not in stub_message["content"]

    # 4. Read first file: "file1.py" again with modified content
    # This should NOT be deduped since the hash has changed
    result1_modified = '{"type": "file", "path": "file1.py", "content": "print(\'hello world\')"}'
    context.append_tool_result("call4", "read", result1_modified)
    assert len(context.messages) == 5
    assert "print('hello world')" in context.messages[-1]["content"]


@pytest.mark.tier2
def test_context_manager_invalidates_read_hash_on_file_mutation() -> None:
    config = DendrophisConfig()
    context = ContextManager(config=config)

    original_read = '{"type": "file", "path": "solver.py", "content": "score = 1"}'
    context.append_tool_result("call_read_1", "read", original_read)

    # Mutate solver.py via edit, then revert back to original content without intermediate read
    context.append_tool_result("call_edit_1", "edit", '{"success": true, "file_path": "solver.py"}')
    context.append_tool_result("call_read_2", "read", original_read)

    last_message = context.messages[-1]
    assert last_message["tool_call_id"] == "call_read_2"
    assert "score = 1" in last_message["content"]


@pytest.mark.tier1
def test_context_manager_capping() -> None:
    config = DendrophisConfig()
    context = ContextManager(config=config)

    # Add 502 unique file reads to exceed the cap
    for index in range(502):
        result = f'{{"type": "file", "path": "file_{index}.py", "content": "print({index})"}}'
        context.append_tool_result(f"call_{index}", "read", result)

    # Check that the dict size is capped at 500 (keys are normalized absolute paths)
    assert len(context._read_file_hashes) == 500

    # Check that the oldest file ("file_0.py") was evicted
    assert _normalized_dedup_path("file_0.py") not in context._read_file_hashes

    # Check that newer files are still present
    assert _normalized_dedup_path("file_501.py") in context._read_file_hashes


@pytest.mark.tier2
def test_read_dedup_path_spelling_variants_share_one_hash() -> None:
    """A read under './x.py' and one under the absolute path of x.py dedup together."""
    import os

    config = DendrophisConfig()
    context = ContextManager(config=config)

    relative_path = "solver.py"
    absolute_path = os.path.join(os.getcwd(), relative_path)
    read_payload = json.dumps({"type": "file", "path": relative_path, "content": "score = 1"})

    context.append_tool_result("call_rel", "read", read_payload)
    absolute_payload = json.dumps({"type": "file", "path": absolute_path, "content": "score = 1"})
    context.append_tool_result("call_abs", "read", absolute_payload)

    # Same file, same content, different spelling -> stubbed, not re-served in full.
    assert json.loads(context.messages[-1]["content"])["status"] == "unchanged_since_last_read"


@pytest.mark.tier2
def test_mutation_invalidates_read_hash_via_relative_path() -> None:
    """An edit issued as './x.py' invalidates the hash stored under 'x.py'."""
    config = DendrophisConfig()
    context = ContextManager(config=config)

    original_read = json.dumps({"type": "file", "path": "solver.py", "content": "score = 1"})
    context.append_tool_result("call_read_1", "read", original_read)
    context.append_tool_result("call_edit_1", "edit", json.dumps({"success": True, "file_path": "./solver.py"}))
    context.append_tool_result("call_read_2", "read", original_read)

    assert "score = 1" in context.messages[-1]["content"]


@pytest.mark.tier1
def test_insert_system_after_prompt_rebases_indexes() -> None:
    """Insertion at index 1 must not leave stale positional indexes behind."""
    config = DendrophisConfig()
    context = ContextManager(config=config)

    context.append_user("first question")  # turn 1 -> message index 1
    context.append_assistant("answer")
    context.insert_system_after_prompt("[Primer manifest]")  # lands at index 1

    # The turn map must still point at the surviving user message (now index 2).
    assert context._turn_to_index[1] == 2
    assert context.messages[context._turn_to_index[1]]["role"] == "user"


@pytest.mark.tier2
def test_remove_messages_with_prefix_rebases_indexes() -> None:
    """Prefix removal shifts later positions up and rebuilds the turn map."""
    config = DendrophisConfig()
    context = ContextManager(config=config)

    context.append_user("first question")  # turn 1
    context.insert_system_after_prompt("[Primer manifest v1]")
    context.append_user("second question")  # turn 2

    removed = context.remove_messages_with_prefix("[Primer manifest")
    assert removed == 1
    assert context._turn_count == 2
    # Both user messages still resolve to their actual positions.
    user_indexes = [index for index, message in enumerate(context.messages) if message["role"] == "user"]
    assert [context._turn_to_index[turn] for turn in (1, 2)] == user_indexes


@pytest.mark.tier2
def test_replace_last_assistant_skips_tool_call_turns() -> None:
    """An assistant turn with tool_calls is never overridden (pairing invariant)."""
    config = DendrophisConfig()
    context = ContextManager(config=config)

    context.append_user("read the file")
    context.append_assistant(
        "Reading.",
        tool_calls=[{"function": {"name": "read", "arguments": "{}"}, "id": "call_1"}],
    )

    assert context.replace_last_assistant("replacement") is False
    # The tool_calls survived intact.
    assert context.messages[-1]["tool_calls"] is not None


@pytest.mark.tier2
def test_merge_last_turns_skips_empty_merge() -> None:
    """Two empty assistant turns must not merge into an empty assistant message."""
    config = DendrophisConfig()
    context = ContextManager(config=config)

    context.append_user("user text")
    context.append_assistant("")
    context.append_user("nudge text")
    context.append_assistant("")
    before = len(context.messages)

    context.merge_last_turns()
    assert len(context.messages) == before


@pytest.mark.tier2
def test_merge_last_turns_collapses_nudge() -> None:
    config = DendrophisConfig()
    context = ContextManager(config=config)

    # Simulate: assistant turn 1 (intent, no tool call) -> nudge user msg -> assistant turn 2
    context.append_user("user: read the file")
    context.append_assistant("Let me read the file first.")
    context.append_user(
        "You described an action but did not call a tool. "
        "Proceed with the tool call now, or state clearly that you are finished."
    )
    context.append_assistant("I'll read the file now.")

    before = len(context.messages)
    context.merge_last_turns()

    # Nudge user message removed, two assistant turns merged into one: -2 messages
    assert len(context.messages) == before - 2
    roles = [m["role"] for m in context.messages]
    assert roles == ["system", "user", "assistant"]
    merged = context.messages[-1]
    assert "Let me read the file first." in merged["content"]
    assert "I'll read the file now." in merged["content"]


@pytest.mark.tier2
def test_merge_last_turns_keeps_tool_calls_from_post_nudge_turn() -> None:
    config = DendrophisConfig()
    context = ContextManager(config=config)

    context.append_user("user: read the file")
    context.append_assistant("Let me read the file first.")
    context.append_user("nudge text")
    # Post-nudge turn makes a tool call
    context.append_assistant(
        "Reading now.",
        tool_calls=[{"function": {"name": "read", "arguments": "{}"}, "id": "call_1"}],
    )

    context.merge_last_turns()

    merged = context.messages[-1]
    assert merged["role"] == "assistant"
    assert merged["tool_calls"] is not None
    assert merged["tool_calls"][0]["function"]["name"] == "read"
    assert "Let me read the file first." in merged["content"]


@pytest.mark.tier2
def test_merge_last_turns_noop_without_nudge() -> None:
    config = DendrophisConfig()
    context = ContextManager(config=config)

    context.append_user("user: hello")
    context.append_assistant("Hi there!")
    before = len(context.messages)

    # No user message sandwiched between assistant turns -> no-op
    context.merge_last_turns()
    assert len(context.messages) == before


@pytest.mark.tier2
def test_tool_policy_sets_populated_from_base_tool_metadata() -> None:
    """Dedup-policy name sets derive from BaseTool class metadata, not hardcoded tuples."""
    from dendrophis.context import manager as context_manager

    # Canonical names of the flagged built-ins must be discovered dynamically.
    assert {"read", "glob", "list_dir"} <= context_manager._READ_TOOL_NAMES
    assert {"edit", "patch", "write", "append", "edit_function"} <= context_manager._PATH_MUTATING_TOOL_NAMES
    assert {"bash", "execute_code", "invoke_subagent"} <= context_manager._BLANKET_INVALIDATING_TOOL_NAMES

    # The three policy categories are mutually exclusive per tool.
    all_policy_names = (
        context_manager._READ_TOOL_NAMES
        | context_manager._PATH_MUTATING_TOOL_NAMES
        | context_manager._BLANKET_INVALIDATING_TOOL_NAMES
    )
    assert len(all_policy_names) == (
        len(context_manager._READ_TOOL_NAMES)
        + len(context_manager._PATH_MUTATING_TOOL_NAMES)
        + len(context_manager._BLANKET_INVALIDATING_TOOL_NAMES)
    )


@pytest.mark.tier2
def test_remove_messages_with_prefix_invalidates_removed_file_block() -> None:
    """Removing a message that owns a tracked FileBlock must unmark it rather than pointing at a neighbor."""
    config = DendrophisConfig()
    context = ContextManager(config)

    context.append_file("target.py", "print('hello')")
    context.append_user("follow-up question")
    tracked_index = context.get_file_tracker().get_file_message_index("target.py")
    assert tracked_index >= 0
    context.get_file_tracker().mark_cacheable("target.py")

    message_prefix = context.messages[tracked_index]["content"][:20]
    removed_count = context.remove_messages_with_prefix(message_prefix)
    assert removed_count == 1
    assert context.get_file_tracker().get_file_message_index("target.py") == -1
    assert "target.py" not in context.get_file_tracker().list_cached_files()


@pytest.mark.tier2
def test_context_manager_pop_cache_control_append_turn_and_intervening_system_merge() -> None:
    """pop_last_user ignores cache_control mismatch, append_file records post-increment turn,
    update_file_caches/invalidate_file_cache tolerate None indexes, and merge_last_turns
    handles intervening system messages."""
    config = DendrophisConfig()
    config.caching.enabled = True
    config.caching.tier2_file_blocks = True
    context = ContextManager(config)

    # pop_last_user still pops transcript when messages[-1] carries cache_control
    context.append_user("nudge candidate")
    context.messages[-1]["cache_control"] = {"type": "ephemeral"}
    assert context.pop_last_user() is True
    assert not any("nudge candidate" in str(message.get("content", "")) for message in context.messages)
    assert not any("nudge candidate" in str(message.get("content", "")) for message in context.transcript)

    # append_file tracks the post-increment turn count
    context.append_file("alpha.py", "value = 1\n")
    alpha_block = context.get_file_tracker()._files["alpha.py"]
    assert alpha_block.turn_added == context.get_turn_count()

    # None message index must not raise TypeError
    context.get_file_tracker().get_file_message_index = lambda _path: None  # type: ignore[method-assign]
    context.update_file_caches()
    context.invalidate_file_cache("missing.py")

    # merge_last_turns collapses nudge even when a system message intervened
    context.append_assistant("Let me inspect alpha.py.")
    context.append_user("You described an action but did not call a tool.")
    context.append_system("[Memory surfaced (ID: m1): note]")
    context.append_assistant("Inspecting now.")
    context.merge_last_turns()

    roles = [message["role"] for message in context.messages]
    assert roles[-2:] == ["assistant", "system"]
    assert "Let me inspect alpha.py." in context.messages[-2]["content"]
    assert "Inspecting now." in context.messages[-2]["content"]
    assert context.messages[-1]["content"] == "[Memory surfaced (ID: m1): note]"
