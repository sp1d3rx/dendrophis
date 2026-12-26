"""Tests for context compaction."""

import json

import pytest

from dendrophis.config.schema import DendrophisConfig, LLMConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import ReasoningDeltaEvent, TextDeltaEvent
from dendrophis.llm.compactor import (
    MAX_COMPACTION_ROUNDS,
    SUMMARY_PROMPT,
    TAIL_MSG_MAX_CHARS,
    _choose_tail_end,
    _messages_to_text,
    _prune_tool_stub,
    _shrink_tool_content,
    compact,
    prune,
)

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
]


def test_messages_to_text_excludes_system_and_raw_read_bodies() -> None:
    file_read_payload = json.dumps({"type": "file", "path": "src/model.py", "content": "RAW_FILE_BODY_SECRET"})
    unchanged_stub_payload = json.dumps({"status": "unchanged_since_last_read", "path": "src/model.py"})
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "system", "content": "system instructions that should be omitted"},
        {"role": "tool", "name": "read", "content": file_read_payload},
        {"role": "tool", "name": "read", "content": unchanged_stub_payload},
        {"role": "assistant", "content": "Hi there"},
        {"role": "user", "content": "Thanks"},
    ]
    text = _messages_to_text(messages)
    assert "system instructions that should be omitted" not in text
    assert "RAW_FILE_BODY_SECRET" not in text
    assert "unchanged_since_last_read" not in text
    assert "[TOOL:read] path=src/model.py" in text
    assert "Hello" in text
    assert "Hi there" in text
    assert "Thanks" in text


def test_messages_to_text_retains_verifiable_tool_outcomes_and_tail_metrics() -> None:
    long_training_stdout = "epoch=1 loss=0.95\n" + ("progress_line\n" * 200) + "FINAL val_score=0.842 passed=18/18"
    bash_payload = json.dumps({"success": True, "returncode": 0, "stdout": long_training_stdout, "stderr": ""})
    error_payload = json.dumps({"error": "old_string not found in solver.py"})
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "function": {"name": "bash", "arguments": '{"command": "pytest -q"}'}},
            ],
        },
        {"role": "tool", "name": "bash", "tool_call_id": "call_1", "content": bash_payload},
        {"role": "tool", "name": "edit", "tool_call_id": "call_2", "content": error_payload},
    ]
    text = _messages_to_text(messages)
    assert "Tool calls: bash(" in text
    assert "returncode=0" in text
    assert "epoch=1 loss=0.95" in text
    assert "FINAL val_score=0.842 passed=18/18" in text
    assert "[TOOL:edit ERROR]" in text
    assert "old_string not found in solver.py" in text


def test_summary_prompt_is_arex_friendly() -> None:
    assert "propose -> measure -> reflect -> revise" in SUMMARY_PROMPT
    assert "Verifiable Feedback & Metrics" in SUMMARY_PROMPT
    assert "Attempted Hypotheses & Dead-Ends" in SUMMARY_PROMPT
    assert "best result achieved so far" in SUMMARY_PROMPT


def test_summary_prompt_has_fixed_output_template() -> None:
    """A fixed template keeps the summary structure stable across compactions,
    so a later compaction can reliably merge into the prior summary."""
    assert "Output EXACTLY this template" in SUMMARY_PROMPT
    for header in (
        "## Objective & Constraints",
        "## Working State & Edits",
        "## Verifiable Feedback & Metrics",
        "## Attempted Hypotheses & Dead-Ends",
        "## Open Issues & Next Plan",
    ):
        assert header in SUMMARY_PROMPT
    assert "MERGE" in SUMMARY_PROMPT


def test_messages_to_text_labels_prior_summary_and_caps_total_chars() -> None:
    prior_summary = {"role": "assistant", "content": "[Context summary — earlier conversation compacted]\n\nold state"}
    messages = [prior_summary] + [{"role": "user", "content": f"msg {i} " + "y" * 500} for i in range(20)]
    text = _messages_to_text(messages)
    assert "[PRIOR CONTEXT SUMMARY]" in text
    assert "[ASSISTANT]" not in text

    capped = _messages_to_text(messages, max_chars=2000)
    assert "omitted from this summary input" in capped
    assert "msg 19" in capped  # newest blocks are kept
    assert "msg 0" not in capped  # oldest blocks are dropped first


def test_choose_tail_end_stops_at_token_budget() -> None:
    """The kept tail is bounded by tokens, not just by message count."""
    messages: list[dict] = [{"role": "user", "content": "u"}]
    messages += [{"role": "tool", "name": "read", "content": "z" * 40_000} for _ in range(6)]
    messages.append({"role": "assistant", "content": "a"})
    end = _choose_tail_end(messages, start=1, context_limit=128_000, budget_pct=0.05, min_msgs=2)
    assert end == len(messages) - 2  # assistant + one big tool, not all six tools


def test_messages_to_text_handles_malformed_messages() -> None:
    messages = [
        None,
        {"role": "user"},
        {"content": "no role"},
        {"role": "assistant", "content": ["text", {"text": "list content"}]},
        {"role": "user", "content": 123},
        {"role": "user", "content": "x" * 20000},
    ]
    text = _messages_to_text(messages)
    assert "no role" in text
    assert "list content" in text
    assert "123" in text
    assert text.count("x") == 10001  # 10000 kept + 1 in "[truncated]"
    assert "[truncated]" in text


@pytest.mark.anyio
async def test_compact_ignores_reasoning_deltas() -> None:
    """Reasoning/thinking tokens must not leak into the compacted summary."""

    class FakeLLM:
        async def stream_chat(self, messages, tools=None):
            yield ReasoningDeltaEvent(delta="The user wants me to summarize...")
            yield TextDeltaEvent(delta="Final summary text.")

    config = DendrophisConfig()
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        *[
            {"role": role, "content": content}
            for i in range(8)
            for role, content in [("user", f"u{i}"), ("assistant", f"a{i}")]
        ],
    ]

    result = await compact(context, FakeLLM())

    assert result["compacted"] is True
    summary_msgs = [
        message
        for message in context.messages
        if isinstance(message.get("content"), str) and message["content"].startswith("[Context summary")
    ]
    assert len(summary_msgs) == 1
    assert summary_msgs[0]["role"] == "assistant"
    assert "The user wants me to summarize" not in summary_msgs[0]["content"]
    assert "Final summary text" in summary_msgs[0]["content"]


@pytest.mark.anyio
async def test_compact_short_history() -> None:
    """Test compaction with a short history to verify dynamic tail_count scaling."""

    class FakeLLM:
        async def stream_chat(self, messages, tools=None):
            yield TextDeltaEvent(delta="Compacted summary.")

    config = DendrophisConfig()
    context = ContextManager(config)
    # Total of 6 messages (3 turns). TAIL_TURNS * 2 = 12, so this history is short.
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "how are you?"},
        {"role": "assistant", "content": "good"},
        {"role": "user", "content": "last user message"},
    ]

    result = await compact(context, FakeLLM())

    assert result["compacted"] is True
    # Verify that the history was compacted
    assert result["messages_compacted"] > 0
    assert any(
        isinstance(message.get("content"), str) and "Compacted summary." in message["content"]
        for message in context.messages
    )


@pytest.mark.anyio
async def test_compact_pins_original_user_message() -> None:
    """The first user message (the session objective) survives compaction verbatim."""

    class FakeLLM:
        async def stream_chat(self, messages, tools=None):
            yield TextDeltaEvent(delta="summary")

    config = DendrophisConfig()
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "ORIGINAL OBJECTIVE: fix the parser"},
        *[{"role": role, "content": f"m{i}"} for i in range(10) for role in ("user", "assistant")],
    ]

    result = await compact(context, FakeLLM())

    assert result["compacted"] is True
    assert context.messages[1] == {"role": "user", "content": "ORIGINAL OBJECTIVE: fix the parser"}


@pytest.mark.anyio
async def test_compact_shrinks_oversized_tail_messages() -> None:
    """Huge tool results in the kept tail are truncated in place so they cannot
    pin most of the context and force a re-compaction every few tool calls."""

    class FakeLLM:
        async def stream_chat(self, messages, tools=None):
            yield TextDeltaEvent(delta="compact summary")

    config = DendrophisConfig()
    context = ContextManager(config)
    big_read = json.dumps({"type": "file", "path": "big.txt", "content": "z" * 100_000})
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "objective"},
        {"role": "user", "content": "step 1"},
        {"role": "assistant", "content": "reading"},
        {"role": "user", "content": "step 2"},
        {"role": "assistant", "content": "reading more"},
        {"role": "user", "content": "step 3"},
        {"role": "assistant", "content": "reading again"},
        {"role": "tool", "name": "read", "tool_call_id": "c1", "content": big_read},
        {"role": "tool", "name": "read", "tool_call_id": "c2", "content": big_read},
        {"role": "tool", "name": "read", "tool_call_id": "c3", "content": big_read},
        {"role": "assistant", "content": "done reading"},
    ]
    context.recalculate_tokens()
    before = context.token_count

    result = await compact(context, FakeLLM())

    assert result["compacted"] is True
    assert context.token_count < before // 2
    tail_tool_messages = [
        message for message in context.messages if message.get("role") == "tool" and message.get("name") == "read"
    ]
    assert tail_tool_messages, "the big reads should still be in the kept tail"
    for tool_message in tail_tool_messages:
        payload = json.loads(tool_message["content"])
        assert len(payload["content"]) <= TAIL_MSG_MAX_CHARS + 100
        assert "middle truncated" in payload["content"]


@pytest.mark.anyio
async def test_compact_repeats_rounds_until_below_threshold() -> None:
    """If one pass cannot get under the threshold (tail alone is too big), the next
    pass uses a smaller tail instead of leaving the context at the limit."""

    calls = 0

    class FakeLLM:
        async def stream_chat(self, messages, tools=None):
            nonlocal calls
            calls += 1
            yield TextDeltaEvent(delta=f"summary {calls}")

    config = DendrophisConfig(llm=LLMConfig(context_limit=200, compaction_threshold=0.5))
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "objective"},
        *[
            {"role": role, "content": "x" * 400}  # ~100 tokens each
            for _ in range(12)
            for role in ("user", "assistant")
        ],
    ]
    context.recalculate_tokens()
    assert context.needs_compaction()

    result = await compact(context, FakeLLM())

    assert result["compacted"] is True
    assert calls > 1, "expected multiple compaction rounds while still over threshold"
    assert calls <= MAX_COMPACTION_ROUNDS
    # The pinned objective is still the first non-system message.
    assert context.messages[1] == {"role": "user", "content": "objective"}


def test_prune_tool_stub_formats() -> None:
    error_payload = json.dumps({"error": "old_string not found in solver.py: line 42"})
    stub, path = _prune_tool_stub({"name": "edit"}, error_payload)
    assert stub.startswith("[TOOL:edit ERROR] old_string not found in solver.py")
    assert "details pruned" in stub
    assert path is None

    stub, path = _prune_tool_stub(
        {"name": "read"}, json.dumps({"type": "file", "path": "a.py", "content": "x" * 999, "total_lines": 42})
    )
    assert stub == "[TOOL:read] path=a.py (42 lines pruned — re-read to view)"
    assert path == "a.py"

    stub, _ = _prune_tool_stub({"name": "bash"}, json.dumps({"returncode": 1, "stdout": "y" * 500, "stderr": "boom"}))
    assert stub.startswith("[TOOL:bash] returncode=1")
    assert "500 chars pruned" in stub

    # non-JSON falls back to the first line; already-stubbed passes through
    stub, _ = _prune_tool_stub({"name": "bash"}, "line one\n" + "y" * 5000)
    assert stub.startswith("[TOOL:bash] line one")
    assert "chars pruned" in stub
    already = "[TOOL:read] path=x (pruned)"
    assert _prune_tool_stub({"name": "read"}, already)[0] == already


def test_shrink_tool_content_recurses_into_nested_fields() -> None:
    """execute_code-style results nest huge payloads in local_variables — the
    shrinker must truncate oversized strings at any depth, not just top-level keys."""
    payload = {
        "success": True,
        "stdout": "s" * 100,
        "local_variables": {"doc": "d" * 100_000, "seg": "e" * 50_000, "n": 5, "tags": ["a", "b"]},
    }
    shrunk = _shrink_tool_content(json.dumps(payload), TAIL_MSG_MAX_CHARS)
    parsed = json.loads(shrunk)
    assert len(parsed["local_variables"]["doc"]) <= TAIL_MSG_MAX_CHARS + 100
    assert "middle truncated" in parsed["local_variables"]["doc"]
    assert len(parsed["local_variables"]["seg"]) <= TAIL_MSG_MAX_CHARS + 100
    # small values keep their types
    assert parsed["local_variables"]["n"] == 5
    assert parsed["local_variables"]["tags"] == ["a", "b"]
    assert parsed["stdout"] == "s" * 100


def test_prune_stubs_old_tool_outputs_and_strips_old_reasoning() -> None:
    config = DendrophisConfig()
    context = ContextManager(config)
    big_read = json.dumps({"type": "file", "path": "big.txt", "content": "z" * 50_000, "total_lines": 2000})
    bash_out = json.dumps({"returncode": 1, "stdout": "x" * 30_000, "stderr": "boom"})
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "objective"},
        {"role": "assistant", "content": "old thinking", "reasoning_content": "hmm " * 500},
        {"role": "tool", "name": "read", "tool_call_id": "c1", "content": big_read},
        {"role": "tool", "name": "bash", "tool_call_id": "c2", "content": bash_out},
        *[{"role": "user", "content": f"recent {i}"} for i in range(16)],
    ]
    context._read_file_hashes["big.txt"] = "deadbeef"
    context.recalculate_tokens()
    before = context.token_count

    stats = prune(context)

    assert stats["reasoning_stripped"] == 1
    assert stats["tool_results_stubbed"] == 2
    assert stats["tokens_reclaimed"] > 0
    assert context.token_count < before
    assert "reasoning_content" not in context.messages[2]
    assert context.messages[3]["content"].startswith("[TOOL:read] path=big.txt")
    assert context.messages[4]["content"].startswith("[TOOL:bash] returncode=1")
    # dedup hash for the pruned read was invalidated so a re-read returns full content
    assert "big.txt" not in context._read_file_hashes
    # recent window and pinned objective untouched
    assert context.messages[-1]["content"] == "recent 15"
    assert context.messages[1]["content"] == "objective"
    # idempotent
    stats2 = prune(context)
    assert stats2["tokens_reclaimed"] == 0
    assert stats2["tool_results_stubbed"] == 0
    assert stats2["reasoning_stripped"] == 0


def test_prune_noop_does_not_recount_context() -> None:
    """A no-op prune must not re-encode the whole context.

    prune() runs at the top of every turn-loop iteration above the prune
    threshold; a full recount there measured ~21us/KB (~9ms per tool-call
    iteration at a 128k limit) even when nothing changed.
    """
    config = DendrophisConfig()
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "objective"},
        *[{"role": "user", "content": f"recent {i}"} for i in range(20)],
    ]
    context.recalculate_tokens()
    before = context.token_count

    recount_calls: list[int] = []
    original_recount = context.recalculate_tokens

    def spy() -> None:
        recount_calls.append(1)
        original_recount()

    context.recalculate_tokens = spy  # type: ignore[method-assign]

    stats = prune(context)

    assert stats["tokens_reclaimed"] == 0
    assert stats["reasoning_stripped"] == 0
    assert stats["tool_results_stubbed"] == 0
    assert context.token_count == before
    assert recount_calls == []


def test_prune_adjusts_token_count_incrementally() -> None:
    """A changing prune adjusts token_count from the mutated messages only."""
    config = DendrophisConfig()
    context = ContextManager(config)
    big_read = json.dumps({"type": "file", "path": "big.txt", "content": "z" * 50_000, "total_lines": 2000})
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "objective"},
        {"role": "assistant", "content": "old", "reasoning_content": "hmm " * 500},
        {"role": "tool", "name": "read", "tool_call_id": "c1", "content": big_read},
        *[{"role": "user", "content": f"recent {i}"} for i in range(16)],
    ]
    context.recalculate_tokens()
    before = context.token_count

    recount_calls: list[int] = []
    original_recount = context.recalculate_tokens

    def spy() -> None:
        recount_calls.append(1)
        original_recount()

    context.recalculate_tokens = spy  # type: ignore[method-assign]

    stats = prune(context)

    assert stats["tokens_reclaimed"] > 0
    assert context.token_count == before - stats["tokens_reclaimed"]
    assert recount_calls == []


@pytest.mark.anyio
async def test_compact_clears_read_hashes_even_if_later_round_fails() -> None:
    """If round 1 compacts context.messages and round 2 fails, read hashes must not remain stale."""
    from dendrophis.events import ErrorEvent

    call_count = 0

    class FailOnSecondRoundLLM:
        async def stream_chat(self, messages, tools=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                yield TextDeltaEvent(delta="round 1 summary")
            else:
                yield ErrorEvent(message="upstream failure on round 2")

    config = DendrophisConfig(llm=LLMConfig(context_limit=200, compaction_threshold=0.5))
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "objective"},
        *[{"role": role, "content": "x" * 400} for _turn_index in range(12) for role in ("user", "assistant")],
    ]
    context._read_file_hashes["/tmp/compacted.py"] = "stale_hash"
    context.recalculate_tokens()

    with pytest.raises(RuntimeError, match="upstream failure on round 2"):
        await compact(context, FailOnSecondRoundLLM())

    assert call_count == 2
    assert context._read_file_hashes == {}


def test_prune_invalidates_raw_read_hashes_for_non_file_read_tools() -> None:
    """Pruning a glob/list_dir tool result must clear _raw_read_hashes so re-running returns fresh output."""
    config = DendrophisConfig()
    context = ContextManager(config)
    glob_output = json.dumps({"files": [f"file_{file_index}.py" for file_index in range(40)], "count": 40})
    context.append_user("objective")
    context.append_assistant("searching")
    context.append_tool_result("call_glob_1", "glob", glob_output)
    for turn_index in range(16):
        context.append_user(f"recent {turn_index}")

    assert context._raw_read_hashes

    stats = prune(context)
    assert stats["tool_results_stubbed"] == 1
    assert context._raw_read_hashes == {}

    context.append_tool_result("call_glob_2", "glob", glob_output)
    assert "unchanged_since_last_read" not in context.messages[-1]["content"]


def test_prune_watermark_skips_already_pruned_prefix_and_resets_on_edit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated prune() calls must skip already-pruned prefix messages until context mutates structurally."""
    import dendrophis.llm.compactor as compactor_module

    config = DendrophisConfig()
    context = ContextManager(config)
    context.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "objective"},
        *[
            {"role": "tool", "name": "bash", "tool_call_id": f"call_{idx}", "content": json.dumps({"returncode": 0})}
            for idx in range(20)
        ],
        *[{"role": "user", "content": f"recent {idx}"} for idx in range(16)],
    ]
    context.recalculate_tokens()

    stub_calls = 0
    real_stub = compactor_module._prune_tool_stub

    def counting_stub(message_dict: dict, raw_content: str) -> tuple[str, str | None]:
        nonlocal stub_calls
        stub_calls += 1
        return real_stub(message_dict, raw_content)

    monkeypatch.setattr(compactor_module, "_prune_tool_stub", counting_stub)

    first_stats = prune(context)
    assert first_stats["tool_results_stubbed"] == 20
    assert stub_calls == 20

    stub_calls = 0
    second_stats = prune(context)
    assert second_stats["tool_results_stubbed"] == 0
    assert stub_calls == 0

    context.append_user("new recent turn")
    stub_calls = 0
    third_stats = prune(context)
    assert third_stats["tool_results_stubbed"] == 0
    assert stub_calls == 0

    context.reset_prune_watermark()
    context.messages[2]["content"] = json.dumps({"returncode": 1, "stdout": "re-inserted"})
    fourth_stats = prune(context)
    assert fourth_stats["tool_results_stubbed"] == 1
