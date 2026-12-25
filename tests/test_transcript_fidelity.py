"""Full-fidelity transcript tests.

The ContextManager keeps two lists: ``messages`` (the LLM working set, which
prune()/compact()/read-dedup mutate in place) and ``transcript`` (the
full-fidelity record that display, export, and persistence read from). These
tests pin the fidelity guarantee: lossy transforms never touch the transcript.
"""

from __future__ import annotations

import json
from copy import deepcopy

import pytest

from dendrophis.config.schema import DendrophisConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import TextDeltaEvent
from dendrophis.llm.compactor import compact, prune
from dendrophis.session.chat import SessionStats
from dendrophis.session.persister import SessionPersister

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_session,
]


def make_context() -> ContextManager:
    return ContextManager(DendrophisConfig())


def test_appends_mirror_full_content_to_transcript() -> None:
    context = make_context()
    context.append_user("hello there")
    context.append_assistant(
        "answer text",
        tool_calls=[{"id": "c1", "function": {"name": "bash", "arguments": "{}"}}],
        reasoning_content="thinking it through",
    )
    context.append_tool_result("c1", "bash", "full output line 1\nfull output line 2")

    transcript = context.transcript
    assert [m["role"] for m in transcript[1:]] == ["user", "assistant", "tool"]
    assert transcript[2]["reasoning_content"] == "thinking it through"
    assert transcript[2]["tool_calls"][0]["function"]["name"] == "bash"
    assert transcript[3]["content"] == "full output line 1\nfull output line 2"


def test_read_dedup_stub_does_not_touch_transcript() -> None:
    context = make_context()
    result = '{"type": "file", "path": "file1.py", "content": "print(1)"}'
    context.append_tool_result("call1", "read", result)
    context.append_tool_result("call2", "read", result)

    # Working set: second identical read collapses to a dedup stub.
    assert json.loads(context.messages[-1]["content"])["status"] == "unchanged_since_last_read"
    # Transcript: both reads keep the full original content.
    assert context.transcript[-1]["content"] == result
    assert context.transcript[-2]["content"] == result


def test_transcript_deep_copy_isolation() -> None:
    context = make_context()
    arguments = '{"cmd": 1}'
    context.append_assistant(
        "text",
        tool_calls=[{"id": "c1", "function": {"name": "bash", "arguments": arguments}}],
    )
    context.messages[-1]["content"] = "MUTATED"
    context.messages[-1]["tool_calls"][0]["function"]["arguments"] = "MUTATED"
    assert context.transcript[-1]["content"] == "text"
    assert context.transcript[-1]["tool_calls"][0]["function"]["arguments"] == arguments


def test_prune_leaves_transcript_intact() -> None:
    context = make_context()
    context.append_user("objective")
    for index in range(12):
        context.append_assistant(f"answer {index}", reasoning_content=f"reasoning {index}")
        context.append_tool_result(f"call{index}", "bash", f"output {index} " * 50)

    transcript_before = deepcopy(context.transcript)
    stats = prune(context)

    assert stats["reasoning_stripped"] > 0
    assert stats["tool_results_stubbed"] > 0
    assert context.transcript == transcript_before
    # Sanity: the working set really was stubbed.
    assert any(isinstance(m.get("content"), str) and m["content"].startswith("[TOOL:") for m in context.messages)


@pytest.mark.anyio
async def test_compact_leaves_transcript_intact() -> None:
    class FakeLLM:
        async def stream_chat(self, messages, tools=None):
            yield TextDeltaEvent(delta="Compacted summary.")

    context = make_context()
    context.append_user("objective")
    for index in range(12):
        context.append_assistant(f"answer {index}")
        context.append_tool_result(f"call{index}", "bash", f"output {index} " * 50)

    transcript_before = deepcopy(context.transcript)
    result = await compact(context, FakeLLM())

    assert result["compacted"] is True
    assert context.transcript == transcript_before
    assert any(
        isinstance(m.get("content"), str) and m["content"].startswith("[Context summary") for m in context.messages
    )
    assert not any(
        isinstance(m.get("content"), str) and m["content"].startswith("[Context summary") for m in context.transcript
    )


def test_remove_messages_with_prefix_mirrors_to_transcript() -> None:
    context = make_context()
    context.append_system("[System: Skill alpha activated] do things")
    context.append_user("hello")
    context.append_system("[System: Skill beta activated] do other things")

    removed = context.remove_messages_with_prefix("[System: Skill")

    assert removed == 2
    assert not any("Skill" in str(m.get("content")) for m in context.messages)
    assert not any("Skill" in str(m.get("content")) for m in context.transcript)


def test_replace_last_assistant_mirrors_to_transcript() -> None:
    context = make_context()
    context.append_user("question")
    context.append_assistant("old answer")

    assert context.replace_last_assistant("new answer") is True
    assert context.messages[-1]["content"] == "new answer"
    assert context.transcript[-1]["content"] == "new answer"


def test_merge_last_turns_mirrors_to_transcript() -> None:
    context = make_context()
    context.append_assistant("before nudge")
    context.append_user("continue please")
    context.append_assistant("after nudge")

    context.merge_last_turns()

    assert context.messages[-1]["role"] == "assistant"
    assert context.messages[-1]["content"] == "before nudge\n\nafter nudge"
    assert context.transcript[-1]["role"] == "assistant"
    assert context.transcript[-1]["content"] == "before nudge\n\nafter nudge"
    assert not any(m["role"] == "user" and "continue" in str(m.get("content")) for m in context.transcript[-1:])


def test_insert_system_after_prompt_mirrors_position() -> None:
    context = make_context()
    context.append_user("first user message")
    context.insert_system_after_prompt("injected block")

    assert context.messages[1]["content"] == "injected block"
    assert context.transcript[1]["content"] == "injected block"
    assert context.transcript[2]["role"] == "user"


def test_reset_clears_transcript() -> None:
    context = make_context()
    context.append_user("hello")
    context.append_assistant("answer")

    context.reset()

    assert context.transcript == deepcopy(context.messages)
    assert not any(m["role"] == "user" for m in context.transcript)


def test_persister_roundtrip_preserves_transcript(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(SessionPersister, "DEFAULT_SESSIONS_DIR", tmp_path)
    config = DendrophisConfig()
    context = make_context()
    context.append_user("hello")
    context.append_assistant(
        "",
        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}],
    )
    context.append_tool_result("c1", "bash", "full output")
    # Simulate the lossy working set (as prune() would leave it).
    context.messages[-1]["content"] = "[TOOL:bash] returncode=0, stdout 11 chars pruned"

    persister = SessionPersister(context=context, stats=SessionStats(), config=config)
    path = persister.save(session_id="abc12345")
    assert path is not None

    fresh = make_context()
    loader = SessionPersister(context=fresh, stats=SessionStats(), config=DendrophisConfig())
    summary, _, _ = loader.load(str(path))

    assert summary is not None
    # Working set restored as saved (stubbed); transcript restored full-fidelity.
    assert fresh.messages[-1]["content"] == "[TOOL:bash] returncode=0, stdout 11 chars pruned"
    assert fresh.transcript[-1]["content"] == "full output"


def test_load_legacy_file_without_transcript_falls_back(tmp_path) -> None:
    legacy_payload = {
        "session_id": "legacy123",
        "model": "some-model",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ],
    }
    path = tmp_path / "session-legacy.json"
    path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    fresh = make_context()
    loader = SessionPersister(context=fresh, stats=SessionStats(), config=DendrophisConfig())
    summary, _, _ = loader.load(str(path))

    assert summary is not None
    assert [m["content"] for m in fresh.transcript] == ["hi", "yo"]
    # Fallback is a deep copy: later working-set mutation cannot corrupt it.
    fresh.messages[0]["content"] = "MUTATED"
    assert fresh.transcript[0]["content"] == "hi"
