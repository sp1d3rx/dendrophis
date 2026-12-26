"""Auto-compaction must fire MID-LOOP, not only at turn start.

Regressions covered:
1. A long agentic turn (stream -> tool calls -> tool results -> repeat) that
   pushes context past compaction_threshold between iterations must trigger
   compaction at the top of the next loop iteration.
2. If compaction keeps failing, a breaker caps attempts at 3 per turn instead
   of retrying every iteration.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dendrophis.config.schema import DendrophisConfig, LLMConfig
from dendrophis.context.manager import ContextManager
from dendrophis.events import (
    ContextUpdatedEvent,
    ErrorEvent,
    ToolCall,
    TurnResult,
)
from dendrophis.session.chat import ChatOrchestrator

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_context,
    pytest.mark.subsystem_events,
]
THRESHOLD_TOKENS = 850


class _Recorder:
    """Event-bus stub that records published events in order."""

    def __init__(self) -> None:
        self.events: list = []

    def publish(self, event) -> None:
        self.events.append(event)


class _FakeContext:
    """Minimal ContextManager stand-in whose context 'fills up' after a tool result.

    Token math: start at 100; +10 per user/assistant message; +900 per tool
    result. So after the first tool round, token_count = 100 + 10 + 10 + 900
    = 1020 >= THRESHOLD_TOKENS and needs_compaction() flips to True.
    """

    def __init__(self) -> None:
        self.messages: list[dict] = [{"role": "system", "content": "sys"}]
        self.token_count = 100
        self._turn_count = 0

    def append_user(self, text: str, images=None) -> None:
        self.messages.append({"role": "user", "content": text})
        self.token_count += 10
        self._turn_count += 1

    def append_system(self, text: str) -> None:
        self.messages.append({"role": "system", "content": text})
        self.token_count += 10

    def append_assistant(self, content: str, tool_calls=None, reasoning_content: str | None = None) -> None:
        self.messages.append({"role": "assistant", "content": content})
        self.token_count += 10

    def append_tool_result(self, tool_call_id: str, name: str, content: str) -> None:
        self.messages.append({"role": "tool", "tool_call_id": tool_call_id, "name": name, "content": content})
        self.token_count += 900

    def get_messages_for_api(self) -> list[dict]:
        return list(self.messages)

    def get_turn_count(self) -> int:
        return self._turn_count

    def needs_compaction(self) -> bool:
        return self.token_count >= THRESHOLD_TOKENS

    @property
    def token_pct(self) -> float:
        return self.token_count / 1_000

    def recalculate_tokens(self) -> None:
        pass  # token_count is driven manually in these tests

    def invalidate_pruned_reads(self, paths) -> None:
        pass


class _FakeExecutor:
    async def execute(self, tool_calls):
        return [SimpleNamespace(tool_call_id=call.id, name=call.name, content='{"ok": true}') for call in tool_calls]


class _FillingLLM:
    """Yields `tool_rounds` tool-call turns, then a final stop turn."""

    def __init__(self, tool_rounds: int) -> None:
        self.tool_rounds = tool_rounds
        self.calls = 0

    async def stream_chat(self, messages, tools=None, enable_cache_control=False):
        self.calls += 1
        if self.calls <= self.tool_rounds:
            yield TurnResult(
                text="",
                reasoning="",
                tool_calls=[ToolCall(index=0, id="call_1", name="read", arguments='{"path": "x"}')],
                finish_reason="tool_calls",
            )
        else:
            yield TurnResult(text="done", reasoning="", tool_calls=[], finish_reason="stop")


def _config() -> DendrophisConfig:
    cfg = DendrophisConfig(llm=LLMConfig(model="test-model", base_url="http://127.0.0.1:9/v1", api_key="k"))
    cfg.caching.enabled = False  # skip understanding / file-cache side paths
    return cfg


def _orchestrator(
    recorder: _Recorder,
    context,
    llm,
    compactor,
    config: DendrophisConfig | None = None,
) -> ChatOrchestrator:
    return ChatOrchestrator(
        context=context,
        llm=llm,
        stats=MagicMock(),
        config=config or _config(),
        event_bus=recorder,
        understanding_detector=None,
        tool_registry=None,
        tool_executor_session=_FakeExecutor(),
        skill_manager=None,
        compactor=compactor,
    )


@pytest.mark.anyio
async def test_auto_compaction_fires_mid_loop() -> None:
    """Context that fills past the threshold during a tool round must be compacted."""
    recorder = _Recorder()
    context = _FakeContext()
    llm = _FillingLLM(tool_rounds=1)

    compactor_calls = 0

    async def compactor(ctx, llm_client, enable_caching=False) -> dict:
        nonlocal compactor_calls
        compactor_calls += 1
        ctx.token_count = 100  # simulate successful compaction freeing tokens
        return {"compacted": True, "messages_compacted": 5, "kept_recent": 2}

    orchestrator = _orchestrator(recorder, context, llm, compactor)
    await orchestrator.send_message("go")

    assert compactor_calls == 1, "compaction must fire mid-loop when the threshold is crossed"
    assert context.token_count < THRESHOLD_TOKENS
    # A ContextUpdatedEvent must be emitted after the mid-loop compaction so the UI can refresh.
    assert any(isinstance(e, ContextUpdatedEvent) for e in recorder.events)
    assert not any(isinstance(e, ErrorEvent) for e in recorder.events)


@pytest.mark.anyio
async def test_auto_compaction_breaker_caps_failures() -> None:
    """A persistently failing compactor must not be retried on every loop iteration."""
    recorder = _Recorder()
    context = _FakeContext()
    llm = _FillingLLM(tool_rounds=5)  # long agentic turn: 6 loop iterations

    compactor_calls = 0

    async def failing_compactor(ctx, llm_client, enable_caching=False) -> dict:
        nonlocal compactor_calls
        compactor_calls += 1
        raise RuntimeError("summary LLM exploded")

    orchestrator = _orchestrator(recorder, context, llm, failing_compactor)
    await orchestrator.send_message("go")

    assert compactor_calls == 3, f"breaker must cap attempts at 3, got {compactor_calls}"
    failures = [e for e in recorder.events if isinstance(e, ErrorEvent) and "compaction" in e.message]
    assert len(failures) == 3


@pytest.mark.anyio
async def test_pruning_pass_runs_before_compaction_and_can_avert_it() -> None:
    """The deterministic prune runs at the prune threshold, before the compaction
    threshold; if pruning alone brings context back under compaction_threshold,
    no LLM compaction fires."""
    recorder = _Recorder()
    cfg = _config()
    cfg.llm.context_limit = 1_000
    cfg.llm.compaction_threshold = 0.85
    context = ContextManager(cfg)
    context.append_user("go")
    context.append_assistant("running tests")
    context.append_tool_result("c1", "bash", json.dumps({"returncode": 0, "stdout": "x" * 20_000, "stderr": ""}))
    # push the big tool result out of the prune-protected recent window
    for i in range(20):
        context.append_user(f"note {i}")
        context.append_assistant(f"ack {i}")
    assert context.needs_compaction()  # ~5k tokens vs 850 threshold

    llm = _FillingLLM(tool_rounds=0)
    compactor_calls = 0

    async def compactor(ctx, llm_client, enable_caching=False) -> dict:
        nonlocal compactor_calls
        compactor_calls += 1
        return {"compacted": True}

    orchestrator = _orchestrator(recorder, context, llm, compactor, config=cfg)
    await orchestrator.send_message("again")

    assert compactor_calls == 0, "pruning alone should have brought context under the compaction threshold"
    tool_msgs = [m for m in context.messages if m.get("role") == "tool"]
    assert any(m["content"].startswith("[TOOL:bash]") and "pruned" in m["content"] for m in tool_msgs)
    assert not context.needs_compaction()


@pytest.mark.anyio
async def test_compaction_restores_active_skill_instructions() -> None:
    """Active skills must survive compaction.

    Skill activation injects a '[System: Skill ... activated]' user message.
    Compaction folds it into the summary, so afterwards the model receives no
    instructions while the skills panel still shows the skill active. The
    orchestrator must drop stale activation messages and append one fresh
    instruction block after a successful compaction.
    """
    recorder = _Recorder()
    context = _FakeContext()
    context.messages.extend(
        [
            {"role": "user", "content": "[System: Skill 'py-style' activated]\nold instructions body"},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": "[System: Skill 'caveman' activated (intensity: full)]\ncaveman body"},
        ]
    )

    skill = SimpleNamespace(name="py-style", raw_content="---\nname: py-style\n---\n# fresh py-style body")
    other_skill = SimpleNamespace(name="caveman", raw_content="---\nname: caveman\n---\n# fresh caveman body")
    skill_manager = SimpleNamespace(
        active_skills={"py-style": skill, "caveman": other_skill},
        get_instructions=lambda: "# fresh py-style body\n# fresh caveman body",
    )

    async def compactor(ctx, llm_client, enable_caching=False) -> dict:
        ctx.messages = [{"role": "assistant", "content": "[Context summary]"}, {"role": "user", "content": "tail"}]
        return {"compacted": True, "messages_compacted": 3, "kept_recent": 1}

    orchestrator = _orchestrator(recorder, context, None, compactor)
    orchestrator.skill_manager = skill_manager

    result = await orchestrator.compact()

    assert result["compacted"] is True
    appended_system_messages = [
        message
        for message in context.messages
        if message.get("role") == "system" and "Active Skills" in str(message.get("content", ""))
    ]
    assert len(appended_system_messages) == 1, context.messages
    assert "# fresh py-style body" in appended_system_messages[0]["content"]
    assert "# fresh caveman body" in appended_system_messages[0]["content"]


@pytest.mark.anyio
async def test_compaction_without_active_skills_no_skill_block() -> None:
    recorder = _Recorder()
    context = _FakeContext()
    context.messages.append({"role": "user", "content": "[System: Skill 'py-style' activated]\nbody"})

    async def compactor(ctx, llm_client, enable_caching=False) -> dict:
        ctx.messages = [{"role": "assistant", "content": "[Context summary]"}]
        return {"compacted": True, "messages_compacted": 1, "kept_recent": 0}

    orchestrator = _orchestrator(recorder, context, None, compactor)
    orchestrator.skill_manager = SimpleNamespace(active_skills={}, get_instructions=lambda: "")

    await orchestrator.compact()

    assert not any("Active Skills" in str(message.get("content", "")) for message in context.messages)


@pytest.mark.anyio
async def test_compaction_drops_stale_activation_in_kept_tail() -> None:
    """An activation message that survived inside the kept tail is removed."""
    recorder = _Recorder()
    context = _FakeContext()

    async def compactor(ctx, llm_client, enable_caching=False) -> dict:
        # Simulate a tail that still contains the activation message.
        ctx.messages = [
            {"role": "assistant", "content": "[Context summary]"},
            {"role": "user", "content": "[System: Skill 'py-style' activated]\nstale body"},
            {"role": "user", "content": "real recent message"},
        ]
        return {"compacted": True, "messages_compacted": 2, "kept_recent": 2}

    skill = SimpleNamespace(name="py-style", raw_content="---\nname: py-style\n---\nfresh body")
    orchestrator = _orchestrator(recorder, context, None, compactor)
    orchestrator.skill_manager = SimpleNamespace(
        active_skills={"py-style": skill},
        get_instructions=lambda: "# fresh body",
    )

    await orchestrator.compact()

    assert not any(str(message.get("content", "")).startswith("[System: Skill '") for message in context.messages), (
        context.messages
    )
    assert any("Active Skills" in str(message.get("content", "")) for message in context.messages)
