"""Post-turn memory usefulness self-assessment (verdicts).

After a turn, one cheap non-streaming completion grades each surfaced memory
as useful/noise/harmful; verdicts are appended to the surface log as a second
record type. Ground-truth data for future score reinforcement - collection
only, no score changes. Gated by memory.surface_log_enabled (default off).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from dendrophis.config.schema import DendrophisConfig, MemoryConfig
from dendrophis.events import MemoryAssociationEvent, TurnResult
from dendrophis.session.chat import (
    ChatOrchestrator,
    SessionStats,
    _build_verdict_prompt,
    _parse_memory_verdicts,
)

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_events,
]
MEMORY_ID_A = "a1b2c3d4e5f60718"
MEMORY_ID_B = "f0e1d2c3b4a59687"


def _association(memory_id: str = MEMORY_ID_A) -> MemoryAssociationEvent:
    return MemoryAssociationEvent(
        trigger="fix the scroll bug",
        memory_content="full memory body",
        memory_summary="sticky latch regression",
        memory_id=memory_id,
        relevance_score=0.61,
        confidence="strong",
        when="earlier today",
        source="project",
    )


class FakeVerdictLLM:
    """LLM stub: canned turn stream plus canned verdict completion."""

    def __init__(self, verdict_text: str = "", turn_text: str = "Done.") -> None:
        self.verdict_text = verdict_text
        self.turn_text = turn_text
        self.complete_calls = 0
        self.last_verdict_messages: list[dict] | None = None

    async def stream_chat(self, messages, tools=None, enable_cache_control=True, tool_choice="auto"):
        yield TurnResult(text=self.turn_text, reasoning="", tool_calls=[], finish_reason="stop")

    async def complete(self, messages, tools=None):
        self.complete_calls += 1
        self.last_verdict_messages = messages
        return TurnResult(text=self.verdict_text, reasoning="", tool_calls=[], finish_reason="stop")


def _orchestrator(tmp_path, *, enabled: bool = True) -> ChatOrchestrator:
    """Same construction pattern as tests/test_surface_log.py (object() stubs)."""
    config = DendrophisConfig()
    config.memory = MemoryConfig(
        surface_log_enabled=enabled,
        surface_log_path=str(tmp_path / "surface_log.jsonl"),
    )
    config.debug_log = str(tmp_path / "debug.log")
    return ChatOrchestrator(
        context=object(),  # type: ignore[arg-type]
        llm=object(),  # type: ignore[arg-type]
        stats=SessionStats(),
        config=config,
        event_bus=object(),  # type: ignore[arg-type]
        understanding_detector=None,  # type: ignore[arg-type]
        tool_registry=None,  # type: ignore[arg-type]
        tool_executor_session=None,  # type: ignore[arg-type]
        skill_manager=None,  # type: ignore[arg-type]
        compactor=lambda *args, **kwargs: None,
        session_id="verdict-session-0001",
    )


def _read_records(tmp_path) -> list[dict]:
    log_path = tmp_path / "surface_log.jsonl"
    if not log_path.exists():
        return []
    return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


# --- Prompt construction and parsing (pure) -----------------------------------


def test_verdict_prompt_contains_request_and_memories() -> None:
    prompt = _build_verdict_prompt("fix the scroll bug", [(MEMORY_ID_A, "sticky latch regression")])
    assert "fix the scroll bug" in prompt
    assert MEMORY_ID_A in prompt
    assert "sticky latch regression" in prompt
    for verdict_value in ("useful", "noise", "harmful"):
        assert verdict_value in prompt


def test_parse_verdicts_happy_path() -> None:
    raw_text = (
        f"{MEMORY_ID_A} useful - told me the latch regression was already fixed upstream\n"
        f"{MEMORY_ID_B} noise - about primer cadence, unrelated to scroll work\n"
    )
    verdicts = _parse_memory_verdicts(raw_text, [(MEMORY_ID_A, ""), (MEMORY_ID_B, "")])
    assert verdicts[MEMORY_ID_A][0] == "useful"
    assert "latch regression" in verdicts[MEMORY_ID_A][1]
    assert verdicts[MEMORY_ID_B][0] == "noise"


def test_parse_verdicts_garbage_response_is_unknown() -> None:
    verdicts = _parse_memory_verdicts("I don't have enough context to judge.", [(MEMORY_ID_A, "")])
    assert verdicts[MEMORY_ID_A][0] == "unknown"


def test_parse_verdicts_missing_id_is_unknown() -> None:
    raw_text = f"{MEMORY_ID_B} useful - relevant"
    verdicts = _parse_memory_verdicts(raw_text, [(MEMORY_ID_A, ""), (MEMORY_ID_B, "")])
    assert verdicts[MEMORY_ID_A][0] == "unknown"
    assert verdicts[MEMORY_ID_B][0] == "useful"


# --- Evaluation: core path, gating, failure rules ------------------------------


async def test_verdict_written_when_surfaces_exist(tmp_path) -> None:
    orchestrator = _orchestrator(tmp_path, enabled=True)
    fake_llm = FakeVerdictLLM(verdict_text=f"{MEMORY_ID_A} useful - directly relevant to the scroll fix")
    orchestrator.llm = fake_llm  # type: ignore[assignment]

    await orchestrator._evaluate_memory_verdicts("fix the scroll bug", [(MEMORY_ID_A, "sticky latch regression")])

    assert fake_llm.complete_calls == 1
    sent_content = fake_llm.last_verdict_messages[0]["content"]
    assert "fix the scroll bug" in sent_content
    assert "sticky latch regression" in sent_content
    verdict_records = [record for record in _read_records(tmp_path) if record.get("type") == "verdict"]
    assert len(verdict_records) == 1
    verdict_record = verdict_records[0]
    assert verdict_record["memory_id"] == MEMORY_ID_A
    assert verdict_record["verdict"] == "useful"
    assert verdict_record["session_id"] == "verdict-session-0001"
    assert "reason" in verdict_record


async def test_no_verdict_call_without_surfaces(tmp_path) -> None:
    orchestrator = _orchestrator(tmp_path, enabled=True)
    fake_llm = FakeVerdictLLM()
    orchestrator.llm = fake_llm  # type: ignore[assignment]

    orchestrator._schedule_memory_verdicts("do a thing", [])
    await asyncio.sleep(0)

    assert fake_llm.complete_calls == 0
    assert _read_records(tmp_path) == []


async def test_no_verdict_call_when_flag_off(tmp_path) -> None:
    orchestrator = _orchestrator(tmp_path, enabled=False)
    fake_llm = FakeVerdictLLM()
    orchestrator.llm = fake_llm  # type: ignore[assignment]

    orchestrator._schedule_memory_verdicts("do a thing", [(MEMORY_ID_A, "sticky latch regression")])
    await asyncio.sleep(0)

    assert fake_llm.complete_calls == 0
    assert _read_records(tmp_path) == []


async def test_cancelled_turn_skips_verdicts(tmp_path) -> None:
    orchestrator = _orchestrator(tmp_path, enabled=True)
    fake_llm = FakeVerdictLLM(verdict_text=f"{MEMORY_ID_A} useful - whatever")
    orchestrator.llm = fake_llm  # type: ignore[assignment]
    orchestrator.cancel_flag.set()

    orchestrator._schedule_memory_verdicts("fix", [(MEMORY_ID_A, "sticky latch regression")])
    await orchestrator._evaluate_memory_verdicts("fix", [(MEMORY_ID_A, "sticky latch regression")])

    assert fake_llm.complete_calls == 0
    assert _read_records(tmp_path) == []


async def test_parse_failure_records_unknown(tmp_path) -> None:
    orchestrator = _orchestrator(tmp_path, enabled=True)
    fake_llm = FakeVerdictLLM(verdict_text="Sorry, I can't tell from the information given.")
    orchestrator.llm = fake_llm  # type: ignore[assignment]

    await orchestrator._evaluate_memory_verdicts("fix the scroll bug", [(MEMORY_ID_A, "sticky latch regression")])

    assert fake_llm.complete_calls == 1
    verdict_records = [record for record in _read_records(tmp_path) if record.get("type") == "verdict"]
    assert len(verdict_records) == 1
    assert verdict_records[0]["verdict"] == "unknown"


async def test_verdict_call_failure_records_unknown_and_does_not_raise(tmp_path) -> None:
    class BrokenLLM:
        def __init__(self) -> None:
            self.complete_calls = 0

        async def complete(self, messages, tools=None):
            self.complete_calls += 1
            raise RuntimeError("endpoint down")

    orchestrator = _orchestrator(tmp_path, enabled=True)
    broken_llm = BrokenLLM()
    orchestrator.llm = broken_llm  # type: ignore[assignment]

    await orchestrator._evaluate_memory_verdicts("fix", [(MEMORY_ID_A, "s"), (MEMORY_ID_B, "t")])

    assert broken_llm.complete_calls == 1
    verdict_records = [record for record in _read_records(tmp_path) if record.get("type") == "verdict"]
    assert {record["memory_id"] for record in verdict_records} == {MEMORY_ID_A, MEMORY_ID_B}
    assert all(record["verdict"] == "unknown" for record in verdict_records)


async def test_schedule_runs_evaluation_as_detached_task(tmp_path) -> None:
    orchestrator = _orchestrator(tmp_path, enabled=True)
    fake_llm = FakeVerdictLLM(verdict_text=f"{MEMORY_ID_A} noise - unrelated")
    orchestrator.llm = fake_llm  # type: ignore[assignment]

    orchestrator._schedule_memory_verdicts("fix", [(MEMORY_ID_A, "sticky latch regression")])
    pending_tasks = list(orchestrator._memory_verdict_tasks)
    assert len(pending_tasks) == 1
    await pending_tasks[0]

    assert orchestrator._memory_verdict_tasks == set()
    assert fake_llm.complete_calls == 1


# --- send_message glue: association -> surface record + detached verdicts ------


class _StubContext:
    """Minimal ContextManager surface used by send_message with caching off."""

    def __init__(self) -> None:
        self.system_messages: list[str] = []
        self.user_texts: list[str] = []

    def append_user(self, text: str, images=None) -> None:
        self.user_texts.append(text)

    def append_system(self, text: str) -> None:
        self.system_messages.append(text)

    def append_assistant(self, text: str, tool_calls=None, reasoning=None) -> None:
        pass

    def get_messages_for_api(self) -> list[dict]:
        return [{"role": "user", "content": text} for text in self.user_texts]

    @property
    def token_pct(self) -> float:
        return 0.0

    def needs_compaction(self) -> bool:
        return False


class _StubBus:
    def __init__(self) -> None:
        self.event_types: list[type] = []

    def publish(self, event) -> None:
        self.event_types.append(type(event))


class _FixedAssociationGenerator:
    def __init__(self, association: MemoryAssociationEvent) -> None:
        self.association = association
        self.calls = 0

    def on_turn(self, text: str):
        self.calls += 1
        return self.association


async def test_send_message_surfaces_and_verdicts(tmp_path) -> None:
    orchestrator = _orchestrator(tmp_path, enabled=True)
    stub_context = _StubContext()
    stub_bus = _StubBus()
    fake_llm = FakeVerdictLLM(verdict_text=f"{MEMORY_ID_A} useful - pointed at the exact regression")
    generator = _FixedAssociationGenerator(_association(MEMORY_ID_A))
    orchestrator.context = stub_context  # type: ignore[assignment]
    orchestrator.event_bus = stub_bus  # type: ignore[assignment]
    orchestrator.llm = fake_llm  # type: ignore[assignment]
    orchestrator.association_generator = generator  # type: ignore[assignment]

    await orchestrator.send_message("fix the scroll bug")
    # Verdicts run fire-and-forget: drain the detached task before asserting.
    await asyncio.gather(*list(orchestrator._memory_verdict_tasks))

    assert generator.calls == 1
    assert any(message.startswith(f"[Memory surfaced (ID: {MEMORY_ID_A})") for message in stub_context.system_messages)
    assert fake_llm.complete_calls == 1
    records = _read_records(tmp_path)
    assert [record["type"] for record in records] == ["surface", "verdict"]
    verdict_record = records[1]
    assert verdict_record["memory_id"] == MEMORY_ID_A
    assert verdict_record["verdict"] == "useful"
