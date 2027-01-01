"""Tests for subagent configuration, directory expansion, and handler wiring."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from dendrophis.config.schema import DendrophisConfig
from dendrophis.llm.client import LLMClient
from dendrophis.subagents.handlers.debugger import DebuggerHandler
from dendrophis.subagents.handlers.planner import PlannerHandler
from dendrophis.subagents.handlers.researcher import ResearcherHandler
from dendrophis.subagents.messages import SubagentRequest

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
    pytest.mark.subsystem_llm,
    pytest.mark.subsystem_subagents,
]


@pytest.fixture
def mock_llm_client() -> LLMClient:
    mock_client = MagicMock(spec=LLMClient)
    mock_client._config = MagicMock()
    mock_client._config.base_url = "http://127.0.0.1:9999/v1"
    mock_client.stream_chat = AsyncMock()
    return mock_client


@pytest.fixture
def sample_config() -> DendrophisConfig:
    return DendrophisConfig.from_dict(
        {
            "llm": {
                "base_url": "http://127.0.0.1:9999/v1",
                "model": "test-model",
            }
        }
    )


def test_planner_handler_uses_injected_client(mock_llm_client: LLMClient, sample_config: DendrophisConfig) -> None:
    handler = PlannerHandler(llm_client=mock_llm_client, config=sample_config)
    assert handler.llm is mock_llm_client


def test_debugger_handler_uses_injected_client(mock_llm_client: LLMClient, sample_config: DendrophisConfig) -> None:
    handler = DebuggerHandler(llm_client=mock_llm_client, config=sample_config)
    assert handler.llm is mock_llm_client


def test_researcher_extracts_knowledge_gaps() -> None:
    synthesis_markdown = (
        "## Summary\n"
        "Here is the summary of findings.\n\n"
        "### Knowledge Gaps\n"
        "- Missing authentication tests\n"
        "- Unknown database schema details\n"
    )
    extracted_gaps = ResearcherHandler._extract_knowledge_gaps(synthesis_markdown)
    assert len(extracted_gaps) == 2
    assert "Missing authentication tests" in extracted_gaps
    assert "Unknown database schema details" in extracted_gaps


@pytest.mark.asyncio
@pytest.mark.tier3
async def test_researcher_expands_directory_context(sample_config: DendrophisConfig) -> None:
    handler = ResearcherHandler(config=sample_config)
    request = SubagentRequest(
        agent="researcher",
        task_id="task-test",
        payload={"query": "version", "sources": ["files"]},
        context={"files": ["dendrophis/"]},
    )

    response = await handler.execute(request)
    assert response.status == "success"
    findings_list = response.result.get("findings", [])
    directory_findings = [finding_item for finding_item in findings_list if finding_item.get("type") == "directory"]
    file_findings = [finding_item for finding_item in findings_list if finding_item.get("type") == "file"]

    assert len(directory_findings) >= 1
    assert len(file_findings) >= 1


@pytest.mark.asyncio
async def test_bootstrapper_applies_low_reasoning_effort_without_mutating_session_client() -> None:
    from dendrophis.session.subagents import SubagentBootstrapper

    config = DendrophisConfig.from_dict(
        {
            "llm": {
                "base_url": "http://127.0.0.1:9/v1",
                "api_key": "k",
                "model": "test-model",
                "reasoning_effort": "high",
            }
        }
    )
    assert config.subagents.reasoning_effort == "low"

    session_client = LLMClient(config.llm)
    bootstrapper = SubagentBootstrapper(llm_client=session_client, memory_store=None, config=config)
    bootstrapper.initialize()
    try:
        assert session_client._config.reasoning_effort == "high"
        assert bootstrapper._subagent_llm_client is not session_client
        assert bootstrapper._subagent_llm_client._config.reasoning_effort == "low"
        subagent_client = bootstrapper._subagent_llm_client
    finally:
        await bootstrapper.aclose()

    assert subagent_client._http.is_closed is True
    assert session_client._http.is_closed is False
    await session_client.aclose()


def test_subagents_reasoning_effort_normalization() -> None:
    blank_config = DendrophisConfig.from_dict({"subagents": {"reasoning_effort": "   "}})
    assert blank_config.subagents.reasoning_effort is None

    upper_config = DendrophisConfig.from_dict({"subagents": {"reasoning_effort": " Low "}})
    assert upper_config.subagents.reasoning_effort == "low"


@pytest.mark.asyncio
async def test_debugger_and_planner_embed_referenced_text_files(tmp_path: Path) -> None:
    import json

    from dendrophis.events import TextDeltaEvent

    source_file = tmp_path / "render.js"
    source_file.write_text("function drawAnt() { return 42; }\n", encoding="utf-8")
    image_file = tmp_path / "shot.png"
    image_file.write_bytes(b"\x89PNG\r\n\x1a\n")

    captured_prompts: list[str] = []

    def _make_capturing_client(response_payload: dict) -> LLMClient:
        client = MagicMock(spec=LLMClient)
        client._config = MagicMock()
        client._config.base_url = "http://127.0.0.1:9/v1"

        async def _stream_chat(messages):
            captured_prompts.append(messages[-1]["content"])
            yield TextDeltaEvent(delta=json.dumps(response_payload))

        client.complete = None
        client.stream_chat = _stream_chat
        return client

    debugger = DebuggerHandler(
        llm_client=_make_capturing_client(
            {
                "root_cause": "test",
                "location": {"file": "render.js", "line": 1, "function": "drawAnt"},
                "reproduction": "n/a",
                "analysis": "n/a",
                "fix_strategy": "n/a",
                "confidence": "high",
                "related_issues": [],
            }
        )
    )
    debug_response = await debugger.execute(
        SubagentRequest(
            agent="debugger",
            task_id="d1",
            payload={"task": "ants invisible", "artifacts": [str(source_file), str(image_file)]},
        )
    )
    assert debug_response.status == "success"
    assert "function drawAnt()" in captured_prompts[-1]
    assert "Binary file omitted" in captured_prompts[-1]

    planner = PlannerHandler(
        llm_client=_make_capturing_client(
            {
                "files": [],
                "interfaces": {"shared_shapes": [], "contracts": [], "wiring": ""},
                "steps": [],
                "parallel_groups": [],
                "estimated_cost": "low",
                "risks": [],
            }
        )
    )
    plan_response = await planner.execute(
        SubagentRequest(
            agent="planner",
            task_id="p1",
            payload={"task": "plan update"},
            context={"files": [str(source_file)]},
        )
    )
    assert plan_response.status == "success"
    assert "function drawAnt()" in captured_prompts[-1]


@pytest.mark.asyncio
async def test_debugger_read_only_tool_loop_reads_follow_up_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from dendrophis.events.types import ToolCall, TurnResult

    monkeypatch.chdir(tmp_path)
    target_file = tmp_path / "helper.py"
    target_file.write_text("def compute():\n    return 1 / 0\n", encoding="utf-8")

    turn_calls = 0

    class _ToolLoopClient:
        _config = MagicMock(base_url="http://127.0.0.1:9/v1")

        async def complete(self, messages, tools=None):
            nonlocal turn_calls
            turn_calls += 1
            if turn_calls == 1:
                tool_names = {entry["function"]["name"] for entry in (tools or [])}
                assert tool_names == {"read", "list_dir", "glob", "ripgrep"}
                return TurnResult(
                    text="",
                    reasoning="",
                    tool_calls=[
                        ToolCall(id="call-1", name="read", arguments=json.dumps({"file_path": "helper.py"}), index=0)
                    ],
                    finish_reason="tool_calls",
                )
            assert any("return 1 / 0" in str(msg.get("content", "")) for msg in messages if msg.get("role") == "tool")
            return TurnResult(
                text=json.dumps(
                    {
                        "root_cause": "Division by zero in compute()",
                        "location": {"file": "helper.py", "line": 2, "function": "compute"},
                        "reproduction": "Call compute()",
                        "analysis": "1 / 0 raises ZeroDivisionError",
                        "fix_strategy": "Return a valid value instead of dividing by zero",
                        "confidence": "high",
                        "related_issues": [],
                    }
                ),
                reasoning="",
                tool_calls=[],
                finish_reason="stop",
            )

    debugger = DebuggerHandler(llm_client=_ToolLoopClient())  # type: ignore[arg-type]
    response = await debugger.execute(
        SubagentRequest(agent="debugger", task_id="d-loop", payload={"task": "ZeroDivisionError in helper.py"})
    )
    assert response.status == "success"
    assert turn_calls == 2
    assert response.result["location"]["file"] == "helper.py"


def test_orchestrator_mode_defaults_false_and_gates_hint() -> None:
    from dendrophis.hints import _build_pool

    default_cfg = DendrophisConfig()
    assert default_cfg.subagents.orchestrator_mode is False
    default_hints = [hint.text for hint in _build_pool(default_cfg)]
    assert any("orchestrator_mode" in text for text in default_hints)

    orchestrator_cfg = DendrophisConfig.from_dict({"subagents": {"orchestrator_mode": True}})
    assert orchestrator_cfg.subagents.orchestrator_mode is True
    orchestrator_hints = [hint.text for hint in _build_pool(orchestrator_cfg)]
    assert not any("orchestrator_mode" in text for text in orchestrator_hints)


def test_effective_system_prompt_appends_configurable_orchestrator_prompt() -> None:
    from dendrophis.context.manager import ContextManager

    interactive_cfg = DendrophisConfig.from_dict({"system_prompt": "Base prompt."})
    assert interactive_cfg.effective_system_prompt() == "Base prompt."
    assert ContextManager(interactive_cfg).messages[0]["content"] == "Base prompt."

    orchestrator_cfg = DendrophisConfig.from_dict(
        {"system_prompt": "Base prompt.", "subagents": {"orchestrator_mode": True}}
    )
    rendered = orchestrator_cfg.effective_system_prompt()
    assert rendered.startswith("Base prompt.\n\nOrchestrator Mode (ACTIVE):")
    assert ContextManager(orchestrator_cfg).messages[0]["content"] == rendered

    custom_cfg = DendrophisConfig.from_dict(
        {
            "system_prompt": "Base prompt.",
            "subagents": {"orchestrator_mode": True, "orchestrator_prompt": "Custom coordinator rules."},
        }
    )
    assert custom_cfg.effective_system_prompt() == "Base prompt.\n\nCustom coordinator rules."


def test_qwen_folds_mid_conversation_system_messages_to_user() -> None:
    cfg = DendrophisConfig.from_dict(
        {"llm": {"base_url": "http://127.0.0.1:8000/v1", "api_key": "k", "model": "Qwen4-35B-A3B-Unbound-MLX-6bit"}}
    )
    client = LLMClient(cfg.llm)
    sanitized = client._sanitize_messages(
        [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Planner running."},
            {"role": "system", "content": "[Subagent abc (planner) finished: {}]"},
        ]
    )
    assert [msg["role"] for msg in sanitized] == ["system", "user", "assistant", "user"]
    assert "planner" in sanitized[-1]["content"]


def test_switch_string_false_coerces_to_bool_false() -> None:
    cfg = DendrophisConfig.from_dict({"subagents": {"orchestrator_mode": "False"}})
    assert cfg.subagents.orchestrator_mode is False
    assert "Orchestrator Mode (ACTIVE)" not in cfg.effective_system_prompt()


def test_test_runner_detects_html_js_project_instead_of_running_pytest(tmp_path: Path) -> None:
    from dendrophis.subagents.handlers.test_runner import TestRunnerHandler

    (tmp_path / "index.html").write_text("<html></html>\n", encoding="utf-8")
    js_dir = tmp_path / "js"
    js_dir.mkdir()
    (js_dir / "main.js").write_text("export const ready = true;\n", encoding="utf-8")

    handler = TestRunnerHandler()
    command, append_target = handler._resolve_command(None, str(tmp_path))
    assert command is not None
    assert command != "pytest"
    assert "node --check" in command
    assert append_target is False

    # Custom multi-word command is preserved verbatim without appending target.
    custom_cmd, custom_append = handler._resolve_command("node --test js/main.test.js", str(tmp_path))
    assert custom_cmd == "node --test js/main.test.js"
    assert custom_append is False
