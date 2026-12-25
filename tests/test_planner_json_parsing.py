"""Tests for planner's repairing JSON extraction (shared extract_json_dict swap).

Covers the extract_json_dict contract on planner-shaped payloads directly and
the PlannerHandler paths that consume it, for malformed LLM output: trailing
commas, single-quoted keys, truncated responses, code fences, prose, and
empty/whitespace input.
"""

from __future__ import annotations

import pytest

from dendrophis.events import TextDeltaEvent
from dendrophis.subagents.handlers.json_extract import extract_json_dict
from dendrophis.subagents.handlers.planner import PlannerHandler
from dendrophis.subagents.messages import SubagentRequest

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_events,
    pytest.mark.subsystem_subagents,
]


class FakeStreamClient:
    """LLM client stub yielding a canned response text."""

    def __init__(self, response_text: str):
        self._response_text = response_text

    async def stream_chat(self, messages, tools=None):
        yield TextDeltaEvent(delta=self._response_text)


def _plan_request() -> SubagentRequest:
    return SubagentRequest(
        agent="planner",
        task_id="t1",
        payload={"task": "decompose the migration", "constraints": {}},
    )


VALID_PLAN = (
    '{"steps": [{"order": 1, "agent": "researcher", "instruction": "Find files",'
    ' "inputs": {}, "outputs": {}, "dependencies": []}],'
    ' "parallel_groups": [[1]], "estimated_cost": "low", "risks": ["R1"]}'
)


# ── extract_json_dict: repairs on planner-shaped payloads ────────────────────


def test_valid_plan_object_passes_through():
    assert extract_json_dict(VALID_PLAN) == {
        "steps": [
            {
                "order": 1,
                "agent": "researcher",
                "instruction": "Find files",
                "inputs": {},
                "outputs": {},
                "dependencies": [],
            }
        ],
        "parallel_groups": [[1]],
        "estimated_cost": "low",
        "risks": ["R1"],
    }


def test_trailing_commas_are_repaired():
    text = '{"steps": [{"order": 1, "agent": "researcher",},], "parallel_groups": [[1],], "estimated_cost": "low",}'
    assert extract_json_dict(text) == {
        "steps": [{"order": 1, "agent": "researcher"}],
        "parallel_groups": [[1]],
        "estimated_cost": "low",
    }


def test_single_quoted_keys_and_values_are_repaired():
    text = "{'steps': [{'order': 1, 'agent': 'code-writer', 'instruction': 'Do it'}], 'risks': ['R1']}"
    assert extract_json_dict(text) == {
        "steps": [{"order": 1, "agent": "code-writer", "instruction": "Do it"}],
        "risks": ["R1"],
    }


def test_unquoted_keys_are_repaired():
    text = '{steps: [{"order": 1, "agent": "debugger"}], estimated_cost: "high"}'
    assert extract_json_dict(text) == {
        "steps": [{"order": 1, "agent": "debugger"}],
        "estimated_cost": "high",
    }


def test_truncated_output_is_repaired():
    text = '{"steps": [{"order": 1, "agent": "researcher", "instruction": "Find the'
    assert extract_json_dict(text) == {"steps": [{"order": 1, "agent": "researcher", "instruction": "Find the"}]}


def test_truncated_mid_array_is_repaired():
    text = '{"steps": [{"order": 1, "agent": "researcher"}, {"order": 2, "agent": "code-writer", "instruction": "Patch"'
    assert extract_json_dict(text) == {
        "steps": [
            {"order": 1, "agent": "researcher"},
            {"order": 2, "agent": "code-writer", "instruction": "Patch"},
        ]
    }


def test_code_fenced_plan_is_extracted():
    text = f"```json\n{VALID_PLAN}\n```"
    assert extract_json_dict(text)["estimated_cost"] == "low"


def test_prose_around_plan_is_extracted():
    text = f"Here is the plan:\n{VALID_PLAN}\nHope that helps."
    assert extract_json_dict(text)["parallel_groups"] == [[1]]


# ── extract_json_dict: None contract ─────────────────────────────────────────


def test_empty_text_returns_none():
    assert extract_json_dict("") is None


def test_whitespace_only_returns_none():
    assert extract_json_dict("   \n\t ") is None


def test_plain_prose_returns_none():
    assert extract_json_dict("I will decompose this task into steps.") is None


def test_non_object_json_returns_none():
    assert extract_json_dict("[1, 2, 3]") is None
    assert extract_json_dict('"just a string"') is None
    assert extract_json_dict("42") is None


# ── PlannerHandler: malformed responses ──────────────────────────────────────


@pytest.mark.asyncio
async def test_handler_repairs_trailing_comma_plan():
    handler = PlannerHandler(
        llm_client=FakeStreamClient(
            '{"steps": [{"order": 1, "agent": "researcher",},], "parallel_groups": [[1],],'
            ' "estimated_cost": "low", "risks": ["R1"],}'
        )
    )
    response = await handler.execute(_plan_request())
    assert response.status == "success"
    assert response.result["steps"][0]["agent"] == "researcher"
    assert response.result["estimated_cost"] == "low"


@pytest.mark.asyncio
async def test_handler_repairs_single_quoted_plan():
    handler = PlannerHandler(
        llm_client=FakeStreamClient(
            "{'steps': [{'order': 1, 'agent': 'code-writer', 'instruction': 'Do it'}],"
            " 'parallel_groups': [[1]], 'estimated_cost': 'medium', 'risks': ['R1']}"
        )
    )
    response = await handler.execute(_plan_request())
    assert response.status == "success"
    assert response.result["steps"][0]["instruction"] == "Do it"


@pytest.mark.asyncio
async def test_handler_repairs_truncated_plan():
    handler = PlannerHandler(
        llm_client=FakeStreamClient('{"steps": [{"order": 1, "agent": "researcher", "instruction": "Find the')
    )
    response = await handler.execute(_plan_request())
    assert response.status == "success"
    assert response.result["steps"][0]["instruction"] == "Find the"


@pytest.mark.asyncio
async def test_handler_repairs_code_fenced_plan():
    handler = PlannerHandler(llm_client=FakeStreamClient(f"```json\n{VALID_PLAN}\n```"))
    response = await handler.execute(_plan_request())
    assert response.status == "success"
    assert response.result["parallel_groups"] == [[1]]


@pytest.mark.asyncio
async def test_handler_empty_response_is_failure():
    handler = PlannerHandler(llm_client=FakeStreamClient("   \n "))
    response = await handler.execute(_plan_request())
    assert response.status == "failure"
    assert "No response" in response.result["error"]


@pytest.mark.asyncio
async def test_handler_plain_prose_falls_back_to_synthetic_plan():
    prose = "I will decompose this task into three steps without emitting JSON."
    handler = PlannerHandler(llm_client=FakeStreamClient(prose))
    response = await handler.execute(_plan_request())
    assert response.status == "success"
    assert response.result["risks"] == ["Response was not valid JSON"]
    assert response.result["steps"][0]["instruction"] == prose
