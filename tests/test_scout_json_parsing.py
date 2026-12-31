"""Tests for scout's repairing JSON extraction (json-repair swap).

Covers the extract_json_dict contract directly and the ScoutHandler paths that
consume it, for malformed LLM output: trailing commas, single-quoted keys,
truncated responses, and empty/whitespace input.
"""

from __future__ import annotations

import pytest

from dendrophis.events import TextDeltaEvent
from dendrophis.subagents.handlers.json_extract import extract_json_dict
from dendrophis.subagents.handlers.scout import ScoutHandler
from dendrophis.subagents.messages import SubagentRequest

pytestmark = [
        pytest.mark.subsystem_events,
    pytest.mark.subsystem_subagents,
]


class FakeStreamClient:
    """LLM client stub yielding a canned response text."""

    def __init__(self, response_text: str):
        self._response_text = response_text

    async def stream_chat(self, messages, tools=None):
        yield TextDeltaEvent(delta=self._response_text)


def _snapshot_request() -> SubagentRequest:
    return SubagentRequest(
        agent="scout",
        task_id="t1",
        payload={"project_name": "p", "files": [{"path": "a.py", "language": "python", "content": "x=1"}]},
    )


def _query_request() -> SubagentRequest:
    return SubagentRequest(
        agent="scout",
        task_id="t1",
        payload={"query": "fix the parser", "project_name": "proj", "understanding": "U.", "manifest": "- a.py: X."},
    )


# ── extract_json_dict: repairs ───────────────────────────────────────────────


@pytest.mark.tier1
def test_valid_json_object_passes_through():
    assert extract_json_dict('{"understanding": "N.", "files": []}') == {"understanding": "N.", "files": []}


@pytest.mark.tier1
def test_trailing_commas_are_repaired():
    text = '{"understanding": "N.", "files": [{"path": "a.py", "summary": "S."},]}'
    assert extract_json_dict(text) == {"understanding": "N.", "files": [{"path": "a.py", "summary": "S."}]}


@pytest.mark.tier2
def test_nested_trailing_commas_are_repaired():
    text = '{"files": [{"path": "a.py",},],}'
    assert extract_json_dict(text) == {"files": [{"path": "a.py"}]}


@pytest.mark.tier2
def test_single_quoted_keys_and_values_are_repaired():
    text = "{'understanding': 'N.', 'files': [{'path': 'a.py'}]}"
    assert extract_json_dict(text) == {"understanding": "N.", "files": [{"path": "a.py"}]}


@pytest.mark.tier2
def test_unquoted_keys_are_repaired():
    assert extract_json_dict('{understanding: "N.", files: []}') == {"understanding": "N.", "files": []}


@pytest.mark.tier2
def test_truncated_output_is_repaired():
    assert extract_json_dict('{"understanding": "Narrative about the') == {"understanding": "Narrative about the"}


@pytest.mark.tier2
def test_truncated_mid_array_is_repaired():
    text = '{"understanding": "N.", "files": [{"path": "a.py", "summary": "S"}, {"path": "b.py"'
    assert extract_json_dict(text) == {
        "understanding": "N.",
        "files": [{"path": "a.py", "summary": "S"}, {"path": "b.py"}],
    }


@pytest.mark.tier2
def test_code_fenced_json_is_extracted():
    text = '```json\n{"understanding": "N.", "files": []}\n```'
    assert extract_json_dict(text) == {"understanding": "N.", "files": []}


@pytest.mark.tier2
def test_prose_around_json_is_extracted():
    text = 'Here is the result:\n{"understanding": "N.", "files": []}\nHope that helps.'
    assert extract_json_dict(text) == {"understanding": "N.", "files": []}


# ── extract_json_dict: None contract ─────────────────────────────────────────


@pytest.mark.tier2
def test_empty_text_returns_none():
    assert extract_json_dict("") is None


@pytest.mark.tier2
def test_whitespace_only_returns_none():
    assert extract_json_dict("   \n\t ") is None


@pytest.mark.tier2
def test_plain_prose_returns_none():
    assert extract_json_dict("not json at all") is None


@pytest.mark.tier2
def test_non_object_json_returns_none():
    assert extract_json_dict("[1, 2, 3]") is None
    assert extract_json_dict('"just a string"') is None
    assert extract_json_dict("42") is None


# ── ScoutHandler: snapshot mode ──────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_snapshot_mode_repairs_trailing_comma_response():
    handler = ScoutHandler(
        llm_client=FakeStreamClient('{"understanding": "N.", "files": [{"path": "a.py", "summary": "S."},]}')
    )
    response = await handler.execute(_snapshot_request())
    assert response.status == "success"
    assert response.result["understanding"] == "N."
    assert response.result["files"][0]["summary"] == "S."


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_snapshot_mode_repairs_truncated_response():
    handler = ScoutHandler(llm_client=FakeStreamClient('{"understanding": "Narrative about the'))
    response = await handler.execute(_snapshot_request())
    assert response.status == "success"
    assert response.result["understanding"] == "Narrative about the"


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_snapshot_mode_empty_response_is_failure():
    handler = ScoutHandler(llm_client=FakeStreamClient("   \n "))
    response = await handler.execute(_snapshot_request())
    assert response.status == "failure"
    assert "No response" in response.result["error"]


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_snapshot_mode_plain_prose_is_failure():
    handler = ScoutHandler(llm_client=FakeStreamClient("not json at all"))
    response = await handler.execute(_snapshot_request())
    assert response.status == "failure"
    assert "JSON" in response.result["error"]


# ── ScoutHandler: query mode ─────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_query_mode_repairs_single_quoted_response():
    handler = ScoutHandler(llm_client=FakeStreamClient("{'files': [{'path': 'a.py', 'reason': 'Core logic.'}]}"))
    response = await handler.execute(_query_request())
    assert response.status == "success"
    assert response.result["files"][0]["path"] == "a.py"


@pytest.mark.asyncio
@pytest.mark.tier2
async def test_query_mode_whitespace_response_is_failure():
    handler = ScoutHandler(llm_client=FakeStreamClient(""))
    response = await handler.execute(_query_request())
    assert response.status == "failure"
    assert "No response" in response.result["error"]
