import pytest

from dendrophis.tools.builtins.python_exec import LOCAL_VAR_MAX_CHARS, OUTPUT_MAX_CHARS, execute_code

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_tools,
]


@pytest.mark.anyio
async def test_python_exec_tool_success() -> None:
    code_to_run = "result = 1 + 2\nprint('hello world')"
    result = await execute_code.execute(code=code_to_run, description="Run a simple test case")
    assert result["success"] is True
    assert result["stdout"].strip() == "hello world"
    assert result["stderr"] == ""
    assert result["exception"] == ""
    assert result["local_variables"]["result"] == 3


@pytest.mark.anyio
async def test_python_exec_tool_failure() -> None:
    code_to_run = "raise ValueError('some error')"
    result = await execute_code.execute(code=code_to_run, description="Run a failing test case")
    assert result["success"] is False
    assert "ValueError: some error" in result["exception"]


@pytest.mark.anyio
async def test_python_exec_tool_caps_huge_outputs_and_locals() -> None:
    """A local holding a whole file and a giant stdout must not blow up the context."""
    code_to_run = "doc = 'x' * 500_000\nprint('y' * 500_000)\nsmall = 42"
    result = await execute_code.execute(code=code_to_run, description="Generate huge output")
    assert result["success"] is True
    assert len(result["stdout"]) <= OUTPUT_MAX_CHARS + 100
    assert "middle truncated" in result["stdout"]
    assert "500000" not in result["stdout"][-200:]  # tail of a run of 'y' is elided, not dumped
    local_doc = result["local_variables"]["doc"]
    assert isinstance(local_doc, str)
    assert len(local_doc) <= LOCAL_VAR_MAX_CHARS + 200
    assert "truncated" in local_doc
    # small locals pass through untouched
    assert result["local_variables"]["small"] == 42
