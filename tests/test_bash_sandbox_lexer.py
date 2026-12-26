"""Ring-2 regression tests for BashSandbox quoting, nesting, and recursion guards (#38)."""

from __future__ import annotations

import pytest

from dendrophis.tools.bash_sandbox import BashSandbox, CommandCategory, FileWriteEffect

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_tools,
]


def test_extract_parens_respects_quotes_inside_command_substitution() -> None:
    sandbox = BashSandbox()
    for command in (
        "echo \"$(echo ')' && rm -rf /)\"",
        'echo "$(echo ")" && rm -rf /)"',
        'echo "$(echo "$(echo \')\')" && rm -rf /)"',
    ):
        result = sandbox.simulate(command)
        assert result.dangerous is True, command
        assert "rm -rf" in result.reason, command


def test_normalise_backticks_respects_quotes_inside_backticks() -> None:
    sandbox = BashSandbox()
    sneaky = "echo `echo '`' && rm -rf /`"
    sneaky_result = sandbox.simulate(sneaky)
    assert sneaky_result.dangerous is True
    assert "rm -rf" in sneaky_result.reason

    literal = "echo 'literal `rm -rf /`'"
    literal_result = sandbox.simulate(literal)
    assert literal_result.dangerous is False
    assert literal_result.categories == {CommandCategory.FILESYSTEM_READ}


def test_split_operators_separates_parens_and_braces_and_ignores_literal_brace() -> None:
    sandbox = BashSandbox()
    for command in (
        "echo { ; rm -rf /",
        "(echo } && rm -rf /)",
        "echo ${foo:-bar} && rm -rf /",
        "{ rm -rf /; } >/dev/null",
    ):
        result = sandbox.simulate(command)
        assert result.dangerous is True, command


def test_redirection_extraction_respects_nesting_and_arithmetic() -> None:
    sandbox = BashSandbox()
    arith_cmp = sandbox.simulate("echo $(( 2 > 1 ))")
    assert CommandCategory.FILESYSTEM_WRITE not in arith_cmp.categories
    assert arith_cmp.categories == {CommandCategory.FILESYSTEM_READ}

    arith_sub = sandbox.simulate("echo $(( $(rm -rf /) + 1 ))")
    assert arith_sub.dangerous is True

    nested_redirect = sandbox.simulate("echo $(echo hi > out.txt)")
    outer_writes = [effect for effect in nested_redirect.effects if isinstance(effect, FileWriteEffect)]
    assert outer_writes == []
    assert any(
        isinstance(inner_effect, FileWriteEffect) and inner_effect.path == "out.txt"
        for effect in nested_redirect.effects
        for inner_effect in getattr(effect, "inner_effects", ())
    )


def test_recursion_depth_guard_flags_deep_nesting_without_crashing() -> None:
    sandbox = BashSandbox()

    deep_sudo = "sudo " * 25 + "ls"
    sudo_result = sandbox.simulate(deep_sudo)
    assert sudo_result.dangerous is True
    assert "maximum depth" in sudo_result.reason

    deep_eval = "eval " * 25 + "ls"
    eval_result = sandbox.simulate(deep_eval)
    assert eval_result.dangerous is True
    assert "maximum depth" in eval_result.reason

    deep_sub = "ls"
    for _ in range(25):
        deep_sub = f"$({deep_sub})"
    sub_result = sandbox.simulate(deep_sub)
    assert sub_result.dangerous is True
    assert "maximum depth" in sub_result.reason
