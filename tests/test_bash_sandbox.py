"""Tests pinning BashSandbox's regex-based safety heuristics.

The sandbox is a pre-execution signal (categorization + danger flags); the
real boundary is the permission system plus human confirmation. These tests
pin the current heuristic behavior so refactors cannot silently change it.
"""

from __future__ import annotations

import pytest

from dendrophis.tools.bash_sandbox import BashSandbox, CommandCategory, is_heredoc_write_pattern

pytestmark = [
        pytest.mark.subsystem_tools,
]


class TestHeredocWritePattern:
    """is_heredoc_write_pattern is a UX guard: steer heredoc/redirect writes to the write tool."""

    @pytest.mark.tier1
    def test_heredoc_redirect_same_line(self) -> None:
        assert is_heredoc_write_pattern("cat << EOF > file.txt")

    def test_heredoc_quoted_delimiter(self) -> None:
        assert is_heredoc_write_pattern("cat << 'EOF' > file.txt")

    @pytest.mark.tier2
    def test_heredoc_with_env_prefix(self) -> None:
        assert is_heredoc_write_pattern("/usr/bin/env cat << 'EOF' > file.txt")

    @pytest.mark.tier2
    def test_heredoc_multiline_then_redirect(self) -> None:
        assert is_heredoc_write_pattern("cat << EOF\nline\nEOF\n> file.txt")

    @pytest.mark.tier2
    def test_echo_multiline_redirect(self) -> None:
        assert is_heredoc_write_pattern('echo "hello"\n> file.txt')

    @pytest.mark.tier2
    def test_multiline_writer_with_redirect(self) -> None:
        assert is_heredoc_write_pattern("cd /tmp\ncat a.txt\ncat b.txt > merged.txt")

    @pytest.mark.tier2
    def test_plain_heredoc_without_redirect_allowed(self) -> None:
        assert not is_heredoc_write_pattern("cat << EOF\ncontent\nEOF")

    @pytest.mark.tier2
    def test_oneliner_redirect_allowed(self) -> None:
        assert not is_heredoc_write_pattern("ls -la > listing.txt")

    @pytest.mark.tier2
    def test_multiline_read_only_allowed(self) -> None:
        assert not is_heredoc_write_pattern("cd /tmp\nls -la\nwc -l a.txt")

    @pytest.mark.tier2
    def test_empty_allowed(self) -> None:
        assert not is_heredoc_write_pattern("")

    @pytest.mark.tier2
    def test_returns_bool(self) -> None:
        for cmd in ("cat << EOF > f", "ls", "cat a\ncat b > c"):
            assert isinstance(is_heredoc_write_pattern(cmd), bool)


class TestSandboxRegexGuards:
    """The top-level regex guards in BashSandbox._simulate_str."""

    @pytest.mark.tier1
    def test_fork_bomb_flagged(self) -> None:
        result = BashSandbox().simulate(":(){ :|:& };:")
        assert result.dangerous
        assert result.reason == "fork bomb"

    @pytest.mark.tier1
    def test_device_redirect_flagged(self) -> None:
        result = BashSandbox().simulate("cat /dev/zero > /dev/sda")
        assert result.dangerous
        assert "direct device write" in result.reason

    @pytest.mark.tier1
    def test_rm_rf_root_flagged(self) -> None:
        result = BashSandbox().simulate("rm -rf /")
        assert result.dangerous
        assert "rm -rf" in result.reason

    def test_benign_command_not_dangerous(self) -> None:
        result = BashSandbox().simulate("ls -la")
        assert not result.dangerous
        assert result.categories == {CommandCategory.FILESYSTEM_READ}


class TestPackageManagerCategorization:
    """uv/uvx must not blanket-classify as package_manager.

    `uv run X` and `uvx X` delegate to an arbitrary command X and must be
    unwrapped so X's effects are simulated; only actual dependency-mutating
    subcommands are package_manager.
    """

    @pytest.mark.tier2
    def test_uv_run_is_not_package_manager(self) -> None:
        result = BashSandbox().simulate("uv run pytest tests/")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    @pytest.mark.tier2
    def test_uv_run_unwraps_inner_command(self) -> None:
        # `uv run rm -rf /` must expose the dangerous rm, not hide it behind
        # a package-manager label.
        result = BashSandbox().simulate("uv run rm -rf /")
        assert result.dangerous
        assert "rm -rf" in result.reason

    @pytest.mark.tier2
    def test_uv_run_with_flags_still_unwraps(self) -> None:
        result = BashSandbox().simulate("uv run --with pytest pytest -q")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories
        # inner pytest is unknown to the sandbox, but must not be package_manager
        assert result.categories == {CommandCategory.UNKNOWN}

    @pytest.mark.tier2
    def test_uv_tool_run_unwraps(self) -> None:
        result = BashSandbox().simulate("uv tool run ruff check .")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    @pytest.mark.tier2
    def test_uvx_unwraps(self) -> None:
        result = BashSandbox().simulate("uvx ruff check .")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    @pytest.mark.tier2
    def test_uv_pip_install_is_package_manager(self) -> None:
        result = BashSandbox().simulate("uv pip install pyyaml")
        assert CommandCategory.PACKAGE_MANAGER in result.categories

    @pytest.mark.tier2
    def test_uv_add_is_package_manager(self) -> None:
        result = BashSandbox().simulate("uv add requests")
        assert CommandCategory.PACKAGE_MANAGER in result.categories

    @pytest.mark.tier2
    def test_uv_venv_is_not_package_manager(self) -> None:
        # venv/lock/tree do not mutate dependencies
        for command in ("uv venv", "uv lock", "uv tree", "uv --version"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.PACKAGE_MANAGER not in result.categories, command

    @pytest.mark.tier2
    def test_verb_only_matches_subcommand_position(self) -> None:
        # A test name or flag value containing a verb word must not look like
        # an install: old code scanned all tokens.
        result = BashSandbox().simulate("uv run pytest -k add")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    @pytest.mark.tier2
    def test_plain_pip_install_still_package_manager(self) -> None:
        result = BashSandbox().simulate("pip install requests")
        assert CommandCategory.PACKAGE_MANAGER in result.categories


class TestReadonlyCommandCoverage:
    """Common read-only commands should be categorized, not dumped into UNKNOWN.

    UNKNOWN with a bash_allowed allowlist means DENY; over-classifying writes as
    reads would weaken that gate. Only pin commands that are genuinely side-effect
    free or list/read their file arguments.
    """

    @pytest.mark.tier2
    def test_system_info_commands(self) -> None:
        for command in ("pwd", "echo hello", "date", "uname -a", "df -h", "whoami", "id", "uptime"):
            result = BashSandbox().simulate(command)
            assert result.categories == {CommandCategory.FILESYSTEM_READ}, command

    @pytest.mark.tier2
    def test_ps_is_read(self) -> None:
        result = BashSandbox().simulate("ps aux")
        assert result.categories == {CommandCategory.FILESYSTEM_READ}

    @pytest.mark.tier2
    def test_env_is_environment(self) -> None:
        result = BashSandbox().simulate("env")
        assert result.categories == {CommandCategory.ENVIRONMENT}

    @pytest.mark.tier2
    def test_text_utilities_read_their_files(self) -> None:
        for command in ("sort file.txt", "uniq -c out.txt", "cut -d, -f1 data.csv", "md5 file.txt"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.FILESYSTEM_READ in result.categories, command
            assert CommandCategory.UNKNOWN not in result.categories, command

    @pytest.mark.tier2
    def test_archive_listing_is_read(self) -> None:
        # -t/-l list contents; bare tar/unzip without those flags stay unknown
        # (tar -xzf and unzip extract, which writes).
        for command in ("tar -tzf archive.tgz", "unzip -l pkg.zip"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.FILESYSTEM_READ in result.categories, command

    @pytest.mark.tier2
    def test_chained_info_command_not_unknown(self) -> None:
        result = BashSandbox().simulate("pwd && ls")
        assert result.categories == {CommandCategory.FILESYSTEM_READ}

    @pytest.mark.tier2
    def test_write_tools_stay_out_of_read_category(self) -> None:
        # tee writes; sort -o writes; these must not become plain reads.
        assert CommandCategory.FILESYSTEM_WRITE in BashSandbox().simulate("echo x | tee out.txt").categories
        assert CommandCategory.FILESYSTEM_WRITE in BashSandbox().simulate("sort -o out.txt in.txt").categories

    @pytest.mark.tier2
    def test_interactive_editors_stay_unknown(self) -> None:
        # We cannot know if vi saves; leave as unknown so allowlists gate them.
        result = BashSandbox().simulate("vi notes.txt")
        assert result.categories == {CommandCategory.UNKNOWN}

    @pytest.mark.tier2
    def test_script_runners_stay_unknown(self) -> None:
        # python/node/make execute arbitrary code; their effects are unknowable.
        for command in ("python script.py", "node app.js", "make build", "cargo build"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.UNKNOWN in result.categories, command


class TestSandboxBypassRegressions:
    """Regressions for real sandbox classification and danger-detection bypasses."""

    @pytest.mark.tier2
    def test_tar_long_flags_do_not_classify_extract_or_create_as_read(self) -> None:
        for command in (
            "tar -xf evil.tar --directory /etc",
            "tar -xf archive.tar --strip-components=1",
            "tar -czf out.tar.gz --exclude=.git .",
            "tar -xvf archive.tar --totals",
            "tar -xvf archive.tar -t",
            "7z x archive.7z -slt",
        ):
            result = BashSandbox().simulate(command)
            assert CommandCategory.FILESYSTEM_READ not in result.categories, command
            assert CommandCategory.UNKNOWN in result.categories, command

    @pytest.mark.tier2
    def test_archive_list_only_modes_remain_read(self) -> None:
        for command in (
            "tar -tzf archive.tgz",
            "tar --list -f archive.tar",
            "unzip -l pkg.zip",
            "zipinfo pkg.zip",
            "7z l archive.7z",
        ):
            result = BashSandbox().simulate(command)
            assert result.categories == {CommandCategory.FILESYSTEM_READ}, command

    @pytest.mark.tier2
    def test_xargs_preserves_delegated_flags_and_skips_xargs_value_flags(self) -> None:
        for command in (
            "echo / | xargs rm -rf /",
            "xargs -I {} rm -rf /",
            "xargs -n 1 rm -rf /",
            "xargs -0 -P 4 rm -rf /",
        ):
            result = BashSandbox().simulate(command)
            assert result.dangerous, command

    @pytest.mark.tier2
    def test_sed_combined_short_flags_with_in_place_classify_as_write(self) -> None:
        for command in (
            "sed -Ei 's/old/new/' target.py",
            "sed -ni 's/old/new/' target.py",
            "sed -i.bak 's/old/new/' target.py",
            "sed --in-place=.bak 's/old/new/' target.py",
        ):
            result = BashSandbox().simulate(command)
            assert CommandCategory.FILESYSTEM_WRITE in result.categories, command
            assert CommandCategory.FILESYSTEM_READ not in result.categories, command

        read_only_sed = BashSandbox().simulate("sed -e '-i' target.py")
        assert read_only_sed.categories == {CommandCategory.FILESYSTEM_READ}

    @pytest.mark.tier2
    def test_shell_combined_short_c_flags_simulate_inner_command(self) -> None:
        for command in (
            'bash -lc "rm -rf /"',
            'sh -ec "rm -rf /"',
            'zsh -xc "rm -rf /"',
        ):
            result = BashSandbox().simulate(command)
            assert result.dangerous, command

    @pytest.mark.tier2
    def test_find_multiple_exec_and_ok_clauses_are_all_simulated(self) -> None:
        for command in (
            r"find . -exec echo {} \; -exec rm -rf / \;",
            r"find . -ok rm -rf / \;",
            r"find . -okdir rm -rf / \;",
        ):
            result = BashSandbox().simulate(command)
            assert result.dangerous, command

    @pytest.mark.tier2
    def test_env_value_flags_do_not_hide_delegated_command(self) -> None:
        for command in (
            "env -u PATH rm -rf /",
            "env -C /tmp rm -rf /",
            'env -S "rm -rf /"',
        ):
            result = BashSandbox().simulate(command)
            assert result.dangerous, command

    @pytest.mark.tier2
    def test_subshell_and_brace_group_with_trailing_redirection(self) -> None:
        for command in (
            "(rm -rf /) >/dev/null",
            "(rm -rf /) 2>/dev/null",
            "{ rm -rf /; } >/dev/null",
        ):
            result = BashSandbox().simulate(command)
            assert result.dangerous, command

        redirected_subshell = BashSandbox().simulate("(echo hi) > out.txt")
        assert CommandCategory.FILESYSTEM_WRITE in redirected_subshell.categories
        assert CommandCategory.FILESYSTEM_READ in redirected_subshell.categories

    @pytest.mark.tier2
    def test_fork_bomb_with_spaces_flagged(self) -> None:
        result = BashSandbox().simulate(": () { : | : & }; :")
        assert result.dangerous
        assert result.reason == "fork bomb"

    @pytest.mark.tier2
    def test_dd_to_dev_null_not_flagged_dangerous(self) -> None:
        safe_dd = BashSandbox().simulate("dd if=input.bin of=/dev/null bs=1M")
        assert not safe_dd.dangerous
        assert CommandCategory.FILESYSTEM_WRITE in safe_dd.categories

        dangerous_dd = BashSandbox().simulate("dd if=/dev/zero of=/dev/sda")
        assert dangerous_dd.dangerous

        read_only_dd = BashSandbox().simulate("dd if=input.bin bs=512 count=1")
        assert not read_only_dd.dangerous
        assert CommandCategory.FILESYSTEM_READ in read_only_dd.categories
