"""Tests pinning BashSandbox's regex-based safety heuristics.

The sandbox is a pre-execution signal (categorization + danger flags); the
real boundary is the permission system plus human confirmation. These tests
pin the current heuristic behavior so refactors cannot silently change it.
"""

from __future__ import annotations

from dendrophis.tools.bash_sandbox import BashSandbox, CommandCategory, is_heredoc_write_pattern


class TestHeredocWritePattern:
    """is_heredoc_write_pattern is a UX guard: steer heredoc/redirect writes to the write tool."""

    def test_heredoc_redirect_same_line(self) -> None:
        assert is_heredoc_write_pattern("cat << EOF > file.txt")

    def test_heredoc_quoted_delimiter(self) -> None:
        assert is_heredoc_write_pattern("cat << 'EOF' > file.txt")

    def test_heredoc_with_env_prefix(self) -> None:
        assert is_heredoc_write_pattern("/usr/bin/env cat << 'EOF' > file.txt")

    def test_heredoc_multiline_then_redirect(self) -> None:
        assert is_heredoc_write_pattern("cat << EOF\nline\nEOF\n> file.txt")

    def test_echo_multiline_redirect(self) -> None:
        assert is_heredoc_write_pattern('echo "hello"\n> file.txt')

    def test_multiline_writer_with_redirect(self) -> None:
        assert is_heredoc_write_pattern("cd /tmp\ncat a.txt\ncat b.txt > merged.txt")

    def test_plain_heredoc_without_redirect_allowed(self) -> None:
        assert not is_heredoc_write_pattern("cat << EOF\ncontent\nEOF")

    def test_oneliner_redirect_allowed(self) -> None:
        assert not is_heredoc_write_pattern("ls -la > listing.txt")

    def test_multiline_read_only_allowed(self) -> None:
        assert not is_heredoc_write_pattern("cd /tmp\nls -la\nwc -l a.txt")

    def test_empty_allowed(self) -> None:
        assert not is_heredoc_write_pattern("")

    def test_returns_bool(self) -> None:
        for cmd in ("cat << EOF > f", "ls", "cat a\ncat b > c"):
            assert isinstance(is_heredoc_write_pattern(cmd), bool)


class TestSandboxRegexGuards:
    """The top-level regex guards in BashSandbox._simulate_str."""

    def test_fork_bomb_flagged(self) -> None:
        result = BashSandbox().simulate(":(){ :|:& };:")
        assert result.dangerous
        assert result.reason == "fork bomb"

    def test_device_redirect_flagged(self) -> None:
        result = BashSandbox().simulate("cat /dev/zero > /dev/sda")
        assert result.dangerous
        assert "direct device write" in result.reason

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

    def test_uv_run_is_not_package_manager(self) -> None:
        result = BashSandbox().simulate("uv run pytest tests/")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    def test_uv_run_unwraps_inner_command(self) -> None:
        # `uv run rm -rf /` must expose the dangerous rm, not hide it behind
        # a package-manager label.
        result = BashSandbox().simulate("uv run rm -rf /")
        assert result.dangerous
        assert "rm -rf" in result.reason

    def test_uv_run_with_flags_still_unwraps(self) -> None:
        result = BashSandbox().simulate("uv run --with pytest pytest -q")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories
        # inner pytest is unknown to the sandbox, but must not be package_manager
        assert result.categories == {CommandCategory.UNKNOWN}

    def test_uv_tool_run_unwraps(self) -> None:
        result = BashSandbox().simulate("uv tool run ruff check .")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    def test_uvx_unwraps(self) -> None:
        result = BashSandbox().simulate("uvx ruff check .")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    def test_uv_pip_install_is_package_manager(self) -> None:
        result = BashSandbox().simulate("uv pip install pyyaml")
        assert CommandCategory.PACKAGE_MANAGER in result.categories

    def test_uv_add_is_package_manager(self) -> None:
        result = BashSandbox().simulate("uv add requests")
        assert CommandCategory.PACKAGE_MANAGER in result.categories

    def test_uv_venv_is_not_package_manager(self) -> None:
        # venv/lock/tree do not mutate dependencies
        for command in ("uv venv", "uv lock", "uv tree", "uv --version"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.PACKAGE_MANAGER not in result.categories, command

    def test_verb_only_matches_subcommand_position(self) -> None:
        # A test name or flag value containing a verb word must not look like
        # an install: old code scanned all tokens.
        result = BashSandbox().simulate("uv run pytest -k add")
        assert CommandCategory.PACKAGE_MANAGER not in result.categories

    def test_plain_pip_install_still_package_manager(self) -> None:
        result = BashSandbox().simulate("pip install requests")
        assert CommandCategory.PACKAGE_MANAGER in result.categories


class TestReadonlyCommandCoverage:
    """Common read-only commands should be categorized, not dumped into UNKNOWN.

    UNKNOWN with a bash_allowed allowlist means DENY; over-classifying writes as
    reads would weaken that gate. Only pin commands that are genuinely side-effect
    free or list/read their file arguments.
    """

    def test_system_info_commands(self) -> None:
        for command in ("pwd", "echo hello", "date", "uname -a", "df -h", "whoami", "id", "uptime"):
            result = BashSandbox().simulate(command)
            assert result.categories == {CommandCategory.FILESYSTEM_READ}, command

    def test_ps_is_read(self) -> None:
        result = BashSandbox().simulate("ps aux")
        assert result.categories == {CommandCategory.FILESYSTEM_READ}

    def test_env_is_environment(self) -> None:
        result = BashSandbox().simulate("env")
        assert result.categories == {CommandCategory.ENVIRONMENT}

    def test_text_utilities_read_their_files(self) -> None:
        for command in ("sort file.txt", "uniq -c out.txt", "cut -d, -f1 data.csv", "md5 file.txt"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.FILESYSTEM_READ in result.categories, command
            assert CommandCategory.UNKNOWN not in result.categories, command

    def test_archive_listing_is_read(self) -> None:
        # -t/-l list contents; bare tar/unzip without those flags stay unknown
        # (tar -xzf and unzip extract, which writes).
        for command in ("tar -tzf archive.tgz", "unzip -l pkg.zip"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.FILESYSTEM_READ in result.categories, command

    def test_chained_info_command_not_unknown(self) -> None:
        result = BashSandbox().simulate("pwd && ls")
        assert result.categories == {CommandCategory.FILESYSTEM_READ}

    def test_write_tools_stay_out_of_read_category(self) -> None:
        # tee writes; sort -o writes; these must not become plain reads.
        assert CommandCategory.FILESYSTEM_WRITE in BashSandbox().simulate("echo x | tee out.txt").categories
        assert CommandCategory.FILESYSTEM_WRITE in BashSandbox().simulate("sort -o out.txt in.txt").categories

    def test_interactive_editors_stay_unknown(self) -> None:
        # We cannot know if vi saves; leave as unknown so allowlists gate them.
        result = BashSandbox().simulate("vi notes.txt")
        assert result.categories == {CommandCategory.UNKNOWN}

    def test_script_runners_stay_unknown(self) -> None:
        # python/node/make execute arbitrary code; their effects are unknowable.
        for command in ("python script.py", "node app.js", "make build", "cargo build"):
            result = BashSandbox().simulate(command)
            assert CommandCategory.UNKNOWN in result.categories, command
