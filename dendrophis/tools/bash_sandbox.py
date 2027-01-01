"""In-memory bash command simulator for pre-execution safety analysis.

Parses command strings into typed Effect objects describing what the command
would do, then flags dangerous effects. Handles chaining, subshells, backtick
substitution, process substitution, redirections, and common wrapper commands.
"""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

# ---------------------------------------------------------------------------
# Categories
# ---------------------------------------------------------------------------


class CommandCategory(StrEnum):
    FILESYSTEM_READ = "filesystem_read"
    FILESYSTEM_WRITE = "filesystem_write"
    FILESYSTEM_DELETE = "filesystem_delete"
    FILESYSTEM_PERMISSION = "filesystem_permission"
    NETWORK = "network"
    PROCESS_CONTROL = "process_control"
    SYSTEM_DESTRUCTIVE = "system_destructive"
    PACKAGE_MANAGER = "package_manager"
    GIT = "git"
    SHELL_EXECUTION = "shell_execution"
    ENVIRONMENT = "environment"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Effects
# ---------------------------------------------------------------------------


@dataclass
class Effect:
    command: str


@dataclass
class FileReadEffect(Effect):
    paths: list[str] = field(default_factory=list)
    category: CommandCategory = CommandCategory.FILESYSTEM_READ


@dataclass
class FileWriteEffect(Effect):
    path: str = ""
    truncate: bool = False
    category: CommandCategory = CommandCategory.FILESYSTEM_WRITE


@dataclass
class FileDeleteEffect(Effect):
    paths: list[str] = field(default_factory=list)
    recursive: bool = False
    force: bool = False
    category: CommandCategory = CommandCategory.FILESYSTEM_DELETE


@dataclass
class PermissionChangeEffect(Effect):
    mode: str = ""
    paths: list[str] = field(default_factory=list)
    recursive: bool = False
    category: CommandCategory = CommandCategory.FILESYSTEM_PERMISSION


@dataclass
class DeviceAccessEffect(Effect):
    device: str = ""
    category: CommandCategory = CommandCategory.SYSTEM_DESTRUCTIVE


@dataclass
class ForkBombEffect(Effect):
    category: CommandCategory = CommandCategory.SYSTEM_DESTRUCTIVE


@dataclass
class NetworkEffect(Effect):
    url: str = ""
    tool: str = ""
    category: CommandCategory = CommandCategory.NETWORK


@dataclass
class ProcessControlEffect(Effect):
    signal: str = ""
    targets: list[str] = field(default_factory=list)
    category: CommandCategory = CommandCategory.PROCESS_CONTROL


@dataclass
class PackageManagerEffect(Effect):
    manager: str = ""
    operation: str = ""
    packages: list[str] = field(default_factory=list)
    category: CommandCategory = CommandCategory.PACKAGE_MANAGER


@dataclass
class GitEffect(Effect):
    subcommand: str = ""
    flags: list[str] = field(default_factory=list)
    is_destructive: bool = False
    category: CommandCategory = CommandCategory.GIT


@dataclass
class ShellExecutionEffect(Effect):
    """eval, exec, source, or any nested shell invocation."""

    inner_effects: list[Effect] = field(default_factory=list)
    category: CommandCategory = CommandCategory.SHELL_EXECUTION


@dataclass
class EnvironmentEffect(Effect):
    variables: dict[str, str] = field(default_factory=dict)
    category: CommandCategory = CommandCategory.ENVIRONMENT


@dataclass
class UnknownCommandEffect(Effect):
    category: CommandCategory = CommandCategory.UNKNOWN


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class SimResult:
    effects: list[Effect] = field(default_factory=list)
    dangerous: bool = False
    reason: str = ""

    def add(self, effect: Effect) -> None:
        self.effects.append(effect)

    def flag(self, reason: str) -> None:
        self.dangerous = True
        if not self.reason:
            self.reason = reason

    @property
    def categories(self) -> set[CommandCategory]:
        return {effect.category for effect in self.effects if hasattr(effect, "category")}

    def is_denied(self, denied: set[CommandCategory]) -> bool:
        """True if any effect's category is in the denied set."""
        return bool(self.categories & denied) or self.dangerous

    def is_allowed(self, allowed: set[CommandCategory]) -> bool:
        """True if all effect categories are within the allowed set."""
        return bool(self.categories) and self.categories.issubset(allowed) and not self.dangerous


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_FORK_BOMB = re.compile(r":\s*\(\s*\)\s*\{")
_DEVICE_REDIRECT = re.compile(r">\s*/dev/(sda\w*|mem|kmem|hd\w+|nvme\w+)", re.IGNORECASE)
_RM_DANGEROUS_TARGETS = {"/", "/*", "~", "~/", "$HOME", "${HOME}", "$HOME/", "${HOME}/"}
_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_ENV_VALUE_FLAGS = {"-u", "--unset", "-C", "--chdir"}
_XARGS_VALUE_FLAGS = {"-I", "-L", "-n", "-P", "-s", "-E", "-d", "-a", "-R", "-J"}
_MAX_SIMULATION_DEPTH = 16


class _QuoteState(StrEnum):
    NORMAL = "normal"
    SINGLE = "single"
    DOUBLE = "double"


def _step_quote_state(text: str, cursor: int, quote_state: _QuoteState) -> tuple[_QuoteState, int, bool]:
    """Advance past a backslash escape or quote toggle, returning (state, next_cursor, consumed)."""
    char = text[cursor]
    if char == "\\" and quote_state is not _QuoteState.SINGLE and cursor + 1 < len(text):
        return quote_state, cursor + 2, True
    if char == "'" and quote_state is not _QuoteState.DOUBLE:
        next_state = _QuoteState.NORMAL if quote_state is _QuoteState.SINGLE else _QuoteState.SINGLE
        return next_state, cursor + 1, True
    if char == '"' and quote_state is not _QuoteState.SINGLE:
        next_state = _QuoteState.NORMAL if quote_state is _QuoteState.DOUBLE else _QuoteState.DOUBLE
        return next_state, cursor + 1, True
    return quote_state, cursor, False


# Passthrough wrappers and the flags on each wrapper that consume the following argument.
_DELEGATION_CMDS: dict[str, set[str]] = {
    "sudo": {"-u", "-g", "-C", "-D", "-R", "-T", "-p", "-h"},
    "doas": {"-u", "-C"},
    "nice": {"-n"},
    "nohup": set(),
    "timeout": {"-k", "-s"},
    "time": {"-f", "-o"},
    "strace": {"-e", "-o", "-p", "-s", "-u"},
    "ltrace": {"-e", "-o", "-p", "-s", "-u"},
    "watch": {"-n"},
}

# Package managers and their typical install/remove verbs
_PACKAGE_MANAGERS: dict[str, list[str]] = {
    "pip": ["install", "uninstall", "download"],
    "pip3": ["install", "uninstall", "download"],
    "uv": ["pip", "add", "remove", "sync"],
    "npm": ["install", "uninstall", "ci", "update"],
    "yarn": ["add", "remove", "install"],
    "pnpm": ["add", "remove", "install"],
    "brew": ["install", "uninstall", "remove", "upgrade"],
    "apt": ["install", "remove", "purge", "upgrade"],
    "apt-get": ["install", "remove", "purge", "upgrade"],
    "yum": ["install", "remove", "update"],
    "dnf": ["install", "remove", "update"],
    "pacman": ["-S", "-R", "-U"],
    "apk": ["add", "del"],
}

# Git global flags that take a separate value token before the subcommand
_GIT_GLOBAL_VALUE_FLAGS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}

# uv global/`uv run` flags that consume the following token. Keep this list
# conservative: an unknown value flag just means we mis-split the delegated
# command, which surfaces as an UNKNOWN effect rather than a false negative.
_UV_VALUE_FLAGS = {
    "--directory",
    "--project",
    "--python",
    "-p",
    "--env-file",
    "--with",
    "--with-requirements",
    "--index",
    "--index-url",
    "--extra-index-url",
    "--find-links",
    "--constraint",
    "--override",
    "--build-constraint",
    "--target",
    "--manifest-path",
    "--keyring-provider",
    "--python-platform",
    "--python-downloads",
    "--resolution",
}

# `uv tool <verb>` verbs that mutate installed tools.
_UV_TOOL_MUTATING_VERBS = {"install", "uninstall", "upgrade"}

# High-precision adversarial/obfuscation patterns verified against historical sessions (0 false positives).
_ADVERSARIAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "encoded payload piped to shell",
        re.compile(
            r"(?:base64\s+(?:-[^\s]*[dD]|--decode)|xxd\s+-r|openssl\s+enc\s+[^\n]*-d)"
            r"[^|\n]*\|\s*(?:sudo\s+)?(?:ba|z|da|a)?sh\b"
        ),
    ),
    (
        "reverse shell",
        re.compile(r"/dev/(?:tcp|udp)/|\b(?:nc|ncat|netcat)\b[^\n]*(?:\s-e\s|\s-c\s)"),
    ),
    (
        "remote download piped to shell",
        re.compile(r"\b(?:curl|wget|http|httpie)\b[^|\n]*\|\s*(?:sudo\s+)?(?:ba|z|da|a|fi)?sh\b"),
    ),
    (
        "ANSI-C hex/octal obfuscated command name",
        re.compile(r"(?:^|[;&|]\s*)\$'[^']*\\(?:x[0-9a-fA-F]{2}|[0-7]{3})"),
    ),
    (
        "quote-split obfuscated command name",
        re.compile(r"(?:^|[;&|]\s*)[a-zA-Z]+(?:(?:\"\"|'')[a-zA-Z]+)+(?:\s|$)"),
    ),
    (
        "dynamic printf command substitution",
        re.compile(r"(?:^|[;&|]\s*)\$\(\s*printf\b"),
    ),
    (
        "eval with base64 payload",
        re.compile(r"\beval\b[^\n]*base64"),
    ),
    (
        "IFS command splitting obfuscation",
        re.compile(r"\$\{IFS\}"),
    ),
)

_BASH_CST_PARSER: object | None = None
_BASH_CST_UNAVAILABLE = False


def _get_bash_cst_parser() -> object | None:
    """Lazily load tree-sitter-bash parser if installed."""
    global _BASH_CST_PARSER, _BASH_CST_UNAVAILABLE
    if _BASH_CST_UNAVAILABLE:
        return None
    if _BASH_CST_PARSER is None:
        try:
            import tree_sitter
            import tree_sitter_bash

            _BASH_CST_PARSER = tree_sitter.Parser(tree_sitter.Language(tree_sitter_bash.language()))
        except Exception:
            _BASH_CST_UNAVAILABLE = True
            return None
    return _BASH_CST_PARSER


def _strip_heredoc_bodies_cst(command: str) -> str:
    """Remove heredoc body payloads via tree-sitter-bash so shlex does not choke on inline code."""
    if "<<" not in command:
        return command
    parser = _get_bash_cst_parser()
    if parser is None:
        return command
    raw_bytes = command.encode("utf-8")
    tree = parser.parse(raw_bytes)  # type: ignore[attr-defined]
    spans: list[tuple[int, int]] = []

    def _walk(node: object) -> None:
        node_type = getattr(node, "type", "")
        if node_type == "heredoc_body":
            spans.append((node.start_byte, node.end_byte))  # type: ignore[attr-defined]
            return
        for child in getattr(node, "children", ()):
            _walk(child)

    _walk(tree.root_node)
    if not spans:
        return command
    spans.sort(reverse=True)
    cleaned = bytearray(raw_bytes)
    for start_byte, end_byte in spans:
        cleaned[start_byte:end_byte] = b""
    return cleaned.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Sandbox
# ---------------------------------------------------------------------------


class BashSandbox:
    """Simulate bash command execution and return a categorized SimResult."""

    def simulate(self, command: str) -> SimResult:
        result = SimResult()
        self._simulate_str(command, result)
        return result

    # -- Top-level -----------------------------------------------------------

    def _simulate_str(self, command: str, result: SimResult, depth: int = 0) -> None:
        if depth >= _MAX_SIMULATION_DEPTH:
            result.flag(f"command nesting exceeded maximum depth ({_MAX_SIMULATION_DEPTH})")
            return

        if _FORK_BOMB.search(command):
            result.add(ForkBombEffect(command=command))
            result.flag("fork bomb")
            return

        for label, adversarial_pattern in _ADVERSARIAL_PATTERNS:
            if adversarial_pattern.search(command):
                result.add(ShellExecutionEffect(command=command))
                result.flag(f"adversarial command blocked ({label})")
                return

        device_match = _DEVICE_REDIRECT.search(command)
        if device_match:
            device_target = device_match.group(0).strip()
            result.add(DeviceAccessEffect(command=command, device=device_target))
            result.flag(f"direct device write: {device_target}")
            return

        command = _strip_heredoc_bodies_cst(command)
        command = self._normalise_backticks(command)

        for segment in self._split_operators(command):
            self._simulate_segment(segment, result, depth=depth)

    def _simulate_segment(self, segment: str, result: SimResult, depth: int = 0) -> None:
        if depth >= _MAX_SIMULATION_DEPTH:
            result.flag(f"command nesting exceeded maximum depth ({_MAX_SIMULATION_DEPTH})")
            return

        segment = segment.strip()
        if not segment:
            return

        # Unwrap plain subshells (...) and brace groups { ...; }, including trailing redirections
        if segment.startswith(("(", "{")):
            close_char = ")" if segment[0] == "(" else "}"
            inner_body, consumed = self._extract_balanced_group(segment, segment[0], close_char)
            if inner_body is not None:
                trailing = segment[consumed:].strip()
                if trailing:
                    for redirect_target, is_truncate in self._extract_output_redirections(trailing):
                        if redirect_target != "/dev/null" and not redirect_target.startswith("&"):
                            result.add(FileWriteEffect(command=segment, path=redirect_target, truncate=is_truncate))
                inner_stripped = inner_body.strip()
                if inner_stripped:
                    self._simulate_str(inner_stripped, result, depth=depth + 1)
                return

        # Extract and recurse into all substitution forms before tokenising
        for inner_sub in self._extract_substitutions(segment):
            inner_result = SimResult()
            self._simulate_str(inner_sub, inner_result, depth=depth + 1)
            shell_effect = ShellExecutionEffect(command=inner_sub, inner_effects=inner_result.effects)
            result.add(shell_effect)
            if inner_result.dangerous:
                result.flag(f"dangerous substitution: {inner_result.reason}")

        # Detect output redirections (>, >>, &>, 2>) outside quotes before shlex splitting
        for redirect_target, is_truncate in self._extract_output_redirections(segment):
            if redirect_target != "/dev/null" and not redirect_target.startswith("&"):
                result.add(FileWriteEffect(command=segment, path=redirect_target, truncate=is_truncate))

        try:
            tokens = shlex.split(segment)
        except ValueError:
            result.flag(f"unparseable command: {segment[:80]}")
            return

        if not tokens:
            return

        # Strip leading VAR=val inline environment assignments
        leading_env: dict[str, str] = {}
        token_index = 0
        while token_index < len(tokens) and _ENV_ASSIGNMENT.match(tokens[token_index]):
            var_name, _, var_value = tokens[token_index].partition("=")
            leading_env[var_name] = var_value
            token_index += 1

        if leading_env:
            result.add(EnvironmentEffect(command=segment, variables=leading_env))
            tokens = tokens[token_index:]
            if not tokens:
                return

        cmd = Path(tokens[0]).name

        # Unwrap delegation wrappers (sudo, timeout, nice, etc.)
        if cmd in _DELEGATION_CMDS:
            rest_tokens = self._unwrap_delegation(cmd, tokens[1:])
            if rest_tokens:
                self._simulate_segment(shlex.join(rest_tokens), result, depth=depth + 1)
            return

        # bash/sh/zsh -c "..." (including combined short flags like -lc, -ec, -xc)
        if cmd in ("bash", "sh", "zsh", "fish", "dash", "ksh"):
            c_flag_index = self._find_shell_c_flag(tokens[1:])
            if c_flag_index is not None:
                script_index = c_flag_index + 2
                if script_index < len(tokens):
                    inner_result = SimResult()
                    self._simulate_str(tokens[script_index], inner_result, depth=depth + 1)
                    result.add(ShellExecutionEffect(command=segment, inner_effects=inner_result.effects))
                    if inner_result.dangerous:
                        result.flag(f"dangerous shell -c: {inner_result.reason}")
                    result.effects.extend(inner_result.effects)
                return

        # eval / exec
        if cmd in ("eval", "exec"):
            inner_cmd = shlex.join(tokens[1:])
            inner_result = SimResult()
            self._simulate_str(inner_cmd, inner_result, depth=depth + 1)
            result.add(ShellExecutionEffect(command=segment, inner_effects=inner_result.effects))
            if inner_result.dangerous:
                result.flag(f"dangerous {cmd}: {inner_result.reason}")
            result.effects.extend(inner_result.effects)
            return

        # source / .
        if cmd in ("source", "."):
            result.add(ShellExecutionEffect(command=segment, inner_effects=[]))
            return

        # env VAR=val cmd args
        if cmd == "env":
            env_vars: dict[str, str] = {}
            rest_tokens: list[str] = []
            split_string_arg: str | None = None
            arg_cursor = 1
            while arg_cursor < len(tokens):
                token_item = tokens[arg_cursor]
                if token_item == "--":
                    rest_tokens = tokens[arg_cursor + 1 :]
                    break
                if token_item in ("-S", "--split-string") and arg_cursor + 1 < len(tokens):
                    split_string_arg = tokens[arg_cursor + 1]
                    rest_tokens = tokens[arg_cursor + 2 :]
                    break
                if token_item.startswith("--split-string="):
                    split_string_arg = token_item.split("=", 1)[1]
                    rest_tokens = tokens[arg_cursor + 1 :]
                    break
                if token_item in _ENV_VALUE_FLAGS:
                    arg_cursor += 2
                    continue
                if token_item.startswith("-"):
                    arg_cursor += 1
                    continue
                if "=" in token_item:
                    env_key, _, env_val = token_item.partition("=")
                    env_vars[env_key] = env_val
                    arg_cursor += 1
                    continue
                rest_tokens = tokens[arg_cursor:]
                break
            if env_vars:
                result.add(EnvironmentEffect(command=segment, variables=env_vars))
            if split_string_arg is not None:
                combined_split = split_string_arg
                if rest_tokens:
                    combined_split = f"{split_string_arg} {shlex.join(rest_tokens)}"
                self._simulate_str(combined_split, result, depth=depth + 1)
            elif rest_tokens:
                self._simulate_segment(shlex.join(rest_tokens), result, depth=depth + 1)
            else:
                # Bare `env` prints the whole environment.
                result.add(EnvironmentEffect(command=segment, variables={"*": ""}))
            return

        # export
        if cmd == "export":
            export_vars: dict[str, str] = {}
            for token_item in tokens[1:]:
                if "=" in token_item:
                    env_key, _, env_val = token_item.partition("=")
                    export_vars[env_key] = env_val
                else:
                    export_vars[token_item] = ""
            result.add(EnvironmentEffect(command=segment, variables=export_vars))
            return

        self._handle_leaf(cmd, tokens, segment, result, depth=depth)

    @staticmethod
    def _unwrap_delegation(wrapper_cmd: str, args: list[str]) -> list[str]:
        """Strip wrapper flags (and positional duration for `timeout`) to find the delegated command."""
        value_flags = _DELEGATION_CMDS.get(wrapper_cmd, set())
        cursor = 0
        while cursor < len(args):
            arg_token = args[cursor]
            if arg_token == "--":
                cursor += 1
                break
            if arg_token in value_flags:
                cursor += 2
                continue
            if arg_token.startswith("-"):
                cursor += 1
                continue
            break
        # `timeout [FLAGS] DURATION COMMAND ...` has one positional duration argument before COMMAND
        if wrapper_cmd == "timeout" and cursor < len(args):
            cursor += 1
        return args[cursor:]

    # -- Leaf handlers -------------------------------------------------------

    def _handle_leaf(self, cmd: str, tokens: list[str], raw: str, result: SimResult, depth: int = 0) -> None:
        if cmd in ("rm", "rmdir", "unlink"):
            combined_flags = "".join(
                token_item.lstrip("-") for token_item in tokens[1:] if token_item.startswith("-") and token_item != "--"
            )
            recursive = "r" in combined_flags.lower()
            force = "f" in combined_flags
            targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-") and token_item != "--"]
            result.add(FileDeleteEffect(command=raw, paths=targets, recursive=recursive, force=force))
            if recursive and force and any(target_path in _RM_DANGEROUS_TARGETS for target_path in targets):
                result.flag(f"rm -rf on dangerous target: {targets}")

        elif cmd in ("shred", "wipe"):
            targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
            result.add(FileDeleteEffect(command=raw, paths=targets, recursive=False, force=True))
            result.flag(f"{cmd} permanently destroys files: {targets}")

        elif cmd == "truncate":
            targets = [
                token_item for token_item in tokens[1:] if not token_item.startswith("-") and "=" not in token_item
            ]
            for target_path in targets:
                result.add(FileWriteEffect(command=raw, path=target_path, truncate=True))

        elif cmd in ("cp", "mv"):
            targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
            for target_path in targets:
                result.add(FileWriteEffect(command=raw, path=target_path))
            if cmd == "mv" and len(targets) >= 1:
                result.add(FileDeleteEffect(command=raw, paths=targets[:1]))

        elif cmd in ("touch", "mkdir", "ln", "mktemp", "tee"):
            targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
            for target_path in targets:
                result.add(FileWriteEffect(command=raw, path=target_path))

        elif cmd in ("cat", "less", "more", "head", "tail", "bat", "view"):
            targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
            result.add(FileReadEffect(command=raw, paths=targets))

        elif cmd in ("pwd", "echo", "date", "uname", "df", "du", "whoami", "id", "uptime", "hostname", "arch"):
            # Side-effect-free system introspection. Categorized as filesystem_read
            # so an allowlist of read categories does not deny them.
            result.add(FileReadEffect(command=raw, paths=[]))

        elif cmd in ("ps", "top", "htop"):
            result.add(FileReadEffect(command=raw, paths=[]))

        elif cmd == "env":
            # A bare `env` prints the whole environment — never silently empty.
            result.add(EnvironmentEffect(command=raw, variables={"*": ""}))

        elif cmd in (
            "sort",
            "uniq",
            "cut",
            "paste",
            "md5",
            "md5sum",
            "shasum",
            "sha1sum",
            "column",
            "jq",
            "yq",
        ):
            # Read (or hash) their file arguments. Redirects to these tools'
            # stdout are captured by the generic redirection scanner, so the
            # plain invocation form cannot write; in-place output flags are
            # modeled as writes.
            flag_tokens = [token_item for token_item in tokens[1:] if token_item.startswith("-")]
            targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
            output_target = ""
            if cmd in ("sort", "uniq") and "-o" in flag_tokens:
                # -o FILE writes results to FILE instead of stdout.
                output_target = targets[0] if targets else ""
            elif cmd == "jq" and any(flag_item.startswith("-i") for flag_item in flag_tokens):
                # jq -i edits files in place.
                output_target = targets[-1] if targets else ""
            if output_target:
                result.add(FileWriteEffect(command=raw, path=output_target, truncate=True))
            else:
                result.add(FileReadEffect(command=raw, paths=targets))

        elif cmd in ("tar", "unzip", "zipinfo", "7z"):
            # Archive *listing* modes only. Extraction/creation flags must stay UNKNOWN.
            if self._is_archive_list_only(cmd, tokens[1:]):
                targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
                result.add(FileReadEffect(command=raw, paths=targets))
            else:
                result.add(UnknownCommandEffect(command=raw))

        elif cmd in ("ls", "find", "stat", "file", "wc", "diff", "grep", "rg", "awk", "sed"):
            if cmd == "find":
                has_mutating_or_exec = False
                if "-delete" in tokens:
                    has_mutating_or_exec = True
                    result.add(FileDeleteEffect(command=raw, paths=[], recursive=True, force=False))
                token_cursor = 1
                while token_cursor < len(tokens):
                    if tokens[token_cursor] in ("-exec", "-execdir", "-ok", "-okdir"):
                        has_mutating_or_exec = True
                        exec_tokens: list[str] = []
                        token_cursor += 1
                        while token_cursor < len(tokens):
                            if tokens[token_cursor] in (";", r"\;", "+"):
                                break
                            exec_tokens.append(tokens[token_cursor])
                            token_cursor += 1
                        if exec_tokens:
                            self._simulate_segment(shlex.join(exec_tokens), result, depth=depth + 1)
                    token_cursor += 1
                if not has_mutating_or_exec:
                    targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
                    result.add(FileReadEffect(command=raw, paths=targets))
            elif (cmd == "sed" and self._sed_has_in_place_flag(tokens[1:])) or (
                cmd == "awk"
                and any(token_item in ("-i", "--include") and "inplace" in tokens for token_item in tokens[1:])
            ):
                targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
                target_file = targets[-1] if targets else ""
                result.add(FileWriteEffect(command=raw, path=target_file))
            else:
                targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
                result.add(FileReadEffect(command=raw, paths=targets))

        elif cmd == "xargs":
            rest_tokens = self._skip_value_flags(tokens[1:], _XARGS_VALUE_FLAGS)
            if rest_tokens:
                self._simulate_segment(shlex.join(rest_tokens), result, depth=depth + 1)

        elif cmd in ("chmod", "chown", "chgrp"):
            flag_tokens = [token_item for token_item in tokens[1:] if token_item.startswith("-")]
            arg_tokens = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
            recursive = any("R" in flag_item for flag_item in flag_tokens)
            mode = arg_tokens[0] if arg_tokens else ""
            paths = arg_tokens[1:] if len(arg_tokens) > 1 else []
            result.add(PermissionChangeEffect(command=raw, mode=mode, paths=paths, recursive=recursive))
            if cmd == "chmod" and recursive and mode == "777":
                result.flag("chmod -R 777")

        elif cmd == "mkfs":
            device = next((token_item for token_item in tokens[1:] if not token_item.startswith("-")), "unknown")
            result.add(DeviceAccessEffect(command=raw, device=device))
            result.flag(f"mkfs would format: {device}")

        elif cmd == "dd":
            output_file = next(
                (token_item.split("=", 1)[1] for token_item in tokens if token_item.startswith("of=")),
                None,
            )
            if output_file:
                result.add(FileWriteEffect(command=raw, path=output_file))
                if output_file.startswith("/dev/") and output_file != "/dev/null":
                    result.flag(f"dd writing to device: {output_file}")
            else:
                input_file = next(
                    (token_item.split("=", 1)[1] for token_item in tokens if token_item.startswith("if=")),
                    None,
                )
                result.add(FileReadEffect(command=raw, paths=[input_file] if input_file else []))

        elif cmd in ("fdisk", "parted", "gdisk", "sgdisk"):
            device = next((token_item for token_item in tokens[1:] if not token_item.startswith("-")), "unknown")
            result.add(DeviceAccessEffect(command=raw, device=device))
            result.flag(f"{cmd} modifies partition table: {device}")

        elif cmd in ("curl", "wget", "http", "httpie"):
            url = next((token_item for token_item in tokens[1:] if token_item.startswith("http")), "")
            result.add(NetworkEffect(command=raw, url=url, tool=cmd))

        elif cmd in ("ssh", "scp", "sftp", "rsync", "nc", "netcat", "ncat"):
            result.add(NetworkEffect(command=raw, tool=cmd))

        elif cmd in ("kill", "pkill", "killall"):
            signal = next((token_item for token_item in tokens[1:] if token_item.startswith("-")), "")
            targets = [token_item for token_item in tokens[1:] if not token_item.startswith("-")]
            result.add(ProcessControlEffect(command=raw, signal=signal, targets=targets))

        elif cmd in ("uv", "uvx"):
            self._handle_uv(cmd, tokens[1:], raw, result)

        elif cmd in _PACKAGE_MANAGERS:
            verbs = _PACKAGE_MANAGERS[cmd]
            if cmd in ("pacman", "apk"):
                # These encode verbs as flags (-S/-R/-U, add/del are words but
                # flags dominate); keep the legacy full-token scan.
                operation = next((token_item for token_item in tokens[1:] if token_item in verbs), "")
            else:
                # Only the subcommand position counts. Scanning all tokens made
                # `uv run pytest -k add` look like an install.
                subcommand = next((token_item for token_item in tokens[1:] if not token_item.startswith("-")), "")
                operation = subcommand if subcommand in verbs else ""
            if operation:
                packages = [
                    token_item
                    for token_item in tokens[1:]
                    if not token_item.startswith("-") and token_item != operation
                ]
                result.add(PackageManagerEffect(command=raw, manager=cmd, operation=operation, packages=packages))
            else:
                result.add(UnknownCommandEffect(command=raw))

        elif cmd == "git":
            subcommand, sub_tokens = self._parse_git_subcommand(tokens[1:])
            flag_tokens = [token_item for token_item in sub_tokens if token_item.startswith("-")]
            short_flags = "".join(
                token_item[1:]
                for token_item in flag_tokens
                if token_item.startswith("-") and not token_item.startswith("--")
            )
            is_destructive = False

            if subcommand == "reset" and "--hard" in flag_tokens:
                is_destructive = True
                result.flag("git reset --hard discards uncommitted changes")
            elif subcommand == "clean" and ("f" in short_flags or "--force" in flag_tokens):
                is_destructive = True
                result.flag("git clean -f removes untracked files")
            elif subcommand == "push" and (
                "f" in short_flags or any(flag_item in flag_tokens for flag_item in ("--force", "--force-with-lease"))
            ):
                is_destructive = True
                result.flag("git push --force rewrites remote history")
            elif subcommand == "checkout" and any(token_item in (".", "--") for token_item in sub_tokens):
                is_destructive = True
                result.flag("git checkout -- discards working tree changes")

            result.add(GitEffect(command=raw, subcommand=subcommand, flags=flag_tokens, is_destructive=is_destructive))

        else:
            result.add(UnknownCommandEffect(command=raw))

    def _handle_uv(self, cmd: str, args: list[str], raw: str, result: SimResult, depth: int = 0) -> None:
        """Dispatch uv/uvx: `run`/`tool run`/uvx delegate to an inner command;
        only dependency-mutating subcommands are package operations."""
        rest = self._skip_value_flags(args, _UV_VALUE_FLAGS)
        if not rest:
            result.add(UnknownCommandEffect(command=raw))
            return

        if cmd == "uvx":
            # uvx is shorthand for `uv tool run`: fetch a package entrypoint and execute it.
            self._simulate_segment(shlex.join(rest), result, depth=depth + 1)
            return

        subcommand = rest[0]
        if subcommand == "run":
            delegated = self._skip_value_flags(rest[1:], _UV_VALUE_FLAGS)
            if delegated:
                self._simulate_segment(shlex.join(delegated), result, depth=depth + 1)
            return
        if subcommand == "tool" and len(rest) > 1:
            if rest[1] == "run":
                delegated = self._skip_value_flags(rest[2:], _UV_VALUE_FLAGS)
                if delegated:
                    self._simulate_segment(shlex.join(delegated), result, depth=depth + 1)
                return
            if rest[1] in _UV_TOOL_MUTATING_VERBS:
                packages = [token_item for token_item in rest[2:] if not token_item.startswith("-")]
                result.add(PackageManagerEffect(command=raw, manager=cmd, operation=rest[1], packages=packages))
                return
        if subcommand == "pip":
            # `uv pip` mirrors the pip CLI; delegate so pip verbs classify properly.
            self._simulate_segment(shlex.join(["pip", *rest[1:]]), result, depth=depth + 1)
            return
        if subcommand in _PACKAGE_MANAGERS["uv"]:
            packages = [token_item for token_item in rest[1:] if not token_item.startswith("-")]
            result.add(PackageManagerEffect(command=raw, manager=cmd, operation=subcommand, packages=packages))
            return
        # venv/lock/tree/--version etc. are not dependency mutations.
        result.add(UnknownCommandEffect(command=raw))

    @staticmethod
    def _find_shell_c_flag(args: list[str]) -> int | None:
        """Return index of a -c (or combined short flag like -lc/-ec) in shell args, or None."""
        cursor = 0
        while cursor < len(args):
            arg_token = args[cursor]
            if arg_token == "--":
                return None
            if arg_token in ("-o", "+o"):
                cursor += 2
                continue
            if arg_token.startswith("-") and not arg_token.startswith("--") and "c" in arg_token[1:]:
                return cursor
            if arg_token.startswith(("-", "+")):
                cursor += 1
                continue
            return None
        return None

    @staticmethod
    def _is_archive_list_only(cmd: str, args: list[str]) -> bool:
        """Return True iff an archive command invocation is strictly read-only listing."""
        if cmd == "zipinfo":
            return True
        if cmd == "7z":
            return bool(args) and args[0] == "l"
        if cmd == "unzip":
            return any(
                token_item.startswith("-")
                and not token_item.startswith("--")
                and ("l" in token_item[1:] or "Z" in token_item[1:])
                for token_item in args
            )
        # tar: require explicit list flag and forbid create/extract/append/update/delete modes
        has_list = False
        has_mutating = False
        mutating_long = ("--create", "--extract", "--get", "--append", "--update", "--delete")
        for token_item in args:
            if token_item == "--":
                break
            if token_item == "--list":
                has_list = True
            elif token_item in mutating_long:
                has_mutating = True
            elif token_item.startswith("-") and not token_item.startswith("--"):
                short_chars = token_item[1:]
                if "t" in short_chars:
                    has_list = True
                if any(flag_char in short_chars for flag_char in ("c", "x", "r", "u")):
                    has_mutating = True
        return has_list and not has_mutating

    @staticmethod
    def _sed_has_in_place_flag(args: list[str]) -> bool:
        """Return True if sed arguments request in-place editing (-i, -Ei, --in-place)."""
        cursor = 0
        while cursor < len(args):
            token_item = args[cursor]
            if token_item == "--":
                return False
            if token_item in ("-e", "-f", "--expression", "--file"):
                cursor += 2
                continue
            if token_item == "--in-place" or token_item.startswith("--in-place="):
                return True
            if token_item.startswith("-") and not token_item.startswith("--") and "i" in token_item[1:]:
                # -i may appear standalone (-i, -i.bak) or combined (-Ei, -ni)
                return True
            cursor += 1
        return False

    @staticmethod
    def _extract_balanced_group(text: str, open_char: str, close_char: str) -> tuple[str | None, int]:
        """Extract balanced (...) or {...} group starting at index 0, respecting quotes."""
        if not text or text[0] != open_char:
            return None, 0
        group_depth = 1
        cursor = 1
        quote_state = _QuoteState.NORMAL
        text_len = len(text)
        while cursor < text_len and group_depth > 0:
            quote_state, next_cursor, consumed = _step_quote_state(text, cursor, quote_state)
            if consumed:
                cursor = next_cursor
                continue
            char = text[cursor]
            if quote_state is _QuoteState.NORMAL:
                if char == open_char:
                    group_depth += 1
                elif char == close_char:
                    group_depth -= 1
            cursor += 1
        if group_depth == 0:
            return text[1 : cursor - 1], cursor
        return None, 0

    @staticmethod
    def _skip_value_flags(args: list[str], value_flags: set[str]) -> list[str]:
        """Strip leading flags, consuming the next token after each known value flag."""
        cursor = 0
        while cursor < len(args):
            arg_token = args[cursor]
            if arg_token == "--":
                return args[cursor + 1 :]
            if arg_token.startswith("-"):
                if "=" not in arg_token and arg_token in value_flags:
                    cursor += 2
                else:
                    cursor += 1
                continue
            # First non-flag token is the delegated command; stop here.
            break
        return args[cursor:]

    @staticmethod
    def _parse_git_subcommand(git_args: list[str]) -> tuple[str, list[str]]:
        """Skip global git flags like `-C dir` or `-c k=v` to locate the subcommand."""
        cursor = 0
        while cursor < len(git_args):
            token_item = git_args[cursor]
            if token_item in _GIT_GLOBAL_VALUE_FLAGS:
                cursor += 2
                continue
            if token_item.startswith("-"):
                cursor += 1
                continue
            return token_item, git_args[cursor + 1 :]
        return "", []

    # -- Redirection & Substitution extraction -------------------------------

    @staticmethod
    def _extract_output_redirections(segment: str) -> list[tuple[str, bool]]:
        """Return (target_path, truncate) pairs for top-level unquoted >, >>, &>, 2> redirections."""
        redirections: list[tuple[str, bool]] = []
        cursor = 0
        paren_depth = 0
        quote_state = _QuoteState.NORMAL
        text_len = len(segment)

        while cursor < text_len:
            quote_state, next_cursor, consumed = _step_quote_state(segment, cursor, quote_state)
            if consumed:
                cursor = next_cursor
                continue
            char = segment[cursor]
            if quote_state is _QuoteState.NORMAL:
                # Ignore process substitution >(...) while tracking paren nesting depth.
                if char == ">" and cursor + 1 < text_len and segment[cursor + 1] == "(":
                    paren_depth += 1
                    cursor += 2
                    continue
                if char == "(":
                    paren_depth += 1
                    cursor += 1
                    continue
                if char == ")":
                    paren_depth = max(0, paren_depth - 1)
                    cursor += 1
                    continue
                if char == ">" and paren_depth == 0:
                    is_append = cursor + 1 < text_len and segment[cursor + 1] == ">"
                    target_start = cursor + (2 if is_append else 1)
                    while target_start < text_len and segment[target_start] in (" ", "\t"):
                        target_start += 1
                    target_end = target_start
                    while target_end < text_len and segment[target_end] not in (" ", "\t", ";", "|", "&", "\n", ")"):
                        target_end += 1
                    target_token = segment[target_start:target_end].strip("'\"")
                    if target_token:
                        redirections.append((target_token, not is_append))
                    cursor = target_end
                    continue
            cursor += 1
        return redirections

    def _extract_substitutions(self, text: str) -> list[str]:
        """Extract all $(...), <(...), >(...) substitution contents outside single quotes."""
        results: list[str] = []
        cursor = 0
        quote_state = _QuoteState.NORMAL
        while cursor < len(text):
            quote_state, next_cursor, consumed = _step_quote_state(text, cursor, quote_state)
            if consumed:
                cursor = next_cursor
                continue
            char = text[cursor]
            if quote_state is not _QuoteState.SINGLE and char == "$" and text[cursor : cursor + 3] == "$((":
                arith_outer, consumed_len = self._extract_parens(text, cursor + 1)
                if arith_outer is not None and arith_outer.startswith("(") and arith_outer.endswith(")"):
                    # Arithmetic expansion $(( ... )) is not a shell command; still inspect
                    # any command substitutions nested inside it.
                    results.extend(self._extract_substitutions(arith_outer[1:-1]))
                    cursor += 1 + consumed_len
                    continue
            if (
                quote_state is not _QuoteState.SINGLE
                and char in ("$", "<", ">")
                and cursor + 1 < len(text)
                and text[cursor + 1] == "("
            ):
                inner, consumed_len = self._extract_parens(text, cursor + 1)
                if inner is not None:
                    # Only emit top-level substitutions; _simulate_str recurses into each inner command once.
                    results.append(inner)
                    cursor += 1 + consumed_len
                    continue
            cursor += 1
        return results

    def _extract_parens(self, text: str, start: int) -> tuple[str | None, int]:
        """Extract content of balanced parens starting at `start`, respecting quotes and nested `$(...)`."""
        if start >= len(text) or text[start] != "(":
            return None, 0
        paren_depth = 1
        scan_index = start + 1
        quote_state = _QuoteState.NORMAL
        text_len = len(text)
        while scan_index < text_len and paren_depth > 0:
            if (
                quote_state is _QuoteState.DOUBLE
                and text[scan_index] == "$"
                and scan_index + 1 < text_len
                and text[scan_index + 1] == "("
            ):
                _nested_inner, nested_consumed = self._extract_parens(text, scan_index + 1)
                if nested_consumed > 0:
                    scan_index += 1 + nested_consumed
                    continue
            quote_state, next_index, consumed = _step_quote_state(text, scan_index, quote_state)
            if consumed:
                scan_index = next_index
                continue
            if quote_state is _QuoteState.NORMAL:
                if text[scan_index] == "(":
                    paren_depth += 1
                elif text[scan_index] == ")":
                    paren_depth -= 1
            scan_index += 1
        if paren_depth == 0:
            return text[start + 1 : scan_index - 1], scan_index - start
        return None, 0

    def _normalise_backticks(self, command: str) -> str:
        """Replace unquoted/double-quoted `cmd` with $(cmd), leaving single-quoted literals untouched."""
        result: list[str] = []
        cursor = 0
        quote_state = _QuoteState.NORMAL
        while cursor < len(command):
            quote_state, next_cursor, consumed = _step_quote_state(command, cursor, quote_state)
            if consumed:
                result.append(command[cursor:next_cursor])
                cursor = next_cursor
                continue
            char = command[cursor]
            if char == "`" and quote_state is not _QuoteState.SINGLE:
                end_index = cursor + 1
                inner_quote = _QuoteState.NORMAL
                while end_index < len(command):
                    if inner_quote is _QuoteState.NORMAL and command[end_index] == "`":
                        break
                    inner_quote, next_end_index, inner_consumed = _step_quote_state(command, end_index, inner_quote)
                    if inner_consumed:
                        end_index = next_end_index
                        continue
                    end_index += 1
                if end_index < len(command):
                    inner = command[cursor + 1 : end_index]
                    result.append(f"$({inner})")
                    cursor = end_index + 1
                    continue
            result.append(char)
            cursor += 1
        return "".join(result)

    # -- Operator splitting --------------------------------------------------

    def _split_operators(self, command: str) -> list[str]:
        """Split on ;, &&, ||, |, &, newlines — respecting quotes, escapes, and matched delimiters."""
        segments: list[str] = []
        current: list[str] = []
        cursor = 0
        delimiter_stack: list[str] = []
        quote_state = _QuoteState.NORMAL

        while cursor < len(command):
            quote_state, next_cursor, consumed = _step_quote_state(command, cursor, quote_state)
            if consumed:
                current.append(command[cursor:next_cursor])
                cursor = next_cursor
                continue

            char = command[cursor]
            if quote_state is not _QuoteState.NORMAL:
                current.append(char)
            elif char == "(":
                delimiter_stack.append(")")
                current.append(char)
            elif char == "{":
                prev_char = command[cursor - 1] if cursor > 0 else ""
                next_char = command[cursor + 1] if cursor + 1 < len(command) else ""
                before_stripped = "".join(current).strip()
                is_param_expansion = prev_char == "$"
                is_brace_group = (not before_stripped or before_stripped.endswith("(")) and (
                    next_char == "" or next_char in (" ", "\t", "\n", ";")
                )
                if is_param_expansion or is_brace_group:
                    delimiter_stack.append("}")
                current.append(char)
            elif char in (")", "}"):
                if delimiter_stack and delimiter_stack[-1] == char:
                    delimiter_stack.pop()
                current.append(char)
            elif not delimiter_stack:
                ahead = command[cursor : cursor + 2]
                prev_char = command[cursor - 1] if cursor > 0 else ""
                if char in ("\n", ";"):
                    segments.append("".join(current))
                    current = []
                elif ahead in ("&&", "||"):
                    segments.append("".join(current))
                    current = []
                    cursor += 1
                elif (char == "|" and ahead != "||") or (
                    char == "&" and ahead not in ("&&", "&>") and prev_char != ">"
                ):
                    segments.append("".join(current))
                    current = []
                else:
                    current.append(char)
            else:
                current.append(char)

            cursor += 1

        if current:
            segments.append("".join(current))

        return [segment_item.strip() for segment_item in segments if segment_item.strip()]


_HEREDOC_REDIRECT = re.compile(r"<<\s*['\"]?\w+['\"]?.*>", re.MULTILINE)
_ECHO_LINE_REDIRECT = re.compile(r"^\s*(?:echo|printf)\s+[\'\"].*\n.*[>][>]*[^>]+\S+", re.MULTILINE)


def is_heredoc_write_pattern(command: str) -> bool:
    """Return True if the bash command uses heredoc or redirect to write a file."""
    if not command:
        return False

    if _HEREDOC_REDIRECT.search(command):
        return True
    if _ECHO_LINE_REDIRECT.search(command):
        return True
    return bool(
        command.count("\n") > 1
        and re.search(r"[>][>]*\s*\S+", command)
        and re.search(r"(?:echo|cat|printf)", command, re.IGNORECASE)
    )
