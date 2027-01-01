"""Opt-in OS kernel sandbox wrapper for subprocess tools (macOS Seatbelt + Linux bubblewrap).

Confines child processes (`bash` and `execute_code`) at the kernel level:
- macOS: `/usr/bin/sandbox-exec` (Seatbelt SBPL profile) — allows reads, confines writes to
  workspace + /tmp, and denies all external outbound network (allows localhost).
- Linux: `bwrap` (bubblewrap) — mounts `/` read-only, bind-mounts workspace and `/tmp` read-write,
  unshares the network namespace (`--unshare-net`), and sets `--die-with-parent`.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Literal

_SANDBOX_EXEC_PATH = "/usr/bin/sandbox-exec"


def is_seatbelt_available() -> bool:
    """Return True on macOS when /usr/bin/sandbox-exec is executable."""
    return sys.platform == "darwin" and os.access(_SANDBOX_EXEC_PATH, os.X_OK)


def is_bwrap_available() -> bool:
    """Return True on Linux when bubblewrap (bwrap) is installed on PATH."""
    return sys.platform.startswith("linux") and shutil.which("bwrap") is not None


def get_os_sandbox_backend() -> Literal["seatbelt", "bwrap"] | None:
    """Return the active OS kernel sandbox backend for the current platform, or None."""
    if is_seatbelt_available():
        return "seatbelt"
    if is_bwrap_available():
        return "bwrap"
    return None


def is_os_sandbox_available() -> bool:
    """Return True when either macOS Seatbelt or Linux bubblewrap is available."""
    return get_os_sandbox_backend() is not None


def format_os_sandbox_unavailable_warning(os_sandbox_enabled: bool) -> str | None:
    """Return a user-facing startup warning whenever OS sandboxing is disabled or unavailable."""
    if not os_sandbox_enabled:
        return "OS sandbox is disabled (tools.os_sandbox: false); bash and execute_code will run unsandboxed."
    if is_os_sandbox_available():
        return None
    if sys.platform.startswith("linux"):
        return (
            "OS sandbox unavailable: 'bwrap' (bubblewrap) was not found on PATH; "
            "bash and execute_code will run unsandboxed. Install bubblewrap to enable kernel sandboxing."
        )
    if sys.platform == "darwin":
        return (
            "OS sandbox unavailable: /usr/bin/sandbox-exec is not executable; "
            "bash and execute_code will run unsandboxed."
        )
    return "OS sandbox is not supported on this platform; bash and execute_code will run unsandboxed."


def _escape_seatbelt_path(raw_path: str) -> str:
    return raw_path.replace("\\", "\\\\").replace('"', '\\"')


def build_seatbelt_profile(workspace: Path | None = None) -> str:
    """Build a macOS Seatbelt SBPL profile confining writes to workspace/tmp and blocking external network."""
    resolved_workspace = (workspace or Path.cwd()).resolve()
    escaped_workspace = _escape_seatbelt_path(str(resolved_workspace))
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network-outbound)\n"
        '(allow network-outbound (remote ip "localhost:*"))\n'
        '(allow network-outbound (local ip "localhost:*"))\n'
        "(deny file-write*)\n"
        "(allow file-write*\n"
        f'    (subpath "{escaped_workspace}")\n'
        '    (subpath "/tmp")\n'
        '    (subpath "/private/tmp")\n'
        '    (subpath "/private/var/folders")\n'
        '    (literal "/dev/null")\n'
        '    (literal "/dev/tty")\n'
        ")\n"
    )


def build_bwrap_argv(
    argv: list[str],
    workspace: Path | None = None,
    *,
    bwrap_binary: str = "bwrap",
) -> list[str]:
    """Build a Linux bubblewrap (bwrap) argv confining writes to workspace/tmp and blocking network."""
    resolved_workspace = str((workspace or Path.cwd()).resolve())
    return [
        bwrap_binary,
        "--unshare-net",
        "--die-with-parent",
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--bind",
        resolved_workspace,
        resolved_workspace,
        "--bind",
        "/tmp",
        "/tmp",
        "--chdir",
        resolved_workspace,
        "--",
        *argv,
    ]


def wrap_argv_with_seatbelt(argv: list[str], workspace: Path | None = None) -> list[str]:
    """Prefix argv with sandbox-exec -p <profile> when available on macOS."""
    if not is_seatbelt_available():
        return list(argv)
    profile = build_seatbelt_profile(workspace=workspace)
    return [_SANDBOX_EXEC_PATH, "-p", profile, *argv]


def wrap_argv_with_os_sandbox(argv: list[str], workspace: Path | None = None) -> list[str]:
    """Wrap argv with the available OS kernel sandbox (macOS Seatbelt or Linux bubblewrap)."""
    backend = get_os_sandbox_backend()
    if backend == "seatbelt":
        return wrap_argv_with_seatbelt(argv, workspace=workspace)
    if backend == "bwrap":
        bwrap_path = shutil.which("bwrap") or "bwrap"
        return build_bwrap_argv(argv, workspace=workspace, bwrap_binary=bwrap_path)
    return list(argv)


def is_os_sandbox_enabled_in_config() -> bool:
    """Check whether tools.os_sandbox is enabled in env or the active Dendrophis config."""
    for env_key in ("DENDROPHIS_OS_SANDBOX", "DENDROPHIS_SEATBELT_SANDBOX"):
        env_override = os.environ.get(env_key, "").strip().lower()
        if env_override in ("1", "true", "yes", "on"):
            return True
        if env_override in ("0", "false", "no", "off"):
            return False
    try:
        from dendrophis.config.loader import ConfigLoader

        return bool(ConfigLoader.load().config.tools.os_sandbox)
    except Exception:
        return False


is_seatbelt_enabled_in_config = is_os_sandbox_enabled_in_config
