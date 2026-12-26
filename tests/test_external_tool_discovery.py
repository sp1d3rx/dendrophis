"""External custom tool discovery: user directories, confirmation gating, broken modules."""

from __future__ import annotations

from pathlib import Path

from dendrophis.config.schema import ToolsConfig
from dendrophis.events import EventBus
from dendrophis.tools.base import BaseTool
from dendrophis.tools.discovery import discover_tool_classes_from_dirs
from dendrophis.tools.factory import create_builtin_registry

ECHO_TOOL_SOURCE = """
from dendrophis.tools.base import BaseTool


class EchoTool(BaseTool):
    @property
    def name(self):
        return "echo_tool"

    @property
    def description(self):
        return "Echoes the text argument."

    @property
    def parameters(self):
        return {"type": "object", "properties": {"text": {"type": "string"}}}

    async def execute(self, **kwargs):
        return kwargs.get("text", "")
"""

OPT_OUT_TOOL_SOURCE = """
from dendrophis.tools.base import BaseTool


class QuietTool(BaseTool):
    requires_confirmation = False

    @property
    def name(self):
        return "quiet_tool"

    @property
    def description(self):
        return "A tool that opts out of confirmation."

    @property
    def parameters(self):
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs):
        return ""
"""


def _write(directory: Path, file_name: str, source: str) -> Path:
    tool_path = directory / file_name
    tool_path.write_text(source)
    return tool_path


def test_discovery_finds_tool_and_gates_confirmation(tmp_path: Path) -> None:
    _write(tmp_path, "echo_tool.py", ECHO_TOOL_SOURCE)
    discovered = discover_tool_classes_from_dirs([tmp_path])
    assert [tool_class.__name__ for tool_class in discovered] == ["EchoTool"]

    registry = create_builtin_registry(EventBus(), extra_tool_paths=[str(tmp_path)])
    echo_instance = registry.get("echo_tool")
    assert echo_instance is not None
    assert echo_instance.requires_confirmation is True


def test_explicit_opt_out_respected(tmp_path: Path) -> None:
    _write(tmp_path, "quiet_tool.py", OPT_OUT_TOOL_SOURCE)
    registry = create_builtin_registry(EventBus(), extra_tool_paths=[str(tmp_path)])
    quiet_instance = registry.get("quiet_tool")
    assert quiet_instance is not None
    assert quiet_instance.requires_confirmation is False


def test_broken_module_skipped_without_killing_others(tmp_path: Path) -> None:
    _write(tmp_path, "broken.py", "this is not python(((\n")
    _write(tmp_path, "echo_tool.py", ECHO_TOOL_SOURCE)
    registry = create_builtin_registry(EventBus(), extra_tool_paths=[str(tmp_path)])
    assert registry.get("echo_tool") is not None


def test_underscore_files_and_non_python_ignored(tmp_path: Path) -> None:
    _write(tmp_path, "_hidden.py", ECHO_TOOL_SOURCE)
    _write(tmp_path, "notes.txt", "echo_tool")
    discovered = discover_tool_classes_from_dirs([tmp_path])
    assert discovered == []


def test_missing_directory_is_noop(tmp_path: Path) -> None:
    assert discover_tool_classes_from_dirs([tmp_path / "absent"]) == []


def test_config_extra_paths_parses() -> None:
    parsed = ToolsConfig.from_dict({"extra_paths": ["/opt/tools", "~/more"]})
    assert parsed.extra_paths == ["/opt/tools", "~/more"]
