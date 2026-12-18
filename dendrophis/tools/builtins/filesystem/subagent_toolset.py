"""Explicit code-writer subagent toolset.

The main-session registry discovers tools by convention (any BaseTool subclass
in a scanned package), but subagent toolsets are approval-gated: code-writer
gets exactly what this module constructs, nothing more.
"""

from __future__ import annotations

from dendrophis.tools.base import BaseTool
from dendrophis.tools.builtins.filesystem.append import AppendTool
from dendrophis.tools.builtins.filesystem.edit import EditTool
from dendrophis.tools.builtins.filesystem.edit_function import EditFunctionTool
from dendrophis.tools.builtins.filesystem.list_dir import ListDirTool
from dendrophis.tools.builtins.filesystem.patch import PatchTool
from dendrophis.tools.builtins.filesystem.read import ReadTool
from dendrophis.tools.builtins.filesystem.write import WriteTool


def get_agent_tools() -> list[BaseTool]:
    """Factory to create the subagent filesystem toolset."""
    return [
        ReadTool(),
        WriteTool(),
        EditTool(),
        PatchTool(),
        AppendTool(),
        EditFunctionTool(),
        ListDirTool(),
    ]
