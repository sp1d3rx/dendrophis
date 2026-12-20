"""Tool registry — holds and manages available tool instances."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dendrophis.tools.base import BaseTool


def _tool_sort_key(tool: BaseTool) -> tuple[int, str]:
    """Sort key from each tool's self-declared order metadata, name as tiebreak."""
    return (getattr(tool, "order", 1000), tool.name)


class ToolRegistry:
    """Holds all registered tools."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._disabled_tools: dict[str, BaseTool] = {}
        self._schema_cache: list[dict[str, Any]] | None = None

    def add(self, tool: BaseTool) -> None:
        """Add a tool instance to the registry."""
        self._tools[tool.name] = tool
        self._disabled_tools.pop(tool.name, None)
        self._schema_cache = None

    def remove(self, name: str) -> None:
        """Disable and remove a tool from active registration by name."""
        tool = self._tools.pop(name, None)
        if tool:
            self._disabled_tools[name] = tool
            self._schema_cache = None

    def purge(self, name: str) -> None:
        """Completely remove a tool from both active and disabled sets."""
        self._tools.pop(name, None)
        self._disabled_tools.pop(name, None)
        self._schema_cache = None

    def is_disabled(self, name: str) -> bool:
        """Return True if the tool is currently disabled."""
        return name in self._disabled_tools

    def get(self, name: str) -> BaseTool | None:
        """Return the named tool, or None if not registered."""
        return self._tools.get(name)

    def names(self) -> list[str]:
        """Return all registered tool names."""
        return list(self._tools.keys())

    def all(self) -> list[BaseTool]:
        """Return all registered tool instances, ordered by preference."""
        return sorted(self._tools.values(), key=_tool_sort_key)

    def all_schema(self) -> list[dict[str, Any]]:
        """Return list of all tool schemas for OpenAI, ordered by preference."""
        if self._schema_cache is None:
            self._schema_cache = [tool.schema for tool in self.all()]
        return list(self._schema_cache)
