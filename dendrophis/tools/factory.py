"""Factory for creating built-in tool registries using dynamic discovery and Dependency Injection."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING

from dendrophis.tools.builtins.todo_manager import TodoManager
from dendrophis.tools.discovery import (
    USER_TOOLS_DIR,
    discover_tool_classes,
    discover_tool_classes_from_dirs,
    resolve_dependencies_and_instantiate,
)
from dendrophis.tools.interactive.base import InteractiveBaseTool
from dendrophis.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from dendrophis.events.protocol import IEventBus
    from dendrophis.memory import MemoryStore


def create_builtin_registry(
    event_bus: IEventBus,
    interactive: bool = False,
    memory_store: MemoryStore | None = None,
    no_interactive: bool = False,
    extra_tool_paths: list[str] | None = None,
) -> ToolRegistry:
    """Create a tool registry populated with all built-in tools.

    Args:
        event_bus: The event bus for tools that need it
        interactive: If True, use interactive versions of tools
        memory_store: If provided, add memory tools (save_memory, search_memory, recall_memory, delete_memory)
        no_interactive: If True, skip interactive approval flow for python exec (useful for tests)
        extra_tool_paths: Additional directories scanned for user tool modules,
            on top of the default ~/.config/dendrophis/tools.
    """
    registry = ToolRegistry()
    todo_manager = TodoManager(event_bus)

    dependency_dictionary = {
        "event_bus": event_bus,
        "memory_store": memory_store,
        "store": memory_store,
        "todo_manager": todo_manager,
        "no_interactive": no_interactive,
    }

    # pkgutil.walk_packages recurses into dendrophis.tools.builtins.filesystem automatically.
    package_list = (
        ["dendrophis.tools.builtins", "dendrophis.tools.interactive"] if interactive else ["dendrophis.tools.builtins"]
    )
    discovered_classes = discover_tool_classes(package_list)

    # User-installed tool modules: always scan the default user dir, plus any
    # configured extra paths. External tools confirm-gate unless the class body
    # declares requires_confirmation itself.
    search_dirs = [USER_TOOLS_DIR] + [Path(raw_path).expanduser() for raw_path in (extra_tool_paths or [])]
    for external_class in discover_tool_classes_from_dirs(search_dirs):
        if "requires_confirmation" not in vars(external_class):
            external_class.requires_confirmation = True
        discovered_classes.append(external_class)

    instantiated_tools = []
    for tool_class in discovered_classes:
        # Skip abstract bases and tools that declare themselves out of scope
        # for the main session (subagent-only tools set excluded_from_main_session).
        if inspect.isabstract(tool_class) or getattr(tool_class, "excluded_from_main_session", False):
            continue
        # Never instantiate interactive tools when interactive=False: their __init__
        # subscribes permanently to event_bus, leaking dead listeners.
        if not interactive and issubclass(tool_class, InteractiveBaseTool):
            continue
        tool_instance = resolve_dependencies_and_instantiate(tool_class, dependency_dictionary)
        if tool_instance is not None:
            instantiated_tools.append(tool_instance)

    interactive_tools = [tool for tool in instantiated_tools if isinstance(tool, InteractiveBaseTool)]
    base_tools = [tool for tool in instantiated_tools if not isinstance(tool, InteractiveBaseTool)]

    if interactive:
        for tool in interactive_tools:
            tool.silent = bool(getattr(tool, "silent_in_interactive", False))

        interactive_names = {tool.name for tool in interactive_tools}

        for tool in interactive_tools:
            registry.add(tool)

        for tool in base_tools:
            if tool.name not in interactive_names:
                registry.add(tool)
    else:
        for tool in base_tools:
            registry.add(tool)

    return registry
