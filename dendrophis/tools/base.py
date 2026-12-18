"""Abstract base class for all tools."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTool(ABC):
    """Abstract base class for all Dendrophis tools.

    Declarative policy metadata: tools describe themselves here so no central
    file needs to advertise them. Adding or removing a tool is a one-file job.
    """

    # Registry sort priority (lower sorts earlier).
    order: int = 1000

    # Canonical tool name as a class-level default. Declaring it here lets
    # metadata consumers (policy scans, approval checks) read the name without
    # instantiating; the ``name`` property may still override per instance.
    _declared_name: str | None = None

    # True for tools that modify files on disk. Drives the primer auto-save
    # on first mutation in SessionToolExecutor.
    mutates_files: bool = False

    # Where mutated file paths live in the tool arguments. Dotted keys address
    # top-level fields; "field[].subkey" addresses items of a list field
    # (e.g. patch's edits[].file_path).
    file_path_params: tuple[str, ...] = ("file_path",)

    # True for tools whose results are file contents eligible for read dedup.
    # ContextManager stubs unchanged re-reads of these tools' results.
    reads_files: bool = False

    # True for tools that can touch arbitrary paths (shell, exec, subagents):
    # the mutated set is unknowable, so ContextManager clears every dedup
    # hash after their results arrive.
    blanket_invalidates_files: bool = False

    # Default confirmation requirement. Config permission lists still override.
    requires_confirmation: bool = False

    # Quiet progress reporting in interactive UIs (edit/write/patch previews).
    silent_in_interactive: bool = False

    # Hidden from the main-session registry (subagent-only tools).
    excluded_from_main_session: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        """The unique name of the tool."""
        ...

    @property
    @abstractmethod
    def description(self) -> str:
        """A detailed description of what the tool does."""
        ...

    @property
    @abstractmethod
    def parameters(self) -> dict[str, Any]:
        """JSON Schema defining the tool's parameters."""
        ...

    @abstractmethod
    async def execute(self, **kwargs: Any) -> Any:
        """Execute the tool with the given arguments."""
        ...

    @property
    def self_confirming(self) -> bool:
        """True if this tool handles its own human confirmation internally."""
        return False

    def execution_timeout(self, arguments: dict[str, Any]) -> float | None:
        """Per-call execution timeout in seconds, or None for the executor default.

        The tool's own timeout is the only one that can actually kill a stuck
        subprocess, so the executor adds a margin on top of this value.
        """
        return None

    @property
    def permission_controlled(self) -> bool:
        """False for internal tools that should not appear in permission settings."""
        return True

    @property
    def schema(self) -> dict[str, Any]:
        """Return the tool's schema in OpenAI function-calling format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
