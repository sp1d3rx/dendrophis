"""Auto-discovery registry for sidebar panels.

Scans the panels/ directory for subclasses of Panel and
registers them so they can be discovered at runtime.
Also scans ~/.config/dendrophis/panels for user-provided panels.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import pkgutil
import sys
from pathlib import Path
from typing import ClassVar

from dendrophis.ui.widgets.panels.base import Panel

logger = logging.getLogger(__name__)

# Fully-qualified modules that are infrastructure, not panels: the package
# itself and this registry module. (iter_modules() never yields the package's
# own name, so that entry is defensive only.)
_NON_PANEL_MODULES = frozenset({"dendrophis.ui.widgets.panels", "dendrophis.ui.widgets.panels.registry"})

_USER_PANELS_DIR = Path.home() / ".config" / "dendrophis" / "panels"


class PanelRegistry:
    """Registry of discovered panel classes.

    Panels are discovered via the ``discover()`` method which scans the
    panels package for modules and imports them.
    """

    _panels: ClassVar[dict[str, type[Panel]]] = {}

    def __init__(self) -> None:
        raise NotImplementedError("Use class methods, do not instantiate.")

    @classmethod
    def register(cls, panel_class: type[Panel]) -> None:
        """Register a panel class by its panel_id."""
        cls._panels.setdefault(panel_class.panel_id, panel_class)

    @classmethod
    def get(cls, panel_id: str) -> type[Panel] | None:
        """Look up a panel class by id. Returns None if not found."""
        return cls._panels.get(panel_id)

    @classmethod
    def all(cls) -> dict[str, type[Panel]]:
        """Return a copy of all registered panels."""
        return dict(cls._panels)

    @classmethod
    def ids(cls) -> list[str]:
        """Return all registered panel ids, sorted."""
        return sorted(cls._panels)

    @classmethod
    def clear(cls) -> None:
        """Clear the registry (useful for testing)."""
        cls._panels.clear()

    @classmethod
    def discover(cls) -> None:
        """Scan the panels package and import all modules.

        This populates the registry by importing each module, which in turn
        triggers the definition of panel subclasses.
        Also discovers user-provided panels from ~/.config/dendrophis/panels.
        """
        from dendrophis.ui.widgets.panels.base import Panel, TextPanel
        from dendrophis.ui.widgets.panels.event_panel import EventPanel

        panels_pkg = importlib.import_module("dendrophis.ui.widgets.panels")
        for _importer, modname, _ispkg in pkgutil.iter_modules(panels_pkg.__path__, panels_pkg.__name__ + "."):
            if modname in _NON_PANEL_MODULES:
                continue
            try:
                mod = importlib.import_module(modname)
            except ImportError:
                # Log instead of silently swallowing: a broken panel module
                # should be diagnosable, not just invisible.
                logger.warning("Panel module %s failed to import; skipping", modname, exc_info=True)
                continue
            for obj in mod.__dict__.values():
                if isinstance(obj, type) and issubclass(obj, Panel) and obj not in (Panel, TextPanel, EventPanel):
                    cls.register(obj)

        cls._discover_user_panels(Panel, TextPanel, EventPanel)

    @classmethod
    def _discover_user_panels(cls, panel_base: type[Panel], text_panel_base: type, event_panel_base: type) -> None:
        """Discover and load user-provided panels from ~/.config/dendrophis/panels."""
        if not _USER_PANELS_DIR.is_dir():
            return

        for panel_file in _USER_PANELS_DIR.glob("*.py"):
            if panel_file.name.startswith("_"):
                continue

            module_name = f"dendrophis_user_panels_{panel_file.stem}"
            try:
                spec = importlib.util.spec_from_file_location(module_name, panel_file)
                if not spec or not spec.loader:
                    logger.warning("Could not create module spec for user panel %s", panel_file)
                    continue

                mod = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = mod
                spec.loader.exec_module(mod)

                for obj in mod.__dict__.values():
                    if (
                        isinstance(obj, type)
                        and issubclass(obj, panel_base)
                        and obj not in (panel_base, text_panel_base, event_panel_base)
                        and obj.__module__ == module_name
                    ):
                        cls.register(obj)

            except Exception as load_error:
                logger.warning(
                    "Failed to load user panel %s: %s",
                    panel_file,
                    load_error,
                    exc_info=True,
                )
