"""Settings screen package — structured config editor with schema-driven widgets."""

from dendrophis.ui.screens.settings.schema import (
    SETTINGS_SCHEMA,
    FieldSpec,
    GroupSpec,
    TabSpec,
    WidgetKind,
)
from dendrophis.ui.screens.settings.screen import SettingsScreen
from dendrophis.ui.screens.settings.widgets import McpServerEntryRow, McpServerListEditor, Slider

__all__ = [
    "SETTINGS_SCHEMA",
    "FieldSpec",
    "GroupSpec",
    "McpServerEntryRow",
    "McpServerListEditor",
    "SettingsScreen",
    "Slider",
    "TabSpec",
    "WidgetKind",
]
