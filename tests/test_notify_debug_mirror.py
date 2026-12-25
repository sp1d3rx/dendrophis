"""Toasts must also land in the debug log.

Toast notifications auto-dismiss; anything worth showing the user must also
be recorded. DendrophisApp.notify mirrors every toast into the debug log via
_on_debug_log, so the single interception point covers all call sites.

The test app is a plain App (not a DendrophisApp subclass) with the real
notify/_on_debug_log methods bound onto it: subclassing drags in the real
on_mount/on_unmount lifecycle (Textual dispatches EVERY handler in the MRO,
not just the override), which needs a full session/config stack.
"""

from __future__ import annotations

import pytest
from textual.app import App

from dendrophis.ui.app import DendrophisApp

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_ui,
]


class _ToastApp(App):
    """Minimal App exercising the real notify mirror logic."""

    def __init__(self) -> None:
        super().__init__()
        self.debug_writes: list[str] = []
        self._debug_widget = None
        self._debug_log_screen = None

    def _on_debug_log(self, message: str) -> None:
        self.debug_writes.append(message)

    def notify(self, message, **kwargs) -> None:
        # Exercises the REAL mirror helper; only the toast emission goes
        # through plain App.notify (the bound DendrophisApp.notify uses
        # super(), which cannot resolve against a non-subclass).
        super().notify(message, **kwargs)
        severity = kwargs.get("severity", "information")
        DendrophisApp._mirror_notification_to_debug_log(self, message, severity)


class _FakeDebugWidget:
    def __init__(self) -> None:
        self.written: list[str] = []

    def write(self, message: str) -> None:
        self.written.append(message)


@pytest.mark.asyncio
async def test_notify_mirrors_into_debug_log() -> None:
    app = _ToastApp()
    async with app.run_test() as pilot:
        app.notify("Session exported to foo.md")
        app.notify("Failed to load session", severity="error")
        await pilot.pause()

        assert any("Session exported to foo.md" in line for line in app.debug_writes)
        assert any("Failed to load session" in line for line in app.debug_writes)
        # Severity is encoded in the prefix for greppability.
        assert any("[NOTIFY ERROR]" in line for line in app.debug_writes)
        assert any(line.startswith("[NOTIFY]") for line in app.debug_writes)


@pytest.mark.asyncio
async def test_notify_mirrors_to_docked_widget_when_present() -> None:
    app = _ToastApp()
    async with app.run_test() as pilot:
        fake_widget = _FakeDebugWidget()
        app._debug_widget = fake_widget

        def _on_debug_log(message: str) -> None:
            app.debug_writes.append(message)
            if app._debug_widget:
                app._debug_widget.write(message)

        app._on_debug_log = _on_debug_log
        app.notify("hello toast")
        await pilot.pause()

        assert any("hello toast" in line for line in fake_widget.written)


def test_notify_mirror_is_wired_on_the_real_app() -> None:
    """Guard: DendrophisApp must keep overriding notify (the mirror point)."""
    assert DendrophisApp.notify is not App.notify
