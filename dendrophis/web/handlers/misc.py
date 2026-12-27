"""Miscellaneous event handlers: hints and auth failures."""

from __future__ import annotations

from dendrophis.events.types import AuthFailedEvent, HintEvent
from dendrophis.web.handlers.context import HandlerContext


def handle_hint(context: HandlerContext, event: HintEvent) -> None:
    context.broadcast("HINT", {"text": event.text, "icon": event.icon})


def handle_auth_failed(context: HandlerContext, event: AuthFailedEvent) -> None:
    context.broadcast("AUTH_FAILED", {"url": event.url})
    context.broadcast(
        "THOUGHT_LOG",
        {"text": f"🔑 Authentication failed for {event.url} — check your API key.", "level": "error"},
    )
