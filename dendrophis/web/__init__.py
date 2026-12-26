"""Web observability module for Dendrophis."""

from __future__ import annotations

from dendrophis.web.bridge import EventBridge, llm_settings_snapshot
from dendrophis.web.server import WebObservabilityServer

__all__ = ["EventBridge", "WebObservabilityServer", "llm_settings_snapshot"]
