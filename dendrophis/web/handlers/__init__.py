"""Pure event-to-wire-payload handlers extracted from EventBridge (bridge.py split, Phase A step 3).

Each submodule holds the handler functions for one event family (memory, tools,
session, misc). EventBridge builds one HandlerContext in __init__ and keeps thin
delegate methods, so the EventBus registration, the REST surface, and the web
tests all keep calling the same ``bridge._handle_*`` names with identical wire
payloads.
"""

from dendrophis.web.handlers.context import HandlerContext

__all__ = ["HandlerContext"]
