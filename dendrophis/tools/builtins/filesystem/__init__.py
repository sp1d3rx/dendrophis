"""Built-in filesystem tools package.

Tool discovery is convention-based: any module under this package that defines
a concrete BaseTool subclass is picked up automatically by the discovery scan
(dendrophis.tools.discovery). This ``__init__`` intentionally exports nothing —
importing it eagerly would force every tool module to load, defeating the walk.
"""

from __future__ import annotations
