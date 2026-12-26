"""Interactive tools for communicating with the user."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from typing import TYPE_CHECKING, Any

from dendrophis.events import (
    MultipleChoiceRequestEvent,
    MultipleChoiceResponseEvent,
    ToolConfirmationCancelledEvent,
)
from dendrophis.tools.base import BaseTool

if TYPE_CHECKING:
    from dendrophis.events.protocol import IEventBus


class AskMultipleChoiceTool(BaseTool):
    """Tool to ask the user a multiple choice question."""

    USER_RESPONSE_TIMEOUT_SECONDS = 300.0

    def __init__(self, event_bus: IEventBus) -> None:
        self._event_bus = event_bus

    @property
    def permission_controlled(self) -> bool:
        return False

    def execution_timeout(self, arguments: dict[str, Any]) -> float | None:
        return self.USER_RESPONSE_TIMEOUT_SECONDS

    @property
    def name(self) -> str:
        return "ask_multiple_choice"

    @property
    def description(self) -> str:
        return "Ask the user a multiple choice question. Halts execution until the user selects an option."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "REQUIRED. The question to ask the user",
                },
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "REQUIRED. A list of strings representing the possible options",
                },
            },
            "required": ["question", "options"],
        }

    async def execute(self, question: str, options: list[str]) -> dict[str, Any]:
        """Ask the user a multiple choice question and wait for response."""
        if not options:
            return {"error": "Options list cannot be empty"}

        request_id = str(uuid.uuid4())
        running_loop = asyncio.get_running_loop()
        future: asyncio.Future[str | None] = running_loop.create_future()

        def _resolve_future(selected_option: str | None) -> None:
            if not future.done():
                future.set_result(selected_option)

        def _on_response(event: MultipleChoiceResponseEvent) -> None:
            if event.request_id != request_id or running_loop.is_closed():
                return
            with contextlib.suppress(RuntimeError):
                running_loop.call_soon_threadsafe(_resolve_future, event.selected_option)

        self._event_bus.subscribe(MultipleChoiceResponseEvent, _on_response)

        try:
            self._event_bus.publish(
                MultipleChoiceRequestEvent(
                    request_id=request_id,
                    question=question,
                    options=options,
                )
            )

            try:
                selected = await asyncio.wait_for(future, timeout=self.USER_RESPONSE_TIMEOUT_SECONDS)
            except TimeoutError:
                self._event_bus.publish(ToolConfirmationCancelledEvent(request_id=request_id, reason="timeout"))
                return {"error": "Timed out waiting for user response"}
            except asyncio.CancelledError:
                self._event_bus.publish(ToolConfirmationCancelledEvent(request_id=request_id, reason="cancelled"))
                raise

            if selected is None:
                return {"error": "User cancelled or escaped the question prompt"}
            return {"selected_option": selected}
        finally:
            self._event_bus.unsubscribe(MultipleChoiceResponseEvent, _on_response)
