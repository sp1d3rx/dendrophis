"""Settings screen domain: provider, schema broadcast, calibration, REST handlers.

Extracted from bridge.py (bridge.py split, Phase A step 3). WebSettingsScreen
owns the settings provider callable, the attached config session, and the
calibration task; EventBridge keeps thin delegates plus the ``_config_session``
/ ``_settings_provider`` / ``_calibration_task`` property names the web tests
assert on. The small config-session REST payload builders (skills, primer,
export) live here too — they all read the same attached session; the memory
builders got their own module (dendrophis/web/memories.py) because they are
substantial enough to stand alone.

The class is named WebSettingsScreen to avoid colliding with the Textual
settings screen in dendrophis/ui/screens/settings.py.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dendrophis.events.types import (
    ConfigChangeRequest,
    ConfigReloadedEvent,
    ReasoningEffortChangeRequest,
    TemperatureChangeRequest,
)

logger = logging.getLogger(__name__)


def llm_settings_snapshot(llm_config: Any) -> dict[str, Any]:
    """Build the webui settings-screen snapshot from an LLMConfig instance."""
    return {
        "model": getattr(llm_config, "model", ""),
        "temperature": getattr(llm_config, "temperature", None),
        "reasoning_effort": getattr(llm_config, "reasoning_effort", None),
        "max_tokens": getattr(llm_config, "max_tokens", None),
        "top_k": getattr(llm_config, "top_k", None),
        "top_p": getattr(llm_config, "top_p", None),
        "min_p": getattr(llm_config, "min_p", None),
        "repetition_penalty": getattr(llm_config, "repetition_penalty", None),
        "presence_penalty": getattr(llm_config, "presence_penalty", None),
        "frequency_penalty": getattr(llm_config, "frequency_penalty", None),
        "context_limit": getattr(llm_config, "context_limit", None),
        "compaction_threshold": getattr(llm_config, "compaction_threshold", None),
        "timeout": getattr(llm_config, "timeout", None),
    }


class WebSettingsScreen:
    """Settings provider, schema broadcast, calibration, and settings REST handlers.

    Lock-free holder like the other Phase A extractions: ``state_lock`` is the
    bridge's shared RLock, reused exactly where the original methods locked.
    ``broadcast``, ``event_bus_provider``, and ``resolve_target_loop`` are
    injected by EventBridge so the holder never reaches back into the bridge.
    """

    def __init__(
        self,
        *,
        state_lock: threading.RLock,
        broadcast: Callable[[str, dict[str, Any]], None],
        event_bus_provider: Callable[[], Any],
        resolve_target_loop: Callable[[], asyncio.AbstractEventLoop | None],
    ) -> None:
        self._state_lock = state_lock
        self._broadcast = broadcast
        self._event_bus_provider = event_bus_provider
        self._resolve_target_loop = resolve_target_loop
        # Optional callable returning the current settings dict for the
        # webui settings screen; pushed on connect and on every change.
        self.settings_provider: Callable[[], dict[str, Any]] | None = None
        # Session attached for the full schema-driven settings screen.
        self.config_session: Any = None
        self.calibration_task: asyncio.Task[Any] | None = None

    def set_settings_provider(self, provider: Callable[[], dict[str, Any]]) -> None:
        """Register the settings snapshot provider used by the settings screen."""
        self.settings_provider = provider

    def set_config_session(self, session: Any) -> None:
        """Attach the session so the full settings screen can read/apply config."""
        self.config_session = session

    def current_settings(self) -> dict[str, Any] | None:
        if self.settings_provider is None:
            return None
        try:
            return self.settings_provider()
        except Exception:
            logger.debug("Settings provider failed", exc_info=True)
            return None

    def broadcast_settings_schema(self) -> None:
        if self.config_session is None:
            return
        try:
            from dendrophis.web.settings import build_settings_payload

            self._broadcast("SETTINGS_SCHEMA", build_settings_payload(self.config_session))
        except Exception:
            logger.debug("Settings schema broadcast failed", exc_info=True)

    def switch_config_file(self, path: str) -> str | None:
        """Switch the active config file and broadcast the refreshed schema."""
        if self.config_session is None:
            return "No session attached"
        if not path:
            return "Missing config path"
        try:
            self.config_session.switch_config(path)
        except Exception as switch_error:
            return f"Config switch failed: {switch_error}"
        self.broadcast_settings_schema()
        return None

    def save_settings(self, payload: dict[str, Any]) -> str | None:
        """Apply a settings save synchronously; returns an error string or None."""
        if self.config_session is None:
            return "No session attached"
        from dendrophis.web.settings import apply_settings_changes

        try:
            return apply_settings_changes(self.config_session, payload)
        except Exception as save_exception:
            logger.debug("Settings save failed", exc_info=True)
            return f"Save failed: {save_exception}"

    def apply_settings(self, key: str, value: Any) -> str | None:
        """Apply one settings-screen change; returns an error string or None.

        temperature and reasoning_effort go through their dedicated request
        events (which persist and emit change notifications); everything else
        uses the generic ConfigChangeRequest setter.
        """
        event_bus = self._event_bus_provider()
        if event_bus is None:
            return "No event bus attached; settings are unavailable."
        if key == "temperature":
            try:
                parsed_value = float(value)
            except (TypeError, ValueError):
                return f"Invalid temperature: {value!r}"
            event_bus.publish(TemperatureChangeRequest(temperature=parsed_value))
        elif key == "reasoning_effort":
            normalized = str(value).strip().lower() if value is not None else ""
            if normalized == "default":
                normalized = None
            event_bus.publish(ReasoningEffortChangeRequest(reasoning_effort=normalized or None))
        elif key in ("max_tokens", "top_k", "context_limit"):
            try:
                parsed_value = int(value)
            except (TypeError, ValueError):
                return f"Invalid {key}: {value!r}"
            event_bus.publish(ConfigChangeRequest(key=key, value=parsed_value))
        else:
            return f"Unknown setting: {key!r}"
        return None

    def start_calibration(self, payload: dict[str, Any], *, run_calibration: Callable[..., Any]) -> str | None:
        """Kick off background model calibration for the settings screen.

        Returns an error string when calibration cannot start; the result
        itself arrives asynchronously as SETTINGS_CALIBRATION_DONE.
        ``run_calibration`` is the bridge's ``_run_calibration`` delegate, passed
        in so instance-level monkeypatching of that method keeps working.
        """
        if self.config_session is None:
            return "No session attached"
        model_id = str(payload.get("model_id") or "").strip()
        if not model_id:
            return "Please specify a model name to calibrate."
        llm_config = getattr(self.config_session.config, "llm", None)
        base_url = str(payload.get("base_url") or "").strip() or getattr(llm_config, "base_url", "")
        api_key = str(payload.get("api_key") or "").strip() or getattr(llm_config, "api_key", "")
        try:
            target_loop = asyncio.get_running_loop()
        except RuntimeError:
            target_loop = self._resolve_target_loop()
        if target_loop is None or target_loop.is_closed():
            return "Calibration unavailable: no event loop."
        with self._state_lock:
            if self.calibration_task is not None and not self.calibration_task.done():
                return "Calibration already in progress."
            calibration_task = target_loop.create_task(run_calibration(model_id, base_url, api_key))
            self.calibration_task = calibration_task
        return None

    async def run_calibration(self, model_id: str, base_url: str, api_key: str) -> None:
        """Run calibration in the background and push the populated form back to clients."""
        from dendrophis.llm.calibration import (
            calibrate_model,
            diff_calibration_changes,
            format_calibration_changes,
            format_calibration_summary,
            format_injection_warning,
        )

        try:
            capabilities = await calibrate_model(model_id=model_id, base_url=base_url, api_key=api_key, force=True)
            summary_text = format_calibration_summary(capabilities)
            saved_llm = self.config_session.config_loader._raw.get("llm") or {}
            changes_text = format_calibration_changes(diff_calibration_changes(capabilities, saved_llm))
            from dendrophis.web.settings import apply_calibration_to_payload, build_settings_payload

            refreshed_payload = build_settings_payload(self.config_session)
            apply_calibration_to_payload(refreshed_payload, capabilities)
            self._broadcast("SETTINGS_SCHEMA", refreshed_payload)
            if changes_text:
                message = f"Calibrated {model_id} — changes vs saved config: {changes_text}. Review and Save."
            else:
                message = f"Calibrated {model_id} — config already matches ({summary_text})."
            injection_warning = format_injection_warning(model_id, capabilities)
            done_payload: dict[str, Any] = {"model": model_id, "message": message}
            if injection_warning:
                done_payload["warning"] = injection_warning
                event_bus = getattr(self.config_session, "event_bus", None)
                if event_bus is not None:
                    from dendrophis.events import HintEvent

                    event_bus.publish(HintEvent(text=injection_warning, icon="⚠️"))
            self._broadcast("SETTINGS_CALIBRATION_DONE", done_payload)
        except asyncio.CancelledError:
            raise
        except Exception as calibration_error:
            logger.debug("Calibration failed", exc_info=True)
            self._broadcast("SETTINGS_CALIBRATION_DONE", {"model": model_id, "error": str(calibration_error)})
        finally:
            current_task = asyncio.current_task()
            with self._state_lock:
                if self.calibration_task is current_task:
                    self.calibration_task = None

    def handle_settings_save(self, payload: dict[str, Any]) -> None:
        """Apply a full settings-screen save and re-broadcast the schema."""
        error = self.save_settings(payload)
        self._broadcast("SETTINGS_SAVE_RESULT", {"error": error} if error else {"error": None})
        if not error:
            self.broadcast_settings_schema()

    def handle_settings_switch_config(self, path: str) -> None:
        """Switch the active config file from the settings screen header."""
        if self.config_session is None or not path:
            return
        error = self.switch_config_file(path)
        if error:
            self._broadcast("SETTINGS_SAVE_RESULT", {"error": error})

    def handle_settings_changed(self, event: Any) -> None:
        """Re-broadcast the settings snapshot after any settings change."""
        current_settings = self.current_settings()
        if current_settings is not None:
            self._broadcast("SETTINGS", {"settings": current_settings})

    def handle_config_reloaded(self, event: ConfigReloadedEvent) -> None:
        self._broadcast("CONFIG_RELOADED", {"external": event.external})
        self.handle_settings_changed(None)
        self.broadcast_settings_schema()


# ---------------------------------------------------------------------------
# Config-session REST payload builders (small; they all read the attached
# session, so they live with the settings screen module rather than in
# their own files).
# ---------------------------------------------------------------------------


def models_payload(config_session: Any, active_model: str) -> dict[str, Any] | None:
    """Build the MODELS event payload (catalog + active model + favorites) or None.

    Mirrors the original ``EventBridge._models_payload``: ``active_model`` is
    the bridge's live stats model, falling back to the config's llm.model.
    """
    if config_session is None:
        return None
    try:
        models_snapshot = [
            {
                "id": model_info.id,
                "context_window": model_info.context_window,
                "cost_per_1m": model_info.cost_per_1m,
                "supports_tools": model_info.supports_tools,
                "is_text_generation": model_info.is_text_generation,
            }
            for model_info in (getattr(config_session, "models", None) or [])
        ]
        if not models_snapshot:
            return None
        return {
            "models": models_snapshot,
            "active_model": active_model or config_session.config.llm.model,
            "favorites": list(config_session.config.llm.favorite_models),
        }
    except Exception:
        logger.debug("Models payload build failed", exc_info=True)
        return None


def skills_payload(config_session: Any) -> dict[str, Any] | None:
    """Build the list of available skills for sidebar and autocomplete."""
    skill_manager = getattr(config_session, "_skill_manager", None)
    if skill_manager is None:
        return None
    skills_list: list[dict[str, str]] = []
    for skill_name in skill_manager.list_skills():
        skill_instance = skill_manager.get_skill(skill_name)
        if skill_instance is None:
            continue
        first_line = (skill_instance.description or "").splitlines()[0] if skill_instance.description else ""
        skills_list.append({"name": skill_name, "description": first_line})
    return {"skills": skills_list}


def primer_payload(config_session: Any) -> dict[str, Any]:
    """Return tracked primer files and metadata from the attached session."""
    if config_session is None:
        return {"available": False, "files": [], "project_name": ""}
    primer_manager = getattr(config_session, "_primer", None)
    tracked_files: list[str] = []
    if primer_manager is not None and hasattr(primer_manager, "get_tracked_files"):
        with contextlib.suppress(Exception):
            tracked_files = list(primer_manager.get_tracked_files())
    elif hasattr(config_session, "_tracked_files"):
        with contextlib.suppress(Exception):
            tracked_files = list(config_session._tracked_files)
    return {
        "available": True,
        "project_name": str(getattr(primer_manager, "project_name", "") or Path.cwd().name),
        "files": tracked_files,
    }


def track_primer_file(config_session: Any, file_path: str) -> str | None:
    if config_session is None or not hasattr(config_session, "track_file"):
        return "Primer unavailable."
    cleaned_path = file_path.strip()
    if not cleaned_path:
        return "Missing file path."
    if not config_session.track_file(cleaned_path):
        return f"Could not track file: {cleaned_path}"
    return None


def untrack_primer_file(config_session: Any, file_path: str) -> str | None:
    if config_session is None or not hasattr(config_session, "untrack_file"):
        return "Primer unavailable."
    cleaned_path = file_path.strip()
    if not cleaned_path:
        return "Missing file path."
    if not config_session.untrack_file(cleaned_path):
        return f"Could not untrack file: {cleaned_path}"
    return None


def export_session_markdown(config_session: Any) -> tuple[str, str]:
    """Render the current session conversation as Markdown and return (filename, content)."""
    session_id = str(getattr(config_session, "session_id", "") or "session")[:8]
    filename = f"dendrophis-{session_id}.md"
    context_obj = getattr(config_session, "context", None)
    messages = getattr(context_obj, "messages", []) if context_obj is not None else []
    lines: list[str] = [f"# Dendrophis Session `{session_id}`", ""]
    for message_entry in messages:
        if not isinstance(message_entry, dict):
            continue
        role = str(message_entry.get("role", "unknown")).capitalize()
        content = message_entry.get("content", "")
        if isinstance(content, list):
            text_parts = [
                str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("type") == "text"
            ]
            body = "\n".join(text_parts)
        else:
            body = str(content or "")
        if not body.strip():
            continue
        lines.append(f"## {role}")
        lines.append("")
        lines.append(body)
        lines.append("")
    return filename, "\n".join(lines)
