"""Schema-driven settings payload builder and change applier for the webui.

Mirrors the TUI SettingsScreen: the web editor is generated from the same
SETTINGS_SCHEMA (tabs/groups/fields with widget kinds and parse rules), values
are resolved from the live config, and saves round-trip through the raw YAML
dict via config_loader.save + session.reload_config.
"""

from __future__ import annotations

import copy
import io
import logging
from typing import TYPE_CHECKING, Any

from ruamel.yaml import YAML

from dendrophis.config.loader import discover_config_files
from dendrophis.permissions.presets import serialize_presets
from dendrophis.ui.screens.settings.schema import SETTINGS_SCHEMA, FieldSpec, WidgetKind, iter_fields
from dendrophis.ui.widgets.panels import PanelRegistry

if TYPE_CHECKING:
    from dendrophis.session.session import Session

logger = logging.getLogger(__name__)

TOOL_PERM_OPTIONS = [("Allow", "allow"), ("Confirm", "confirm"), ("Deny", "deny")]
CAT_PERM_OPTIONS = [("Auto-approve", "auto"), ("Require confirm", "confirm"), ("Deny", "deny")]


def _get_config_value(config_obj: Any, key_path: tuple[str, ...], default: Any = "") -> Any:
    """Resolve a nested config value by key path (getattr or dict access)."""
    obj = config_obj
    for key in key_path:
        obj = obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)
    return obj


def _serialize_field(field: FieldSpec, config_obj: Any, *, max_context: int = 131072) -> dict[str, Any]:
    value = _get_config_value(config_obj, field.key_path, default="")
    if value is None:
        value = ""
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(item) for item in value)
    serialized_value = str(value)
    # Select widgets carry a "None" sentinel option (Default / Auto-detect);
    # an empty value would match no option and render blank in the browser.
    if (
        field.widget.value == "select"
        and serialized_value == ""
        and any(option_value == "None" for _, option_value in field.options)
    ):
        serialized_value = "None"
    payload: dict[str, Any] = {
        "key_path": list(field.key_path),
        "widget_id": field.widget_id,
        "label": field.label,
        "widget": field.widget.value,
        "options": [[label, option_val] for label, option_val in field.options],
        "value": serialized_value,
    }
    if field.widget == WidgetKind.SLIDER:
        try:
            numeric_val = int(float(serialized_value)) if serialized_value else 4096
        except (TypeError, ValueError):
            numeric_val = 4096
        payload["min"] = 4096
        payload["max"] = max(max_context, numeric_val, 4096)
        payload["step"] = 4096
        payload["value"] = str(numeric_val)
    return payload


def _tool_permission_rows(session: Session) -> list[dict[str, str]]:
    """Effective per-tool permission decisions (deny wins, allowlist semantics)."""
    perms = session.config.permissions
    denied = set(perms.denied_tools)
    confirm = set(perms.require_confirmation)
    auto = set(perms.auto_approve_tools)
    allowed = set(perms.allowed_tools)
    registry = getattr(session, "_tool_registry", None)
    rows: list[dict[str, str]] = []
    if not registry:
        return rows
    for tool_name in registry.names():
        tool_instance = registry.get(tool_name)
        if not (tool_instance and tool_instance.permission_controlled):
            continue
        if tool_name in denied or (allowed and tool_name not in allowed):
            decision = "deny"
        elif tool_name in confirm:
            decision = "confirm"
        elif tool_name in auto or tool_name in allowed:
            decision = "allow"
        else:
            decision = "confirm"
        rows.append({"name": tool_name, "value": decision})
    return rows


def _category_permission_rows(session: Session) -> list[dict[str, str]]:
    from dendrophis.tools.bash_sandbox import CommandCategory

    perms = session.config.permissions
    denied_cats = set(perms.bash.denied_categories)
    auto_cats = set(perms.bash.auto_approve_categories)
    rows: list[dict[str, str]] = []
    for category in CommandCategory:
        if category.value in denied_cats:
            decision = "deny"
        elif category.value in auto_cats:
            decision = "auto"
        else:
            decision = "confirm"
        rows.append({"name": category.value, "value": decision})
    return rows


def build_settings_payload(session: Session) -> dict[str, Any]:
    """Full settings-screen payload: schema + live values + dynamic extras."""
    config_obj = session.config
    loader = session.config_loader
    active_model = getattr(session, "models_by_id", {}).get(config_obj.llm.model)
    model_window = int(getattr(active_model, "context_window", 0) or 0) if active_model else 0
    try:
        current_limit = int(config_obj.llm.context_limit or 0)
    except (TypeError, ValueError):
        current_limit = 0
    max_context = max(model_window, current_limit, 131072)
    schema_payload = [
        {
            "id": tab.id,
            "title": tab.title,
            "groups": [
                {
                    "title": group.title,
                    "columns": group.columns,
                    "fields": [_serialize_field(field, config_obj, max_context=max_context) for field in group.fields],
                }
                for group in tab.groups
            ],
        }
        for tab in SETTINGS_SCHEMA
    ]
    config_files = [str(path) for path in discover_config_files()]
    current_path = str(loader.path)
    if current_path not in config_files:
        config_files.append(current_path)
    return {
        "config_path": current_path,
        "config_files": config_files,
        "ui_theme": str(getattr(config_obj.ui, "theme", "") or ""),
        "schema": schema_payload,
        "panels": PanelRegistry.ids(),
        "tool_permissions": _tool_permission_rows(session),
        "category_permissions": _category_permission_rows(session),
        "permission_presets": serialize_presets(),
        "system_prompt": config_obj.system_prompt,
        "system_prompt_source": loader.system_prompt_source,
        "raw_yaml": loader.raw_yaml,
        "mcp_servers": copy.deepcopy(config_obj.mcp_servers),
    }


def apply_calibration_to_payload(payload: dict[str, Any], capabilities: Any) -> None:
    """Populate calibrated recommendations into the settings form payload.

    Mirrors the TUI SettingsScreen._apply_calibrated_capabilities_to_form:
    only the fields calibration actually detected are overwritten, so the
    form shows the recommendations for review before the user saves.
    """
    applicable = capabilities.get_applicable_llm_settings()
    if not applicable:
        return

    widget_values: dict[str, str] = {}
    if "thinking_start_mode" in applicable:
        widget_values["llm_thinking_start_mode"] = str(applicable["thinking_start_mode"])
    if "tool_mode" in applicable:
        widget_values["llm_tool_mode"] = str(applicable["tool_mode"])
    if "preserve_reasoning" in applicable:
        widget_values["llm_preserve_reasoning"] = str(applicable["preserve_reasoning"])
    if "use_responses_api" in applicable:
        responses_value = applicable["use_responses_api"]
        widget_values["llm_use_responses_api"] = "None" if responses_value is None else str(bool(responses_value))
    if "reasoning_effort" in applicable and applicable["reasoning_effort"] is None:
        widget_values["llm_reasoning_effort"] = "None"
    if "stop" in applicable:
        stop_tokens = applicable["stop"]
        widget_values["llm_stop"] = ", ".join(stop_tokens) if isinstance(stop_tokens, list) else ""
    if "context_limit" in applicable:
        widget_values["llm_context_limit"] = str(int(applicable["context_limit"]))

    for tab_spec in payload.get("schema", []):
        for group_spec in tab_spec.get("groups", []):
            for field_spec in group_spec.get("fields", []):
                new_value = widget_values.get(field_spec.get("widget_id"))
                if new_value is not None:
                    field_spec["value"] = new_value


def _set_nested(data_dict: dict[str, Any], keys: list[str], value: Any) -> None:
    current_dict = data_dict
    for key in keys[:-1]:
        if key not in current_dict or not isinstance(current_dict[key], dict):
            current_dict[key] = {}
        current_dict = current_dict[key]
    current_dict[keys[-1]] = value


def _apply_permission_changes(
    raw: dict[str, Any],
    *,
    tool_permissions: list[dict[str, Any]] | None = None,
    category_permissions: list[dict[str, Any]] | None = None,
) -> None:
    """Apply tool and bash-category permission rows into their distinct raw sections."""
    permissions_dict = raw.get("permissions")
    if not isinstance(permissions_dict, dict):
        permissions_dict = {}
        raw["permissions"] = permissions_dict

    if tool_permissions is not None:
        denied_tools: list[str] = []
        require_confirmation: list[str] = []
        auto_approve_tools: list[str] = []
        existing_allowed = permissions_dict.get("allowed_tools")
        updated_allowed = (
            [str(entry) for entry in existing_allowed]
            if isinstance(existing_allowed, list) and existing_allowed
            else None
        )
        for change in tool_permissions:
            value = change.get("value")
            name = change.get("name")
            if not name:
                continue
            tool_name = str(name)
            if value == "deny":
                denied_tools.append(tool_name)
                if updated_allowed is not None:
                    updated_allowed = [entry for entry in updated_allowed if entry != tool_name]
            elif value == "confirm":
                require_confirmation.append(tool_name)
                if updated_allowed is not None and tool_name not in updated_allowed:
                    updated_allowed.append(tool_name)
            else:
                auto_approve_tools.append(tool_name)
                if updated_allowed is not None and tool_name not in updated_allowed:
                    updated_allowed.append(tool_name)
        permissions_dict["denied_tools"] = denied_tools
        permissions_dict["require_confirmation"] = require_confirmation
        permissions_dict["auto_approve_tools"] = auto_approve_tools
        if updated_allowed is not None:
            permissions_dict["allowed_tools"] = updated_allowed

    if category_permissions is not None:
        denied_cats: list[str] = []
        auto_cats: list[str] = []
        bash_dict = permissions_dict.get("bash")
        if not isinstance(bash_dict, dict):
            bash_dict = {}
            permissions_dict["bash"] = bash_dict
        existing_allowed_cats = bash_dict.get("allowed_categories")
        updated_allowed_cats = (
            [str(entry) for entry in existing_allowed_cats]
            if isinstance(existing_allowed_cats, list) and existing_allowed_cats
            else None
        )
        for change in category_permissions:
            value = change.get("value")
            name = change.get("name")
            if not name:
                continue
            category_name = str(name)
            if value == "deny":
                denied_cats.append(category_name)
                if updated_allowed_cats is not None:
                    updated_allowed_cats = [entry for entry in updated_allowed_cats if entry != category_name]
            elif value == "auto":
                auto_cats.append(category_name)
                if updated_allowed_cats is not None and category_name not in updated_allowed_cats:
                    updated_allowed_cats.append(category_name)
            elif value == "confirm" and updated_allowed_cats is not None and category_name not in updated_allowed_cats:
                updated_allowed_cats.append(category_name)
        bash_dict["denied_categories"] = denied_cats
        bash_dict["auto_approve_categories"] = auto_cats
        if updated_allowed_cats is not None:
            bash_dict["allowed_categories"] = updated_allowed_cats


def apply_settings_changes(session: Session, payload: dict[str, Any]) -> str | None:
    """Apply a settings save; returns an error string or None on success.

    payload keys:
      changes: [{key_path: [...], value: <raw string or typed>}]
      tool_permissions: [{name, value}]
      category_permissions: [{name, value}]
      system_prompt: str (only when source is not system.md)
      mcp_servers: dict
      raw_yaml: str (whole-file replacement)
    """
    loader = session.config_loader

    raw_yaml = payload.get("raw_yaml")
    if isinstance(raw_yaml, str):
        try:
            loader.save(raw_yaml)
        except Exception as save_error:
            return f"YAML Error: {save_error}"
        session.reload_config()
        return None

    raw = copy.deepcopy(loader._raw)
    # Snapshot previous llm section BEFORE mutating raw so model switches save the old model's keys.
    previous_llm = copy.deepcopy(raw.get("llm")) if isinstance(raw.get("llm"), dict) else {}
    previous_model_id = previous_llm.get("model")
    field_specs = {field.widget_id: field for field in iter_fields(SETTINGS_SCHEMA)}
    changes = payload.get("changes") or []

    has_custom_color_change = False
    for change in changes:
        key_path = change.get("key_path")
        if not isinstance(key_path, list) or not key_path:
            return f"Invalid key_path: {key_path!r}"
        normalized_path = [str(part) for part in key_path]
        widget_id = "_".join(normalized_path)
        spec = field_specs.get(widget_id)
        value = change.get("value")
        if spec is not None and spec.widget == WidgetKind.SWITCH and isinstance(value, str):
            value = value.strip().lower() in ("true", "1", "yes", "on")
        elif spec is not None and spec.widget == WidgetKind.SLIDER:
            try:
                value = int(float(value))
            except (TypeError, ValueError) as parse_error:
                return f"Invalid value for {spec.label}: {parse_error}"
        elif spec is not None and spec.parse is not None and isinstance(value, str):
            try:
                value = spec.parse(value)
            except Exception as parse_error:
                return f"Invalid value for {spec.label}: {parse_error}"
        elif spec is None:
            return f"Unknown setting: {widget_id!r}"
        _set_nested(raw, normalized_path, value)
        if normalized_path[:2] == ["ui", "colors"]:
            has_custom_color_change = True

    if has_custom_color_change:
        _set_nested(raw, ["ui", "theme"], "dendrophis-custom")

    tool_permissions = payload.get("tool_permissions")
    category_permissions = payload.get("category_permissions")
    if isinstance(tool_permissions, list) or isinstance(category_permissions, list):
        _apply_permission_changes(
            raw,
            tool_permissions=tool_permissions if isinstance(tool_permissions, list) else None,
            category_permissions=category_permissions if isinstance(category_permissions, list) else None,
        )

    if "system_prompt" in payload and loader.system_prompt_source != "system.md":
        raw["system_prompt"] = payload["system_prompt"]

    if "mcp_servers" in payload:
        raw["mcp_servers"] = payload["mcp_servers"]

    # Keep llm.model_settings synchronized when llm.model changes (TUI parity).
    from dendrophis.config.schema import PER_MODEL_LLM_KEYS

    active_llm = raw.get("llm") if isinstance(raw.get("llm"), dict) else None
    active_model_id = active_llm.get("model") if active_llm is not None else None
    if (
        active_llm is not None
        and isinstance(previous_model_id, str)
        and previous_model_id
        and active_model_id != previous_model_id
    ):
        model_settings_map = active_llm.get("model_settings")
        if not isinstance(model_settings_map, dict):
            model_settings_map = {}
            active_llm["model_settings"] = model_settings_map
        model_settings_map[previous_model_id] = {
            setting_key: copy.deepcopy(previous_llm[setting_key])
            for setting_key in PER_MODEL_LLM_KEYS
            if setting_key in previous_llm
        }
    if active_llm is not None and isinstance(active_model_id, str) and active_model_id:
        model_settings_map = active_llm.get("model_settings")
        if not isinstance(model_settings_map, dict):
            model_settings_map = {}
            active_llm["model_settings"] = model_settings_map
        model_settings_map[active_model_id] = {
            setting_key: copy.deepcopy(active_llm[setting_key])
            for setting_key in PER_MODEL_LLM_KEYS
            if setting_key in active_llm
        }

    yaml_dumper = YAML()
    yaml_dumper.preserve_quotes = True
    buf = io.StringIO()
    yaml_dumper.dump(raw, buf)
    try:
        loader.save(buf.getvalue())
    except Exception as save_error:
        return f"Save failed: {save_error}"
    session.reload_config()
    return None
