from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from dendrophis.config.loader import ConfigLoader
from dendrophis.config.schema import DendrophisConfig

pytestmark = [
    pytest.mark.subsystem_config,
]


@pytest.mark.tier1
def test_config_loader_default_system_prompt(tmp_path: Path) -> None:
    config_file_path = tmp_path / "config.yaml"
    config_file_path.write_text("llm:\n  model: test-model\n", encoding="utf-8")

    with patch("dendrophis.config.loader.Path.exists", autospec=True) as mock_exists:

        def side_effect(path_instance: Path) -> bool:
            if path_instance.name == "system.md":
                return False
            return path_instance == config_file_path

        mock_exists.side_effect = side_effect

        load_result = ConfigLoader.load(str(config_file_path))
        assert load_result.system_prompt_source == "default"
        default_prompt = DendrophisConfig().system_prompt
        assert load_result.config.system_prompt == default_prompt


@pytest.mark.tier2
def test_config_loader_system_md_override_not_persisted_on_save(tmp_path: Path) -> None:
    config_file_path = tmp_path / "config.yaml"
    config_file_path.write_text("llm:\n  model: test-model\n", encoding="utf-8")
    system_md_file_path = tmp_path / "system.md"
    system_md_content = "Custom prompt from system.md"
    system_md_file_path.write_text(system_md_content, encoding="utf-8")

    previous_directory = os.getcwd()
    try:
        os.chdir(tmp_path)
        load_result = ConfigLoader.load(str(config_file_path))
        assert load_result.system_prompt_source == "system.md"
        assert load_result.config.system_prompt == system_md_content

        load_result.loader.save()
        saved_yaml = config_file_path.read_text(encoding="utf-8")
        assert "Custom prompt from system.md" not in saved_yaml
    finally:
        os.chdir(previous_directory)


@pytest.mark.tier2
def test_env_api_key_override_not_leaked_on_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_file_path = tmp_path / "config.yaml"
    config_file_path.write_text('llm:\n  model: test-model\n  api_key: ""\n', encoding="utf-8")
    monkeypatch.setenv("DENDROPHIS_API_KEY", "sk-secret-env-token")

    load_result = ConfigLoader.load(str(config_file_path))
    assert load_result.config.llm.api_key == "sk-secret-env-token"

    load_result.loader._raw["llm"]["temperature"] = 0.5
    load_result.loader.save()

    saved_yaml = config_file_path.read_text(encoding="utf-8")
    assert "sk-secret-env-token" not in saved_yaml
    assert load_result.config.llm.api_key == "sk-secret-env-token"


@pytest.mark.tier2
def test_null_non_optional_fields_preserve_defaults() -> None:
    parsed = DendrophisConfig.from_dict(
        {
            "permissions": {"allowed_tools": None, "denied_tools": None},
            "mcp_servers": None,
            "hooks": {"pre_tool_use": []},
            "tools": {"extra_paths": ["/legacy/ignored"], "max_consecutive_failures": None},
        }
    )
    assert parsed.permissions.allowed_tools == []
    assert parsed.permissions.denied_tools == []
    assert parsed.permissions.auto_approve_tools == []
    assert parsed.mcp_servers == {}
    assert parsed.tools.max_consecutive_failures == 3


@pytest.mark.tier2
def test_permissions_auto_approve_tools_roundtrip() -> None:
    """The explicit allow list survives config parsing (old configs without it default to [])."""
    parsed = DendrophisConfig.from_dict(
        {"permissions": {"auto_approve_tools": ["delete_memory"], "denied_tools": ["bash"]}}
    )
    assert parsed.permissions.auto_approve_tools == ["delete_memory"]
    assert parsed.permissions.denied_tools == ["bash"]
    assert DendrophisConfig().permissions.auto_approve_tools == []


@pytest.mark.tier1
def test_set_config_value_writes_nested_key_and_roundtrips(tmp_path: Path) -> None:
    """set_config_value updates a nested key in raw YAML, saves, and re-validates."""
    config_file_path = tmp_path / "config.yaml"
    config_file_path.write_text("llm:\n  model: test-model\n", encoding="utf-8")

    load_result = ConfigLoader.load(str(config_file_path))
    loader = load_result.loader

    loader.set_config_value(["caching", "primer_exclude_patterns"], ["docs/*", "*.bak"])
    loader.set_config_value(["brand_new_section", "some_key"], 42)

    saved_yaml = config_file_path.read_text(encoding="utf-8")
    assert "docs/*" in saved_yaml
    assert "some_key: 42" in saved_yaml

    reloaded = ConfigLoader.load(str(config_file_path))
    assert reloaded.config.caching.primer_exclude_patterns == ["docs/*", "*.bak"]

    with pytest.raises(ValueError, match="at least one key"):
        loader.set_config_value([], "nope")


@pytest.mark.tier1
def test_config_loader_upgrades_missing_os_sandbox_default_on_disk(tmp_path: Path) -> None:
    config_file_path = tmp_path / "config.yaml"
    config_file_path.write_text(
        "# user comment\nllm:\n  model: test-model\ntools:\n  parallel_tools: true\n",
        encoding="utf-8",
    )

    load_result = ConfigLoader.load(str(config_file_path))
    assert load_result.config.tools.os_sandbox is True

    upgraded_text = config_file_path.read_text(encoding="utf-8")
    assert "# user comment" in upgraded_text
    assert "os_sandbox: true" in upgraded_text
    assert "orchestrator_mode: false" in upgraded_text
    assert "background: 0" in upgraded_text
    assert "timeout: 300.0" in upgraded_text
    assert "reasoning_effort: low" in upgraded_text

    # Explicit user values must never be overwritten on subsequent loads.
    config_file_path.write_text(
        "llm:\n  model: test-model\ntools:\n  os_sandbox: false\n"
        "subagents:\n  background: 3\n  reasoning_effort: high\n",
        encoding="utf-8",
    )
    reloaded = ConfigLoader.load(str(config_file_path))
    assert reloaded.config.tools.os_sandbox is False
    assert reloaded.config.subagents.background == 3
    assert reloaded.config.subagents.reasoning_effort == "high"
    assert "os_sandbox: false" in config_file_path.read_text(encoding="utf-8")


@pytest.mark.tier1
def test_save_and_reload_validate_before_mutating_disk_or_state(tmp_path: Path) -> None:
    """Invalid YAML on save() or reload() must not overwrite the file on disk or corrupt loader state."""
    config_file_path = tmp_path / "config.yaml"
    original_yaml = "llm:\n  model: original-model\n"
    config_file_path.write_text(original_yaml, encoding="utf-8")

    loader = ConfigLoader.load(str(config_file_path)).loader
    expected_on_disk = config_file_path.read_text(encoding="utf-8")

    for bad_yaml, expected_pattern in (
        ("- not-a-mapping\n", "YAML mapping"),
        ("ui: dark\n", "Expected mapping for UIConfig"),
        ("mcp_servers:\n  broken:\n", "Null value not allowed"),
        ("mcp_servers:\n  broken:\n    enabled: true\n", "Either command or url"),
    ):
        with pytest.raises(ValueError, match=expected_pattern):
            loader.save(new_yaml_text=bad_yaml)
        assert config_file_path.read_text(encoding="utf-8") == expected_on_disk
        assert loader.config.llm.model == "original-model"

    config_file_path.write_text("- corrupted-on-disk\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        loader.reload()
    assert loader.config.llm.model == "original-model"


@pytest.mark.tier2
def test_set_llm_value_handles_null_llm_section(tmp_path: Path) -> None:
    """set_llm_value must succeed even when the YAML file has an empty `llm:` section."""
    config_file_path = tmp_path / "config.yaml"
    config_file_path.write_text("llm:\n", encoding="utf-8")

    loader = ConfigLoader.load(str(config_file_path)).loader
    loader.set_llm_value("model", "new-model")

    assert loader.config.llm.model == "new-model"
    assert ConfigLoader.load(str(config_file_path)).config.llm.model == "new-model"


@pytest.mark.tier2
def test_empty_dendrophis_config_env_falls_back_to_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty DENDROPHIS_CONFIG env var must be treated as unset, not as a missing explicit path."""
    monkeypatch.setenv("DENDROPHIS_CONFIG", "")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    load_result = ConfigLoader.load()
    assert load_result.path == tmp_path / ".config" / "dendrophis" / "config.yaml"
    assert load_result.path.exists()
