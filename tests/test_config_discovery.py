"""Profile config discovery and bare-name resolution.

When dendrophis runs as a `uv tool` install, the repo's configs/ directory is
absent, so named configs must resolve against the profile dir
(~/.config/dendrophis/configs/). ConfigLoader.load("omlx") should find
configs/omlx.yaml locally or <profile>/omlx.yaml, and discover_config_files()
feeds the settings-screen config dropdown.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import dendrophis.config.loader as loader_mod
from dendrophis.config.loader import ConfigLoader, discover_config_files

pytestmark = [
    pytest.mark.tier2,
    pytest.mark.subsystem_config,
]


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    """Point Path.home() and PROFILE_CONFIG_DIR at a tmp profile."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    profile = tmp_path / ".config" / "dendrophis" / "configs"
    monkeypatch.setattr(loader_mod, "PROFILE_CONFIG_DIR", profile)
    monkeypatch.delenv("DENDROPHIS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_bare_name_resolves_profile_config(fake_home):
    profile = fake_home / ".config" / "dendrophis" / "configs"
    profile.mkdir(parents=True)
    (profile / "omlx.yaml").write_text("llm:\n  model: profile-model\n", encoding="utf-8")

    result = ConfigLoader.load("omlx")

    assert result.loader.path == profile / "omlx.yaml"
    assert result.config.llm.model == "profile-model"


def test_bare_name_resolves_local_configs_dir(fake_home):
    local = fake_home / "configs"
    local.mkdir()
    (local / "local.yaml").write_text("llm:\n  model: local-model\n", encoding="utf-8")

    result = ConfigLoader.load("local")

    assert result.config.llm.model == "local-model"
    assert result.loader.path.resolve() == local / "local.yaml"


def test_local_configs_dir_wins_over_profile(fake_home):
    local = fake_home / "configs"
    local.mkdir()
    (local / "omlx.yaml").write_text("llm:\n  model: local-wins\n", encoding="utf-8")
    profile = fake_home / ".config" / "dendrophis" / "configs"
    profile.mkdir(parents=True)
    (profile / "omlx.yaml").write_text("llm:\n  model: profile-loses\n", encoding="utf-8")

    result = ConfigLoader.load("omlx")

    assert result.config.llm.model == "local-wins"


def test_missing_explicit_config_still_raises(fake_home):
    with pytest.raises(FileNotFoundError):
        ConfigLoader.load("does-not-exist")


def test_discover_config_files_lists_local_and_profile(fake_home):
    (fake_home / "dendrophis.yaml").write_text("llm: {}\n", encoding="utf-8")
    local = fake_home / "configs"
    local.mkdir()
    (local / "omlx.yaml").write_text("llm: {}\n", encoding="utf-8")
    profile = fake_home / ".config" / "dendrophis" / "configs"
    profile.mkdir(parents=True)
    (profile / "cloud.yaml").write_text("llm: {}\n", encoding="utf-8")
    (profile / "omlx.yaml").write_text("llm: {}\n", encoding="utf-8")  # duplicate name, different dir
    home_config = fake_home / ".config" / "dendrophis" / "config.yaml"
    home_config.parent.mkdir(parents=True, exist_ok=True)
    home_config.write_text("llm: {}\n", encoding="utf-8")

    found = discover_config_files()
    names = [p.name for p in found]

    assert "dendrophis.yaml" in names
    assert "config.yaml" in names
    assert names.count("omlx.yaml") == 2  # local + profile copy both listed
    assert "cloud.yaml" in names
    assert len(found) == len({p.resolve() for p in found}), "duplicates must be resolved away"
