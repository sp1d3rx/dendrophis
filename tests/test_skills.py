"""Tests for the skill manager."""

from pathlib import Path

import pytest

from dendrophis.skills.manager import (
    BUNDLED_SCRIPTS_DIR,
    BUNDLED_SKILLS_DIR,
    SkillManager,
    ensure_user_skills_dir,
)

pytestmark = [
        pytest.mark.subsystem_skills,
]


@pytest.fixture
def skills_dir(tmp_path: Path) -> Path:
    return tmp_path


def _write_skill(skills_dir: Path, filename: str, content: str) -> None:
    (skills_dir / filename).write_text(content, encoding="utf-8")


@pytest.mark.tier1
def test_load_skill_with_alias(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "py-style.md",
        "---\nname: py-style\naliases: [py-codestyle, python-style]\n"
        "description: >\n  Python style guide.\n---\n\nRules\n",
    )
    manager = SkillManager(skills_dir)
    manager.load_skills()

    assert manager.list_skills() == ["py-style"]
    assert manager.activate("py-codestyle")
    assert manager.is_active("py-style")
    assert manager.activate("python-style")
    assert manager.is_active("py-style")


@pytest.mark.tier2
def test_activate_by_name_still_works(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "caveman.md",
        "---\nname: caveman\ndescription: >\n  Caveman mode.\n---\n\nRespond terse.\n",
    )
    manager = SkillManager(skills_dir)
    manager.load_skills()

    assert manager.activate("caveman")
    assert manager.is_active("caveman")


@pytest.mark.tier2
def test_unknown_command_returns_false(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "caveman.md",
        "---\nname: caveman\ndescription: >\n  Caveman mode.\n---\n\nRespond terse.\n",
    )
    manager = SkillManager(skills_dir)
    manager.load_skills()

    assert not manager.activate("unknown-skill")
    assert not manager.is_active("caveman")


@pytest.mark.tier2
def test_parse_folded_yaml_description(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "caveman.md",
        (
            "---\nname: caveman\ndescription: >\n"
            "  Ultra-compressed communication mode.\n  Cuts token usage ~75%.\n"
            "---\n\nTerse rules.\n"
        ),
    )
    manager = SkillManager(skills_dir)
    manager.load_skills()

    assert "caveman" in manager._all_skills
    caveman_skill = manager._all_skills["caveman"]
    assert "Ultra-compressed communication mode." in caveman_skill.description
    assert ">" not in caveman_skill.description
    assert manager.activate("caveman")
    instructions = manager.get_instructions()
    assert "Terse rules." in instructions


@pytest.mark.tier2
def test_deactivate_skill(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "caveman.md",
        "---\nname: caveman\ndescription: Terse mode\n---\n\nTerse rules.\n",
    )
    manager = SkillManager(skills_dir)
    manager.load_skills()

    assert manager.activate("caveman")
    assert manager.is_active("caveman")
    assert manager.deactivate("caveman")
    assert not manager.is_active("caveman")
    assert manager.get_instructions() == ""


@pytest.mark.tier2
def test_scripts_dir_placeholder_expanded(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "seo-audit.md",
        "---\nname: seo-audit\ndescription: SEO\n---\n\nRun `python3 {{scripts_dir}}/seo/onpage_review.py`.\n",
    )
    manager = SkillManager(skills_dir)
    manager.load_skills()
    assert manager.activate("seo-audit")
    expected = str(BUNDLED_SCRIPTS_DIR)
    assert f"python3 {expected}/seo/onpage_review.py" in manager.get_instructions()


@pytest.mark.tier1
def test_ensure_user_skills_dir_seeds_bundled_skills(tmp_path: Path) -> None:
    dest = tmp_path / "skills"
    result = ensure_user_skills_dir(dest)

    assert result == dest
    bundled_names = {p.name for p in BUNDLED_SKILLS_DIR.glob("*.md")}
    assert bundled_names
    assert {p.name for p in dest.glob("*.md")} == bundled_names


@pytest.mark.tier2
def test_ensure_user_skills_dir_leaves_existing_dir_untouched(tmp_path: Path) -> None:
    dest = tmp_path / "skills"
    dest.mkdir()
    _write_skill(dest, "my-skill.md", "---\nname: mine\ndescription: x\n---\n\nBody\n")

    result = ensure_user_skills_dir(dest)

    assert result == dest
    assert [path.name for path in dest.glob("*.md")] == ["my-skill.md"]


@pytest.mark.tier2
def test_reload_clears_deleted_skills_and_skips_unreadable_files(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "keep.md",
        "---\nname: keep\naliases: [keep-alias]\ndescription: Keep me\n---\n\nKeep body.\n",
    )
    _write_skill(
        skills_dir,
        "remove.md",
        "---\nname: remove\naliases: [remove-alias]\ndescription: Remove me\n---\n\nRemove body.\n",
    )
    # Invalid UTF-8 file must be skipped without aborting remaining skills.
    (skills_dir / "bad_utf8.md").write_bytes(b"\xff\xfe\x00invalid")

    manager = SkillManager(skills_dir)
    manager.load_skills()
    assert manager.list_skills() == ["keep", "remove"]

    (skills_dir / "remove.md").unlink()
    manager.load_skills()
    assert manager.list_skills() == ["keep"]
    assert manager.get_skill("remove") is None
    assert manager.get_skill("remove-alias") is None


@pytest.mark.tier2
def test_get_instructions_preserves_body_when_frontmatter_contains_dashes(skills_dir: Path) -> None:
    _write_skill(
        skills_dir,
        "dashed.md",
        '---\nname: dashed\ndescription: "Use --- separator carefully"\n---\n\nActual skill instructions.\n',
    )
    manager = SkillManager(skills_dir)
    manager.load_skills()
    assert manager.activate("dashed")
    instructions = manager.get_instructions()
    assert "Actual skill instructions." in instructions
    assert "description:" not in instructions
