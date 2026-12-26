"""Skill manager for loading and activating Markdown-based skills."""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ruamel.yaml import YAML

logger = logging.getLogger(__name__)

USER_SKILLS_DIR = Path.home() / ".config" / "dendrophis" / "skills"
"""Per-user skills directory; survives any install method (repo, pip, uv tool)."""

BUNDLED_SKILLS_DIR = Path(__file__).resolve().parent
"""Skills shipped inside the package; used to seed USER_SKILLS_DIR on first run."""

BUNDLED_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
"""Helper scripts referenced by skills via the {{scripts_dir}} placeholder."""


@dataclass(frozen=True)
class Skill:
    """Metadata for a loaded skill."""

    name: str
    description: str
    raw_content: str
    aliases: tuple[str, ...] = ()


def ensure_user_skills_dir(target: Path | None = None) -> Path:
    """Return the per-user skills directory, seeding bundled skills on first run.

    An existing directory is left untouched so users can edit or delete skills
    freely. If seeding fails (e.g. read-only home), fall back to the bundled
    package directory so skills still load read-only.
    """
    dest = target if target is not None else USER_SKILLS_DIR
    if dest.is_dir():
        return dest
    staging_dir = dest.parent / f".{dest.name}.staging-{uuid.uuid4().hex[:8]}"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        staging_dir.mkdir(parents=True, exist_ok=False)
        for md_file in sorted(BUNDLED_SKILLS_DIR.glob("*.md")):
            shutil.copy2(md_file, staging_dir / md_file.name)
        staging_dir.rename(dest)
    except OSError:
        shutil.rmtree(staging_dir, ignore_errors=True)
        if dest.is_dir():
            return dest
        logger.warning("Cannot seed user skills dir %s; falling back to bundled skills", dest)
        return BUNDLED_SKILLS_DIR
    return dest


@dataclass
class SkillManager:
    """Manages discovery and activation of skills."""

    skills_dir: Path
    active_skills: dict[str, Skill] = field(default_factory=dict)
    _all_skills: dict[str, Skill] = field(default_factory=dict)
    _aliases: dict[str, str] = field(default_factory=dict, repr=False)
    _active_args: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False)
    _loaded: bool = field(default=False, repr=False)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load_skills(self) -> None:
        """Scan skills directory and parse Markdown files."""
        self._all_skills.clear()
        self._aliases.clear()
        if self.skills_dir.exists():
            for md_file in sorted(self.skills_dir.glob("*.md")):
                try:
                    content = md_file.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as read_error:
                    logger.warning("Skipping unreadable skill file %s: %s", md_file.name, read_error)
                    continue
                skill = self._parse_skill(content)
                if skill:
                    self._all_skills[skill.name] = skill
                    for alias in skill.aliases:
                        if alias in self._aliases and self._aliases[alias] != skill.name:
                            logger.warning(
                                "Skill alias %r overwritten: %r -> %r", alias, self._aliases[alias], skill.name
                            )
                        self._aliases[alias] = skill.name
                else:
                    logger.warning("Skill file %s has no frontmatter (needs name/description); skipping", md_file.name)

        for alias, target_name in list(self._aliases.items()):
            if alias in self._all_skills:
                logger.warning("Skill alias %r conflicts with skill name; ignoring alias for %r", alias, target_name)
                del self._aliases[alias]

        # Refresh still-present active skills and prune deleted ones.
        for active_name in list(self.active_skills.keys()):
            if active_name in self._all_skills:
                self.active_skills[active_name] = self._all_skills[active_name]
            else:
                del self.active_skills[active_name]
                self._active_args.pop(active_name, None)

        self._loaded = True

    def _parse_skill(self, content: str) -> Skill | None:
        """Extract name, description and aliases from Markdown frontmatter."""
        frontmatter_match = re.match(r"^---\s*\n(.*?)\n---\s*\n", content, re.DOTALL)
        if not frontmatter_match:
            return None

        frontmatter_text = frontmatter_match.group(1)
        try:
            yaml_parser = YAML(typ="safe")
            frontmatter_data = yaml_parser.load(frontmatter_text)
            if isinstance(frontmatter_data, dict):
                skill_name = str(frontmatter_data.get("name", "")).strip()
                if not skill_name:
                    return None
                skill_description = str(frontmatter_data.get("description", "")).strip()
                raw_aliases = frontmatter_data.get("aliases", ())
                if isinstance(raw_aliases, list):
                    aliases = tuple(str(alias_item).strip() for alias_item in raw_aliases if str(alias_item).strip())
                elif isinstance(raw_aliases, str):
                    aliases = (raw_aliases.strip(),)
                else:
                    aliases = ()
                return Skill(
                    name=skill_name,
                    description=skill_description,
                    raw_content=content,
                    aliases=aliases,
                )
        except Exception as yaml_error:
            logger.debug("Falling back to regex skill frontmatter parser: %s", yaml_error)

        skill_name = self._extract_frontmatter_value(frontmatter_text, "name")
        if not skill_name:
            return None

        skill_description = self._extract_frontmatter_value(frontmatter_text, "description")
        if skill_description is None:
            skill_description = ""
        skill_description = skill_description.replace("\\n", "\n")

        aliases = self._extract_aliases(frontmatter_text)
        return Skill(name=skill_name, description=skill_description, raw_content=content, aliases=aliases)

    def _extract_frontmatter_value(self, fm: str, key: str) -> str | None:
        """Extract a single-line frontmatter value for ``key``."""
        pattern = rf"^{key}:\s*(.*)$"
        match = re.search(pattern, fm, re.MULTILINE)
        if not match:
            return None
        return match.group(1).strip()

    def _extract_aliases(self, fm: str) -> tuple[str, ...]:
        """Parse optional aliases from frontmatter (inline list or YAML block list)."""
        inline = re.search(r"^aliases:\s*(\[.*?\])\s*$", fm, re.MULTILINE)
        if inline:
            items = re.findall(r"['\"]?([A-Za-z0-9_-]+)['\"]?", inline.group(1))
            return tuple(item.strip() for item in items if item.strip())

        block_match = re.search(r"^aliases:\s*$\n((?:\s*-\s*\S+\s*\n)+)", fm, re.MULTILINE)
        if block_match:
            items = re.findall(r"^\s*-\s*(\S+)", block_match.group(1), re.MULTILINE)
            return tuple(item.strip() for item in items if item.strip())

        return ()

    def _resolve_name(self, name: str) -> str:
        """Resolve a skill name or alias to the canonical skill name."""
        if name in self._all_skills:
            return name
        return self._aliases.get(name, name)

    def activate(self, name: str, args: list[str] | None = None) -> bool:
        """Activate a skill by name or alias."""
        canonical = self._resolve_name(name)
        if canonical in self._all_skills:
            self.active_skills[canonical] = self._all_skills[canonical]
            cleaned_args = tuple(str(arg_item) for arg_item in (args or ()) if str(arg_item))
            if cleaned_args:
                self._active_args[canonical] = cleaned_args
            else:
                self._active_args.pop(canonical, None)
            return True
        return False

    def deactivate(self, name: str) -> bool:
        """Deactivate a skill by name or alias."""
        canonical = self._resolve_name(name)
        if canonical in self.active_skills:
            del self.active_skills[canonical]
            self._active_args.pop(canonical, None)
            return True
        return False

    def get_instructions(self) -> str:
        """Combine all active skill contents into a single instruction block."""
        if not self.active_skills:
            return ""

        instructions = ["\n# Active Skills Instructions\n"]
        scripts_dir = str(BUNDLED_SCRIPTS_DIR)
        for skill_name, skill in self.active_skills.items():
            frontmatter_match = re.match(r"^---\s*\n.*?\n---\s*(?:\n|$)", skill.raw_content, re.DOTALL)
            if frontmatter_match:
                body = skill.raw_content[frontmatter_match.end() :].strip()
            else:
                body = skill.raw_content.strip()
            rendered_body = body.replace("{{scripts_dir}}", scripts_dir)
            skill_args = self._active_args.get(skill_name)
            if skill_args:
                rendered_body = f"{rendered_body}\nArguments: {' '.join(skill_args)}"
            instructions.append(rendered_body)

        return "\n".join(instructions)

    def list_skills(self) -> list[str]:
        """Return names of all discovered skills."""
        return sorted(self._all_skills.keys())

    def get_skill(self, name: str) -> Skill | None:
        """Resolve ``name`` (or an alias) to its loaded ``Skill``, or ``None``."""
        canonical = self._resolve_name(name)
        return self._all_skills.get(canonical)

    def clear_active(self) -> None:
        """Deactivate all currently active skills."""
        self.active_skills.clear()
        self._active_args.clear()

    def is_active(self, name: str) -> bool:
        return self._resolve_name(name) in self.active_skills
