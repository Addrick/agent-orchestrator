# src/skills/skill_md.py
"""Reading a `SKILL.md`: YAML front matter (`name`, `description`), then the
instructions. Any other front matter is ignored, `allowed-tools` included: a
skill cannot give a persona tools."""

import re
from dataclasses import dataclass
from typing import Any, Dict, Optional

import yaml

from src.skills.errors import SkillError

# One word, because `set skills` takes a list separated by spaces.
_VALID_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_FRONT_MATTER = re.compile(r"---[ \t]*\n(.*?\n)---[ \t]*(?:\n|\Z)(.*)", re.DOTALL)
# A field we read, with the indented or empty lines its value runs on over.
_FIELD = re.compile(r"^(name|description):(.*(?:\n(?:[ \t]+.*|(?=\n)))*)", re.MULTILINE)

# Beside its own: an escape for a character that does not exist, and deep nesting.
_YAML_ERRORS = (yaml.YAMLError, ValueError, OverflowError, RecursionError)


@dataclass(frozen=True)
class SkillMd:
    name: str
    description: str
    body: str


def parse_skill_md(text: str, folder: Optional[str] = None) -> SkillMd:
    """Parse the text of a SKILL.md. `folder` is the name used when the front
    matter gives none. Raises `SkillError` saying what is missing."""
    text = text.removeprefix("\ufeff").replace("\r\n", "\n")
    match = _FRONT_MATTER.match(text)
    if match is None:
        raise SkillError("no front matter (a block between '---' lines at the top)")
    fields = _front_matter(match.group(1))
    name = _one_line(fields.get("name")) or (folder or "")
    if not name:
        raise SkillError("no name in the front matter")
    if not _VALID_NAME.fullmatch(name):
        raise SkillError(f"the name {name[:80]!r} is not a single word of letters, digits, '.', '_' "
                         "or '-' (64 at most)")
    description = _one_line(fields.get("description"))
    if not description:
        raise SkillError("no description in the front matter")
    return SkillMd(name=name, description=description, body=match.group(2).lstrip("\n"))


def _front_matter(block: str) -> Dict[str, Any]:
    try:
        fields = _yaml(block)
    except _YAML_ERRORS:
        # Published skills often have an unquoted ': ' in the description,
        # which is not valid YAML. Read the two fields one at a time then.
        fields = {key: _field(raw) for key, raw in _FIELD.findall(block)}
    if not isinstance(fields, dict):
        raise SkillError("the front matter is not a list of 'key: value' lines")
    return fields


def _yaml(text: str) -> Any:
    # BaseLoader leaves every value a string. Converting them is no use here
    # (a name `1.10` would become 1.1), and it fails with all kinds of errors
    # on a bad date, number or tag, even in a field we do not read.
    return yaml.load(text, Loader=yaml.BaseLoader)


def _field(raw: str) -> str:
    """One field's value: YAML if it is a quoted or folded string, else as written."""
    try:
        value = _yaml(raw)
    except _YAML_ERRORS:
        return raw
    return value if isinstance(value, str) else raw


def _one_line(value: Any) -> str:
    # Only plain values: YAML aliases can build a small list that prints as
    # gigabytes.
    if not isinstance(value, str):
        return ""
    # An escape in the YAML can leave half a character (a lone surrogate),
    # which cannot be sent to the portal or to a model.
    text = value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return " ".join(text.split())
