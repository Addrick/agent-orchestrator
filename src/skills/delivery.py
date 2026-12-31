# src/skills/delivery.py
"""How a persona's enabled skills reach the model.

The system prompt gets one line per skill (its id and description); the
instructions are read when a task needs them. Who reads them depends on what
runs the persona, so that is decided here, once.
"""

from typing import List, Literal, Sequence

from src.skills.library import Skill, get_library
from src.utils.model_utils import get_model_prefix

LOAD_SKILL = "load_skill"
MAX_DESCRIPTION_CHARS = 1024  # the format's own limit; not all skills keep to it

# "tool": the `load_skill` tool. "path": the agent opens the file itself.
# "none": the model cannot be given skills.
SkillDelivery = Literal["tool", "path", "none"]

_INTRO = {
    "tool": ("Skills are instructions for particular kinds of task. When a request matches one "
             f"below, call {LOAD_SKILL} with its id before you start, then follow what it says."),
    "path": ("Skills are instructions for particular kinds of task. When a request matches one "
             "below, read its SKILL.md at the path given before you start, then follow what it "
             "says. Files it refers to are in the same folder."),
}


def skill_delivery(model_name: str) -> SkillDelivery:
    """How `model_name` gets skills."""
    prefix = get_model_prefix(model_name)
    if prefix == "cc":
        return "path"  # Claude Code ignores derpr's tools and can read this disk
    if prefix == "opencode":
        return "none"  # ignores derpr's tools, and runs on another machine
    return "tool"


def usable_skills(skill_ids: Sequence[str], model_name: str) -> List[Skill]:
    """The enabled skills that are installed, for a model that can use them.
    In id order, so that the prompt does not change with the order they were
    switched on in."""
    if not skill_ids or skill_delivery(model_name) == "none":
        return []
    installed = get_library().skills()
    return [installed[i] for i in sorted(set(skill_ids)) if i in installed]


def skills_block(skill_ids: Sequence[str], model_name: str) -> str:
    """The list of skills for the system prompt, or '' when there are none."""
    skills = usable_skills(skill_ids, model_name)
    if not skills:
        return ""
    delivery = skill_delivery(model_name)
    lines = ["<skills>", _INTRO[delivery], ""]
    for skill in skills:
        description = skill.description
        if len(description) > MAX_DESCRIPTION_CHARS:
            description = description[:MAX_DESCRIPTION_CHARS].rstrip() + "…"
        path = f" (path: {skill.path / 'SKILL.md'})" if delivery == "path" else ""
        lines.append(f"- {skill.id}{path}: {description}")
    return "\n".join([*lines, "</skills>"])
