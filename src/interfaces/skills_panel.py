# src/interfaces/skills_panel.py
"""JSON shapes for the portal's Skills tab (DP-567). The library itself is
`src/skills/library.py`; server paths stay out of what is served."""

from typing import Any, Dict, Mapping

from fastapi.responses import JSONResponse

from src.persona import Persona
from src.skills.errors import SkillError, SkillNotFound
from src.skills.library import Skill, SkillSource


def skill_view(skill: Skill, personas: Mapping[str, Persona]) -> Dict[str, Any]:
    return {
        "id": skill.id, "name": skill.name, "description": skill.description,
        # Shown before a removal, which takes the skill away from them.
        "used_by": sorted(name for name, p in personas.items() if skill.id in p.get_skills()),
    }


def source_view(source: SkillSource, personas: Mapping[str, Persona]) -> Dict[str, Any]:
    return {
        "id": source.id, "kind": source.kind, "url": source.url, "ref": source.ref,
        "subdir": source.subdir, "commit": source.commit,
        "added_at": source.added_at, "updated_at": source.updated_at,
        "problems": source.problems,
        "skills": [skill_view(s, personas) for s in source.skills],
    }


def audit_state(source: SkillSource) -> Dict[str, Any]:
    """What the audit log keeps: enough to find the exact text installed."""
    return {"url": source.url, "ref": source.ref, "subdir": source.subdir, "commit": source.commit,
            "skills": [s.name for s in source.skills]}


def error_response(error: SkillError) -> JSONResponse:
    return JSONResponse(status_code=404 if isinstance(error, SkillNotFound) else 400,
                        content={"error": str(error)})
