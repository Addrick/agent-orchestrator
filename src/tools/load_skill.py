# src/tools/load_skill.py
"""`load_skill` (DP-567): a persona reads one of its own skills."""

import asyncio
import logging
from typing import Any, Callable, Dict, Optional

from src.persona import Persona
from src.skills.delivery import LOAD_SKILL, usable_skills
from src.skills.errors import SkillError
from src.skills.library import get_library
from src.tools.tool_manager import ToolManager
from src.tools.turn_context import get_turn_context

logger = logging.getLogger(__name__)


class LoadSkillHandler:
    def __init__(self, persona_lookup: Callable[[str], Optional[Persona]]) -> None:
        self._persona_lookup = persona_lookup

    def register(self, manager: ToolManager) -> None:
        manager.register(LOAD_SKILL, self._load_skill)

    async def _load_skill(
        self, skill: str, file: Optional[str] = None, offset: int = 0,
    ) -> Dict[str, Any]:
        ctx = get_turn_context()
        persona = self._persona_lookup(ctx.persona_name) if ctx else None
        if persona is None:
            return {"error": f"{LOAD_SKILL} works only during a persona's turn."}
        return await asyncio.to_thread(self._read, persona, skill, file or None, offset or 0)

    @staticmethod
    def _read(persona: Persona, skill: str, file: Optional[str], offset: int) -> Dict[str, Any]:
        skills = usable_skills(persona.get_skills(), persona.get_model_name())
        # Small models tend to drop the source from the id.
        matches = [s.id for s in skills if s.id == skill] or [s.id for s in skills if s.name == skill]
        if len(matches) != 1:
            return {"error": f"'{skill}' is not one of your skills. "
                             f"Yours are: {', '.join(s.id for s in skills) or 'none'}."}
        logger.info("load_skill: %s reads %s (%s)", persona.get_name(), matches[0], file or "instructions")
        try:
            return get_library().read(matches[0], file, offset)
        except SkillError as e:
            return {"error": str(e)}
