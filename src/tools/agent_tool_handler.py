# src/tools/agent_tool_handler.py

import json
import logging
from typing import Any, Dict, FrozenSet, List, Optional, TYPE_CHECKING

from src.tools.turn_context import get_turn_context

if TYPE_CHECKING:
    from src.agents.agent_manager import AgentManager
    from src.memory.memory_manager import MemoryManager
    from src.tools.tool_manager import ToolManager

logger = logging.getLogger(__name__)

# DP-519: personas restricted to managing a specific subset of agents.
PERSONA_MANAGED_AGENTS: Dict[str, FrozenSet[str]] = {
    "stagr": frozenset({"codr"}),
}


def _manage_agent_refusal(agent_name: str, action: str) -> Optional[str]:
    """Why a `manage_agent` call is refused in the current turn, or None.

    Enforces two invariants in the tool layer (DP-519):
    1. Persona scope: a persona listed in `PERSONA_MANAGED_AGENTS` (stagr) may
       manage only its allowed agent(s) (`codr`).
    2. Explicit resume: `resume` is refused during any automated wake or
       continuation turn (`TurnContext.is_continuation`), even if the persona's
       tool policy sets `manage_agent` to `allow`.
    """
    ctx = get_turn_context()
    if ctx is None:
        return None
    allowed = PERSONA_MANAGED_AGENTS.get(ctx.persona_name)
    if allowed is not None and agent_name not in allowed:
        return (
            f"Persona '{ctx.persona_name}' may only manage agent(s): "
            f"{', '.join(sorted(allowed))} (not '{agent_name}')."
        )
    if action == "resume" and ctx.is_continuation:
        return (
            f"Cannot resume agent '{agent_name}' during an automated wake or "
            "continuation turn; resume requires an explicit request from the operator."
        )
    return None


class AgentToolHandler:
    """
    Registers agent management tools with a ToolManager.

    Provides three tools:
    - get_agent_status: read-only status query
    - get_agent_history: read-only action history query
    - manage_agent: start/stop/restart agents (write operation)
    """

    def __init__(
        self,
        agent_manager: "AgentManager",
        memory_manager: "MemoryManager",
    ) -> None:
        self._agent_manager = agent_manager
        self._memory_manager = memory_manager

    def register(self, manager: "ToolManager") -> None:
        """Register all agent tools with the tool manager."""
        manager.register("get_agent_status", self._get_agent_status)
        manager.register("get_agent_history", self._get_agent_history)
        manager.register("lookup_agent_history", self._lookup_agent_history)
        manager.register("manage_agent", self._manage_agent, settler=self._manage_agent_settled)

    async def _get_agent_status(
        self, agent_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return status for one or all agents."""
        logger.info(f"Executing tool: get_agent_status for agent={agent_name or 'all'}")
        return self._agent_manager.get_status(agent_name)

    async def _get_agent_history(
        self,
        agent_name: str,
        limit: int = 10,
        ticket_id: Optional[str] = None,
        customer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return recent action history for an agent, with optional context filters."""
        logger.info(
            f"Executing tool: get_agent_history for agent={agent_name}, "
            f"limit={limit}, ticket={ticket_id}, customer={customer}"
        )

        # Build match_contexts from optional filters
        match_contexts: Optional[List[tuple[str, str]]] = None
        if ticket_id or customer:
            match_contexts = []
            if ticket_id:
                match_contexts.append(("ticket", ticket_id))
            if customer:
                match_contexts.append(("customer", customer))

        actions = self._memory_manager.get_relevant_agent_actions(
            agent_name=agent_name,
            match_contexts=match_contexts,
            limit=limit,
        )

        # Format actions for tool response
        formatted: List[Dict[str, Any]] = []
        for action in actions:
            entry: Dict[str, Any] = {
                "id": action.get("id"),
                "action_type": action.get("action_type"),
                "trigger_context": action.get("trigger_context"),
                "outcome": action.get("outcome"),
                "timestamp": str(action.get("timestamp", "")),
            }

            # Include outcome payload summary
            payload = action.get("outcome_payload")
            if payload:
                try:
                    entry["outcome_details"] = json.loads(payload)
                except (json.JSONDecodeError, TypeError):
                    entry["outcome_details"] = payload

            # Include child steps for failed actions
            if action.get("outcome") in ("failed", "error", "notification_failed"):
                steps = self._memory_manager.get_action_steps(action.get("id", 0))
                if steps:
                    entry["steps"] = [
                        {
                            "action_type": s.get("action_type"),
                            "outcome": s.get("outcome"),
                        }
                        for s in steps
                    ]

            formatted.append(entry)

        return {
            "agent_name": agent_name,
            "action_count": len(formatted),
            "actions": formatted,
        }

    async def _lookup_agent_history(
        self, action_id: int,
    ) -> Dict[str, Any]:
        """Dereference an action series by id: parent row + steps + contexts."""
        logger.info(f"Executing tool: lookup_agent_history action_id={action_id}")
        parent = self._memory_manager.get_agent_action(action_id)
        if parent is None:
            return {"action_id": action_id, "found": False}

        def _coerce(row: Dict[str, Any]) -> Dict[str, Any]:
            out: Dict[str, Any] = {
                "id": row.get("id"),
                "parent_id": row.get("parent_id"),
                "agent_name": row.get("agent_name"),
                "action_type": row.get("action_type"),
                "trigger_context": row.get("trigger_context"),
                "outcome": row.get("outcome"),
                "timestamp": str(row.get("timestamp", "")),
            }
            for key in ("action_payload", "outcome_payload"):
                val = row.get(key)
                if not val:
                    continue
                try:
                    out[key] = json.loads(val)
                except (json.JSONDecodeError, TypeError):
                    out[key] = val
            return out

        steps = self._memory_manager.get_action_steps(action_id)
        contexts = self._memory_manager.get_action_contexts(action_id)
        return {
            "action_id": action_id,
            "found": True,
            "parent": _coerce(parent),
            "steps": [_coerce(s) for s in steps],
            "contexts": [{"type": t, "value": v} for t, v in contexts],
        }

    async def _manage_agent_settled(
        self, agent_name: str = "", action: str = "", **_: Any,
    ) -> Optional[Dict[str, str]]:
        """Refuse out-of-scope targets and continuation-turn resumes before
        they park for approval (DP-514, DP-519)."""
        reason = _manage_agent_refusal(agent_name, action)
        return {"error": reason} if reason is not None else None

    async def _manage_agent(
        self, agent_name: str, action: str,
    ) -> Dict[str, str]:
        """Start, stop, restart, pause, or resume an agent."""
        logger.info(f"Executing tool: manage_agent action={action} for agent={agent_name}")

        reason = _manage_agent_refusal(agent_name, action)
        if reason is not None:
            raise ValueError(reason)

        if action == "start":
            message = await self._agent_manager.start_agent(agent_name)
        elif action == "stop":
            message = await self._agent_manager.stop_agent(agent_name)
        elif action == "restart":
            message = await self._agent_manager.restart_agent(agent_name)
        elif action == "pause":
            message = await self._agent_manager.pause_agent(agent_name)
        elif action == "resume":
            message = await self._agent_manager.resume_agent(agent_name)
        else:
            raise ValueError(
                f"Unknown action '{action}'. Must be start, stop, restart, pause, or resume."
            )

        return {"status": "success", "message": message}
