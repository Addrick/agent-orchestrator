"""Tool definition for the skill library (DP-567).

`automatic`: offered by `RequestBuilder.filter_tools_for_persona` to a persona
that has skills, never through its tool policy.

Not `produces_untrusted`: a skill is text the operator installed and switched
on for the persona, like its prompt.
"""
from typing import Any, Dict, List

SKILL_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "is_write": False,
        "automatic": True,
        "capabilities": {
            "produces_untrusted": False,
            "irreversible": False,
            "locality": "local",
            "sensitivity": "internal",
        },
        "function": {
            "name": "load_skill",
            "description": (
                "Read one of the skills listed under <skills>: its instructions, and the names of "
                "its other files. When the instructions refer to one of those files, call this "
                "again with `file`. Long text comes a page at a time: follow `next_offset` to read on."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "description": "The skill's id, as listed under <skills>."},
                    "file": {
                        "type": "string",
                        "description": "A file from the skill's `files` list. Leave out for the instructions.",
                    },
                    "offset": {
                        "type": "integer",
                        "description": "Character offset to start reading from (default 0).",
                        "default": 0,
                    },
                },
                "required": ["skill"],
            },
        },
    },
]
