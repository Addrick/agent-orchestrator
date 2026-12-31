# src/memory/prompt_calibration.py
"""Correct the prompt-size estimate with the size the server reports (DP-565).

`context_budget` guesses tokens from characters. The model's own server knows
the exact number and returns it with every reply, so each reply teaches this
module how far off the guess was for that persona and model. The next prompt's
budget is then expressed in estimate units that stand for real tokens.

Two things are learned per (persona, model):

* `scale`: real tokens per estimated token (the tokenizer, the kind of text);
* `fixed`: the estimated size of what history trimming cannot see, which is the
  system prompt and the tool definitions.

Held in memory only. After a restart, or with a provider that reports no usage
(agy, cc, opencode), the plain estimate applies until the first reply.
"""

import json
import logging
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from src.memory.context_budget import estimate_tokens, estimate_tool_tokens, message_tokens

logger = logging.getLogger(__name__)

# Below this a chat template's fixed overhead dominates and the ratio says
# little about the text.
MIN_PROMPT_TOKENS = 1000
SCALE_MIN, SCALE_MAX = 0.5, 3.0
# An estimate that ran low overflows the model, so a higher scale is taken at
# once. A lower one only frees room, so it is approached step by step.
FALL_WEIGHT = 0.3


class _Learned(NamedTuple):
    scale: float
    fixed: int


class PromptCalibration:
    def __init__(self) -> None:
        self._learned: Dict[Tuple[str, str], _Learned] = {}

    def record(self, persona_name: Optional[str], model_name: Optional[str],
               history_object: Dict[str, Any], tools: Optional[List[Dict[str, Any]]],
               prompt_tokens: int) -> None:
        """Learn from one reply: what was sent, and the size the server counted."""
        current = history_object.get("current_message") or {}
        if not persona_name or not model_name or prompt_tokens < MIN_PROMPT_TOKENS \
                or current.get("image_url"):
            return  # an image's tokens are not in any text estimate
        fixed = estimate_tokens(history_object.get("persona_prompt") or "")
        if tools:
            fixed += estimate_tool_tokens(json.dumps(tools, default=str))
        estimate = fixed + estimate_tokens(current.get("text") or "") \
            + sum(message_tokens(m) for m in history_object.get("message_history") or [])
        if estimate <= 0:
            return
        scale = min(SCALE_MAX, max(SCALE_MIN, prompt_tokens / estimate))
        key = (persona_name, model_name)
        known = self._learned.get(key)
        if known is not None and scale < known.scale:
            scale = known.scale + FALL_WEIGHT * (scale - known.scale)
        self._learned[key] = _Learned(scale, fixed)
        logger.debug("Prompt size for %s/%s: %d real, %d estimated, scale %.2f",
                     persona_name, model_name, prompt_tokens, estimate, scale)

    def history_budget(self, persona_name: str, model_name: str, real_tokens: int) -> int:
        """Turn a budget in real tokens into one the history estimate can be
        compared with. Unchanged while nothing has been learned."""
        known = self._learned.get((persona_name, model_name))
        if known is None or real_tokens <= 0:
            return real_tokens
        # A system prompt larger than the whole budget must not turn the budget
        # negative: `truncate_messages_to_budget` reads that as "no limit".
        return max(1, int(real_tokens / known.scale) - known.fixed)
