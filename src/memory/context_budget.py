# src/memory/context_budget.py
"""Token-budget enforcement shared between chat_system and the kobold engine adapter.

`max_context_tokens` is a persona setting that caps the *total* context
(prompt + reserved response), matching KoboldCPP's `max_context_length`
semantic. Effective prompt-prune budget
is therefore `max_context_tokens - response_token_limit`.

This module estimates tokens from characters and prunes oldest-first.
`prompt_calibration` corrects the estimate with the prompt size the model's
server reports.
"""

import json
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def estimate_tokens(text: str) -> int:
    """Char/4 token estimate. Empty string → 0.

    Cheap and deterministic — no tokenizer roundtrip. Prose and code measured
    4.0-4.7 characters per token on Mistral 5 Nano (DP-565).
    """
    if not text:
        return 0
    return (len(text) + 3) // 4


# Tool calls and tool output are JSON, ids, paths and hashes, which split into
# more tokens: 2.2-3.6 characters each on Mistral 5 Nano (DP-565), 2.64 over a
# whole tool-heavy prompt on Qwen (DP-471).
TOOL_CHARS_PER_TOKEN = 2.6


def estimate_tool_tokens(text: str) -> int:
    """Token estimate for tool calls, tool results and tool definitions."""
    return math.ceil(len(text) / TOOL_CHARS_PER_TOKEN) if text else 0


def _message_tokens(msg: Dict[str, Any]) -> int:
    """Token cost of a single OAI-style message dict.

    Sums `content` (string or list-of-parts) token estimates, plus serialized
    `tool_calls` when present. Role overhead is not modelled — char/4 already
    absorbs the rounding error.

    `tool_calls` has to be counted: a call-only assistant message carries no
    `content` key at all, so scoring it 0 would let the pruner drop it without
    reducing the running total while its (non-empty) `tool` results survive.
    `content` is counted beside them: since DP-338 a tool-call message may also
    carry the prose the model wrote with its batch, which is replayed on every
    later turn (DP-441).
    """
    total = 0
    if msg.get("tool_calls"):
        total += estimate_tool_tokens(json.dumps(msg["tool_calls"], default=str))
    estimate = estimate_tool_tokens if msg.get("role") == "tool" else estimate_tokens
    content = msg.get("content")
    if isinstance(content, str):
        total += estimate(content)
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            t = part.get("text")
            if isinstance(t, str):
                total += estimate(t)
    return total


def message_tokens(msg: Dict[str, Any]) -> int:
    """Public name for one message's estimated token cost (DP-495 cut)."""
    return _message_tokens(msg)


def truncate_messages_to_budget(
    messages: List[Dict[str, Any]],
    max_tokens: Optional[int],
) -> Tuple[List[Dict[str, Any]], int]:
    """Drop oldest non-system messages until total ≤ `max_tokens`.

    Preserves: every `role == "system"` entry, the most recent
    `role == "user"` entry (so the current turn is never evicted), and a
    trailing assistant message without `tool_calls` — a prefill the model
    resumes (DP-447 continue), which is the current turn too: dropping it
    would make the server answer afresh, and that answer would be stored as
    the continuation. The LTM block rides inside the latest user turn
    (DP-431) and is therefore preserved implicitly.

    Returns `(pruned_messages, dropped_count)`. No-op (`dropped_count=0`)
    when `max_tokens` is None / non-positive, or when the input already
    fits the budget. If the preserved set alone exceeds the budget, returns
    just the preserved set with the dropped count of everything else.
    """
    if max_tokens is None or max_tokens <= 0:
        return messages, 0

    total = sum(_message_tokens(m) for m in messages)
    if total <= max_tokens:
        return messages, 0

    last_user_idx: Optional[int] = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break
    tail = messages[-1]
    prefill_idx = len(messages) - 1 \
        if tail.get("role") == "assistant" and not tail.get("tool_calls") else None

    kept: List[Dict[str, Any]] = []
    dropped = 0
    running = total
    n = len(messages)
    i = 0
    while i < n:
        msg = messages[i]
        # An assistant message carrying `tool_calls` and the `tool` messages
        # answering it are one atomic unit. Cutting between them leaves an
        # unpaired block at the head of the wire array, and both Anthropic and
        # Gemini reject the whole request for it. DP-296 made such blocks
        # routine — every park and every errored turn now persists one — so a
        # pairing-blind pruner would fail most long conversations, not just
        # those that used tools successfully.
        end = i + 1
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            while end < n and messages[end].get("role") == "tool":
                end += 1
        span = messages[i:end]

        is_system = msg.get("role") == "system"
        is_last_user = (i == last_user_idx)
        if running <= max_tokens or is_system or is_last_user or i == prefill_idx:
            kept.extend(span)
        else:
            running -= sum(_message_tokens(m) for m in span)
            dropped += len(span)
        i = end

    return kept, dropped


def plan_block_cut(
    rows: Sequence[Tuple[bool, int]],
    *,
    budget: Optional[int],
    fixed_tokens: int = 0,
    keep_at_most: Optional[int] = None,
    high: float = 0.9,
    low: float = 0.5,
    trigger: bool = True,
) -> Optional[int]:
    """How many of the oldest window rows to cut as one block (DP-495).

    `rows` are the prompt's history rows that are not yet in a block, oldest
    first, each `(starts_turn, tokens)`: `starts_turn` marks a row the remaining
    window may begin on (a user turn — a row's tool calls and their results are
    one row, so a row boundary never splits them). `fixed_tokens` is what the
    prompt carries besides history (the new user message, recalled memory).

    Token watermark: when `fixed + window` exceeds `high` of `budget` (and
    `trigger` is set — a new user message arrived), cut the fewest rows that
    bring it to `low` of `budget`. `trigger=False` skips the high check (the
    48 h idle trim), cutting to `low` only.

    History already cut into a block that Hindsight has not finished with is
    still shown but not counted: it is on its way out, and counting it would
    cut a fresh small block every turn while Hindsight is slow — the
    one-turn retains this exists to end. If it pushes the prompt past the
    budget, the caller's oldest-first fallback drops it for that request.

    Count cap: `keep_at_most` (the caller passes half a message-count cap
    that is cutting rows off) cuts the window to at most that many rows, so
    a cap that binds trims in blocks instead of sliding.

    The cut always ends where the remaining window starts on a turn (or at
    the end: everything). Returns the row count to cut, or None for no cut.
    """
    n = len(rows)
    if n == 0:
        return None
    boundaries = [k for k in range(1, n) if rows[k][0]] + [n]
    window = sum(t for _, t in rows)
    suffix = [0] * (n + 1)
    for k in range(n - 1, -1, -1):
        suffix[k] = suffix[k + 1] + rows[k][1]

    cut = 0
    if budget is not None and budget > 0:
        over = fixed_tokens + window > high * budget
        target = low * budget
        if (over or not trigger) and fixed_tokens + window > target:
            cut = next((k for k in boundaries if fixed_tokens + suffix[k] <= target), n)
    if keep_at_most is not None and n > keep_at_most:
        cut = max(cut, next(k for k in boundaries if n - k <= keep_at_most))
    return cut or None


def drop_orphaned_tool_head(
    messages: List[Dict[str, Any]],
    injected: Optional[Iterable[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Drop a tool sequence left dangling at the head of `messages`.

    A tool turn is three messages long — `user`, `assistant` (with
    `tool_calls`), `tool` (the result) — while the windows that trim history
    count *messages*, not turns, so a cut can land mid-sequence and leave the
    history *starting* on an `assistant`-with-`tool_calls` or a `tool` message
    whose triggering user turn is gone.

    Two of the three producers of that shape are now fixed upstream, and this
    is the backstop rather than the primary defense for them:

    * `truncate_messages_to_budget` above treats an `assistant`+`tool_calls`
      message and its `tool` answers as one atomic span (DP-296), so the token
      pruner no longer splits a pair;
    * `format_raw_history_for_llm` refuses to replay an assistant row's
      `tool_context` unless a preceding `user` turn exists in the window
      (DP-296 / DP-474), closing the DB sliding-window case at the source.

    This function remains load-bearing in two places:

    * `client_messages` (a non-streaming OAI client supplies its own array,
      which `prepare_request` takes verbatim apart from stripping one leading
      system message) — neither guard above runs on it;
    * The DB path whenever `truncate_messages_to_budget` evicts the leading
      `user` turn ahead of an approval-resume chain (`user` -> `assistant(text)`
      -> `assistant(tool_calls)` -> `tool` -> ...). Pruning the `user` turn
      leaves `assistant(text)` at the head ahead of `assistant(tool_calls)`.
      Scanning past leading plain assistant text messages ensures that any
      orphaned tool calls or results behind them are dropped before
      `build_google_history` merges consecutive assistant entries into a
      leading `model` turn carrying `function_call` without a preceding `user`
      turn.

    Providers reject that shape: Google returns 400 "function call turn must
    come immediately after a user turn" for a leading `function_call`, and
    "function response turn must come immediately after a function call turn"
    for a leading bare result. Since the orphan's context is already gone, the
    repair is to drop it — no valid prompt can be built from a half turn.

    Two kinds of message may sit *in front* of the orphan without making it
    well-formed, and must be scanned through rather than treated as the head:

    * `role == "system"` entries, which `truncate_messages_to_budget`
      deliberately preserves while dropping the conversation around them, and
      of which the `client_messages` path strips only one;
    * anything in `injected` — optional non-conversational `user` preamble
      messages matched by **identity**, so callers injecting head content
      (such as synthetic prompts or test fixtures) can pass blocks that should
      not count as conversational user turns. (DP-431 moved LTM recall into the
      newest user turn, so `prepare_request` no longer passes `injected`).

    Neither is a turn the orphan can legally attach to, so skipping them and
    continuing the scan is what makes the repair fire in the cases that
    actually reach a provider.

    Returns `(repaired_messages, dropped_count)`. The skipped preamble and any
    leading plain assistant messages are preserved in the result; only the
    orphaned tool messages are removed.
    """
    injected_ids = {id(m) for m in (injected or ())}

    first_user_idx = None
    for idx, msg in enumerate(messages):
        if msg.get("role") == "user" and id(msg) not in injected_ids:
            first_user_idx = idx
            break

    boundary = len(messages) if first_user_idx is None else first_user_idx
    kept_head: List[Dict[str, Any]] = []
    dropped = 0
    for msg in messages[:boundary]:
        role = msg.get("role")
        if role == "tool" or (role == "assistant" and msg.get("tool_calls")):
            dropped += 1
            continue
        kept_head.append(msg)

    if dropped == 0:
        return messages, 0

    return kept_head + messages[boundary:], dropped
