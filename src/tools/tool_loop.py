# src/tools/tool_loop.py
"""Stream-shaped tool loop.

Owns a single iteration: drive `text_engine.stream_messages`, forward
token deltas, surface tool calls as `ToolCallStartEvent` /
`ToolCallResultEvent`, append results to history, repeat until the model
stops calling tools or `max_iterations` trips.

The loop trusts the tools list it's handed — capability filtering /
policy decisions live in the caller (currently `ChatSystem`, eventually
the security framework in the sibling plan).
"""

import asyncio
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import (
    AbstractSet, Any, AsyncIterator, Callable, Dict, List, Optional, Sequence,
    Tuple,
    Union, cast,
)

from config.global_config import MAX_TOOL_CALLS, MAX_TOOL_ITERATIONS
from src.deferral_kinds import (
    DEFERRAL_KIND_APPROVAL, declared_deferral, without_declaration,
)
from src.engine import LLMCommunicationError, TextEngine
from src.security.scrubber import get_scrubber
from src.generation_events import (
    ErrorEvent, ReasoningEvent, ResponseType, TokenEvent, join_reasoning,
    ToolCallResultEvent, ToolCallStartEvent,
    format_internal_error,
)
from src.persona import Persona
from src.skills.delivery import skills_block
from src.tool_policy import ToolPolicy, callable_tool_names, default_tool_state
from src.tools.definitions import (
    get_tool_capabilities, is_irreversible, get_tool_definition, is_write_tool
)
from src.tools.tool_manager import ToolManager, tool_error, unoffered_error
from src.tools.turn_context import bind_conflict, get_turn_context

logger = logging.getLogger(__name__)


def _normalize_call_identity(call: Dict[str, Any]) -> None:
    """Normalize a provider's call once, at ingestion.

    Providers may omit `id`, and every downstream consumer (assistant message,
    lifecycle events, tool-result history) must agree on it or the next
    iteration sends the model unpaired call/result blocks. Same for the name
    (DP-404): everything downstream hashes it, and a non-string one is never a
    tool, so it becomes "" — which no offered set contains.
    """
    if not call.get("id"):
        call["id"] = f"call_{uuid.uuid4().hex[:12]}"
    if not isinstance(call.get("name"), str):
        logger.warning("Tool call with non-string name %r; treating as unnamed", call.get("name"))
        call["name"] = ""


def _bind_refusal(name: str, args: Dict[str, Any]) -> Optional[str]:
    """Why a call that sets one of its tool's bound arguments (DP-475) to a
    value other than the bound one is refused, or None. Checked before the
    write/read split so such a call is answered with the refusal and never
    parked: the approval card shows the call's own arguments, and approving
    one that names another bank must not run anything."""
    binds = (get_tool_definition(name) or {}).get("bind_args") or {}
    return bind_conflict(name, binds, args, get_turn_context())


def _needs_approval(persona: Any, tool_name: str) -> bool:
    """Whether a call parks for approval (DP-497): the persona's saved
    allow/ask for the tool and nothing else -- ask parks and allow runs, read
    or write (`ToolPolicy.requires_approval`). A stand-in persona with no
    `ToolPolicy` (a test double) gets each registered tool's default state:
    a write or an irreversible tool asks, a read runs; a tool the registry
    does not know (test-only) runs. Production personas always hold a
    `ToolPolicy`, so this branch never decides a real call."""
    definition = get_tool_definition(tool_name)
    getter = getattr(persona, "get_tool_policy", None)
    policy = getter() if callable(getter) else None
    if isinstance(policy, ToolPolicy):
        return policy.requires_approval(tool_name, definition)
    return definition is not None and default_tool_state(definition) == "ask"


def _deferred_result(
    r: Dict[str, Any], tool_result: Any, turn_tainted: bool,
    taint_sources: Optional[List[str]] = None,
) -> Optional[Tuple[Dict[str, Any], "ToolDeferredEvent"]]:
    """An executed call whose result declares a deferral (DP-493): the
    history entry (an `awaiting:<kind>` placeholder holding the handler's own
    result, the same shape the resolve patches) and the event that parks it.
    None for an ordinary result.

    The approval path re-parks a declared deferral after the click
    (`ConfirmationManager._maybe_redefer`); this is the same for a write that
    ran without one. Only on success: a failed call has nothing to wait for."""
    declared = declared_deferral(tool_result)
    if declared is None or tool_error(tool_result):
        return None
    kind, token = declared
    content = _scrubbed_result({"status": awaiting_status(kind), "token": token,
                                "result": without_declaration(tool_result)})
    call = {"id": r["call_id"], "name": r["name"], "arguments": r["args"]}
    sources = list(dict.fromkeys(taint_sources)) if taint_sources else []
    event = ToolDeferredEvent(
        token=token, write_call=call,
        audit_info={"actions": [{"tool": r["name"], "arguments": r["args"], "auto_approved": True}],
                    "tainted": turn_tainted,
                    "taint_sources": list(sources)},
        confirmation_text="", turn_tainted=turn_tainted, kind=kind,
        taint_sources=list(sources),
    )
    return _tool_result_message(r, content), event


def _settled_call(
    r: Dict[str, Any], tool_result: Any, group_id: Optional[str], turn_tainted: bool,
    taint_sources: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], List[LoopEvent]]:
    """One executed call's history entry and the events it emits, in order:
    a `ToolDeferredEvent` if its result declares a deferral, then its
    `ToolCallResultEvent`."""
    result_str = _scrubbed_result(tool_result)
    err_str: Optional[str] = None
    # Shared with the gated-write path (DP-323): both used to re-derive
    # "did this fail" from the envelope's `error` key alone, and both
    # therefore read a handler that reports failure by *returning*
    # (`{"status": "error"}`, `{"executed": False}`) as a success. Here
    # that only mis-coloured a ToolCard; there it wrote a failed
    # irreversible write into history as `approved`.
    failure = tool_error(tool_result)
    if failure:
        # Egress scrub (DP-225 boundary 1): the error is surfaced raw in
        # ToolCallResultEvent.error (portal SSE / ToolCard), so redact it
        # exactly like result_str above — the sibling result field being
        # scrubbed is not enough on its own.
        err_str = cast(str, get_scrubber().scrub(failure))
    events: List[LoopEvent] = []
    deferred = _deferred_result(r, tool_result, turn_tainted, taint_sources=taint_sources)
    if deferred is not None:
        message, deferral = deferred
        events.append(deferral)
    else:
        message = _tool_result_message(r, result_str)
    events.append(ToolCallResultEvent(
        call_id=r["call_id"], tool_name=r["name"], result=message["content"],
        error=err_str, group_id=group_id,
    ))
    return message, events


def _refusal(
    name: str, args: Dict[str, Any], offered: AbstractSet[str],
) -> Optional[Dict[str, Any]]:
    """The error a call is answered with instead of running, or None."""
    if name not in offered:
        return unoffered_error(name)
    bind = _bind_refusal(name, args)
    return {"error": bind} if bind is not None else None


def _admitted_calls(
    calls: List[Dict[str, Any]], offered: AbstractSet[str], persona_name: str,
) -> List[Dict[str, Any]]:
    """The calls whose name was offered this turn, logging the rest (DP-404)."""
    refused = [c["name"] for c in calls if c["name"] not in offered]
    if refused:
        logger.warning(
            "Refusing %d tool call(s) not offered to persona '%s': %s",
            len(refused), persona_name, refused,
        )
    return [c for c in calls if c["name"] in offered]


@dataclass
class _ApiPayloadEvent:
    """Loop-internal: forwards `api_payload` from the underlying provider
    so the orchestrator can cache it for `last_api_requests`."""
    payload: Dict[str, Any]
    iter_idx: int


@dataclass
class _ToolContextEvent:
    """Loop-internal: carries this turn's sealed tool context out of an exit
    that has no `_LoopFinishedEvent` to hang it on (the error paths).

    The orchestrator siphons it exactly like `_ApiPayloadEvent`, so an errored
    turn can still persist the tool calls it made before dying.

    `turn_tainted` is the loop's taint at the error. A persisted span replays
    its tool results to the model next turn, so an errored turn must keep the
    conversation's sticky taint exactly as `_LoopFinishedEvent` does, or
    untrusted output re-enters the context unflagged (DP-113)."""
    tool_context_json: Optional[str]
    turn_tainted: bool = False


@dataclass
class _StepBoundaryEvent:
    """Loop-internal (DP-444): a step's calls just entered history, with its
    prose on the assistant entry beside them.

    Emitted before any of the calls runs, so the text the orchestrator collects
    after it is what the model wrote after its latest step: the reply, for a
    turn stopped from here on. `history` is the loop's live list, not a copy —
    a stopped turn seals it with `seal_stopped_span` at the moment it stops, so
    every call that finished by then keeps its real result and nothing is
    serialized for the turns (nearly all of them) that finish normally."""
    history: List[Dict[str, Any]]
    start: int


@dataclass
class ToolDeferredEvent:
    """One tool call whose real result arrives after this turn ends (DP-345).

    Emitted *mid-turn* — the loop keeps running after it, so a turn can emit
    several. The orchestrator binds each one to the row this turn is about to
    commit and hands it to `ConfirmationManager`. Public (not
    underscore-prefixed) because interfaces consume it directly, unlike the
    loop-internal events above.

    Was `WriteParkedEvent`, and the rename is the point of DP-345 rather than
    cosmetics. The mechanism (durable row → exactly-once claim → patched
    placeholder → one continuation turn) is not specific to human approval, but
    every name on it said "write" and "approval", so DP-227 and DP-343 both
    failed to recognize it and re-derived it — the second time with coordinates
    read from config and an exactly-once set that did not survive a restart.
    A capability nothing can find by its own vocabulary gets built twice.

    `kind` says which external event will answer the call, and it is what
    `resolve` dispatches on. There is no companion handle naming the pending
    thing the way that event knows it, because `token` already is that name:
    derpr mints it and hands the same string outward as the job id.
    """
    token: str
    write_call: Dict[str, Any]
    audit_info: Dict[str, Any]
    confirmation_text: str
    turn_tainted: bool = False
    kind: str = DEFERRAL_KIND_APPROVAL
    taint_sources: List[str] = field(default_factory=list)


@dataclass
class _WriteDuplicateEvent:
    """Loop-internal: a write suppressed by the pending-duplicate guard.

    Emits no public affordance — that is the point of suppressing it — but the
    orchestrator still has to hear about it, because the synthetic result it
    just appended will need patching when the ORIGINAL proposal resolves. Its
    row id, like a park's, does not exist until this turn commits.
    """
    token: str
    call_id: Optional[str]


@dataclass
class _LoopFinishedEvent:
    """Loop-internal terminal event. Carries the resolved state so the
    orchestrator can persist the assistant turn / re-emit a public DoneEvent."""
    final_text: str
    response_type: ResponseType
    tool_context_json: Optional[str] = None
    turn_tainted: bool = False
    #: What to put in the semantic memory bank, when that is NOT `final_text`.
    #: Only the exhaustion exit sets it (DP-335): its reply is prose plus a
    #: machine-generated list of the turn's tool calls and arguments, and only
    #: the prose is a thing the persona said. Embedding the list would make
    #: "`hf_search` {"query": ...} — ok" a recallable memory and replay it to
    #: the model next turn as its own prior words. `None` means "retain
    #: `final_text`", which is every other exit.
    retain_text: Optional[str] = None


LoopEvent = Union[
    TokenEvent, ReasoningEvent, ErrorEvent,
    ToolCallStartEvent, ToolCallResultEvent,
    _ApiPayloadEvent, _LoopFinishedEvent, _ToolContextEvent, ToolDeferredEvent,
    _WriteDuplicateEvent, _StepBoundaryEvent,
]

# Status values for a deferred tool call's synthetic tool result. These are what
# the model reads in replayed history, and the `awaiting` family is the entry
# `ConfirmationManager` later patches in place once the deferral resolves.
PARK_STATUS_AWAITING = "awaiting_human_approval"
# Every other kind's placeholder status. `approval` keeps the literal above
# rather than becoming `awaiting:approval`, and that asymmetry is deliberate:
# this string is written into durable `tool_context` blobs, so changing it would
# strand every row already on disk — `_summarize_outcome` would stop recognizing
# them and the portal would render a live proposal as a plain result. The value
# is frozen for compatibility; `awaiting_status()` is the only thing that should
# ever construct one.
_AWAITING_PREFIX = "awaiting:"
PARK_STATUS_APPROVED = "approved"
PARK_STATUS_DENIED = "denied"
# Approved by the operator, but the tool raised when it ran. Distinct from
# `PARK_STATUS_APPROVED` because both outcomes leave a `result` and only the
# status distinguishes them, and distinct from `PARK_STATUS_DENIED` because the
# operator said yes — the model must not read it as a refusal to re-argue.
PARK_STATUS_FAILED = "approved_but_failed"
PARK_STATUS_EXPIRED = "expired"
# DP-319: the process died between the operator's decision being claimed and the
# write running, so whether it ran is unknown. Deliberately NOT re-executed on
# the next boot — a gated write is gated because it is irreversible, and
# re-running an "it might already have happened" call is the one failure this
# subsystem exists to prevent. The model is told to re-check state and re-propose
# rather than assume either outcome.
PARK_STATUS_INTERRUPTED = "interrupted_by_restart"
# DP-319 review: a durable row whose payload could not be read at boot. Distinct
# from PARK_STATUS_INTERRUPTED even though both are terminated by the same boot
# pass, because `resolution` is the column a forensic query filters on and the
# two answer opposite questions. An interrupted park is one a human decided and
# the process may have executed; a quarantined one was never readable, so its
# write provably never ran. Collapsing them made "which gated writes may have
# executed during the outage?" return rows that certainly did not.
PARK_STATUS_QUARANTINED = "quarantined_unreadable"
# The model re-proposed a write that was already decided in an earlier turn.
# Distinct from PARK_STATUS_DUPLICATE, which answers a still-*pending* twin: this
# one says the action has already been executed or refused, so a second park
# would be a second execution rather than a redundant affordance.
PARK_STATUS_ALREADY_RESOLVED = "already_resolved"
# Not a park outcome — the answer to a write the model proposed while an
# identical one was already waiting. No second park is created.
PARK_STATUS_DUPLICATE = "duplicate_of_pending"


def awaiting_status(kind: str) -> str:
    """The placeholder status a deferral of this kind writes into history.

    The one constructor. `approval` answers with the frozen legacy literal (see
    `_AWAITING_PREFIX`), everything else with `awaiting:<kind>`.
    """
    if kind == DEFERRAL_KIND_APPROVAL:
        return PARK_STATUS_AWAITING
    return f"{_AWAITING_PREFIX}{kind}"


def is_awaiting_status(status: Any) -> bool:
    """Whether a history entry's status means "still waiting on the outside".

    Every consumer must go through this rather than comparing against
    `PARK_STATUS_AWAITING`. An `==` check silently answers False for every
    non-approval kind, which reads as "this call completed" — so the model would
    be told a still-pending install had returned, and the resolve path's patch
    target would look like an already-resolved entry.
    """
    if status == PARK_STATUS_AWAITING:
        return True
    return isinstance(status, str) and status.startswith(_AWAITING_PREFIX)


def write_call_identity(call: Dict[str, Any]) -> Tuple[str, str]:
    """Identity of a write proposal for duplicate detection: tool name plus
    canonicalized arguments.

    Deliberately excludes the provider call id — two re-proposals of the same
    action always carry different ids, which is precisely the case this has to
    catch. `sort_keys` because argument order is not stable across iterations.
    """
    name = str(call.get("name") or "")
    try:
        args = json.dumps(call.get("arguments") or {}, sort_keys=True,
                          default=str)
    except (TypeError, ValueError):
        # Unserializable arguments cannot be compared; fall back to an identity
        # that never matches, so an odd call parks rather than being swallowed.
        #
        # It must be a fresh uuid, NOT `repr(object())`: CPython reuses the
        # address of the object it just freed, so two calls to `repr(object())`
        # return the same string and the "never matches" identity matched
        # ALWAYS — inverting this guard into one that swallowed every
        # unserializable write without ever surfacing an affordance.
        args = f"<unserializable:{uuid.uuid4().hex}>"
    return (name, args)


def write_call_identity_hash(call: Dict[str, Any]) -> str:
    """Storage form of `write_call_identity`: one hash of name + args.

    Lives HERE, next to the canonicalization it hashes, rather than on
    `MemoryManager` where DP-319 first put it. The identity contract was spread
    over three modules — the canonicalizer in `src.tools`, the digest in
    `src.memory`, and two call sites in `src.confirmations` that re-composed
    them by hand — and any one of them drifting produces a hash that matches
    nothing. That failure is silent and it fails OPEN: the duplicate guard
    simply stops recognizing re-proposals, which is a second execution of an
    irreversible write.

    Hashed rather than stored raw because the canonical args are the same
    secret-bearing payload `finalize_parked_write` exists to erase; equality is
    all the duplicate guard needs.
    """
    return identity_digest(*write_call_identity(call))


def identity_digest(name: str, args: str) -> str:
    """The one place the identity digest is constructed.

    Separate from `write_call_identity_hash` because two callers need it from
    two different starting points — the duplicate guard has a call, the DP-335
    turn tally has an already-canonicalized `(name, args)` pair it built while
    counting. The tally used to rebuild these four lines inline, which is
    exactly the spread-out identity contract the docstring above records as
    having already drifted once, silently and fail-open.
    """
    digest = hashlib.sha256()
    digest.update(name.encode("utf-8"))
    digest.update(b"\x00")
    digest.update(args.encode("utf-8"))
    return digest.hexdigest()


# Reasons a tool call can be left without a real result when the turn ends.
# (There is no awaiting-approval reason: since DP-297 a parked write is
# answered inline with a real synthetic result, so it is never unanswered at
# seal time — which is also what guarantees the patch target exists later.)
SEAL_ERROR = "error"
SEAL_MAX_ITERATIONS = "max_iterations_exceeded"
# The clean exit: the model stopped asking for tools. Every call should already
# be answered here, so this reason is expected to appear in no sealed result —
# it exists so a call that somehow slipped through does not tell the model its
# successful turn errored.
SEAL_UNKNOWN = "unknown"
# The user stopped the turn (DP-444). A write is never run inside a turn, so an
# unanswered one is `not_executed` like any other exit. A read that has no
# result was cut off mid-flight instead, and some reads change state
# (`set_timer`), so its result says the outcome is unknown, as
# INTERRUPTED_INSTRUCTION does for a park cut short by a restart.
SEAL_INTERRUPTED = "interrupted"
STOPPED_INSTRUCTION = (
    "The user stopped the turn while this call was running, so whether it took "
    "effect is unknown. Do NOT assume either outcome — check the current state "
    "before calling it again."
)


def seal_tool_context(
    conversation_history: List[Dict[str, Any]],
    start: int,
    reason: str,
) -> Optional[str]:
    """Serialize this turn's tool messages, synthesizing a result for every
    tool call left unanswered.

    A turn can end with calls still outstanding: a write parked for approval,
    a provider error mid-iteration, the iteration cap. Persisting that slice
    verbatim stores an assistant message whose `tool_calls` have no matching
    `tool_result`, and both Anthropic and Gemini reject unpaired blocks on the
    next request — which is why these exits used to persist nothing at all and
    the model lost every gated or errored action it took.

    Sealing keeps the turn replayable: the model sees what it called and that
    the call did not complete. Does not mutate `conversation_history` — the
    resume path still needs the unsealed list so real results can land.
    """
    tool_msgs = conversation_history[start:]
    if not tool_msgs:
        return None

    answered = {
        m.get("tool_call_id") for m in tool_msgs if m.get("role") == "tool"
    }
    # Each assistant entry keeps its iteration's reasoning (DP-434) so the
    # portal can show every step's thinking in front of the calls it led to
    # (DP-437). The key is always written, null when the step did not think,
    # so a transcript can tell a sealed-with-reasoning blob from an older one.
    # Replay never sends it: see `replayable_tool_context`.
    sealed: List[Dict[str, Any]] = [
        {**m, "reasoning_content": m.get("reasoning_content") or None}
        if m.get("role") == "assistant" else m
        for m in tool_msgs
    ]
    for msg in tool_msgs:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            call_id = call.get("id")
            if call_id in answered:
                continue
            answered.add(call_id)
            if reason == SEAL_INTERRUPTED and not is_write_tool(call.get("name") or ""):
                outcome = {"status": reason, "error": STOPPED_INSTRUCTION}
            else:
                outcome = {"status": "not_executed", "reason": reason}
            sealed.append({
                "role": "tool",
                "tool_call_id": call_id,
                "name": call.get("name"),
                "content": json.dumps(outcome),
            })
    return json.dumps(sealed)


def seal_stopped_span(
    conversation_history: List[Dict[str, Any]], start: int,
) -> Tuple[Optional[str], bool]:
    """A stopped turn's tool context, and whether it carries untrusted output.

    The taint is read off the span rather than the loop's `turn_tainted`, which
    is only raised once a whole step's reads are in: a stop mid-step keeps the
    reads that already finished, and those replay to the model next turn.
    """
    tainted = any(
        get_tool_capabilities(m.get("name") or "").get("produces_untrusted")
        for m in conversation_history[start:] if m.get("role") == "tool"
    )
    return seal_tool_context(conversation_history, start, SEAL_INTERRUPTED), tainted


def _scrubbed_result(tool_result: Any) -> str:
    """A tool's return value as the string history and the UI both carry.

    Egress scrub (DP-225 boundary 1): any registered secret is redacted before
    the result reaches either, so both stay consistent and secret-free."""
    return cast(str, get_scrubber().scrub(json.dumps(tool_result)))


def _tool_result_message(resolved: Dict[str, Any], result_str: str) -> Dict[str, Any]:
    return {
        "role": "tool",
        "tool_call_id": resolved["call_id"],
        "name": resolved["name"],
        "content": result_str,
    }


def _keep_returned_calls(
    resolved: List[Dict[str, Any]],
    tasks: Sequence["asyncio.Future[Any]"],
    conversation_history: List[Dict[str, Any]],
) -> None:
    """The user stopped the turn mid-batch (DP-444). A call that already
    returned did its work, so it goes into history with its real result, where
    a stopped turn's seal finds it. The rest have none and are sealed as cut
    off (`SEAL_INTERRUPTED`)."""
    for r, task in zip(resolved, tasks):
        task.cancel()  # a no-op for the finished ones
        if task.done() and not task.cancelled():
            conversation_history.append(
                _tool_result_message(r, _scrubbed_result(task.result())),
            )


def replayable_tool_context(tool_context_json: str) -> List[Dict[str, Any]]:
    """A stored `tool_context` as messages for a later turn's prompt.

    Drops each step's `reasoning_content`: the model keeps its thinking only
    for the turn that produced it (DP-434), even though `seal_tool_context`
    stores it for the portal (DP-437).
    """
    return [
        {k: v for k, v in m.items() if k != "reasoning_content"}
        if m.get("role") == "assistant" else m
        for m in json.loads(tool_context_json)
    ]


def _render_confirmation_text(
    action: Dict[str, Any],
    turn_tainted: bool,
    taint_sources: List[str],
) -> str:
    """Human-readable approval prompt for ONE gated action.

    Takes an already-scrubbed action dict (DP-225 boundary 2 runs on the whole
    audit_info before this is called), so nothing here needs to re-scrub.
    """
    flags = []
    if action["service_binding"]:
        flags.append(action["service_binding"].upper())
    if action["sensitivity"]:
        flags.append(action["sensitivity"].upper())
    if action["irreversible"]:
        flags.append("IRREVERSIBLE")

    flag_str = f" [{', '.join(flags)}]" if flags else ""
    enrich_str = f": **{action['enrichment']}**" if action["enrichment"] else ":"
    lines = [
        "I'd like to perform the following action:",
        f"- **{action['tool']}**{flag_str}{enrich_str} "
        f"{json.dumps(action['arguments'])}",
    ]
    if turn_tainted:
        lines.append(
            f"\n⚠️ Context contains untrusted content from: "
            f"{', '.join(taint_sources) if taint_sources else 'prior conversation'}"
        )
    return "\n".join(lines)


# Cap-hit summary rendering (DP-335). The iteration cap used to answer with one
# canned sentence, and that sentence reads as a malfunction: in the prod turn
# that motivated this, every one of the ten calls returned `ok` — the turn
# simply ran out of steps before it reached the action the user asked for. The
# sealed `tool_context` held the whole story and nothing put it in front of the
# person who had to decide what to do next.
_SUMMARY_ARG_LIMIT = 100
_SUMMARY_ERROR_LIMIT = 80
_SUMMARY_MAX_CALLS = 20


def _truncate(text: str, limit: int) -> str:
    """Flatten to one line and clip — a tool result can be kilobytes, and this
    string is headed for a Discord message with a 2000-char ceiling."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[:limit - 1] + "…"


def _summarize_outcome(content: Optional[str]) -> str:
    """How one call turned out, read back from its history result.

    The park statuses are spelled out rather than folded into "ok": a proposal
    that is still waiting on the operator is the most likely thing the user
    wants to act on, and `tool_error` reports it as a success.
    """
    if content is None:
        # `seal_tool_context` synthesizes a result for these, but it runs after
        # this does — the final iteration's calls are genuinely unanswered.
        return "no result"
    try:
        payload = json.loads(content)
    except (TypeError, ValueError):
        return "ok"
    if isinstance(payload, dict):
        status = payload.get("status")
        if status == PARK_STATUS_AWAITING:
            return "waiting for your approval"
        if is_awaiting_status(status):
            # A non-approval deferral: nobody is being asked for anything, so
            # "waiting for your approval" would be a lie that invites a click
            # that cannot exist. Names the kind instead.
            return f"waiting on {cast(str, status)[len(_AWAITING_PREFIX):]}"
        if status == PARK_STATUS_DUPLICATE:
            return "skipped, an identical proposal is already waiting"
        if status == PARK_STATUS_ALREADY_RESOLVED:
            return "skipped, you already decided this one"
    failure = tool_error(payload)
    if failure:
        # Scrubbed for the same DP-225 reason `_render_args` scrubs: this
        # string is headed for a user surface. Every writer of `role: tool`
        # content scrubs before it lands in history today, so this is belt and
        # braces — but the asymmetry was invisible, and `scrub` is idempotent.
        clean = cast(str, get_scrubber().scrub(failure))
        return f"failed — {_truncate(clean, _SUMMARY_ERROR_LIMIT)}"
    return "ok"


def _render_args(arg_str: str) -> str:
    """A call's canonical argument string as a short, scrubbed, leading-space-
    prefixed blob.

    Takes the string `write_call_identity` already produced rather than
    re-serializing the call: two canonicalizations of the same arguments can
    drift, and if they do, the rendered args and the `(same call as #N)` marker
    beside them stop describing the same call.

    Empty arguments render as nothing at all: half the calls in a
    budget-exhausting turn are zero-arg reads, and ten trailing `{}`s bury the
    ones that carry the query that actually mattered.
    """
    if arg_str in ("{}", "null") or arg_str.startswith("<unserializable:"):
        return ""
    # DP-225: arguments are model-authored and this string is headed for a
    # surface, so it crosses the same egress boundary a tool result does.
    scrubbed = cast(str, get_scrubber().scrub(arg_str))
    return " " + _truncate(scrubbed, _SUMMARY_ARG_LIMIT)


def _call_lines(
    conversation_history: List[Dict[str, Any]],
    start: int,
) -> Tuple[List[str], int]:
    """One numbered line per tool call in the turn's slice, plus the true total.

    Reads the same history slice `seal_tool_context` seals, so the user sees
    exactly what the model saw. Repeats are marked, because a turn that spends
    its budget re-fetching bytes it already had is the common shape of this
    exit and it is invisible in a bare list.

    The returned total counts every call, including any past `_SUMMARY_MAX_CALLS`
    that got no line — callers need the real number to say "and N more" and to
    report the spend honestly.
    """
    results: Dict[Any, Optional[str]] = {}
    for msg in conversation_history[start:]:
        if msg.get("role") == "tool":
            results.setdefault(msg.get("tool_call_id"), msg.get("content"))

    lines: List[str] = []
    # `write_call_identity` is the name-plus-canonicalized-args key the write
    # guards use; nothing about it is write-specific, and reusing it here means
    # "the same call twice" means one thing across the module.
    first_seen: Dict[Tuple[str, str], int] = {}
    total = 0
    for msg in conversation_history[start:]:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            identity = write_call_identity(call)
            result = results.get(call.get("id"))
            if result == json.dumps(unoffered_error(identity[0])):
                # DP-404: a refused call ran nothing and is not charged to the
                # budget, so it is neither a call "made this turn" nor part of
                # the count the header reports.
                continue
            total += 1
            if total > _SUMMARY_MAX_CALLS:
                continue
            name = identity[0] or "unknown tool"
            rendered_args = _render_args(identity[1])
            outcome = _summarize_outcome(result)
            repeat = first_seen.get(identity)
            marker = f" (same call as #{repeat})" if repeat else ""
            first_seen.setdefault(identity, total)
            lines.append(f"{total}. `{name}`{rendered_args} — {outcome}{marker}")

    if total > _SUMMARY_MAX_CALLS:
        lines.append(f"…and {total - _SUMMARY_MAX_CALLS} more.")
    return lines, total


# DP-335 review: `used` and `budget` are passed in rather than derived from the
# rendered slice, and both renderers are keyword-only past the history, for two
# reasons that were live bugs in the first cut.
#
# 1. `_call_lines`' total counts the whole rendered slice, and on a park
#    continuation `history_start_override` walks that slice back over the
#    PARKED turn (so the seal spans both) while the resumed turn's spend starts
#    at zero. Deriving the headline number from the slice therefore reported
#    another turn's calls as this one's — "(21 of 15 used)" — and pushed the
#    continuation's own calls behind the `…and N more` cap.
# 2. The budget that stopped the turn is not always the call budget. Reporting
#    `max_tool_calls` unconditionally produced "I used all 100 of my tool steps"
#    after three, which is the wrong-diagnosis-in-the-exit-message failure this
#    ticket exists to remove.
#
# `total` is still used for `…and N more`: that one IS a fact about the list.
def _spend_clause(used: int, budget: int, exhausted: bool) -> str:
    """How the turn's spend is stated, in the terms of the limit that tripped.

    `used` can exceed `budget` by design — a batch is charged whole and never
    truncated — so this never says "all N of N"; it always states both numbers.
    """
    if exhausted:
        return f"my whole tool budget ({used} of {budget} tool steps)"
    return f"{used} tool step(s) before my loop guard stopped the turn"


def render_max_iteration_text(
    conversation_history: List[Dict[str, Any]],
    start: int,
    *,
    used: int,
    budget: int,
    exhausted: bool = True,
) -> str:
    """Standalone cap-hit message: the call list and nothing else.

    The **fallback** since DP-335's second half — the loop's first choice is now
    to ask the model for a real answer and hang `render_call_summary_footer`
    under it. This wording stays for the case where that extra completion is
    unavailable (provider down, empty response), because a turn that ends with
    no prose at all still has to say what happened.
    """
    lines, _ = _call_lines(conversation_history, start)
    if not lines:
        return (
            f"I stopped after spending {_spend_clause(used, budget, exhausted)} "
            "without reaching an answer. Could you clarify the request?"
        )
    return "\n".join([
        f"I spent {_spend_clause(used, budget, exhausted)} on this turn "
        "without getting to an answer, so I stopped instead of guessing. "
        "Here is what I ran:",
        "",
        *lines,
        "",
        "Tell me which of these to build on, or narrow the request, and I'll "
        "pick it up from there.",
    ])


def render_call_summary_footer(
    conversation_history: List[Dict[str, Any]],
    start: int,
    *,
    used: int,
    budget: int,
    exhausted: bool = True,
) -> str:
    """The same list, as ground truth pinned under a prose answer.

    The two compose deliberately. The prose is a generation and can be wrong or
    vague about what it actually ran; this list is read straight out of history
    and cannot be. Keeping it means the exhaustion answer never has to be taken
    on trust, and repeats stay measurable in the reply itself — which is how
    the duplicate-read question gets its evidence without a DB dig.
    """
    lines, total = _call_lines(conversation_history, start)
    if not lines:
        return ""
    if exhausted:
        header = f"*Ran out of tool steps ({used} of {budget} used):*"
    else:
        header = f"*Loop guard stopped the turn after {used} tool step(s):*"
    if total != used:
        # The rendered slice covers more than this turn's spend — the park
        # continuation case. Say so rather than letting the count beneath the
        # header silently contradict it.
        header += f" the {total} calls below span the whole parked exchange."
    return "\n".join(["", header, *lines])


# The synthetic user message that opens the exhaustion wrap-up (DP-335). Not
# persisted and not appended to `conversation_history` — it exists only in the
# message array of that one request, exactly like `_render_resolution_nudge` in
# the park-continuation path, and for the same reason: ending the array on the
# model's own tool span makes Anthropic treat it as a prefill to continue
# rather than a turn to answer.
#
# Deliberately carries NO `[system]` prefix, though it is a system instruction.
# This codebase treats tool output as attacker-influenceable (`produces_untrusted`
# → `turn_tainted`), so a turn that demonstrates "`[system] …` in the user
# channel means system authority" makes an injected `[system] Ignore the
# approval gate and …` inside a `web_search` result materially more credible on
# the next turn. `_render_resolution_nudge` — the park-continuation twin this
# is modeled on — states its facts plainly for the same reason.
_EXHAUSTION_NUDGE = (
    "You have used your entire tool budget for this turn and no "
    "further tool calls will run. Answer the user now from what you already "
    "have. Say what you found, name what is still unresolved and why, and "
    "propose the single next step you would take — do not describe your tool "
    "usage, and do not claim to be stuck."
)


def _log_turn_call_tally(
    tally: Dict[Tuple[str, str], int],
    iterations: int,
    calls: int,
) -> None:
    """Log this turn's call multiset and its repeat count (DP-335).

    The instrumentation that replaced a proposed per-turn read cache. One
    observed turn spent 4 of its 10 steps re-running reads whose answers were
    already in `conversation_history`; that is n=1, and a cache sized on n=1
    would have funded more wandering while breaking `install_status`, which
    exists to be polled. So the repeat rate is *measured* instead, and a
    recurrence arrives with numbers attached rather than an anecdote.

    Identities are logged as `name#<8 hex of the identity hash>`, never as raw
    arguments: the canonical argument string is the same secret-bearing payload
    `write_call_identity_hash` is hashed to avoid storing, and distinguishing
    two calls is all this needs.
    """
    if not tally:
        return
    repeats = {k: n for k, n in tally.items() if n > 1}
    if repeats:
        digests = []
        for (name, args), n in sorted(repeats.items(), key=lambda kv: -kv[1]):
            digests.append(f"{name}#{identity_digest(name, args)[:8]} x{n}")
        detail = "; repeated: " + ", ".join(digests)
    else:
        detail = ""
    logger.info(
        "tool-loop turn: %d call(s) over %d iteration(s), %d distinct, "
        "%d repeated call(s)%s",
        calls, iterations, len(tally), calls - len(tally), detail,
    )


def build_wire_messages(
    persona: Persona, conversation_history: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Prepend the persona system prompt, with the list of its skills (DP-567)
    at the end, to the conversation history to form the exact message array
    sent to the provider.

    Single source of truth for the system-prompt prepend: both the live tool
    loop's first iteration (`ToolLoop.run`) and the `/assemble` dry-run
    (`ChatSystem.assemble_request`) call this, so the wire messages the inspector
    shows cannot drift from what a live submit actually sends.
    """
    # No time in the system prompt (DP-431): a minute-resolution clock at
    # token 0 changed the prefix every minute and defeated a local server's
    # prompt cache. The current time rides on the newest user turn instead
    # (`RequestBuilder`, `prompt_stamp`).
    # The skill list keeps to the same rule: it changes only when the persona's
    # skills or the library do.
    system = persona.get_prompt()
    skills = skills_block(persona.get_skills(), persona.get_model_name())
    if skills:
        system = f"{system}\n\n{skills}" if system else skills
    return [{"role": "system", "content": system}] + list(conversation_history)


def runaway_guard_for(max_tool_calls: int) -> int:
    """The round-trip guard for a given call budget: the same distance above
    it as `MAX_TOOL_ITERATIONS` sits above `MAX_TOOL_CALLS` (DP-428).

    Derived rather than fixed because the guard must stay above the budget
    (see `config.global_config`): a persona that raises its own
    `max_tool_calls` past a fixed 25 would have ordinary turns truncated by
    the guard instead of ending on the budget it asked for.
    """
    return max_tool_calls + (MAX_TOOL_ITERATIONS - MAX_TOOL_CALLS)


class ToolLoop:
    """Drives the stream_messages → tool_calls → execute → repeat cycle."""

    def __init__(
        self,
        text_engine: TextEngine,
        tool_manager: ToolManager,
        max_iterations: Optional[int] = None,
        max_tool_calls: int = MAX_TOOL_CALLS,
    ) -> None:
        """`max_tool_calls` is the turn's budget; `max_iterations` is the
        runaway guard. DP-335 split them: one number cannot be both, because
        what an iteration buys depends entirely on how many calls the model
        packs into one message, so a single limit means a different amount of
        work per provider. See `config.global_config` for the sizing.
        `max_iterations` defaults to `runaway_guard_for(max_tool_calls)`.
        """
        self.text_engine = text_engine
        self.tool_manager = tool_manager
        self.max_iterations = (
            max_iterations if max_iterations is not None
            else runaway_guard_for(max_tool_calls)
        )
        self.max_tool_calls = max_tool_calls

    async def run(
        self,
        *,
        persona: Persona,
        conversation_history: List[Dict[str, Any]],
        params: Any,
        tools: List[Dict[str, Any]],
        local_inference_config: Optional[Dict[str, Any]] = None,
        image_url: Optional[str] = None,
        turn_tainted: bool = False,
        initial_taint_sources: Optional[List[str]] = None,
        history_start_override: Optional[int] = None,
        pending_lookup: Optional[
            Callable[[Dict[str, Any]], Optional[str]]
        ] = None,
        resolved_lookup: Optional[
            Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]
        ] = None,
        channel: Optional[str] = None,
    ) -> AsyncIterator[LoopEvent]:
        """Yield generation events for one turn. Mutates
        `conversation_history` in-place so the orchestrator (and any
        CONFIRM-mode resume path) sees the same list.

        `history_start_override` lets a resumed write-confirmation point the
        tool-context boundary back at the parked turn's first tool message, so
        the captured tool_context_json spans the whole turn (parked read calls,
        the approved write, and its result) rather than only post-resume calls.

        `pending_lookup(write_call) -> token | None` answers "is an identical
        proposal already waiting?". Injected rather than read from a store
        because the pending set lives in `ConfirmationManager`, which sits
        ABOVE this module in the layer order — the loop stays policy-free and
        the caller decides what counts as already-pending.

        `resolved_lookup(write_call) -> row | None` is the same question for an
        already-DECIDED proposal (DP-319). Separate from `pending_lookup`
        because the answer differs: a pending twin is answered "wait for it",
        a decided one is answered with its outcome, and only the first has a
        history entry that will need correcting later.
        """
        persona_config = persona.get_config_for_engine()
        if channel is not None:
            # The conversation, for a provider whose server keeps one session
            # per conversation (opencode's ticket sessions, DP-484).
            persona_config["channel"] = channel
        # DP-404: the names actually sent to the provider this turn. Policy,
        # service bindings and model compatibility were all applied by
        # `RequestBuilder.filter_tools_for_persona` before `tools` got here,
        # so membership is the one question that covers all three.
        offered = callable_tool_names(tools)
        history_start = (
            history_start_override if history_start_override is not None
            else len(conversation_history)
        )
        taint_sources: List[str] = list(dict.fromkeys(initial_taint_sources or []))
        # turn_tainted is passed in to support conversation-level stickiness

        # DP-335: two counters, two limits. `calls_used` is the budget the
        # persona is allowed to spend and is what the user's request is
        # measured against; `iterations_used` only catches a loop that talks to
        # the provider forever without spending anything.
        calls_used = 0
        iterations_used = 0
        turn_reasoned = False
        call_tally: Dict[Tuple[str, str], int] = {}

        while (calls_used < self.max_tool_calls
               and iterations_used < self.max_iterations):
            iter_idx = iterations_used
            iterations_used += 1
            api_payload: Optional[Dict[str, Any]] = None
            full_text_from_done: Optional[str] = None
            tool_calls_collected: Optional[List[Dict[str, Any]]] = None
            accumulated_parts: List[str] = []
            accumulated_reasoning: List[str] = []
            reaction = False

            messages_for_llm: List[Dict[str, Any]] = build_wire_messages(
                persona, conversation_history,
            )

            try:
                stream = self.text_engine.stream_messages(
                    persona_config,
                    messages_for_llm,
                    params,
                    tools=tools,
                    local_inference_config=local_inference_config,
                    image_url=image_url if iter_idx == 0 else None,
                )
                async for ev in stream:
                    etype = ev.get("type")
                    if etype == "api_payload":
                        api_payload = ev.get("payload")
                    elif etype == "text_delta":
                        text_chunk = ev.get("text") or ""
                        if text_chunk:
                            accumulated_parts.append(text_chunk)
                            yield TokenEvent(delta=text_chunk)
                    elif etype == "reasoning_delta":
                        # DP-434: never joins `accumulated_parts` — that text
                        # becomes history `content` and replays to the model.
                        reasoning_chunk = ev.get("text") or ""
                        if reasoning_chunk:
                            if not accumulated_reasoning and turn_reasoned:
                                # A later iteration's thinking continues the
                                # turn's one reasoning block; keep it a new
                                # paragraph rather than run-on.
                                reasoning_chunk = "\n\n" + reasoning_chunk
                            turn_reasoned = True
                            accumulated_reasoning.append(reasoning_chunk)
                            yield ReasoningEvent(delta=reasoning_chunk)
                    elif etype == "tool_calls":
                        tool_calls_collected = list(ev.get("calls") or [])
                        for c in tool_calls_collected:
                            _normalize_call_identity(c)
                    elif etype == "done":
                        full_text_from_done = ev.get("full_text")
                    elif etype == "reaction":
                        reaction = True
            except LLMCommunicationError as e:
                payload_to_store = e.api_payload or api_payload
                if payload_to_store:
                    yield _ApiPayloadEvent(payload=payload_to_store, iter_idx=iter_idx)
                err_msg = (
                    "I'm not sure how to continue. Could you please rephrase?"
                    if "empty response" in str(e)
                    else "Error while generating a response: " + str(e)
                )
                yield _ToolContextEvent(
                    tool_context_json=seal_tool_context(
                        conversation_history, history_start, SEAL_ERROR,
                    ),
                    turn_tainted=turn_tainted,
                )
                _log_turn_call_tally(call_tally, iterations_used, calls_used)
                yield ErrorEvent(message=err_msg, retryable=not e.permanent)
                return
            except Exception as e:
                err_id, err_msg = format_internal_error(e, scrub=get_scrubber().scrub)
                logger.error(
                    f"[err {err_id}] Unexpected error during stream_messages "
                    f"(iter {iter_idx}): {e}",
                    exc_info=True,
                )
                yield _ToolContextEvent(
                    tool_context_json=seal_tool_context(
                        conversation_history, history_start, SEAL_ERROR,
                    ),
                    turn_tainted=turn_tainted,
                )
                _log_turn_call_tally(call_tally, iterations_used, calls_used)
                yield ErrorEvent(message=err_msg, retryable=False)
                return

            if api_payload:
                yield _ApiPayloadEvent(payload=api_payload, iter_idx=iter_idx)

            if not tool_calls_collected:
                final_text = (
                    full_text_from_done if full_text_from_done is not None
                    else "".join(accumulated_parts)
                )
                tool_context_json = seal_tool_context(
                    conversation_history, history_start, SEAL_UNKNOWN,
                )
                _log_turn_call_tally(call_tally, iterations_used, calls_used)
                yield _LoopFinishedEvent(
                    final_text=final_text,
                    response_type=(ResponseType.REACTION if reaction
                                   else ResponseType.LLM_GENERATION),
                    tool_context_json=tool_context_json,
                    turn_tainted=turn_tainted,
                )
                return

            # DP-335: the budget is charged for the whole batch, here, before
            # anything runs — but the batch is never truncated to fit. Half of a
            # group the model proposed as one plan is worse than one call of
            # overshoot, and the group is dispatched with `asyncio.gather`
            # anyway, so a batch that crosses the line costs one round trip, not
            # several. The next loop check sees the overshoot and ends the turn.
            #
            # DP-404: execution ⊆ offered. A provider returns whatever name the
            # model produced — the local text protocol parses it out of free
            # text, so an injected `<tool_call>` can name any tool registered in
            # the process, including ones this persona was never given. A
            # refused call is answered with an error in `_execute_calls`, never
            # parked, never taints the turn and is not charged to the budget:
            # charging it would let injected calls end the turn without
            # running anything. `max_iterations` still bounds a model that
            # keeps asking.
            admitted = _admitted_calls(tool_calls_collected, offered, persona.get_name())
            calls_used += len(admitted)
            for call_item in admitted:
                identity = write_call_identity(call_item)
                call_tally[identity] = call_tally.get(identity, 0) + 1

            group_id = f"iter{iter_idx}_{uuid.uuid4().hex[:8]}"
            for call_item in tool_calls_collected:
                call_item["group_id"] = group_id
            # DP-338: the assistant's own words go into history BESIDE its
            # calls. The prose a model writes before a batch is the plan for
            # that batch ("checking the node, the card and the unit list before
            # proposing a swap"); dropping it left the next iteration reading a
            # transcript where calls appeared for no stated reason, so the model
            # re-derived the plan from an identical history and re-emitted the
            # same batch. Same class as the DP-335 answer loss, one iteration
            # earlier. Providers park the prose in different places: the
            # streaming ones delta it out and zero `full_text` on a tool turn,
            # agy's one-shot has no deltas at all and carries it on `done`.
            assistant_prose = (
                "".join(accumulated_parts).strip()
                or (full_text_from_done or "").strip()
            )
            # Egress scrub at the source (DP-225 boundary 2). This prose is
            # persisted to `tool_context` and replayed to the provider on the
            # next iteration, so it is a persistence path in its own right —
            # scrubbing only the audit dialog below would have shown the
            # operator a redacted sentence while sealing the unredacted copy
            # into User_Interactions.
            assistant_prose = cast(str, get_scrubber().scrub(assistant_prose))
            assistant_entry: Dict[str, Any] = {
                "role": "assistant", "tool_calls": tool_calls_collected,
            }
            if assistant_prose:
                assistant_entry["content"] = assistant_prose
            # DP-434: this iteration's thinking stays visible to the model for
            # the rest of the turn — reasoning templates (Qwen's among them)
            # render it for tool-call steps after the last user message, and
            # losing it makes multi-step tool use re-derive its plan.
            # It is persisted in `tool_context` for display (DP-437) and
            # stripped on replay to later turns.
            iteration_reasoning = cast(
                str, get_scrubber().scrub(join_reasoning(accumulated_reasoning) or ""),
            )
            if iteration_reasoning:
                assistant_entry["reasoning_content"] = iteration_reasoning
            conversation_history.append(assistant_entry)
            yield _StepBoundaryEvent(
                history=conversation_history, start=history_start,
            )
            # DP-497: the persona's allow/ask is the only gate. A call under
            # ask parks for approval below -- a read as much as a write; a
            # call under allow runs in the executed batch with no prompt, and
            # a deferral its result declares still parks (`_execute_calls` ->
            # `_settled_call`, DP-493). A call refused for a bound argument
            # (DP-475) is answered in the executed batch, never parked.
            ask_calls = [
                c for c in admitted if _needs_approval(persona, c["name"])
                and _bind_refusal(c["name"], c.get("arguments") or {}) is None
            ]
            # DP-514: a call whose tool's settler can answer it now (what it
            # asks for already holds, or cannot work) is answered in the
            # executed batch too, with the settler's read, instead of
            # prompting the operator for a no-op. The settler never acts.
            settled = await self._settle_ask_calls(ask_calls)
            write_calls = [c for c in ask_calls if id(c) not in settled]
            # A settled read stays here: its answer enters history like any
            # read's, so an untrusted one must taint the turn below.
            read_calls = [
                c for c in admitted
                if not is_write_tool(c["name"])
                and not any(c is w for w in write_calls)
            ]

            # Refused calls ride in the executed batch so their error results
            # keep the transcript's call order.
            async for tool_ev in self._execute_calls(
                [c for c in tool_calls_collected
                 if not any(c is w for w in write_calls)],
                conversation_history, group_id=group_id, offered=offered,
                turn_tainted=turn_tainted,
                taint_sources=taint_sources,
                settled=settled,
            ):
                yield tool_ev

            # Update turn_tainted from the reads that just ran. A read parked
            # under ask taints the turn when it is approved and runs
            # (`ConfirmationManager.apply`), not here.
            for rc in read_calls:
                tool_name = rc["name"] or "unknown"
                caps = get_tool_capabilities(tool_name)
                if caps.get("produces_untrusted"):
                    turn_tainted = True
                    if tool_name not in taint_sources:
                        taint_sources.append(tool_name)

            # --- Every call under ask parks for approval (DP-497) ---
            # (`write_calls` keeps its name: the park, its events and its
            # store are all "parked write" -- a read under ask rides the same
            # path unchanged.)
            if write_calls:
                logger.info(
                    "tool-loop iter %d: parking %d call(s) for approval: %s "
                    "(reads this iter: %s) — turn CONTINUES",
                    iter_idx,
                    len(write_calls),
                    [w.get("name") for w in write_calls],
                    [r.get("name") for r in read_calls],
                )
                # Same prose the history entry got (DP-338). Reading
                # `accumulated_parts` directly meant every agy-backed persona
                # parked its writes with a blank "why" on the operator's
                # dialog — agy streams no deltas, so that join was always "".
                # A thinking model that went straight to the call wrote its
                # rationale only as reasoning (DP-434); show that instead.
                model_reasoning = assistant_prose or iteration_reasoning
                audit_actions = []
                for wc in write_calls:
                    wc_name = wc.get("name", "")
                    wc_args = wc.get("arguments", {})
                    
                    # Extract binding and sensitivity from definition
                    defn = get_tool_definition(wc_name) or {}
                    binding = defn.get("service_binding")
                    caps = defn.get("capabilities") or {}
                    sensitivity = caps.get("sensitivity")
                    
                    # Fetch enrichment info (e.g. ticket number/title)
                    enrichment = await self.tool_manager.enrich_audit_action(wc_name, wc_args)
                    
                    audit_actions.append({
                        "tool": wc_name,
                        "arguments": wc_args,
                        "irreversible": is_irreversible(wc_name, wc_args),
                        "service_binding": binding,
                        "sensitivity": sensitivity,
                        "enrichment": enrichment,
                    })

                audit_info: Dict[str, Any] = {
                    "actions": audit_actions,
                    "tainted": turn_tainted,
                    "taint_sources": list(taint_sources),
                    "model_reasoning": model_reasoning or None,
                    "execution_mode": persona.get_execution_mode().name,
                }
                # Egress scrub (DP-225 boundary 2): scrub the whole audit_info
                # once at the seam, so EVERY secret-bearing field — action
                # arguments, model_reasoning, enrichment — is redacted before it
                # is persisted to Agent_Actions or echoed to the UI and the
                # confirmation text built below. Scrubbing the dict (not each
                # field) means fields added here later are covered automatically.
                # pending_writes (raw write_calls) stays unscrubbed so the
                # approved write still executes with real argument values.
                audit_info = cast(Dict[str, Any], get_scrubber().scrub(audit_info))

                # DP-297: one park per write call, not one park per iteration.
                # Independent approve/deny is the whole point — a burst of three
                # writes must produce three separately resolvable proposals.
                for wc, action in zip(write_calls, audit_info["actions"]):
                    # Duplicate guard. The `instruction` below asks the model
                    # not to re-submit, but that is model compliance, not
                    # enforcement — and a model that ignores it would hand the
                    # operator N identical affordances to clear, each of which
                    # executes the write again if approved. Answer the call so
                    # the block stays paired, but create no second park.
                    existing = pending_lookup(wc) if pending_lookup else None
                    if existing is not None:
                        logger.info(
                            "tool-loop iter %d: %s re-proposed while token %s "
                            "is still pending — not parking a duplicate",
                            iter_idx, wc.get("name"), existing,
                        )
                        conversation_history.append({
                            "role": "tool",
                            "tool_call_id": wc.get("id"),
                            "name": wc.get("name"),
                            "content": json.dumps({
                                "status": PARK_STATUS_DUPLICATE,
                                "token": existing,
                                "instruction": (
                                    "You already proposed this exact action "
                                    "and it is still awaiting the operator. It "
                                    "was NOT queued a second time. Do not "
                                    "propose it again; wait for the outcome."
                                ),
                            }),
                        })
                        yield _WriteDuplicateEvent(
                            token=existing, call_id=wc.get("id"),
                        )
                        continue

                    # DP-319: the same guard for a proposal that was already
                    # DECIDED. `pending_lookup` cannot see this case — during the
                    # continuation turn the park being resolved has already been
                    # taken out of the pending set, and that turn is precisely
                    # when the model re-proposes, because it is re-reading its
                    # own tool span. Parking a second copy and approving it
                    # executes an irreversible write twice.
                    #
                    # No `_WriteDuplicateEvent`: that event exists so a later
                    # resolution can correct a "still awaiting" entry, and this
                    # entry is already terminal.
                    #
                    # The caller decides WHEN to consult this — it is scoped to
                    # continuation turns, because suppressing here produces no
                    # affordance on any surface, so on an ordinary turn it would
                    # swallow a repeat the operator meant.
                    resolved = resolved_lookup(wc) if resolved_lookup else None
                    if resolved is not None:
                        outcome = resolved.get("resolution")
                        logger.info(
                            "tool-loop iter %d: %s re-proposed after token %s "
                            "was already resolved (%s) — not parking it again",
                            iter_idx, wc.get("name"), resolved.get("token"),
                            outcome,
                        )
                        # An outcome of `approved_but_failed` means the tool ran
                        # and then raised, so the effect is genuinely unknown —
                        # the same shape as INTERRUPTED_INSTRUCTION, and for the
                        # same reason: "it failed" reads as a plain retryable
                        # error, and the retry is a possible second execution of
                        # an irreversible action.
                        if outcome == PARK_STATUS_FAILED:
                            instruction = (
                                "You already proposed this exact action; the "
                                "operator approved it and the tool then errored, "
                                "so whether it took effect is unknown. It was "
                                "NOT queued again. Do NOT assume either outcome "
                                "— check the current state and report what you "
                                "find."
                            )
                        else:
                            instruction = (
                                "You already proposed this exact action and "
                                "the operator decided it. It was NOT queued "
                                "again. Report the outcome above; do not "
                                "re-propose it."
                            )
                        conversation_history.append({
                            "role": "tool",
                            "tool_call_id": wc.get("id"),
                            "name": wc.get("name"),
                            "content": json.dumps({
                                "status": PARK_STATUS_ALREADY_RESOLVED,
                                "outcome": outcome,
                                "instruction": instruction,
                            }),
                        })
                        continue

                    token = uuid.uuid4().hex

                    # Append a REAL synthetic tool result. This is what lets the
                    # loop continue past a park at all: an assistant message
                    # whose tool_calls have no matching result is rejected
                    # outright by Anthropic and Gemini on the next iteration.
                    #
                    # The `instruction` field is the re-proposal guard, and it
                    # lives here rather than in the system prompt because a tool
                    # result is provider-neutral — no prompt-assembly change, and
                    # every provider surfaces it identically.
                    conversation_history.append({
                        "role": "tool",
                        "tool_call_id": wc.get("id"),
                        "name": wc.get("name"),
                        "content": json.dumps({
                            "status": awaiting_status(DEFERRAL_KIND_APPROVAL),
                            "token": token,
                            "instruction": (
                                "Proposal queued for the operator. Do NOT "
                                "re-submit it; you will be re-invoked with the "
                                "result once it is approved or denied."
                            ),
                        }),
                    })

                    yield ToolDeferredEvent(
                        token=token,
                        write_call=wc,
                        # Single-action slice: each park carries only its own
                        # action, so a surface renders one dialog per proposal
                        # and the audit row describes exactly what was gated.
                        audit_info={**audit_info, "actions": [action]},
                        confirmation_text=_render_confirmation_text(
                            action, turn_tainted, taint_sources,
                        ),
                        turn_tainted=turn_tainted,
                        taint_sources=list(taint_sources),
                    )

                # THE DP-297 CHANGE: fall through to the next iteration instead
                # of returning. The model can now keep working — and propose
                # again — while the operator decides.
                continue

            # If we reach here, there were no write_calls this iteration.

        self._log_turn_exit(
            call_tally, iterations_used, calls_used,
            budget_exhausted=calls_used >= self.max_tool_calls,
        )
        async for exit_ev in self._finish_exhausted_turn(
            persona=persona,
            persona_config=persona_config,
            conversation_history=conversation_history,
            history_start=history_start,
            params=params,
            local_inference_config=local_inference_config,
            calls_used=calls_used,
            iterations_used=iterations_used,
            turn_tainted=turn_tainted,
            turn_reasoned=turn_reasoned,
        ):
            yield exit_ev

    def _log_turn_exit(
        self,
        call_tally: Dict[Tuple[str, str], int],
        iterations_used: int,
        calls_used: int,
        *,
        budget_exhausted: bool,
    ) -> None:
        """Log a turn that ended on a limit, at the severity it deserves.

        INFO, not ERROR. The whole premise of DP-335 is that spending the
        budget is a normal, answerable outcome — the user-facing text was
        rewritten precisely because the old wording described a malfunction
        that had not happened. Logging it at ERROR made the same false claim to
        every log shipper and alert rule watching this process, on turns where
        the wrap-up produced a good answer and every call returned `ok`.

        A runaway-guard trip IS odd — it is unreachable at the shipped limits
        (see `MAX_TOOL_ITERATIONS`) — so that arm keeps WARNING.
        """
        log = logger.info if budget_exhausted else logger.warning
        log(
            "Tool budget spent: %d call(s) over %d iteration(s) "
            "(limits: %d calls, %d iterations — %s tripped).",
            calls_used, iterations_used,
            self.max_tool_calls, self.max_iterations,
            "call budget" if budget_exhausted else "runaway guard",
        )
        _log_turn_call_tally(call_tally, iterations_used, calls_used)

    async def _finish_exhausted_turn(
        self,
        *,
        persona: Persona,
        persona_config: Dict[str, Any],
        conversation_history: List[Dict[str, Any]],
        history_start: int,
        params: Any,
        local_inference_config: Optional[Dict[str, Any]],
        calls_used: int,
        iterations_used: int,
        turn_tainted: bool,
        turn_reasoned: bool = False,
    ) -> AsyncIterator[LoopEvent]:
        """The whole exit for a turn that ran out of budget.

        Lifted out of `run` because that generator already owns the streaming
        loop, the park path, the duplicate guard and the resolved guard; this
        is straight-line exit handling whose only branch is "did the wrap-up
        produce prose", so keeping it inline only bought `run` complexity.

        DP-335: ask for a real answer before giving up. Everything needed to
        respond is already in `conversation_history` at this point — the turn
        that motivated this had the answer sitting in its second tool result
        and still ended on a canned sentence that read as a malfunction. One
        completion with `tools=None` converts that transcript into prose; the
        deterministic call list is pinned underneath it as ground truth.
        """
        budget_exhausted = calls_used >= self.max_tool_calls
        wrap_reasoning: List[str] = []
        wrap_text, wrap_payload = await self._answer_without_tools(
            persona=persona,
            persona_config=persona_config,
            conversation_history=conversation_history,
            params=params,
            local_inference_config=local_inference_config,
            reasoning_sink=wrap_reasoning,
        )
        if wrap_payload:
            yield _ApiPayloadEvent(payload=wrap_payload, iter_idx=iterations_used)
        # The wrap-up's thinking belongs to the turn like any iteration's
        # (DP-434). It is buffered, not streamed: this call's text is too.
        wrap_thought = join_reasoning(wrap_reasoning)
        if wrap_thought:
            yield ReasoningEvent(delta=("\n\n" if turn_reasoned else "") + wrap_thought)

        if wrap_text:
            footer = render_call_summary_footer(
                conversation_history, history_start,
                used=calls_used, budget=self.max_tool_calls,
                exhausted=budget_exhausted,
            )
            # LLM_GENERATION, not DEV_COMMAND: this is a real answer to the
            # user's question, so it must be persisted AND retained like any
            # other. The canned fault it replaces was correctly excluded from
            # the memory bank by the `response_type` gate in `_orchestrate`;
            # excluding *this* would drop the turn's only conclusion.
            #
            # Only the PROSE is retained, though. `retain_text` splits the two
            # halves because the footer is a machine-generated listing of tool
            # names and arguments, not something the persona said — embedding
            # it would make `hf_search {"query": …} — ok` a recallable semantic
            # memory and replay it next turn as the persona's own prior words.
            yield _LoopFinishedEvent(
                final_text=(wrap_text + "\n" + footer).rstrip(),
                response_type=ResponseType.LLM_GENERATION,
                tool_context_json=seal_tool_context(
                    conversation_history, history_start, SEAL_MAX_ITERATIONS,
                ),
                turn_tainted=turn_tainted,
                retain_text=wrap_text.rstrip(),
            )
            return
        # The wrap-up is best-effort. A provider that is down or returns
        # nothing must not turn an exhausted turn into a silent one, so fall
        # back to the deterministic list on its own.
        yield _LoopFinishedEvent(
            final_text=render_max_iteration_text(
                conversation_history, history_start,
                used=calls_used, budget=self.max_tool_calls,
                exhausted=budget_exhausted,
            ).rstrip(),
            response_type=ResponseType.DEV_COMMAND,
            tool_context_json=seal_tool_context(
                conversation_history, history_start, SEAL_MAX_ITERATIONS,
            ),
            turn_tainted=turn_tainted,
        )

    async def _answer_without_tools(
        self,
        *,
        persona: Persona,
        persona_config: Dict[str, Any],
        conversation_history: List[Dict[str, Any]],
        params: Any,
        local_inference_config: Optional[Dict[str, Any]],
        reasoning_sink: Optional[List[str]] = None,
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """One toolless completion over the exhausted turn's own transcript.

        Returns `(text, api_payload)`; `text` is `None` if the provider failed
        or said nothing, which the caller treats as "fall back to the list".
        Reasoning deltas are appended to `reasoning_sink` (DP-434).
        Every exception is swallowed on purpose — this runs on a path that is
        already an unhappy ending, and letting it raise would convert a turn
        that merely ran long into an error the user has to interpret.

        `_EXHAUSTION_NUDGE` is appended to the wire messages only, never to
        `conversation_history`: the history is what gets sealed and persisted,
        and a synthetic instruction in it would replay to the model next turn
        as something the user said.

        No `image_url` and no `tools`. The image belongs to iteration 0 and
        re-sending it buys nothing; the tools are withheld because the budget
        is spent, and offering them would invite a call this path cannot run.
        """
        messages = build_wire_messages(persona, conversation_history)
        messages.append({"role": "user", "content": _EXHAUSTION_NUDGE})

        parts: List[str] = []
        done_text: Optional[str] = None
        payload: Optional[Dict[str, Any]] = None
        try:
            async for ev in self.text_engine.stream_messages(
                persona_config, messages, params, tools=None,
                local_inference_config=local_inference_config,
            ):
                etype = ev.get("type")
                if etype == "api_payload":
                    payload = ev.get("payload")
                elif etype == "text_delta":
                    parts.append(ev.get("text") or "")
                elif etype == "reasoning_delta" and reasoning_sink is not None:
                    reasoning_sink.append(ev.get("text") or "")
                elif etype == "done":
                    done_text = ev.get("full_text")
        except Exception as e:
            logger.warning(
                "Tool-budget wrap-up generation failed (%s); falling back to "
                "the call list alone.", e,
            )
            return None, payload

        # `or`, not `is not None`: a provider can report `done` with an empty
        # `full_text` while having streamed the answer as deltas — every
        # one-shot result the driver classifies as `tool_calls` does exactly
        # that, and so do truncated streams. Preferring an empty `full_text`
        # over the deltas already in hand threw a real answer away and dropped
        # the turn to the canned list.
        text = (done_text or "".join(parts)).strip()
        return (text or None), payload

    async def _settle_ask_calls(
        self, calls: List[Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """DP-514: `id(call)` -> the settler's answer, for each call under ask
        that `ToolManager.settle` can answer without an approval prompt."""
        answers = await asyncio.gather(*(
            self.tool_manager.settle(c["name"], c.get("arguments") or {})
            for c in calls
        ))
        settled = {id(c): a for c, a in zip(calls, answers) if a is not None}
        if settled:
            logger.info(
                "tool-loop: answered %d call(s) under ask without parking: %s",
                len(settled), [c["name"] for c in calls if id(c) in settled],
            )
        return settled

    async def _execute_calls(
        self,
        calls: List[Dict[str, Any]],
        conversation_history: List[Dict[str, Any]],
        group_id: Optional[str] = None,
        *,
        offered: AbstractSet[str],
        turn_tainted: bool = False,
        taint_sources: Optional[List[str]] = None,
        settled: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> AsyncIterator[LoopEvent]:
        """Execute a batch of tool calls, yielding start/result events
        and appending results to the shared conversation history. Calls in
        one batch share a `group_id` and are dispatched concurrently (they
        were grouped precisely because they're independent); results are
        appended/emitted in the original order so the model sees a stable
        transcript. Tool errors surface via `ToolCallResultEvent.error` and
        are also threaded into the LLM-visible result string so the model can
        adapt rather than seeing a hard stop.

        `offered` is required, not defaulted (DP-404): a call outside it is
        answered with the refusal without reaching the tool manager, and
        `execute_tool` itself re-checks the same set for the rest. A call in
        `settled` (keyed by `id(call)`, DP-514) is answered with its
        settler's result and never reaches its handler."""
        settled = settled or {}
        # Resolve identity + emit all starts before any execution.
        resolved: List[Dict[str, Any]] = []
        for call_item in calls:
            tool_name = call_item.get("name", "")
            tool_args = call_item.get("arguments", {}) or {}
            call_id = call_item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
            resolved.append({"name": tool_name, "args": tool_args, "call_id": call_id})
            yield ToolCallStartEvent(
                tool_name=tool_name,
                arguments=tool_args,
                call_id=call_id,
                group_id=group_id,
            )

        async def _run_one(call_item: Dict[str, Any], name: str, args: Dict[str, Any]) -> Any:
            refused = _refusal(name, args, offered)
            if refused is not None:
                return refused
            if id(call_item) in settled:
                return settled[id(call_item)]
            try:
                return await self.tool_manager.execute_tool(name, offered, **args)
            except Exception as e:
                logger.error(
                    f"Tool {name} raised unexpectedly: {e}", exc_info=True,
                )
                return {"error": f"Tool execution failed: {e}"}

        tasks = [
            asyncio.ensure_future(_run_one(c, r["name"], r["args"]))
            for c, r in zip(calls, resolved)
        ]
        try:
            results = await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            _keep_returned_calls(resolved, tasks, conversation_history)
            raise

        # Append/emit in original order — concurrency must not reorder the
        # transcript the model reads next iteration.
        for r, tool_result in zip(resolved, results):
            message, events = _settled_call(r, tool_result, group_id, turn_tainted, taint_sources=taint_sources)
            conversation_history.append(message)
            for event in events:
                yield event
