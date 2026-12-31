# src/persona_fields.py
"""Declarative persona-field registry (DP-200 slice D).

One table describing every operator-tunable persona field, consumed by every
surface that previously hand-maintained its own copy:

  - BotLogic `what <field>` / `set <field>` dev-command dispatch
    (formerly ~50 near-identical `_what_X` / `_set_X` methods),
  - the kobold engine adapter's PATCH /persona/{name} route
    (known-key set + per-field apply/reject semantics),
  - the `help` command's field listings.

Adding a persona field = one `PersonaField` entry here (plus its accessor on
`Persona`, which keeps owning validation/coercion — this module never
reimplements that; `set_cli`/`patch_apply` always delegate to Persona setters).

Fields that need ChatSystem state or an LLM call (`set model`/`set tools`
fuzzy matching, `what models/personas/tools/security`) stay as bespoke
BotLogic methods and are merged into the same dispatch tables there.

All user-visible strings are preserved verbatim from the pre-registry
methods — tests and operators depend on them.
"""

import json
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Type

from config.global_config import (
    DEFAULT_PERSONA, MAX_TOOL_CALLS, MAX_TOOL_CALLS_MIN,
    LTM_TOKENS_PER_ITEM, MEMORY_MAX_SUMMARIES_IN_CONTEXT,
)
from src.origin import split_allowlist_entries
from src.persona import (
    LTM_BUDGETS, LTM_MAX_ITEMS_MIN, LTM_MAX_TOKENS_MIN,
    ExecutionMode, MemoryMode, Persona,
)
from src.skills.delivery import skill_delivery
from src.skills.library import get_library
from src.tool_policy import KNOWN_OVERRIDES

# `what <field>` renderer: persona -> response text.
WhatFn = Callable[[Persona], str]
# `set <field> ...` handler: (full args incl. field name, persona) ->
# (response | None to fall through, mutated).
SetFn = Callable[[List[str], Persona], Tuple[Optional[str], bool]]
# PATCH apply: (persona, raw JSON value) -> True if the value was rejected.
PatchFn = Callable[[Persona, Any], bool]


@dataclass(frozen=True)
class PersonaField:
    name: str                          # dev-command key ('temp', 'top_p', …)
    describe: Optional[WhatFn] = None  # None = not queryable via `what`
    set_cli: Optional[SetFn] = None    # None = not settable via `set`
    patch_key: Optional[str] = None    # JSON key on the PATCH route, if patchable
    patch_apply: Optional[PatchFn] = None
    # DP-513: the accepted values in words, for fields whose rule is not
    # obvious from the input type. Served on GET (the portal shows it next to
    # the input) and echoed per field when a PATCH rejects a value.
    constraint: Optional[str] = None


# ---------------------------------------------------------------------------
# Factories for the recurring shapes
# ---------------------------------------------------------------------------

def _optional_number_setter(
        *,
        caster: Callable[[str], Any],
        apply: Callable[[Persona, Any], Any],
        ok_msg: str,
        fallback_msg: str,
        lo: Optional[float] = None,
        hi: Optional[float] = None,
        range_msg: Optional[str] = None,
) -> SetFn:
    """Numeric param that clears to provider default on non-numeric input.

    Mirrors the legacy `_set_temp`-family semantics exactly: missing arg falls
    through (None, False); a parse failure *sets None* (a mutation) and says
    the default will be used; an out-of-range value is an error with no
    mutation.
    """
    def set_cli(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
        try:
            raw = args[1]
        except IndexError:
            return None, False
        try:
            value = caster(raw)
        except ValueError:
            apply(persona, None)
            return fallback_msg.format(raw=raw, name=persona.get_name()), True
        if range_msg is not None and (
                (lo is not None and value < lo) or (hi is not None and value > hi)):
            return range_msg, False
        apply(persona, value)
        return ok_msg.format(value=value, name=persona.get_name()), True
    return set_cli


_TRUTHY = ('true', 'on', 'yes', '1')
_FALSY = ('false', 'off', 'no', '0')


def _bool_setter(
        *,
        apply: Callable[[Persona, bool], Any],
        missing_msg: str,
        state_msg: Callable[[bool, str], str],
) -> SetFn:
    """on/off toggle with the legacy truthy/falsy token sets."""
    def set_cli(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
        try:
            value_str = args[1].lower()
        except IndexError:
            return missing_msg, False
        if value_str in _TRUTHY:
            new_value = True
        elif value_str in _FALSY:
            new_value = False
        else:
            return f"Error: Invalid value '{value_str}'. Please use 'on' or 'off'.", False
        apply(persona, new_value)
        return state_msg(new_value, persona.get_name()), True
    return set_cli


def _enum_setter(
        *,
        enum_cls: Type[Any],
        apply: Callable[[Persona, str], Any],
        label_title: str,    # "Execution mode"
        label_lower: str,    # "execution mode"
        label_article: str,  # "an execution mode"
) -> SetFn:
    def set_cli(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
        valid_modes = ", ".join([e.name.lower() for e in enum_cls])
        try:
            mode_str = args[1].upper()
        except IndexError:
            return f"Error: Please specify {label_article}. Valid modes are: {valid_modes}.", False
        try:
            enum_cls[mode_str]
            apply(persona, mode_str)
            return f"{label_title} for {persona.get_name()} set to '{mode_str}'.", True
        except KeyError:
            return f"Error: Invalid {label_lower} '{args[1]}'. Valid modes are: {valid_modes}.", False
    return set_cli


def _optional_number_patch(apply: Callable[[Persona, Any], Any]) -> PatchFn:
    """PATCH semantics for the clear-to-default numeric setters: the Persona
    setter returns the resolved value, so None back for non-None input means
    the value was rejected (coerced away)."""
    def patch_apply(persona: Persona, value: Any) -> bool:
        return apply(persona, value) is None and value is not None
    return patch_apply


def _validated_patch(
        coerce: Callable[[Any], Any], apply: Callable[[Persona, Any], Any]) -> PatchFn:
    """PATCH semantics for a clear-to-default setter that must not lose a
    saved value to a typo: null / "" clear, an invalid value is rejected and
    changes nothing (the setter itself would clear on invalid input)."""
    def patch_apply(persona: Persona, value: Any) -> bool:
        if isinstance(value, str) and value.strip() == '':
            value = None
        if value is not None and coerce(value) is None:
            return True
        apply(persona, value)
        return False
    return patch_apply


def _plain_patch(apply: Callable[[Persona, Any], Any]) -> PatchFn:
    def patch_apply(persona: Persona, value: Any) -> bool:
        apply(persona, value)
        return False
    return patch_apply


# ---------------------------------------------------------------------------
# Bespoke (but persona-only) handlers that don't fit a factory
# ---------------------------------------------------------------------------

_CLEAR_TOKENS = ('none', 'null', 'clear', 'default')


def _ltm_setter(
        *,
        apply: Callable[[Persona, Any], bool],
        label: str,
        valid: str,
        describe: WhatFn,
) -> SetFn:
    """DP-491 `set ltm_*`: `none`/`clear`/`default` clear to the default; an
    invalid value is an error and changes nothing (a typo never wipes a
    saved override). On success, echo the resulting `what` line."""
    def set_cli(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
        try:
            raw = args[1].strip()
        except IndexError:
            return f"Error: Please specify {label}. Valid: {valid}.", False
        value = None if raw.lower() in _CLEAR_TOKENS else raw
        if not apply(persona, value):
            return f"Error: Invalid {label} '{raw}'. Valid: {valid}.", False
        return describe(persona), True
    return set_cli


def _ltm_patch(apply: Callable[[Persona, Any], bool]) -> PatchFn:
    """null / "" clear; an invalid value is rejected and changes nothing."""
    def patch_apply(persona: Persona, value: Any) -> bool:
        if isinstance(value, str) and value.strip() == '':
            value = None
        return not apply(persona, value)
    return patch_apply


def _what_ltm_max_items(p: Persona) -> str:
    own = p.get_ltm_max_items() is not None
    return (
        f"LTM items injected per message for '{p.get_name()}': {p.get_effective_ltm_max_items()}"
        + (" (persona override)." if own else
           f" (global default, MEMORY_MAX_SUMMARIES_IN_CONTEXT={MEMORY_MAX_SUMMARIES_IN_CONTEXT}).")
    )


def _what_ltm_max_tokens(p: Persona) -> str:
    v = p.get_ltm_max_tokens()
    return (
        f"LTM recall token cap for '{p.get_name()}': "
        + (f"{v} (persona override)" if v is not None
           else f"default ({p.get_effective_ltm_max_items()} items x {LTM_TOKENS_PER_ITEM})")
        + ". Hindsight only; the SQLite backend ignores it."
    )


def _what_ltm_budget(p: Persona) -> str:
    return (
        f"LTM recall budget for '{p.get_name()}': "
        + (p.get_ltm_budget() or "not set (server default)")
        + ". Hindsight only; the SQLite backend ignores it."
    )


def _what_prompt(p: Persona) -> str:
    return f"Prompt for '{p.get_name()}': {p.get_prompt()}"


def _set_prompt(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    prompt = ' '.join(args[1:])
    if not prompt:
        return None, False
    persona.set_prompt(prompt)
    return 'Prompt saved.', True


def _set_default_prompt(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    persona.set_prompt(DEFAULT_PERSONA)
    return f"Prompt for {persona.get_name()} reset to default.", True


def _set_history(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    if len(args) < 2:
        return "Usage: set history <number|dynamic> [start_value]", False

    mode = args[1].lower()
    if mode == 'dynamic':
        start_value: int
        if len(args) > 2:
            try:
                start_value = int(args[2])
            except ValueError:
                return f"Error: Invalid start value '{args[2]}'. Must be an integer.", False
        else:
            start_value = persona.get_current_effective_history_messages()

        persona.start_new_conversation(start_value)
        return f"Dynamic history mode enabled for {persona.get_name()}, starting at size {start_value}.", True
    else:
        try:
            history_messages = int(mode)
            persona.set_history_messages(history_messages)
            return f"Set static history limit for {persona.get_name()} to '{history_messages}' messages.", True
        except ValueError:
            return f"Error: Invalid history command '{mode}'. Use a number or 'dynamic'.", False


def _set_tokens(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    try:
        limit_str = args[1]
        token_limit = int(limit_str)
        persona.set_response_token_limit(token_limit)
        return f"Set token limit to '{token_limit}' for {persona.get_name()}.", True
    except IndexError:
        return None, False
    except ValueError:
        limit_str = args[1]
        persona.set_response_token_limit(None)
        return f"Non-numeric token limit '{limit_str}' provided. The default token limit will be used for {persona.get_name()}.", True


def _set_service_bindings(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    if len(args) < 2:
        return "Error: Please specify service bindings (comma-separated, or 'none' to clear).", False
    value_str = args[1].lower().strip()
    if value_str in ['none', 'clear', '[]']:
        persona.set_service_bindings([])
        return f"Service bindings for {persona.get_name()} cleared.", True
    bindings = [b.strip() for b in value_str.split(',') if b.strip()]
    persona.set_service_bindings(bindings)
    return f"Service bindings for {persona.get_name()} set to: {', '.join(bindings)}.", True


def _what_skills(p: Persona) -> str:
    """The skill library, and which of it this persona has on (DP-567)."""
    library = get_library().skills()
    enabled = p.get_skills()
    lines = [f"Skills for {p.get_name()}:"]
    lines += [f"- {skill_id} [{'ON' if skill_id in enabled else 'off'}]: {skill.description}"
              for skill_id, skill in library.items()]
    lines += [f"- {skill_id} [UNAVAILABLE]: not in the library"
              for skill_id in enabled if skill_id not in library]
    if not library:
        lines.append("The skill library is empty. Use Add skill in the portal Inspector's Skills tab.")
    if skill_delivery(p.get_model_name()) == "none":
        lines.append(f"Note: the persona's model ({p.get_model_name()}) cannot use skills: opencode "
                     "runs on a machine that does not have the library.")
    return "\n".join(lines)


def _unknown_skills(persona: Persona, skill_ids: List[str]) -> List[str]:
    """Ids that are not in the library. One the persona already has passes: its
    source may be gone for now, and saving another change must not drop it."""
    known = {*get_library().skills(), *persona.get_skills()}
    return [i for i in skill_ids if i not in known]


def _set_skills(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    if len(args) < 2:
        return "Usage: set skills <id> [<id> ...] | none. `what skills` lists the ids.", False
    raw = ' '.join(args[1:]).strip()
    ids, error = _parse_string_list_arg('skills', raw if raw.startswith('[') else raw.replace(',', ' '))
    if ids is None:
        return error, False
    unknown = _unknown_skills(persona, ids)
    if unknown:
        return (f"Error: not in the skill library: {', '.join(unknown)}. "
                "`what skills` lists the ids. Nothing was changed."), False
    persona.set_skills(ids)
    return f"Skills for {persona.get_name()}: {', '.join(persona.get_skills()) or 'none'}.", True


def _patch_skills(persona: Persona, value: Any) -> bool:
    if not isinstance(value, list) or not all(isinstance(i, str) for i in value) \
            or _unknown_skills(persona, value):
        return True
    persona.set_skills(value)
    return False


def _set_chat_template(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    if len(args) < 2:
        return "Error: Please specify a chat template (e.g. 'chatml', 'llama3') or 'none' to clear.", False
    value_str = args[1].lower().strip()
    if value_str in ('none', 'null', 'clear'):
        persona.set_chat_template(None)
        return f"Chat template for {persona.get_name()} cleared (reverting to global default).", True
    from src.generation_params import CHAT_TEMPLATE_THINKING
    if value_str not in CHAT_TEMPLATE_THINKING:
        available = ", ".join(sorted(CHAT_TEMPLATE_THINKING))
        return f"Error: unknown chat template '{value_str}'. Available: {available}.", False
    persona.set_chat_template(value_str)
    return f"Chat template for {persona.get_name()} set to '{value_str}'.", True


def _set_thinking_level(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    # DP-552: `none` is a level (thinking off), not a clear word — clearing
    # means the server decides, which on a thinking-by-default server is ON.
    from src.generation_params import THINKING_LEVEL_CLEAR_WORDS, THINKING_LEVELS
    valid = ", ".join(THINKING_LEVELS)
    try:
        value = args[1].lower()
    except IndexError:
        return f"Error: Please specify a thinking level ({valid}) or 'default' to clear.", False

    if value in THINKING_LEVEL_CLEAR_WORDS:
        persona.set_thinking_level(None)
        return f"Thinking level cleared for {persona.get_name()} (the model server decides).", True
    if value not in THINKING_LEVELS:
        return f"Error: unknown thinking level '{value}'. Valid: {valid}, or 'default' to clear.", False
    persona.set_thinking_level(value)
    return f"Thinking level for {persona.get_name()} set to '{value}'.", True


def _set_max_context_tokens(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    try:
        value = args[1]
    except IndexError:
        return "Error: Please specify an integer max_context_tokens value.", False
    new_val = persona.set_max_context_tokens(value)
    return f"Max context tokens for {persona.get_name()} set to {new_val}.", True


def _set_tool_policy(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    if len(args) < 2:
        return "Usage: set tool_policy <json_string>", False
    json_str = " ".join(args[1:])
    try:
        policy_dict = json.loads(json_str)
        persona.set_tool_policy(policy_dict)
        return f"Tool policy for {persona.get_name()} updated.", True
    except json.JSONDecodeError:
        return "Error: Invalid JSON string for tool policy.", False
    except ValueError as e:
        return f"Error: {e}", False


def _parse_string_list_arg(
        field: str,
        raw: str,
        *,
        split_commas: bool = False,
) -> Tuple[Optional[List[str]], Optional[str]]:
    """Shared `<value ...|json list|none>` argument shape for the string-list
    fields. Returns ``(values, error)`` — exactly one is non-None.

    `none`/`clear`/`null`/`[]` all mean the empty list. JSON members may be
    strings or numbers (a Discord guild id is naturally written unquoted) and
    are stringified; `split_commas` additionally splits bare `a,b` input, for
    fields whose entries can be pasted comma-separated.
    """
    if raw.lower() in ('none', 'clear', 'null', '[]'):
        return [], None
    if raw.startswith('['):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None, f"Error: Invalid JSON list for {field}."
        if not isinstance(parsed, list) or not all(
                isinstance(x, (str, int)) and not isinstance(x, bool) for x in parsed):
            return None, f"Error: {field} must be a JSON list of strings."
        return [str(x) for x in parsed], None
    if split_commas:
        return split_allowlist_entries(raw), None
    return raw.split(), None


def _set_explicit_overrides(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    """`set explicit_overrides <name ...|json list|none>` — the DP-277 gated
    path for the composition-invariant overrides. Deliberately NOT patchable
    and NOT accepted inside `set tool_policy` JSON; this dedicated command is
    the only mutation surface (control-plane, operator-gated at dispatch)."""
    if len(args) < 2:
        return (
            "Usage: set explicit_overrides <name ...|json list|none>. "
            f"Valid overrides: {', '.join(sorted(KNOWN_OVERRIDES))}.",
            False,
        )
    raw = ' '.join(args[1:]).strip()
    overrides, error = _parse_string_list_arg('explicit_overrides', raw)
    if error is not None or overrides is None:
        return error, False
    try:
        persona.set_explicit_overrides(overrides)
    except ValueError as e:
        return f"Error: {e}", False
    shown = ', '.join(persona.get_explicit_overrides()) or 'none'
    return f"Explicit overrides for {persona.get_name()} set to: {shown}.", True


def _describe_origin_allowlist(persona: Persona) -> str:
    """`what origin_allowlist` — DP-330. Reports the authored entries AND
    whether they are actually in force: a wholly-malformed list fails closed,
    so printing the entries alone would describe a policy the persona is not
    running."""
    name = persona.get_name()
    # Unreachable is checked FIRST and independently of `entries`. Both
    # fail-closed shapes that leave the normalized list empty — a non-list
    # value, and a list whose every entry was rejected — used to fall into the
    # branch below and be reported as "unrestricted (any origin may address
    # it)", which is the exact opposite of the persona's actual state and the
    # failure this function's docstring says it exists to prevent.
    if persona.origin_allowlist_is_unreachable():
        return (
            f"Origin allowlist for '{name}': ⚠️ UNREACHABLE from every origin "
            f"— nothing in {persona.get_origin_allowlist_raw()!r} parsed as "
            "'server_id[/channel_id[/author_id]]'. Fix the entries, or clear "
            "the field to make it unrestricted."
        )
    entries = persona.get_origin_allowlist()
    if not entries:
        return (f"Origin allowlist for '{name}': "
                "unrestricted (any origin may address it).")
    shown = ', '.join(entries)
    if persona.origin_allowlist_is_malformed():
        # Name the dropped entries specifically. The authored list is what is
        # stored (so the typo stays visible in the file), which means printing
        # it alone credits the persona with grants it is not enforcing.
        dropped = ', '.join(repr(e) for e in persona.get_origin_allowlist_rejected())
        return (
            f"Origin allowlist for '{name}': {shown} — ⚠️ dropped as malformed "
            f"and NOT in force: {dropped}."
        )
    return f"Origin allowlist for '{name}': {shown}."


def _set_origin_allowlist(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    """`set origin_allowlist <entry ...|json list|none>` — DP-330.

    Entries use the OPERATOR_ALLOWLIST form `server_id[/channel_id[/author_id]]`,
    plus the `portal` keyword (DP-439: the operator-token portal).
    Deliberately NOT patchable: this field decides who may reach the persona at
    all, so the operator-gated dev command is its only mutation surface (same
    reasoning as `set explicit_overrides`).

    ⚠️ **This command always targets the ADDRESSED persona** — there is no
    cross-persona form. So it is possible to lock yourself out with it, and the
    undo is not reachable from the surface that did it: `is_origin_allowed`
    refuses every non-Discord transport once the list is non-empty, so setting
    one from the portal makes the portal's own `dev_command` route answer
    "Persona '<name>' is not available from this channel." on the next call.
    Recovery is a Discord origin the list admits, or editing
    `data/personas.json` and restarting — NOT "run it while addressing a
    different persona", which docs claimed for a while and which silently
    clears the *other* persona's restriction instead.
    """
    if len(args) < 2:
        return (
            "Usage: set origin_allowlist <server_id[/channel_id[/author_id]]|portal ...|"
            "json list|none>. Empty means unrestricted.",
            False,
        )
    raw = ' '.join(args[1:]).strip()
    entries, error = _parse_string_list_arg(
        'origin_allowlist', raw, split_commas=True)
    if error is not None or entries is None:
        return error, False
    # `mutated` drives the audit row AND a full personas.json rewrite, so it has
    # to mean "the field changed", not "a set command ran". Returning True
    # unconditionally logged an `origin_allowlist_change` with identical
    # prior/new state for `set origin_allowlist none` on a persona that never
    # had the key — and permanently added `"origin_allowlist": []` to its
    # on-disk shape — diluting the one signal this ticket added for spotting a
    # real widening.
    prior = persona.get_origin_allowlist()
    prior_declared = persona.origin_allowlist_is_declared()
    stored = persona.set_origin_allowlist(entries)
    mutated = (stored != prior
               or persona.origin_allowlist_is_declared() != prior_declared)
    name = persona.get_name()
    if persona.origin_allowlist_is_unreachable():
        # Fail-closed: nothing parsed, so the persona now matches no origin.
        # Report it as the terminal state it is, and name the only recovery
        # that actually exists — `set origin_allowlist none` is offered, but
        # only a Discord origin can deliver it, and not this one.
        return (
            f"⚠️ origin_allowlist for {name} set to {raw!r}, but NONE of it "
            "parsed as 'server_id[/channel_id[/author_id]]' or 'portal'. The persona is "
            f"now UNREACHABLE from every origin. Fix it by editing {name}'s "
            "`origin_allowlist` in data/personas.json and restarting — this "
            "command can no longer reach the persona to undo itself.",
            mutated,
        )
    if persona.origin_allowlist_is_malformed():
        shown = ', '.join(stored)
        return (
            f"⚠️ origin_allowlist for {name} set to {raw!r}, but some entries "
            "are not 'server_id[/channel_id[/author_id]]' or 'portal' and were dropped. "
            f"In force: {shown}.",
            mutated,
        )
    shown = ', '.join(stored) or 'unrestricted'
    return f"Origin allowlist for {name} set to: {shown}.", mutated


def _mission_setter(
        *,
        apply: Callable[[Persona, Optional[str]], Any],
        label: str,
) -> SetFn:
    """Free-text mission setter: joins the remaining args; 'none'/'clear'
    clears it (DP-255 retain/reflect/observations missions)."""
    def set_cli(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
        text = ' '.join(args[1:]).strip()
        if not text:
            return f"Usage: set {label} <mission text | none>", False
        if text.lower() in ('none', 'clear', 'null'):
            apply(persona, None)
            return f"{label} for {persona.get_name()} cleared.", True
        apply(persona, text)
        return f"{label} for {persona.get_name()} updated.", True
    return set_cli


def _set_disposition(args: List[str], persona: Persona) -> Tuple[Optional[str], bool]:
    """`set disposition <json>` — e.g. {\"skepticism\": 4}. 'none' clears."""
    if len(args) < 2:
        return "Usage: set disposition <json | none>  (keys: skepticism, literalism, empathy; 1-5)", False
    raw = ' '.join(args[1:]).strip()
    if raw.lower() in ('none', 'clear', 'null'):
        persona.set_disposition(None)
        return f"Disposition for {persona.get_name()} cleared (neutral).", True
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return "Error: Invalid JSON for disposition.", False
    if not isinstance(value, dict):
        return "Error: disposition must be a JSON object of {skepticism|literalism|empathy: 1-5}.", False
    persona.set_disposition(value)
    return f"Disposition for {persona.get_name()} set to {persona.get_disposition()}.", True


def _patch_disposition(persona: Persona, value: Any) -> bool:
    """PATCH apply for disposition: accept a dict (or None to clear); reject a
    non-dict, non-null value."""
    if value is not None and not isinstance(value, dict):
        return True
    persona.set_disposition(value)
    return False


def _patch_memory_mode(persona: Persona, value: Any) -> bool:
    before = persona.get_memory_mode()
    persona.set_memory_mode(value)
    if persona.get_memory_mode() != before or value is None:
        return False
    # Mode unchanged: only reject a value that named a *different* mode (or was
    # invalid). Re-sending the current mode — including the lowercase form the
    # API itself displays — is a no-op, not a rejection.
    if isinstance(value, MemoryMode):
        return value != before
    if isinstance(value, str):
        return value.upper() != before.name
    return True


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

PERSONA_FIELDS: List[PersonaField] = [
    PersonaField(
        name='prompt',
        describe=_what_prompt,
        set_cli=_set_prompt,
        patch_key='prompt',
        patch_apply=_plain_patch(lambda p, v: p.set_prompt(v)),
    ),
    PersonaField(
        name='default_prompt',
        set_cli=_set_default_prompt,
    ),
    PersonaField(
        # `set model` is bespoke (async LLM fuzzy match, lives in BotLogic);
        # the PATCH route takes a literal model_name with no fuzzing.
        name='model',
        describe=lambda p: f"{p.get_name()} is using {p.get_model_name()}",
        patch_key='model_name',
        patch_apply=_plain_patch(lambda p, v: p.set_model_name(v)),
    ),
    PersonaField(
        name='history',
        describe=lambda p: f"{p.get_name()} default history message count is {p.get_base_history_messages()}.",
        set_cli=_set_history,
    ),
    PersonaField(
        name='tokens',
        describe=lambda p: f"{p.get_name()} is limited to {p.get_response_token_limit()} response tokens.",
        set_cli=_set_tokens,
        patch_key='max_tokens',
        patch_apply=_plain_patch(lambda p, v: p.set_response_token_limit(v)),
    ),
    PersonaField(
        name='temp',
        describe=lambda p: f"Temperature for {p.get_name()} is set to {p.get_temperature() or 'default'}.",
        set_cli=_optional_number_setter(
            caster=float,
            apply=lambda p, v: p.set_temperature(v),
            ok_msg="Set temperature to {value} for {name}.",
            fallback_msg="Non-numeric temperature '{raw}' provided. The default temperature will be used for {name}.",
            lo=0, hi=2,
            range_msg="Error: Temperature must be between 0 and 2.",
        ),
        patch_key='temperature',
        patch_apply=_optional_number_patch(lambda p, v: p.set_temperature(v)),
    ),
    PersonaField(
        name='top_p',
        describe=lambda p: f"Top P for {p.get_name()} is set to {p.get_top_p() or 'default'}.",
        set_cli=_optional_number_setter(
            caster=float,
            apply=lambda p, v: p.set_top_p(v),
            ok_msg="Set top_p to {value} for {name}.",
            fallback_msg="Non-numeric Top P '{raw}' provided. The default Top P will be used for {name}.",
            lo=0, hi=1,
            range_msg="Error: Top P must be between 0 and 1.",
        ),
        patch_key='top_p',
        patch_apply=_optional_number_patch(lambda p, v: p.set_top_p(v)),
    ),
    PersonaField(
        name='top_k',
        describe=lambda p: f"Top K for {p.get_name()} is set to {p.get_top_k() or 'default'}.",
        set_cli=_optional_number_setter(
            caster=int,
            apply=lambda p, v: p.set_top_k(v),
            ok_msg="Set top_k to {value} for {name}.",
            fallback_msg="Non-numeric Top K '{raw}' provided. The default Top K will be used for {name}.",
        ),
        patch_key='top_k',
        patch_apply=_optional_number_patch(lambda p, v: p.set_top_k(v)),
    ),
    PersonaField(
        name='display_name',
        describe=lambda p: (
            f"Display name in chat for '{p.get_name()}' is "
            f"{'enabled' if p.should_display_name_in_chat() else 'disabled'}."
        ),
        set_cli=_bool_setter(
            apply=lambda p, v: p.set_display_name_in_chat(v),
            missing_msg="Error: Please specify 'on' or 'off' for the display name.",
            state_msg=lambda v, name: (
                f"Displaying name in chat for {name} is now {'enabled' if v else 'disabled'}."
            ),
        ),
    ),
    PersonaField(
        name='execution_mode',
        describe=lambda p: f"Execution mode for '{p.get_name()}' is set to {p.get_execution_mode().name}.",
        set_cli=_enum_setter(
            enum_cls=ExecutionMode,
            apply=lambda p, v: p.set_execution_mode(v),
            label_title="Execution mode",
            label_lower="execution mode",
            label_article="an execution mode",
        ),
    ),
    PersonaField(
        name='memory_mode',
        describe=lambda p: (
            f"Memory mode for '{p.get_name()}' is {p.get_memory_mode().name.lower()}.\n"
            f"Valid modes are: {', '.join([e.name.lower() for e in MemoryMode])}."
        ),
        set_cli=_enum_setter(
            enum_cls=MemoryMode,
            apply=lambda p, v: p.set_memory_mode(v),
            label_title="Memory mode",
            label_lower="memory mode",
            label_article="a memory mode",
        ),
        patch_key='memory_mode',
        patch_apply=_patch_memory_mode,
    ),
    PersonaField(
        name='service_bindings',
        describe=lambda p: (
            f"Service bindings for '{p.get_name()}': "
            f"{', '.join(p.get_service_bindings()) if p.get_service_bindings() else 'none'}."
        ),
        set_cli=_set_service_bindings,
    ),
    PersonaField(
        name='skills',
        describe=_what_skills,
        set_cli=_set_skills,
        patch_key='skills',
        patch_apply=_patch_skills,
        constraint="a list of ids from the skill library",
    ),
    PersonaField(
        name='long_term_memory',
        describe=lambda p: (
            f"Long-term memory retrieval for '{p.get_name()}' is "
            f"{'enabled' if p.get_long_term_memory() else 'disabled'}."
        ),
        set_cli=_bool_setter(
            apply=lambda p, v: p.set_long_term_memory(v),
            missing_msg="Error: Please specify 'on' or 'off' for long_term_memory.",
            state_msg=lambda v, name: (
                f"Long-term memory retrieval {'enabled' if v else 'disabled'} for {name}."
            ),
        ),
        patch_key='long_term_memory',
        patch_apply=_plain_patch(lambda p, v: p.set_long_term_memory(bool(v))),
    ),
    PersonaField(
        name='retain_mission',
        describe=lambda p: (
            f"Retain mission for '{p.get_name()}': "
            + (repr(p.get_retain_mission()) if p.get_retain_mission() else "not set (bank default)")
            + "."
        ),
        set_cli=_mission_setter(apply=lambda p, v: p.set_retain_mission(v), label='retain_mission'),
        patch_key='retain_mission',
        patch_apply=_plain_patch(lambda p, v: p.set_retain_mission(v)),
    ),
    PersonaField(
        name='reflect_mission',
        describe=lambda p: (
            f"Reflect mission for '{p.get_name()}': "
            + (repr(p.get_reflect_mission()) if p.get_reflect_mission() else "not set (bank default)")
            + "."
        ),
        set_cli=_mission_setter(apply=lambda p, v: p.set_reflect_mission(v), label='reflect_mission'),
        patch_key='reflect_mission',
        patch_apply=_plain_patch(lambda p, v: p.set_reflect_mission(v)),
    ),
    PersonaField(
        name='observations_mission',
        describe=lambda p: (
            f"Observations mission for '{p.get_name()}': "
            + (repr(p.get_observations_mission()) if p.get_observations_mission() else "not set (bank default)")
            + "."
        ),
        set_cli=_mission_setter(apply=lambda p, v: p.set_observations_mission(v), label='observations_mission'),
        patch_key='observations_mission',
        patch_apply=_plain_patch(lambda p, v: p.set_observations_mission(v)),
    ),
    PersonaField(
        name='enable_observations',
        describe=lambda p: (
            f"Observation consolidation for '{p.get_name()}' is "
            + ("not set (bank default)" if p.get_enable_observations() is None
               else ("enabled" if p.get_enable_observations() else "disabled"))
            + "."
        ),
        set_cli=_bool_setter(
            apply=lambda p, v: p.set_enable_observations(v),
            missing_msg="Error: Please specify 'on' or 'off' for enable_observations.",
            state_msg=lambda v, name: (
                f"Observation consolidation {'enabled' if v else 'disabled'} for {name}."
            ),
        ),
        patch_key='enable_observations',
        patch_apply=_plain_patch(
            lambda p, v: p.set_enable_observations(None if v is None else bool(v))
        ),
    ),
    PersonaField(
        name='disposition',
        describe=lambda p: (
            f"Disposition for '{p.get_name()}': "
            + (json.dumps(p.get_disposition()) if p.get_disposition() else "neutral (default)")
            + "."
        ),
        set_cli=_set_disposition,
        patch_key='disposition',
        patch_apply=_patch_disposition,
    ),
    PersonaField(
        name='include_ambient_memory',
        describe=lambda p: (
            f"Ambient memory inclusion for '{p.get_name()}' is "
            f"{'enabled' if p.get_include_ambient_memory() else 'disabled'}."
        ),
        set_cli=_bool_setter(
            apply=lambda p, v: p.set_include_ambient_memory(v),
            missing_msg="Error: Please specify 'on' or 'off' for include_ambient_memory.",
            state_msg=lambda v, name: (
                f"Ambient memory inclusion {'enabled' if v else 'disabled'} for {name}."
            ),
        ),
    ),
    PersonaField(
        name='inject_timestamp',
        describe=lambda p: (
            f"Timestamp injection for '{p.get_name()}' is "
            f"{'enabled' if p.get_inject_timestamp() else 'disabled'}."
        ),
        set_cli=_bool_setter(
            apply=lambda p, v: p.set_inject_timestamp(v),
            missing_msg="Error: Please specify 'on' or 'off' for inject_timestamp.",
            state_msg=lambda v, name: (
                f"Timestamp injection {'enabled' if v else 'disabled'} for {name}."
            ),
        ),
        patch_key='inject_timestamp',
        patch_apply=_plain_patch(lambda p, v: p.set_inject_timestamp(bool(v))),
    ),
    PersonaField(
        name='ingest_bank',
        describe=lambda p: (
            f"Ingest target bank for '{p.get_name()}' is "
            + (f"'{p.get_ingest_bank()}'" if p.get_ingest_bank() else f"default ('{p.get_name()}')")
            + "."
        ),
    ),
    PersonaField(
        name='thinking_level',
        describe=lambda p: (
            f"Thinking level for '{p.get_name()}' is "
            + (f"'{p.get_thinking_level()}'" if p.get_thinking_level() else "not set (default)")
            + "."
        ),
        set_cli=_set_thinking_level,
    ),
    PersonaField(
        name='max_context_tokens',
        describe=lambda p: f"Max context tokens for '{p.get_name()}' is {p.get_max_context_tokens()}.",
        set_cli=_set_max_context_tokens,
        patch_key='max_context_tokens',
        patch_apply=_plain_patch(lambda p, v: p.set_max_context_tokens(v)),
    ),
    PersonaField(
        name='max_tool_calls',
        describe=lambda p: (
            f"Max tool calls for '{p.get_name()}' is {p.get_effective_max_tool_calls()}"
            + (" (persona override)." if p.get_max_tool_calls() is not None
               else f" (global default, MAX_TOOL_CALLS={MAX_TOOL_CALLS}).")
        ),
        set_cli=_optional_number_setter(
            caster=int,
            apply=lambda p, v: p.set_max_tool_calls(v),
            ok_msg="Max tool calls for {name} set to {value}.",
            fallback_msg=(
                "Max tool calls for {name} cleared ('{raw}' is not a number); "
                f"the global default ({MAX_TOOL_CALLS}) will be used."
            ),
            lo=MAX_TOOL_CALLS_MIN,
            range_msg=f"Error: max_tool_calls must be at least {MAX_TOOL_CALLS_MIN}.",
        ),
        patch_key='max_tool_calls',
        patch_apply=_validated_patch(
            Persona._coerce_max_tool_calls, lambda p, v: p.set_max_tool_calls(v)),
        constraint=(f"whole number ≥ {MAX_TOOL_CALLS_MIN}; "
                    f"empty = global default ({MAX_TOOL_CALLS})"),
    ),
    PersonaField(
        name='ltm_max_items',
        describe=_what_ltm_max_items,
        set_cli=_ltm_setter(
            apply=lambda p, v: p.set_ltm_max_items(v),
            label='ltm_max_items',
            valid=f"an integer of at least {LTM_MAX_ITEMS_MIN}, or none",
            describe=_what_ltm_max_items,
        ),
        patch_key='ltm_max_items',
        patch_apply=_ltm_patch(lambda p, v: p.set_ltm_max_items(v)),
        constraint=(f"whole number ≥ {LTM_MAX_ITEMS_MIN}; empty = default "
                    f"(MEMORY_MAX_SUMMARIES_IN_CONTEXT={MEMORY_MAX_SUMMARIES_IN_CONTEXT})"),
    ),
    PersonaField(
        name='ltm_max_tokens',
        describe=_what_ltm_max_tokens,
        set_cli=_ltm_setter(
            apply=lambda p, v: p.set_ltm_max_tokens(v),
            label='ltm_max_tokens',
            valid=f"an integer of at least {LTM_MAX_TOKENS_MIN}, or none",
            describe=_what_ltm_max_tokens,
        ),
        patch_key='ltm_max_tokens',
        patch_apply=_ltm_patch(lambda p, v: p.set_ltm_max_tokens(v)),
        constraint=(f"whole number ≥ {LTM_MAX_TOKENS_MIN}; "
                    f"empty = {LTM_TOKENS_PER_ITEM} per item"),
    ),
    PersonaField(
        name='ltm_budget',
        describe=_what_ltm_budget,
        set_cli=_ltm_setter(
            apply=lambda p, v: p.set_ltm_budget(v),
            label='ltm_budget',
            valid=f"{', '.join(LTM_BUDGETS)}, or none",
            describe=_what_ltm_budget,
        ),
        patch_key='ltm_budget',
        patch_apply=_ltm_patch(lambda p, v: p.set_ltm_budget(v)),
        constraint=f"{', '.join(LTM_BUDGETS)}; empty = server default",
    ),
    PersonaField(
        name='chat_template',
        describe=lambda p: (
            f"Chat template for '{p.get_name()}' is "
            + (f"'{p.get_chat_template()}'" if p.get_chat_template() else "not set (default)")
            + "."
        ),
        set_cli=_set_chat_template,
        patch_key='chat_template',
        patch_apply=_plain_patch(lambda p, v: p.set_chat_template(v)),
    ),
    PersonaField(
        name='tool_policy',
        describe=lambda p: (
            f"Tool policy for '{p.get_name()}': {json.dumps(p.get_tool_policy().to_dict(), indent=2)}"
        ),
        set_cli=_set_tool_policy,
    ),
    PersonaField(
        # DP-277: privileged field — no patch_key on purpose; the PATCH route
        # must never carry the composition-invariant kill switch.
        name='explicit_overrides',
        describe=lambda p: (
            f"Explicit overrides for '{p.get_name()}': "
            + (', '.join(p.get_explicit_overrides()) if p.get_explicit_overrides() else 'none')
            + f". Valid: {', '.join(sorted(KNOWN_OVERRIDES))}."
        ),
        set_cli=_set_explicit_overrides,
    ),
    PersonaField(
        # DP-330: privileged field — no patch_key on purpose. It decides which
        # origins may address the persona at all, so it must not be settable
        # from the PATCH route the portal exposes.
        name='origin_allowlist',
        describe=_describe_origin_allowlist,
        set_cli=_set_origin_allowlist,
    ),
]


def cli_what_handlers() -> Dict[str, SetFn]:
    """`what` dispatch entries for every describable registry field, in the
    (args, persona) -> (response, mutated) shape BotLogic handlers use."""
    table: Dict[str, SetFn] = {}
    for f in PERSONA_FIELDS:
        if f.describe is None:
            continue
        describe = f.describe

        def what(args: List[str], persona: Persona,
                 _describe: WhatFn = describe) -> Tuple[Optional[str], bool]:
            return _describe(persona), False
        table[f.name] = what
    return table


def cli_set_handlers() -> Dict[str, SetFn]:
    """`set` dispatch entries for every registry field with a CLI setter."""
    return {f.name: f.set_cli for f in PERSONA_FIELDS if f.set_cli is not None}


def patchable_fields() -> List[PersonaField]:
    return [f for f in PERSONA_FIELDS if f.patch_key is not None]


def apply_patch_fields(persona: Persona, data: Dict[str, Any], rejected: List[str]) -> None:
    """Apply every registry-managed key present in a PATCH body.

    Rejections (values the Persona setter coerced away or refused) are
    appended to `rejected`. Route-specific keys (the history_messages/
    context_length pair, kobold sampler extras) are handled
    by the caller.
    """
    for f in patchable_fields():
        if f.patch_key in data and f.patch_apply is not None:
            if f.patch_apply(persona, data[f.patch_key]):
                rejected.append(f.patch_key)


def field_constraints() -> Dict[str, str]:
    """DP-513: PATCH key -> accepted values in words, for every patchable
    field that declares a constraint. Served on persona GET so the portal can
    show the rule instead of discovering it from a rejection."""
    return {f.patch_key: f.constraint for f in patchable_fields()
            if f.patch_key is not None and f.constraint is not None}


def registry_patch_keys() -> Set[str]:
    """JSON keys on the PATCH route owned by the registry."""
    return {f.patch_key for f in PERSONA_FIELDS if f.patch_key is not None}
