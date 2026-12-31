# src/persona.py

import logging
from enum import Enum, auto
from typing import Optional, Dict, Any, Iterable, List, Tuple, Type, TypeVar, Union

from config import global_config
from src.generation_params import GenerationParams
from src.origin import (
    Origin,
    is_origin_allowed,
    parse_origin_allowlist_entry,
    split_allowlist_entries,
)
from src.tool_policy import KNOWN_OVERRIDES, ToolPolicy

# DP-491: floors on the per-persona LTM recall knobs. DP-513 dropped the
# upper caps (50 items / 32000 tokens): they were arbitrary, and the operator
# setting a knob is the one who pays for a big prompt. Hindsight's budget
# values are its own enum.
LTM_MAX_ITEMS_MIN = 1
LTM_MAX_TOKENS_MIN = 100
LTM_BUDGETS = ('low', 'mid', 'high')

logger = logging.getLogger(__name__)

E = TypeVar('E', bound=Enum)

# DP-330: the fail-closed allowlist entry. A Discord guild id is a decimal
# snowflake, so this can never match one — a persona whose authored allowlist
# is entirely malformed carries this and is unreachable, rather than parsing
# down to an empty (== unrestricted) list.
_UNMATCHABLE_ORIGIN: Tuple[str, str, str] = ('\x00malformed', '\x00', '\x00')


class ExecutionMode(Enum):
    """Defines the autonomy level for a persona's tool-use capabilities."""
    AUTONOMOUS = auto()       # Execute tools immediately
    CONFIRM = auto()          # Present write-tools for user approval before executing


class MemoryMode(Enum):
    """Defines the strategy for retrieving conversation history."""
    CHANNEL_ISOLATED = auto()
    SERVER_WIDE = auto()
    PERSONAL = auto()
    GLOBAL = auto()
    TICKET_ISOLATED = auto()


class Persona:
    """
    A data class to hold settings and state for a specific LLM persona.
    Attributes are managed via getter and setter methods for robust control.
    """

    def __init__(
            self,
            persona_name: str,
            model_name: str,
            prompt: str,
            token_limit: Optional[int] = None,
            history_messages: Optional[int] = None,
            temperature: Optional[float] = None,
            top_p: Optional[float] = None,
            top_k: Optional[int] = None,
            display_name_in_chat: bool = False,
            execution_mode: Any = ExecutionMode.AUTONOMOUS,
            enabled_tools: Optional[List[str]] = None,
            memory_mode: Any = MemoryMode.CHANNEL_ISOLATED,
            service_bindings: Optional[List[str]] = None,
            include_ambient_memory: bool = True,
            thinking_level: Optional[str] = None,
            long_term_memory: bool = True,
            max_context_tokens: Optional[int] = None,
            max_tool_calls: Optional[int] = None,
            params: Any = None,
            chat_template: Optional[str] = None,
            tool_policy: Optional[Union[Dict[str, Any], ToolPolicy]] = None,
            explicit_overrides: Optional[List[str]] = None,
            meta_visible: bool = False,
            ingest_bank: Optional[str] = None,
            security_block_reasons: Optional[List[str]] = None,
            inject_timestamp: bool = True,
            retain_mission: Optional[str] = None,
            reflect_mission: Optional[str] = None,
            observations_mission: Optional[str] = None,
            enable_observations: Optional[bool] = None,
            disposition: Optional[Dict[str, Any]] = None,
            origin_allowlist: Optional[List[str]] = None,
            ltm_max_items: Optional[int] = None,
            ltm_max_tokens: Optional[int] = None,
            ltm_budget: Optional[str] = None,
            skills: Optional[List[str]] = None,
            tool_definitions: Optional[Iterable[Dict[str, Any]]] = None,
    ) -> None:
        self._name: str = persona_name
        self._model_name: str = model_name
        self._prompt: str = prompt

        # Generation params: prefer the structured `params` dict/object when
        # present (new save shape), otherwise start fresh from defaults.
        # Flat kwargs (temperature/top_p/top_k/token_limit) override on top so
        # legacy callers and per-field overrides keep working. Phase A facade
        # — see src/generation_params.py.
        if isinstance(params, GenerationParams):
            self._params: GenerationParams = params
        elif isinstance(params, dict):
            self._params = GenerationParams.from_dict(params)
        else:
            self._params = GenerationParams()
        if temperature is not None:
            self._params.temperature = temperature
        if top_p is not None:
            self._params.top_p = top_p
        if top_k is not None:
            self._params.top_k = top_k

        self._set_and_sanitize_token_limit(
            token_limit if token_limit is not None else self._params.max_tokens
        )

        effective_history = (
            history_messages if history_messages is not None
            else global_config.DEFAULT_HISTORY_MESSAGES
        )
        self._history_messages: int = int(effective_history)
        self._execution_mode: ExecutionMode = self._resolve_enum(
            ExecutionMode, execution_mode, ExecutionMode.AUTONOMOUS)
        self._enabled_tools: List[str] = enabled_tools if enabled_tools is not None else []
        self._memory_mode: MemoryMode = self._resolve_enum(
            MemoryMode, memory_mode, MemoryMode.CHANNEL_ISOLATED)
        self._temp_history_override: Optional[int] = None

        self._display_name_in_chat: bool = display_name_in_chat
        self._service_bindings: List[str] = service_bindings if service_bindings is not None else []
        self._skills: List[str] = self._load_skills(skills)
        self._include_ambient_memory: bool = include_ambient_memory
        self._thinking_level: Optional[str] = thinking_level
        self._long_term_memory: bool = long_term_memory
        self._chat_template: Optional[str] = chat_template if chat_template else None
        self._meta_visible: bool = bool(meta_visible)
        self._ingest_bank: Optional[str] = ingest_bank if ingest_bank else None
        self._inject_timestamp: bool = bool(inject_timestamp)

        # DP-255: per-persona Hindsight retain-tuning knobs. All optional;
        # None means "leave unset" so old persona JSON loads unchanged and the
        # bank keeps its archetype/server default. retain_mission and
        # reflect_mission are only honoured at bank creation (acreate_bank);
        # observations_mission / enable_observations / disposition are
        # live-patchable (apatch_bank_config).
        self._retain_mission: Optional[str] = retain_mission if retain_mission else None
        self._reflect_mission: Optional[str] = reflect_mission if reflect_mission else None
        self._observations_mission: Optional[str] = observations_mission if observations_mission else None
        self._enable_observations: Optional[bool] = (
            bool(enable_observations) if enable_observations is not None else None
        )
        self._disposition: Optional[Dict[str, int]] = self._sanitize_disposition(disposition)

        # DP-330: which origins may address this persona at all. Absent (the
        # default, and what every pre-DP-330 persona file loads with) means
        # unrestricted. Normalized once here so a malformed entry is diagnosed
        # at load rather than on every turn. The declared flag is what lets an
        # explicitly-empty `"origin_allowlist": []` survive a save/load round
        # trip — it is the operator's only in-file hint that the knob exists.
        self._origin_allowlist_declared: bool = origin_allowlist is not None
        # The value exactly as authored, kept so a fail-closed persona persists
        # back as the input that closed it. Writing the *normalized* list
        # instead dropped the entries the normalizer could not stringify, so
        # `[null]` saved as `[]` — unreachable in memory, unrestricted on the
        # next load. See `get_origin_allowlist_for_persist`.
        self._origin_allowlist_raw: Any = origin_allowlist
        (
            self._origin_allowlist,
            self._origin_allowlist_parsed,
            self._origin_allowlist_malformed,
            self._origin_allowlist_rejected,
        ) = self._normalize_origin_allowlist(origin_allowlist, persona_name)

        try:
            self._max_context_tokens: int = int(max_context_tokens) if max_context_tokens is not None else global_config.DEFAULT_MAX_CONTEXT_TOKENS
        except (ValueError, TypeError):
            self._max_context_tokens = global_config.DEFAULT_MAX_CONTEXT_TOKENS

        self._max_tool_calls: Optional[int] = self._coerce_max_tool_calls(max_tool_calls)

        # DP-491: per-persona LTM recall knobs. None = default (global
        # MEMORY_MAX_SUMMARIES_IN_CONTEXT / Hindsight's own), raw so an unset
        # persona keeps tracking the default.
        self._ltm_max_items: Optional[int] = self._load_ltm(
            'ltm_max_items', ltm_max_items, self._coerce_ltm_max_items)
        self._ltm_max_tokens: Optional[int] = self._load_ltm(
            'ltm_max_tokens', ltm_max_tokens, self._coerce_ltm_max_tokens)
        self._ltm_budget: Optional[str] = self._load_ltm(
            'ltm_budget', ltm_budget, self._coerce_ltm_budget)

        if isinstance(tool_policy, ToolPolicy):
            self._tool_policy = tool_policy
        elif isinstance(tool_policy, dict):
            self._tool_policy = ToolPolicy.from_dict(tool_policy)
        else:
            # DP-497: each enabled tool gets its default state, which needs
            # the tool catalog -- a leaf cannot import it, so a caller listing
            # tools without a policy must hand it in.
            if self._enabled_tools and tool_definitions is None:
                raise ValueError(
                    "enabled_tools without a tool_policy needs tool_definitions "
                    "to resolve each tool's default state (DP-497)"
                )
            self._tool_policy = ToolPolicy.from_legacy_list(
                self._enabled_tools, tool_definitions or ())

        self._grandfather_overrides(explicit_overrides)

        # Security quarantine: a non-empty list means the persona's tool
        # composition failed validation at load. It is kept (so it stays
        # selectable/editable) but generation is refused downstream until a
        # live edit (`set tools` / web tools modal → set_enabled_tools /
        # set_tool_policy) re-validates clean. See DP-128.
        self._security_block_reasons: List[str] = (
            list(security_block_reasons) if security_block_reasons else []
        )

    # --- Getters ---

    def get_name(self) -> str:
        return self._name

    def get_model_name(self) -> str:
        """Effective model id used at runtime. The literals ``"default"`` and
        ``"default_agent_model"`` are sentinels that resolve to the global
        ``DEFAULT_MODEL_NAME`` / ``DEFAULT_AGENT_MODEL`` so personas can inherit
        a shared default and move together when it changes.
        Persistence + UI display use ``get_raw_model_name`` to keep the sentinel
        intact (see store.save_personas_to_file, GET /api/v1/persona)."""
        if self._model_name == "default":
            return global_config.DEFAULT_MODEL_NAME
        if self._model_name == "default_agent_model":
            return global_config.DEFAULT_AGENT_MODEL
        return self._model_name

    def get_raw_model_name(self) -> str:
        """The model id as authored (may be the ``"default"`` sentinel,
        unresolved). For serialization + display, never for engine routing."""
        return self._model_name

    def get_prompt(self) -> str:
        return self._prompt

    def get_response_token_limit(self) -> int:
        # _set_and_sanitize_token_limit guarantees max_tokens is always int.
        assert self._params.max_tokens is not None
        return self._params.max_tokens

    def get_generation_params(self) -> GenerationParams:
        """Returns the underlying structured GenerationParams. Phase A seam
        for Section B providers (stream_messages)."""
        return self._params

    def get_history_messages(self, advance: bool = True) -> int:
        """
        Returns the effective history message count.
        If a temporary override is active (from a 'hello' command), it returns
        the override value and (when ``advance`` is True) increments it for the
        next turn.

        DP-142: read-only / dry-run callers (transcript view, /assemble) must
        pass ``advance=False`` so merely viewing or re-syncing does not inflate
        the hello window. Only the LIVE generation path advances the override.
        """
        if self._temp_history_override is not None:
            current_limit = self._temp_history_override
            if advance:
                # Increment by 2 for the user message and the assistant's reply.
                self._temp_history_override += 2
            return current_limit

        return self._history_messages

    def get_base_history_messages(self) -> int:
        """Returns the persona's static, default history message count."""
        return self._history_messages

    def get_temperature(self) -> Optional[float]:
        return self._params.temperature

    def get_top_p(self) -> Optional[float]:
        return self._params.top_p

    def get_top_k(self) -> Optional[int]:
        return self._params.top_k

    def should_display_name_in_chat(self) -> bool:
        return self._display_name_in_chat

    def get_execution_mode(self) -> ExecutionMode:
        return self._execution_mode

    def get_enabled_tools(self) -> List[str]:
        """Returns the list of tool names this persona is allowed to use."""
        # Combine allowed and ask tools for the engine to consider both
        return sorted(list(set(self._tool_policy.allow + self._tool_policy.ask)))

    def get_tool_policy(self) -> ToolPolicy:
        """Returns the persona's structured tool security policy."""
        return self._tool_policy

    def get_explicit_overrides(self) -> List[str]:
        """The composition-invariant overrides active on this persona (DP-277).

        Privileged field: settable only via ``set_explicit_overrides`` (the
        gated operator path), never via the generic tool_policy dict."""
        return list(self._tool_policy.explicit_overrides)

    def get_service_bindings(self) -> List[str]:
        """Returns the list of service integrations this persona is bound to."""
        return self._service_bindings

    @staticmethod
    def _normalize_origin_allowlist(
            value: Any,
            persona_name: str,
    ) -> Tuple[List[str], List[Tuple[str, str, str]], bool, List[Any]]:
        """DP-330: coerce an authored or CLI-supplied allowlist into
        ``(authored_entries, parsed_entries, malformed, rejected_entries)``.

        ``authored`` keeps every entry that stringified, **including ones that
        were then rejected** — it is what gets written back to disk, and
        silently dropping the operator's typo from the file would hide the
        thing they have to fix. ``rejected`` is therefore not derivable from
        ``authored``, and reporting needs it: "12345, \\*" are the authored
        entries but only "12345" is in force.

        The declared type is ``List[str]``, but this value comes straight out
        of a hand-edited JSON file, so nothing about it can be trusted:

        - **Ints are accepted.** A Discord guild id is a number and the
          natural way to write one in JSON is unquoted. Rejecting it is not an
          option — the raw value used to reach ``','.join`` and raise
          ``TypeError``, which ``load_personas_from_file`` swallowed into a
          ``None`` return, which dropped *every* user persona and let the next
          mutating dev command rewrite ``personas.json`` with an empty list.
        - **A bare string is one authored value, not five characters.**
          ``"12345"`` splits on whitespace/commas the way the CLI setter
          does, never into ``list("12345")``.
        - **Entries are parsed one at a time.** Joining them with ``','``
          first meant a comma *inside* an entry silently added a guild that
          was never authored — a typo that widens reachability, the exact
          opposite of the fail-closed property this field is supposed to have.

        Fail-closed on malformed input: if *anything* was supplied but none of
        it parses, the persona becomes unreachable rather than unrestricted.
        An empty allowlist means "no restriction", so leaving a typo'd list to
        parse down to empty would turn a restriction into a wide-open persona
        while ``what origin_allowlist`` kept reporting the authored entries as
        if they were in force. Unreachable is loud, recoverable by editing the
        file, and confined to this one persona.

        **The trigger is "an entry was supplied", not "an entry survived
        stringification".** Keying it off ``authored`` inverted the guarantee
        for the two shapes that never reach that list: a wholly-unstringifiable
        list (``[None]``, ``[True]``, ``[["12345"]]``) and a blank-only one
        (``["", "   "]``) both left ``authored`` empty, so the fail-closed
        branch never fired and the persona came out **unrestricted** — the
        widening this whole function exists to prevent, on input it had already
        diagnosed as bad. Blank entries are rejections, not nothing: an entry
        the operator typed and this function cannot use is exactly what
        ``rejected`` means.
        """
        if value is None:
            return [], [], False, []

        raw_entries: List[Any]
        if isinstance(value, str):
            raw_entries = split_allowlist_entries(value)
        elif isinstance(value, (list, tuple)):
            raw_entries = list(value)
        else:
            logger.warning(
                f"Persona '{persona_name}': origin_allowlist must be a list of "
                f"strings, got {type(value).__name__}; persona is unreachable "
                "until it is fixed."
            )
            return [], [_UNMATCHABLE_ORIGIN], True, [value]

        authored: List[str] = []
        parsed: List[Tuple[str, str, str]] = []
        rejected: List[Any] = []
        for entry in raw_entries:
            if isinstance(entry, bool) or not isinstance(entry, (str, int)):
                rejected.append(entry)
                continue
            text = str(entry).strip()
            if not text:
                # An authored-but-empty entry is a rejection, not an absence.
                # Skipping it silently let `["", "  "]` fall through as an
                # unrestricted persona with malformed=False — no warning, no
                # fail-closed, and nothing in `what origin_allowlist` to say
                # the intended restriction had evaporated.
                rejected.append(entry)
                continue
            authored.append(text)
            # One entry at a time, through the single-entry parser: a comma
            # inside `text` is two grants glued together and must not be
            # honoured. That rule lives in `parse_origin_allowlist_entry`, so
            # a change to the separator cannot quietly turn a rejection here
            # into a grant.
            entry_parsed = parse_origin_allowlist_entry(text)
            if entry_parsed is not None:
                parsed.append(entry_parsed)
            else:
                rejected.append(entry)

        if rejected:
            logger.warning(
                f"Persona '{persona_name}': dropped malformed origin_allowlist "
                f"entries {rejected!r} (expected "
                "'server_id[/channel_id[/author_id]]' or 'portal')."
            )
        if (authored or rejected) and not parsed:
            logger.error(
                f"Persona '{persona_name}': every origin_allowlist entry is "
                f"malformed ({authored or rejected!r}); it is now unreachable "
                "from every origin. Fix the entries or clear the field to make "
                "it unrestricted."
            )
            return authored, [_UNMATCHABLE_ORIGIN], True, rejected
        return authored, parsed, bool(rejected), rejected

    def get_origin_allowlist(self) -> List[str]:
        """DP-330: origins allowed to address this persona, as authored
        (``server_id[/channel_id[/author_id]]`` entries). Empty =
        unrestricted. Identical after a load and after a `set` — both paths
        run the same normalizer, so a persona's on-disk shape does not depend
        on which happened last."""
        return list(self._origin_allowlist)

    def origin_allowlist_is_declared(self) -> bool:
        """DP-330: True if the field was authored at all, including as an
        explicit empty list. `to_dict` persists it on that basis so a shipped
        `"origin_allowlist": []` is not erased by the first mutating dev
        command."""
        return self._origin_allowlist_declared

    def origin_allowlist_is_malformed(self) -> bool:
        """DP-330: True if entries were authored but at least one was
        unusable. When nothing parsed the persona is unreachable (fail
        closed), so callers reporting the field must say so."""
        return self._origin_allowlist_malformed

    def origin_allowlist_is_unreachable(self) -> bool:
        """DP-330: True if the allowlist failed closed — something was
        authored, nothing parsed, and the persona now matches no origin at all.

        Distinct from ``origin_allowlist_is_malformed()``, which is also True
        when *some* entries parsed and the rest were dropped. Reporting and
        persistence need the difference: "three entries in force, one dropped"
        and "unreachable from everywhere" are opposite states and were being
        described with the same string."""
        return _UNMATCHABLE_ORIGIN in self._origin_allowlist_parsed

    def get_origin_allowlist_rejected(self) -> List[Any]:
        """DP-330: the authored entries this persona is NOT enforcing.

        Not derivable from ``get_origin_allowlist()``, which deliberately keeps
        rejected entries so the operator's typo survives the next save. Without
        this, reporting could only print the authored list and call it "in
        force" — for `["12345", "*"]` that names a guild the persona does not
        actually admit."""
        return list(self._origin_allowlist_rejected)

    def get_origin_allowlist_raw(self) -> Any:
        """DP-330: the allowlist exactly as authored, before normalization.

        Only for reporting an unreachable persona and for persisting one — the
        normalized list is what every other caller wants."""
        return self._origin_allowlist_raw

    def get_origin_allowlist_for_persist(self) -> Any:
        """DP-330: what ``store.to_dict`` must write for this field.

        Normally the normalized entries. When the persona failed closed, the
        **raw authored value** instead: the normalizer drops what it cannot
        stringify, so persisting the normalized list turned every fail-closed
        shape into ``[]`` — which reloads as *unrestricted*. A save then
        silently converted "unreachable until you fix this" into "reachable
        from everywhere", and the first `set temp 0.8` on that persona was
        enough to trigger it. Round-tripping the operator's broken input keeps
        the reload idempotent and leaves the thing they have to fix visible in
        the file."""
        if self.origin_allowlist_is_unreachable():
            raw = self._origin_allowlist_raw
            return list(raw) if isinstance(raw, tuple) else raw
        return list(self._origin_allowlist)

    def is_addressable_from(self, origin: Origin) -> bool:
        """DP-330: may `origin` talk to this persona at all?

        True for every persona with no allowlist. With one set, only a
        matching Discord guild passes — DMs and every non-Discord transport
        fail closed (see ``src.origin.is_origin_allowed``).
        """
        return is_origin_allowed(self._origin_allowlist_parsed, origin)

    def is_security_blocked(self) -> bool:
        """True if this persona is quarantined for an insecure tool composition.

        A quarantined persona stays loaded (selectable/editable) but generation
        is refused downstream until its tools are fixed live. See DP-128.
        """
        return bool(self._security_block_reasons)

    def get_security_block_reasons(self) -> List[str]:
        """The composition-validation errors that quarantined this persona (or [])."""
        return list(self._security_block_reasons)

    def set_security_block_reasons(self, reasons: List[str]) -> None:
        """Set (or clear, with ``[]``) the quarantine state. Pure mutator —
        the validation that produces the reasons lives in
        ``src.tools.composition`` (DP-204 inversion); operator-edit paths call
        ``tools.composition.revalidate_persona_security(persona)`` which
        writes the result back through here. See DP-128.
        """
        self._security_block_reasons = list(reasons)

    def get_include_ambient_memory(self) -> bool:
        """Whether to include ambient channel memories in long-term memory retrieval."""
        return self._include_ambient_memory

    def get_long_term_memory(self) -> bool:
        """Whether long-term memory retrieval is enabled for this persona."""
        return self._long_term_memory

    def get_retain_mission(self) -> Optional[str]:
        """Hindsight retain mission for this persona's bank (None = unset).
        Only honoured at bank creation — see chat_system.startup (DP-255)."""
        return self._retain_mission

    def get_reflect_mission(self) -> Optional[str]:
        """Hindsight reflect mission for this persona's bank (None = unset).
        Only honoured at bank creation (DP-255)."""
        return self._reflect_mission

    def get_observations_mission(self) -> Optional[str]:
        """Hindsight observations mission (None = unset). Live-patchable (DP-255)."""
        return self._observations_mission

    def get_enable_observations(self) -> Optional[bool]:
        """Whether Hindsight observation consolidation is enabled for this bank.
        None = leave at the bank/server default. Live-patchable (DP-255)."""
        return self._enable_observations

    def get_disposition(self) -> Optional[Dict[str, int]]:
        """Hindsight extraction disposition ``{skepticism|literalism|empathy: 1..5}``
        or None for the neutral default. Live-patchable (DP-255)."""
        return dict(self._disposition) if self._disposition else None

    def get_ingest_bank(self) -> Optional[str]:
        """Optional override bank for the `ingest_path` tool. None = use persona name."""
        return self._ingest_bank

    def get_thinking_level(self) -> Optional[str]:
        """Returns the thinking level override for extended thinking models (e.g. 'minimal')."""
        return self._thinking_level

    def get_chat_template(self) -> Optional[str]:
        """Returns the persona's instruct-preset name for local inference.

        Since DP-417 only its thinking switch is used — see
        ``generation_params.CHAT_TEMPLATE_THINKING``. None falls back to the
        ``KOBOLD_CHAT_TEMPLATE`` env var, then to the server's default.
        """
        return self._chat_template

    def get_memory_mode(self) -> MemoryMode:
        """Returns the persona's current memory retrieval strategy."""
        return self._memory_mode

    def get_meta_visible(self) -> bool:
        """Whether this persona's bank is included in cross-persona fan-out
        recall (`MemoryRouter.list_visible_personas`). Default False — opt-in
        groundwork for the future Meta-Agent. See memory/project-history/plans/memory_backend_abc.md."""
        return self._meta_visible

    def get_inject_timestamp(self) -> bool:
        """Whether to inject the current timestamp into the system prompt."""
        return self._inject_timestamp

    def set_meta_visible(self, value: bool) -> None:
        self._meta_visible = bool(value)
        logger.info(f"Persona '{self._name}' meta_visible set to {self._meta_visible}.")

    def get_max_context_tokens(self) -> int:
        """Total ctx budget (prompt + reserved response). Same semantic as
        KoboldCPP's `max_context_length` — see context_budget.py."""
        return self._max_context_tokens

    def get_max_tool_calls(self) -> Optional[int]:
        """Per-persona override of `MAX_TOOL_CALLS` (DP-428), or None for the
        global default. Raw, so persistence keeps "unset" distinct from a
        value that happens to equal today's default."""
        return self._max_tool_calls

    def get_effective_max_tool_calls(self) -> int:
        """The tool-call budget this persona's turns actually run with."""
        if self._max_tool_calls is not None:
            return self._max_tool_calls
        return global_config.MAX_TOOL_CALLS

    def get_ltm_max_items(self) -> Optional[int]:
        """Per-persona override of how many LTM hits are injected (DP-491),
        or None for `MEMORY_MAX_SUMMARIES_IN_CONTEXT`."""
        return self._ltm_max_items

    def get_effective_ltm_max_items(self) -> int:
        """The recall `k` this persona's turns actually run with."""
        if self._ltm_max_items is not None:
            return self._ltm_max_items
        return global_config.MEMORY_MAX_SUMMARIES_IN_CONTEXT

    def get_ltm_max_tokens(self) -> Optional[int]:
        """Hindsight recall token cap (DP-491), or None for `k * 500`."""
        return self._ltm_max_tokens

    def get_ltm_budget(self) -> Optional[str]:
        """Hindsight recall budget — low/mid/high (DP-491), or None for the
        server default."""
        return self._ltm_budget

    def get_provider_extra(self, provider: str, key: str) -> Any:
        """Read a single provider-specific knob from `provider_extras[provider][key]`."""
        return self._params.provider_extras.get(provider, {}).get(key)

    def set_provider_extra(self, provider: str, key: str, value: Any) -> None:
        """Write a single provider-specific knob into `provider_extras[provider][key]`.
        Phase E dotted-path setter (see memory/project-history/plans/portal_engine_reintegration.md)."""
        block = self._params.provider_extras.setdefault(provider, {})
        block[key] = value
        logger.info(f"Persona '{self._name}' provider_extras[{provider}][{key}] set to {value!r}.")

    def clear_provider_extra(self, provider: str, key: str) -> bool:
        """Remove `provider_extras[provider][key]`. Returns True if it existed."""
        block = self._params.provider_extras.get(provider)
        if not block or key not in block:
            return False
        del block[key]
        if not block:
            del self._params.provider_extras[provider]
        logger.info(f"Persona '{self._name}' provider_extras[{provider}][{key}] cleared.")
        return True

    # --- Private Helpers ---

    def _grandfather_overrides(self, explicit_overrides: Optional[List[str]]) -> None:
        """DP-277: explicit_overrides is a privileged persona-level field, not
        part of the generic tool_policy dict (ToolPolicy.from_dict ignores
        it). The constructor honors this kwarg so the store can grandfather
        saved values; unknown names are kept but inert (validate_composition
        only honors KNOWN_OVERRIDES, so a typo fails closed)."""
        if not explicit_overrides:
            return
        unknown = set(explicit_overrides) - KNOWN_OVERRIDES
        if unknown:
            logger.warning(
                f"Persona '{self._name}' loaded with unknown explicit_overrides "
                f"{sorted(unknown)} (inert — composition rules still enforced)."
            )
        self._tool_policy.explicit_overrides = list(explicit_overrides)

    _DISPOSITION_KEYS = ("skepticism", "literalism", "empathy")

    @classmethod
    def _sanitize_disposition(cls, value: Any) -> Optional[Dict[str, int]]:
        """Coerce a disposition dict to ``{skepticism|literalism|empathy: 1..5}``.

        Returns None for absent/empty/invalid input (so old JSON without the
        field stays at the bank's neutral default). Only the three known keys
        are kept; each is clamped to the 1-5 integer range. Unparseable values
        for a key drop that key rather than failing the whole load.
        """
        if not isinstance(value, dict) or not value:
            return None
        out: Dict[str, int] = {}
        for key in cls._DISPOSITION_KEYS:
            if key not in value:
                continue
            try:
                iv = int(value[key])
            except (ValueError, TypeError):
                logger.warning(f"Invalid disposition.{key} value {value[key]!r}; skipping.")
                continue
            out[key] = max(1, min(5, iv))
        return out or None

    @staticmethod
    def _resolve_enum(enum_class: Type[E], value: Any, default: E) -> E:
        """Accepts a string or enum member, returns a valid enum member or the default."""
        if isinstance(value, enum_class):
            return value
        if isinstance(value, str):
            try:
                return enum_class[value.upper()]
            except KeyError:
                logger.warning(f"Invalid {enum_class.__name__} '{value}'. Defaulting to {default.name}.")
        return default

    # --- Setters ---

    def _set_and_sanitize_token_limit(self, new_limit: Any) -> None:
        """
        Private method to handle the core logic of setting the token limit. No logging.
        """
        try:
            parsed_limit = int(new_limit)
            if parsed_limit < 100:
                self._params.max_tokens = 100
                logger.debug(f"Warning: low token limit {parsed_limit} provided, clamping to 100.")
            else:
                self._params.max_tokens = parsed_limit
        except (ValueError, TypeError):
            self._params.max_tokens = global_config.DEFAULT_TOKEN_LIMIT

    def set_response_token_limit(self, new_limit: Any) -> int:
        """
        Public setter for token limit. Logs the change and returns the final value.
        """
        original_value = self._params.max_tokens
        self._set_and_sanitize_token_limit(new_limit)
        if self._params.max_tokens != original_value:
            logger.info(f"Persona '{self._name}' response token limit set to {self._params.max_tokens}.")
        else:
            logger.info(
                f"Invalid or no token limit provided: '{new_limit}'. Using value: {self._params.max_tokens}.")
        assert self._params.max_tokens is not None
        return self._params.max_tokens

    def set_model_name(self, new_model_name: str) -> None:
        """Sets the model name for the persona."""
        self._model_name = str(new_model_name)
        logger.info(f"Persona '{self._name}' model set to {self._model_name}.")

    def set_prompt(self, new_prompt: str) -> None:
        """Sets the persona's base prompt."""
        self._prompt = str(new_prompt)
        logger.info(f"Persona '{self._name}' prompt has been updated.")

    def set_history_messages(self, new_length: Any) -> int:
        """
        Sets the static default history message count and disables any active dynamic override.
        """
        self.end_new_conversation()  # Ensure dynamic mode is off when setting a static length.
        try:
            self._history_messages = int(new_length)
            logger.info(f"Persona '{self._name}' history messages set to {self._history_messages}.")
        except (ValueError, TypeError):
            self._history_messages = global_config.DEFAULT_HISTORY_MESSAGES
            logger.info(
                f"Invalid history length provided: '{new_length}'. Setting to default value: {self._history_messages}.")
        return self._history_messages

    def set_temperature(self, new_temp: Any) -> Optional[float]:
        """
        Sets the temperature. Returns the float value if successful,
        or None if the input is invalid (in which case the temperature is also set to None).
        """
        try:
            self._params.temperature = float(new_temp)
            logger.info(f"Persona '{self._name}' temperature set to {self._params.temperature}.")
        except (ValueError, TypeError):
            self._params.temperature = None
            logger.info(f"Invalid temperature value provided: '{new_temp}'. Must be a number. Setting to None.")
        return self._params.temperature

    def set_top_p(self, new_top_p: Any) -> Optional[float]:
        """
        Sets top_p. Returns the float value if successful,
        or None if the input is invalid (in which case top_p is also set to None).
        """
        try:
            self._params.top_p = float(new_top_p)
            logger.info(f"Persona '{self._name}' top_p set to {self._params.top_p}.")
        except (ValueError, TypeError):
            self._params.top_p = None
            logger.info(f"Invalid top_p value provided: '{new_top_p}'. Must be a number. Setting to None.")
        return self._params.top_p

    def set_top_k(self, new_top_k: Any) -> Optional[int]:
        """
        Sets top_k. Returns the integer value if successful,
        or None if the input is invalid (in which case top_k is also set to None).
        """
        try:
            self._params.top_k = int(new_top_k)
            logger.info(f"Persona '{self._name}' top_k set to {self._params.top_k}.")
        except (ValueError, TypeError):
            self._params.top_k = None
            logger.info(f"Invalid top_k value provided: '{new_top_k}'. Must be an integer. Setting to None.")
        return self._params.top_k

    def set_display_name_in_chat(self, new_value: bool) -> None:
        """Sets whether the persona's name should be displayed in chat replies."""
        self._display_name_in_chat = new_value
        logger.info(f"Persona '{self._name}' display_name_in_chat set to {new_value}.")

    def set_execution_mode(self, new_mode: Any) -> None:
        """Sets the execution mode from a string or an ExecutionMode member."""
        if isinstance(new_mode, ExecutionMode):
            self._execution_mode = new_mode
        elif isinstance(new_mode, str):
            try:
                self._execution_mode = ExecutionMode[new_mode.upper()]
            except KeyError:
                logger.warning(f"Invalid execution mode string: '{new_mode}'. No change made.")
                return
        else:
            logger.warning(f"Invalid type for execution mode: {type(new_mode)}. No change made.")
            return
        logger.info(f"Persona '{self._name}' execution mode set to {self._execution_mode.name}.")

    def set_include_ambient_memory(self, value: bool) -> None:
        """Sets whether ambient channel memories are included in long-term retrieval."""
        self._include_ambient_memory = value
        logger.info(f"Persona '{self._name}' include_ambient_memory set to {value}.")

    def set_long_term_memory(self, value: bool) -> None:
        """Enables or disables long-term memory retrieval for this persona."""
        self._long_term_memory = value
        logger.info(f"Persona '{self._name}' long_term_memory set to {value}.")

    def set_retain_mission(self, value: Optional[str]) -> None:
        """Set (or clear with None/empty) the Hindsight retain mission. Takes
        effect on next bank (re)creation only — not live-patchable (DP-255)."""
        self._retain_mission = value if value else None
        logger.info(f"Persona '{self._name}' retain_mission set ({'cleared' if not self._retain_mission else 'updated'}).")

    def set_reflect_mission(self, value: Optional[str]) -> None:
        """Set (or clear) the Hindsight reflect mission. Bank-creation only (DP-255)."""
        self._reflect_mission = value if value else None
        logger.info(f"Persona '{self._name}' reflect_mission set ({'cleared' if not self._reflect_mission else 'updated'}).")

    def set_observations_mission(self, value: Optional[str]) -> None:
        """Set (or clear) the Hindsight observations mission. Live-patchable (DP-255)."""
        self._observations_mission = value if value else None
        logger.info(f"Persona '{self._name}' observations_mission set ({'cleared' if not self._observations_mission else 'updated'}).")

    def set_enable_observations(self, value: Optional[bool]) -> None:
        """Enable/disable Hindsight observations (None to leave at default). Live-patchable (DP-255)."""
        self._enable_observations = bool(value) if value is not None else None
        logger.info(f"Persona '{self._name}' enable_observations set to {self._enable_observations}.")

    def set_disposition(self, value: Optional[Dict[str, Any]]) -> None:
        """Set the Hindsight extraction disposition (clamped 1-5, unknown keys
        dropped; None/empty clears to neutral default). Live-patchable (DP-255)."""
        self._disposition = self._sanitize_disposition(value)
        logger.info(f"Persona '{self._name}' disposition set to {self._disposition}.")

    def set_inject_timestamp(self, value: bool) -> None:
        """Sets whether to inject the current timestamp into the system prompt."""
        self._inject_timestamp = bool(value)
        logger.info(f"Persona '{self._name}' inject_timestamp set to {self._inject_timestamp}.")

    def set_thinking_level(self, value: Optional[str]) -> None:
        """Sets the thinking level for extended thinking models (e.g. 'minimal', None to clear)."""
        self._thinking_level = value
        logger.info(f"Persona '{self._name}' thinking_level set to {value}.")

    def set_chat_template(self, value: Optional[str]) -> None:
        """Sets the instruct-preset name for local inference (its thinking
        switch; see ``generation_params.CHAT_TEMPLATE_THINKING``).

        Valid names are that table's keys (None to clear). This setter is
        lenient — an unknown value is accepted and means the server default,
        so config-load stays robust; the ``set chat_template`` CLI handler
        validates and rejects unknowns.
        """
        self._chat_template = value if value else None
        logger.info(f"Persona '{self._name}' chat_template set to {value!r}.")

    def set_origin_allowlist(self, entries: List[str]) -> List[str]:
        """DP-330: replace the origin allowlist. Returns the stored entries;
        pair it with ``origin_allowlist_is_malformed()`` to report what
        actually took effect. An empty list clears the restriction.

        Runs the same normalizer as the load path, so the field reads back
        identically however it was last written.

        Privileged: reachable only from the operator-gated ``set
        origin_allowlist`` dev command, never from the PATCH route (this
        field decides who may reach the persona, exactly like
        ``explicit_overrides`` decides what it may do).

        **A no-op set changes nothing, including the declared flag.** Clearing
        an already-clear field used to flip ``declared`` to True, which makes
        ``to_dict`` emit ``"origin_allowlist": []`` for a persona that never
        carried the key — a file-shape change from a command that changed no
        policy. Callers diff before/after to decide ``mutated``; this keeps
        that diff honest."""
        requested = list(entries)
        authored, parsed, malformed, rejected = self._normalize_origin_allowlist(
            requested, self._name)
        if (authored == self._origin_allowlist
                and parsed == self._origin_allowlist_parsed
                and malformed == self._origin_allowlist_malformed):
            return list(self._origin_allowlist)

        self._origin_allowlist_raw = requested
        self._origin_allowlist = authored
        self._origin_allowlist_parsed = parsed
        self._origin_allowlist_malformed = malformed
        self._origin_allowlist_rejected = rejected
        self._origin_allowlist_declared = True
        logger.info(
            f"Persona '{self._name}' origin_allowlist set to "
            f"{self._origin_allowlist or 'unrestricted'}.")
        return list(self._origin_allowlist)

    def _load_skills(self, raw: Any) -> List[str]:
        """The skill ids in a save file. A malformed value (the file can be
        edited by hand) is dropped with a warning: it must not stop the load."""
        if raw is None:
            return []
        entries = raw if isinstance(raw, list) else []
        ids = [e for e in entries if isinstance(e, str)]
        if not isinstance(raw, list) or len(ids) != len(entries):
            logger.warning(f"Persona '{self._name}': ignoring malformed skills in {raw!r}.")
        return self._clean_skills(ids)

    @staticmethod
    def _clean_skills(ids: Iterable[str]) -> List[str]:
        return list(dict.fromkeys(i.strip() for i in ids if i.strip()))

    def get_skills(self) -> List[str]:
        """Ids of the library skills switched on for this persona (DP-567).
        Can name a skill that is not installed (any more)."""
        return list(self._skills)

    def set_skills(self, skill_ids: List[str]) -> None:
        """Replace the persona's skills. Whether an id exists is the caller's
        check (`src/persona_fields.py`): the library is not known here."""
        self._skills = self._clean_skills(skill_ids)
        logger.info(f"Persona '{self._name}' skills set to {self._skills}.")

    def set_service_bindings(self, bindings: List[str]) -> None:
        """Sets the list of service integrations this persona is bound to."""
        self._service_bindings = bindings
        logger.info(f"Persona '{self._name}' service_bindings set to {self._service_bindings}.")

    def set_enabled_tools(
            self, new_tools: List[str], definitions: Iterable[Dict[str, Any]],
    ) -> None:
        """Enables exactly ``new_tools``, each at its default state (DP-497:
        reads allow, writes and irreversible tools ask; ``"*"`` expands to the
        catalog's non-dynamic tools). ``definitions`` is the live catalog.

        Pure mutator — does NOT re-run security validation. Operator-facing edit
        paths (`set tools` / `set tool_policy` dev commands, web tools modal) call
        ``tools.composition.revalidate_persona_security()`` afterwards so a live
        edit can clear or trip the quarantine; see BotLogic._handle_set (DP-128).
        """
        self._enabled_tools = new_tools
        # DP-277: overrides are persona-level and survive a policy rebuild —
        # otherwise a benign `set tools` edit would silently drop a
        # grandfathered override and quarantine the persona.
        prior_overrides = self._tool_policy.explicit_overrides
        self._tool_policy = ToolPolicy.from_legacy_list(new_tools, definitions)
        self._tool_policy.explicit_overrides = prior_overrides
        self._enabled_tools = self.get_enabled_tools()
        logger.info(f"Persona '{self._name}' enabled tools set to: {self._enabled_tools}")

    def set_tool_policy(self, policy: Union[Dict[str, Any], ToolPolicy]) -> None:
        """Sets the structured tool security policy. Pure mutator — see
        ``set_enabled_tools`` re: live re-validation (DP-128).

        DP-277: ``explicit_overrides`` in a dict is ignored (from_dict drops
        it) and the persona's current overrides are preserved across the
        replacement; only ``set_explicit_overrides`` changes them.
        """
        prior = self._tool_policy
        prior_overrides = prior.explicit_overrides
        if isinstance(policy, dict):
            self._tool_policy = ToolPolicy.from_dict(policy)
        else:
            self._tool_policy = policy
        # Both branches: a policy replacement never changes the overrides —
        # a ToolPolicy instance built with its own overrides would otherwise
        # bypass the gated setter (or silently drop a grandfathered grant).
        self._tool_policy.explicit_overrides = prior_overrides
        # DP-497: a name still awaiting classification (its MCP server has not
        # registered) stays unclassified if this edit left its state as it
        # was; a name the operator moved now holds a state they chose.
        self._tool_policy.unmigrated = [
            n for n in prior.unmigrated
            if self._tool_policy.state_of(n) == prior.state_of(n) != "off"
        ]
        # Update legacy list for compatibility
        self._enabled_tools = self.get_enabled_tools()
        logger.info(f"Persona '{self._name}' tool policy updated.")

    def set_explicit_overrides(self, overrides: List[str]) -> List[str]:
        """Gated setter for the composition-invariant overrides (DP-277).

        The ONLY mutation path for ``explicit_overrides``. Callers are the
        operator-only edit surfaces (`set explicit_overrides` dev command);
        raises ValueError on unknown override names so a typo cannot silently
        widen or narrow the grant. Returns the prior value for audit logging.
        """
        unknown = set(overrides) - KNOWN_OVERRIDES
        if unknown:
            raise ValueError(
                f"Unknown override(s) {sorted(unknown)}. "
                f"Valid: {sorted(KNOWN_OVERRIDES)}"
            )
        prior = self._tool_policy.explicit_overrides
        self._tool_policy.explicit_overrides = list(overrides)
        logger.info(
            f"Persona '{self._name}' explicit_overrides set to "
            f"{self._tool_policy.explicit_overrides} (was {prior})."
        )
        return prior

    def set_max_context_tokens(self, new_value: Any) -> int:
        """Sets the total context budget. Falls back to default on invalid input."""
        try:
            parsed = int(new_value)
            if parsed < 100:
                logger.warning(f"max_context_tokens {parsed} too low; clamping to 100.")
                parsed = 100
            self._max_context_tokens = parsed
            logger.info(f"Persona '{self._name}' max_context_tokens set to {self._max_context_tokens}.")
        except (ValueError, TypeError):
            self._max_context_tokens = global_config.DEFAULT_MAX_CONTEXT_TOKENS
            logger.info(
                f"Invalid max_context_tokens '{new_value}'. Using default: {self._max_context_tokens}.")
        return self._max_context_tokens

    @staticmethod
    def _coerce_int_min(value: Any, lo: int) -> Optional[int]:
        """An integer >= lo, else None."""
        if value is None or isinstance(value, bool):
            return None
        try:
            parsed = int(value)
        except (ValueError, TypeError):
            return None
        return parsed if parsed >= lo else None

    @staticmethod
    def _coerce_max_tool_calls(value: Any) -> Optional[int]:
        """An integer >= MAX_TOOL_CALLS_MIN, else None (the global default).
        No upper cap since DP-513: the runaway guard is derived from the
        budget (`tool_loop.runaway_guard_for`), so it scales with it."""
        return Persona._coerce_int_min(value, global_config.MAX_TOOL_CALLS_MIN)

    def set_max_tool_calls(self, new_value: Any) -> Optional[int]:
        """Sets the per-persona tool-call budget. None, or anything that does
        not parse as an integer >= MAX_TOOL_CALLS_MIN, clears it back to the
        global default. (The PATCH route pre-validates instead, so a portal
        typo is rejected rather than wiping the override.)"""
        self._max_tool_calls = self._coerce_max_tool_calls(new_value)
        if self._max_tool_calls is None and new_value is not None:
            logger.warning(
                f"Invalid max_tool_calls '{new_value}' for '{self._name}'. Using global default.")
        else:
            logger.info(f"Persona '{self._name}' max_tool_calls set to {self._max_tool_calls}.")
        return self._max_tool_calls

    @staticmethod
    def _coerce_ltm_budget(value: Any) -> Optional[str]:
        if not isinstance(value, str):
            return None
        v = value.strip().lower()
        return v if v in LTM_BUDGETS else None

    @staticmethod
    def _coerce_ltm_max_items(value: Any) -> Optional[int]:
        return Persona._coerce_int_min(value, LTM_MAX_ITEMS_MIN)

    @staticmethod
    def _coerce_ltm_max_tokens(value: Any) -> Optional[int]:
        return Persona._coerce_int_min(value, LTM_MAX_TOKENS_MIN)

    def _load_ltm(self, label: str, value: Any, coerce: Any) -> Any:
        """Constructor-side coercion: an invalid saved value falls back to the
        default, loudly — a silent drop reads as config that applied."""
        coerced = coerce(value)
        if coerced is None and value is not None:
            logger.warning(
                f"Persona '{self._name}': invalid {label} {value!r} in config; using default.")
        return coerced

    def _set_ltm(self, attr: str, label: str, value: Any, coerce: Any) -> bool:
        """DP-491 setter semantics: None clears to the default; an invalid
        value is REJECTED and the current value kept (returns False). Unlike
        max_tool_calls, a typo never wipes a saved override."""
        if value is None:
            setattr(self, attr, None)
            logger.info(f"Persona '{self._name}' {label} cleared to default.")
            return True
        coerced = coerce(value)
        if coerced is None:
            logger.warning(
                f"Persona '{self._name}': rejected invalid {label} {value!r}; "
                f"keeping {getattr(self, attr)!r}.")
            return False
        setattr(self, attr, coerced)
        logger.info(f"Persona '{self._name}' {label} set to {coerced}.")
        return True

    def set_ltm_max_items(self, new_value: Any) -> bool:
        """How many LTM hits are injected per message, >= LTM_MAX_ITEMS_MIN;
        None clears. Returns False (unchanged) on an invalid value."""
        return self._set_ltm('_ltm_max_items', 'ltm_max_items', new_value,
                             self._coerce_ltm_max_items)

    def set_ltm_max_tokens(self, new_value: Any) -> bool:
        """Hindsight recall token cap; None clears. False (unchanged) if invalid."""
        return self._set_ltm('_ltm_max_tokens', 'ltm_max_tokens', new_value,
                             self._coerce_ltm_max_tokens)

    def set_ltm_budget(self, new_value: Any) -> bool:
        """Hindsight recall budget low/mid/high; None clears. False (unchanged)
        if invalid."""
        return self._set_ltm('_ltm_budget', 'ltm_budget', new_value,
                             self._coerce_ltm_budget)

    def set_memory_mode(self, new_mode: Any) -> None:
        """Sets the memory retrieval strategy from a string or a MemoryMode member."""
        if isinstance(new_mode, MemoryMode):
            self._memory_mode = new_mode
        elif isinstance(new_mode, str):
            try:
                self._memory_mode = MemoryMode[new_mode.upper()]
            except KeyError:
                logger.warning(f"Invalid memory mode string: '{new_mode}'. No change made.")
                return
        else:
            logger.warning(f"Invalid type for memory mode: {type(new_mode)}. No change made.")
            return
        logger.info(f"Persona '{self._name}' memory mode set to {self._memory_mode.name}.")

    # --- Conversation State Methods ---

    def start_new_conversation(self, start_value: int = 0) -> None:
        """Initiates a 'fresh start' mode by setting a temporary history override."""
        self._temp_history_override = start_value
        logger.info(f"Persona '{self._name}' starting new conversation with temporary history at size {start_value}.")

    def end_new_conversation(self) -> None:
        """Ends the 'fresh start' mode and reverts to the default history length."""
        if self.is_in_dynamic_history():
            self._temp_history_override = None
            logger.info(f"Persona '{self._name}' ending temporary history, reverting to default.")

    def is_in_dynamic_history(self) -> bool:
        """Returns True if the persona is in a temporary, dynamic history conversation."""
        return self._temp_history_override is not None

    def get_current_effective_history_messages(self) -> int:
        """
        Returns the next history value that will be used, without incrementing the counter.
        Useful for inspecting state with the 'detail' command.
        """
        if self._temp_history_override is not None:
            return self._temp_history_override
        return self._history_messages

    # --- Utility Methods ---

    def append_to_prompt(self, message: str) -> None:
        """Appends text to the persona's base prompt."""
        self._prompt += message

    def get_config_for_engine(self) -> Dict[str, Any]:
        """Returns a dictionary of the current generation parameters for the TextEngine."""
        config: Dict[str, Any] = {
            "persona_name": self._name,
            "model_name": self.get_model_name(),
            "max_output_tokens": self._params.max_tokens,
            "temperature": self._params.temperature,
            "top_p": self._params.top_p,
            "top_k": self._params.top_k,
        }
        if self._thinking_level is not None:
            config["thinking_level"] = self._thinking_level
        if self._chat_template is not None:
            config["chat_template"] = self._chat_template
        config["max_context_tokens"] = self._max_context_tokens
        if self._params.provider_extras:
            config["provider_extras"] = {
                k: dict(v) for k, v in self._params.provider_extras.items()
            }
        return config
