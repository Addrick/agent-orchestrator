# src/chat_system.py

import asyncio
import copy
import logging
from contextlib import aclosing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import (
    Any, AsyncGenerator, AsyncIterator, Callable, Coroutine, Dict, FrozenSet, List, Optional,
    Sequence, Set, Tuple, Union,
)

from config.global_config import (
    HINDSIGHT_RETAIN_CHUNK_SIZE, INGEST_CACHE_DIR, RETAIN_IDLE_FINAL_SECONDS,
    RETAIN_IDLE_SWEEP_SECONDS,
    RETAIN_IDLE_TRIM_SECONDS, RETAIN_LEGACY_WINDOW, RETAIN_MAINTENANCE_INTERVAL_SECONDS,
)
from src.embedding_service import EmbeddingService
from src.clients.service_integration import ServiceIntegration
from src.confirmations import ConfirmationManager, ConversationKey, Decision, ParkedWrite
from src.memory.backend.base import MemoryBackend
from src.memory.errors import RetryTargetMismatch
from src.memory.memory_manager import MemoryManager
from src.memory.retain_blocks import RetainScope, legacy_window, retain_scope, scope_from_row
from src.engine import TextEngine
from src.generation_events import (
    DoneEvent as DoneEvent,
    ErrorEvent as ErrorEvent,
    GenerationEvent as GenerationEvent,
    PendingConfirmationEvent as PendingConfirmationEvent,
    ReasoningEvent as ReasoningEvent,
    ResponseType as ResponseType,
    TokenEvent as TokenEvent,
    ToolCallResultEvent as ToolCallResultEvent,
    ToolCallStartEvent as ToolCallStartEvent,
    ThinkCloseSplitter,
    format_internal_error as format_internal_error,
    join_reasoning,
    render_continue_prefix,
)
from src.engine.providers.local import supports_assistant_prefill, thinking_controls
from src.engine.providers.opencode import workspace_hold
from src.message_handler import BotLogic
from src.origin import ANONYMOUS, Origin
from src.persona import MemoryMode, Persona
from src.deferral_kinds import DEFERRAL_KIND_APPROVAL
from src.request_builder import AssembledRequest, ContinueTurn, RequestBuilder, RequestContext
from src.security.scrubber import get_scrubber
from src.tools.tool_loop import (
    PARK_STATUS_EXPIRED, ToolDeferredEvent, ToolLoop, _ApiPayloadEvent,
    _LoopFinishedEvent, _StepBoundaryEvent, _ToolContextEvent,
    _WriteDuplicateEvent, seal_stopped_span, write_call_identity,
)
from src.turn_persistence import TurnPersistence
from src.tool_policy import callable_tool_names
from src.tools.ingest_path import IngestPathHandler
from src.tools.tool_manager import ToolManager
from src.tools.turn_context import TurnContext, turn_scope
from src.personas.store import save_personas_to_file

logger = logging.getLogger(__name__)

# Turns per block when a memory rebuild (DP-506) groups history from before
# DP-495, which was never cut into blocks. Live cuts take about half a
# context; this is of the same order, and an oversized block is split into
# chunk-size parts at send time anyway.
REBUILD_BLOCK_TURNS = 100


@dataclass
class _ContinuationState:
    """Carries a batch of just-resolved parks into the orchestration kernel.

    `_orchestrate(continuation=...)` runs an ordinary turn that happens to log
    no user row: history is rebuilt LIVE from the DB (where each resolved
    write's entry has already been patched with its real outcome), so the model
    reads what actually happened and summarizes it.

    This replaced DP-124's `_ResumeState`, which instead replayed the parked
    turn's *snapshot* of history. A snapshot cannot survive DP-297's bursts —
    with several parks resolvable in any order, every snapshot predates its
    siblings, so replaying one forks the conversation.
    """
    batch: List[Decision]


def _render_resolution_nudge(
        batch: List[Decision], unapplied: Sequence[str] = (),
) -> str:
    """The synthetic user turn that opens a continuation.

    Exists for a wire-level reason, not a prompt-engineering one: without it the
    message array would end on the parked turn's assistant message, which
    Anthropic treats as a prefill to continue rather than a turn to answer — the
    model would resume its old sentence instead of reporting the outcome.

    Deliberately NOT persisted. `prepare_request` appends it to the in-memory
    history only; the continuation skips `log_user_turn`, so the durable record
    of what happened stays the patched tool entries rather than words the
    operator never typed.

    That non-persistence is the property both re-derived wake paths lost. fixr
    and DP-343 entered through `generate_response`, where `continuation is None`
    and `_orchestrate` therefore calls `log_user_turn` — so their whole
    synthetic wake text, instruction block included, was written to durable
    history as a **user row**, under the operator's real Discord id for DP-343.
    Every later turn in that channel then re-read "Nobody asked you this…" as
    something the operator had typed. The rendering is per-kind; the refusal to
    persist it is not, and that is why there is one of these.
    """
    lines = []
    for decision in batch:
        park = decision.park
        tool_name = park.write_call.get("name") or "action"
        if park.kind != DEFERRAL_KIND_APPROVAL:
            # Nobody decided anything here — the work finished somewhere else.
            # Saying "approved" would credit the operator with a judgement they
            # were never asked for, and the model would report it that way.
            lines.append(f"- {tool_name} ({park.kind}): {decision.status}")
        elif not decision.approved:
            lines.append(f"- denied: {tool_name}")
        elif decision.ok:
            lines.append(f"- approved and executed: {tool_name}")
        else:
            lines.append(f"- approved but FAILED: {tool_name}")
        if not decision.patched:
            # History still reads the `awaiting` placeholder for this call, so
            # the model is about to see its own proposal as pending and would
            # otherwise report the wrong thing. The nudge is ephemeral, but it
            # is the only channel left once the durable one has failed.
            lines[-1] += (" (its history entry could not be updated — trust "
                          "this line, not the tool context)")

    verb = "action" if len(lines) == 1 else "actions"
    if all(d.park.kind == DEFERRAL_KIND_APPROVAL for d in batch):
        header = f"[The operator reviewed {len(lines)} pending {verb}:]"
    elif any(d.park.kind == DEFERRAL_KIND_APPROVAL for d in batch):
        # A mixed batch: an operator click and a job finishing folded into one
        # continuation by the conversation lock. Attributing all of it to the
        # operator would be false for half the list.
        header = f"[{len(lines)} pending {verb} resolved:]"
    else:
        header = f"[{len(lines)} deferred {verb} finished:]"
    if any(d.settled for d in batch):
        # DP-518: an earlier turn about this did not complete. If it got as
        # far as acting, its steps are in the history above.
        lines.append("(an earlier reply about this was cut off before it finished; "
                     "anything it already did is in the history above, so do not do "
                     "it again)")
    for reason in unapplied:
        # DP-528: a click in the same batch that could not be applied (it
        # expired while the reply streamed). Without this line the reply covers
        # only the rest, and the operator reads the silence as "done".
        lines.append(f"- NOT applied: {reason}")
    return (
        header + "\n"
        + "\n".join(lines)
        + "\n[Results are in the tool context above. Report the outcome "
          "briefly. Do not re-propose an action that was already decided, "
          "whether it was approved or denied.]"
    )


@dataclass
class _ContinueTarget:
    """The assistant row a continue (DP-447) extends in place, and how its
    stored reply is rebuilt from what streams.

    Like a retry the row is overwritten in place (`retry_assistant_id`), but
    nothing is archived — the continued text is the same reply, longer.
    """
    row_id: int
    content: str
    reasoning_prefix: str
    prefix: str
    #: Set when the prefix leaves the thinking open: KoboldCPP then streams
    #: the rest of the thinking as text, which this routes back to reasoning.
    splitter: Optional[ThinkCloseSplitter]

    def route(self, ev: Union[TokenEvent, ReasoningEvent]) -> List[Union[TokenEvent, ReasoningEvent]]:
        if self.splitter is not None and isinstance(ev, TokenEvent):
            return self.splitter.feed(ev.delta)
        return [ev]

    def flush(self) -> List[Union[TokenEvent, ReasoningEvent]]:
        return self.splitter.flush() if self.splitter is not None else []

    def reply(self, parts: List[str]) -> str:
        """Joined exactly: the loop's own text is stripped (a continuation
        often starts with the space after the row's last word), and with open
        thinking it also holds the reasoning and the closing tag."""
        return (self.content + "".join(parts)).strip()

    def reasoning(self, parts: List[str]) -> Optional[str]:
        return (self.reasoning_prefix + "".join(parts)).strip() or None


class ChatSystem:
    def __init__(self, memory_manager: MemoryManager, text_engine: TextEngine,
                 embedding_service: Optional[EmbeddingService] = None, *,
                 personas: Dict[str, Persona],
                 system_persona_names: Set[str],
                 tool_manager: ToolManager,
                 models_available: Optional[Dict[str, Any]] = None) -> None:
        # DP-200 slice B: persona loading and tool-handler registration live in
        # src/bootstrap (the composition root). ChatSystem receives its real
        # dependencies instead of locating them itself.
        self.personas: Dict[str, Persona] = personas
        self.system_persona_names: Set[str] = system_persona_names

        self.memory_manager: MemoryManager = memory_manager
        # DP-113: backend boundary for new-shape recall/retain_turn. The
        # MemoryManager owns construction (selector lives in global_config);
        # ChatSystem just borrows the reference + pushes the embedding service
        # into it so SqliteSemanticBackend.recall can translate query → embed.
        self.memory_backend: MemoryBackend = memory_manager.backend
        if embedding_service is not None and hasattr(self.memory_backend, "set_embedding_service"):
            self.memory_backend.set_embedding_service(embedding_service)
        self.text_engine: TextEngine = text_engine
        self.tool_manager: ToolManager = tool_manager

        self.turn_persistence: TurnPersistence = TurnPersistence(
            memory_manager, self.memory_backend,
        )
        # Injected by the composition root (src/bootstrap) so construction
        # stays filesystem-free; `update_models` (BotLogic) and main.py's
        # refresh loop rebind it at runtime.
        self.models_available: Dict[str, Any] = models_available if models_available is not None else {}
        # DP-202: BotLogic takes explicit deps instead of the whole ChatSystem.
        # Rebindable collaborators go in as closures over self so post-init
        # swaps (tests, admin paths) stay visible to the command layer.
        self.bot_logic: BotLogic = BotLogic(
            personas=lambda: self.personas,
            visible_personas=self.visible_personas,
            text_engine=lambda: self.text_engine,
            tool_manager=lambda: self.tool_manager,
            turn_persistence=self.turn_persistence,
            memory_manager=memory_manager,
            get_models_available=lambda: self.models_available,
            set_models_available=lambda models: setattr(self, "models_available", models),
        )
        self.background_tasks: Set[Coroutine[Any, Any, Any]] = set()
        # Lookup closure over self (like request_builder's persona_lookup) so
        # post-init rebinds of `self.tool_manager` stay visible to resumes.
        self.confirmations: ConfirmationManager = ConfirmationManager(
            lambda: self.tool_manager, memory_manager, self._offered_tool_names,
            persona_lookup=lambda name: self.personas.get(name),
        )
        # persona_lookup is a closure over self (not a dict reference) so
        # tests/admin paths that rebind `self.personas` stay visible.
        self.request_builder: RequestBuilder = RequestBuilder(
            memory_manager=memory_manager,
            memory_backend=self.memory_backend,
            tool_manager_lookup=lambda: self.tool_manager,
            persona_lookup=lambda name: self.personas.get(name),
            embedding_service=embedding_service,
        )
        # DP-565: the prompt sizes servers report correct the prompt budget.
        self.text_engine.on_prompt_usage = self.request_builder.prompt_calibration.record
        self._services: Dict[str, ServiceIntegration] = {}
        self._embedding_service: Optional[EmbeddingService] = embedding_service
        # DP-495: stops `run_retain_maintenance` at its next checkpoint.
        self._retain_stop: asyncio.Event = asyncio.Event()

    def _offered_tool_names(self, persona_name: str) -> FrozenSet[str]:
        """What `persona_name` is offered right now (DP-404) — the same
        filter a turn uses, so an approval re-check and a live turn cannot
        disagree. An unknown persona is offered nothing."""
        persona = self.personas.get(persona_name)
        if persona is None:
            return frozenset()
        return callable_tool_names(self.request_builder.filter_tools_for_persona(persona))

    def visible_personas(self) -> Dict[str, Persona]:
        """Personas safe to expose in user-facing listings (dropdowns, status text).

        System personas remain in `self.personas` so they are still routable when
        addressed by name, but are excluded from discovery surfaces — they are
        background workers, not user-selectable assistants.
        """
        return {
            name: persona
            for name, persona in self.personas.items()
            if name not in self.system_persona_names
        }

    def register_service(self, service: ServiceIntegration) -> None:
        """Register a service integration and its tools."""
        self._services[service.name] = service
        service.register_tools(self.tool_manager)
        logger.info(f"Registered service integration: {service.name}")

    def get_service(self, name: str) -> Optional[ServiceIntegration]:
        """Look up a registered service integration by name."""
        return self._services.get(name)

    @property
    def embedding_service(self) -> Optional[EmbeddingService]:
        """Shared embedding service injected at construction.

        None only in minimal setups (e.g. unit tests) that build ChatSystem
        without one; main.py always supplies it. Consumers that can fall back
        to constructing their own (SqliteConsolidator) must not write back —
        the backend only learns about the service at ChatSystem construction.
        """
        return self._embedding_service

    # ------------------------------------------------------------------
    # Public request-assembly API. Request assembly lives in
    # src/request_builder.py; these delegates are the supported external
    # surface (portal/transcript/dry-run inspector) so live submits and the
    # inspector share one code path. Internal callers address
    # `self.request_builder` directly (DP-201b removed the private seams).
    # ------------------------------------------------------------------

    def get_view_history(
            self,
            persona_name: str,
            user_identifier: str,
            channel: Optional[str],
            server_id: Optional[str] = None,
            limit: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """Raw history the way the engine would see it (DP-136 transcript seam)."""
        return self.request_builder.get_view_history(
            persona_name, user_identifier, channel, server_id=server_id, limit=limit,
        )

    async def get_session_memory_block(
            self,
            persona_name: str,
            user_identifier: str,
            channel: str,
            server_id: Optional[str],
            query: Optional[str] = None,
    ) -> Optional[str]:
        """Public LTM seam for interfaces that bypass generate_response (portal)."""
        return await self.request_builder.get_session_memory_block(
            persona_name, user_identifier, channel, server_id, query=query,
        )

    async def assemble_request(
            self,
            persona_name: str,
            user_identifier: str,
            channel: str,
            message: str,
            *,
            server_id: Optional[str] = None,
            image_url: Optional[str] = None,
            history_limit: Optional[int] = None,
            local_inference_config: Optional[Dict[str, Any]] = None,
            is_retry: bool = False,
            client_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[AssembledRequest]:
        """Dry-run assembler (S5 parity seam) — see RequestBuilder.assemble_request."""
        return await self.request_builder.assemble_request(
            persona_name, user_identifier, channel, message,
            server_id=server_id, image_url=image_url,
            history_limit=history_limit,
            local_inference_config=local_inference_config,
            is_retry=is_retry, client_messages=client_messages,
        )

    async def _resolve_continue(
            self, persona: Persona, persona_name: str, user_identifier: str,
            channel: str, continue_turn: ContinueTurn,
    ) -> Tuple[Optional[_ContinueTarget], str]:
        """The row a continue extends, or None and the reason it can't."""
        if persona.get_model_name() != "local":
            # Prefill-and-resume is a local-server behaviour (KoboldCPP appends
            # a trailing assistant message verbatim); a cloud API would answer
            # it as a new turn or reject it.
            return None, "Continue works only with `model local`."
        row = self.memory_manager.latest_portal_assistant(
            persona_name, user_identifier, channel,
        )
        if row is None:
            return None, "Nothing to continue: the conversation does not end on an assistant reply."
        if continue_turn.row_id is not None and int(row["interaction_id"]) != continue_turn.row_id:
            return None, ("Nothing to continue: the reply on screen is not this "
                          "session's latest message.")
        if row.get("tool_context"):
            return None, "Continue does not support a reply with tool steps."
        if not await supports_assistant_prefill():
            # Strata (or an unreachable server): it would answer after the
            # reply instead of resuming it, and the fresh answer would be
            # appended to the row as if it were the continuation.
            return None, ("Continue needs KoboldCPP: the local server running now "
                          "can't resume a reply, it would start a new one.")
        content = row.get("content") or ""
        reasoning = row.get("reasoning_content") or ""
        # The template opens a think block unless this persona switched
        # thinking off — the server default (Qwen) thinks.
        controls = thinking_controls(persona.get_config_for_engine())
        thinks = controls.get("chat_template_kwargs", {}).get("enable_thinking", True)
        prefix, think_open = render_continue_prefix(
            content, reasoning, continue_turn.think_open, template_opens_think=bool(thinks),
        )
        return _ContinueTarget(
            row_id=int(row["interaction_id"]), content=content,
            reasoning_prefix=reasoning, prefix=prefix,
            splitter=ThinkCloseSplitter() if think_open else None,
        ), ""

    async def _orchestrate(
            self,
            persona_name: str,
            user_identifier: str,
            channel: str,
            message: str,
            *,
            server_id: Optional[str] = None,
            image_url: Optional[str] = None,
            history_limit: Optional[int] = None,
            user_display_name: Optional[str] = None,
            platform_message_id: Optional[str] = None,
            timestamp: Optional[datetime] = None,
            local_inference_config: Optional[Dict[str, Any]] = None,
            is_retry: bool = False,
            client_messages: Optional[List[Dict[str, Any]]] = None,
            continuation: Optional[_ContinuationState] = None,
            origin: Optional[Origin] = None,
            continue_turn: Optional[ContinueTurn] = None,
            retry_row_id: Optional[int] = None,
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Shared streaming kernel — single source of truth for the request
        pipeline. Yields TokenEvent for each text delta, terminal DoneEvent
        with final ids, or ErrorEvent on failure. Phase C kernel; both
        `generate_response` (collect-stream wrapper) and `stream_response`
        (portal entry) delegate here.

        `continuation` (DP-297) runs the summary turn after an operator
        resolved one or more gated writes: dev-command preprocessing and
        user-turn logging are skipped, but history is built normally — the
        resolved writes are already patched into it.
        """
        # 1. Dev command preprocessing — short-circuits before any LLM call.
        #    Skipped on a continuation: there is no fresh user message to
        #    interpret, only the synthetic nudge built by the caller.
        #    DP-277: callers that don't assert an authenticated origin get
        #    ANONYMOUS (operator=False) — control-plane commands are refused.
        #    DP-330: the same call also applies the persona origin allowlist —
        #    a disallowed origin gets a refusal here, before the LLM and before
        #    any dev command runs. The gate lives in `preprocess_message`
        #    rather than in this kernel because the Discord and portal adapters
        #    resolve dev commands through that seam WITHOUT entering the
        #    kernel; putting it here gated only one of the three surfaces.
        #    Skipping preprocessing on a continuation therefore also exempts
        #    the resumed turn from the addressing check, which is intended:
        #    the decision was made on the turn that raised the park, and the
        #    approved write has already executed by the time we get here.
        if continuation is None:
            command_result: Optional[Dict[str, Any]] = await self.bot_logic.preprocess_message(
                origin or ANONYMOUS, persona_name, user_identifier, message
            )
            if command_result:
                if command_result.get("mutated", False):
                    save_personas_to_file(self.personas, self.system_persona_names)
                yield DoneEvent(
                    text=command_result["response"],
                    response_type=ResponseType.DEV_COMMAND,
                )
                return

        persona: Optional[Persona] = self.personas.get(persona_name)
        if persona is None:
            yield DoneEvent(
                text="Error: Persona not found.",
                response_type=ResponseType.DEV_COMMAND,
            )
            return

        # DP-128: a persona quarantined for an insecure tool composition is
        # refused here — no LLM call, no tools — until its tools are fixed live.
        # Dev commands (e.g. `set tools ...`) are handled above before this gate,
        # so the operator can repair the persona in-band without a restart.
        if persona.is_security_blocked():
            reasons = persona.get_security_block_reasons()
            detail = "\n".join(f" - {r}" for r in reasons)
            yield DoneEvent(
                text=(
                    f"⚠️ Persona '{persona_name}' is quarantined (insecure tool "
                    f"composition):\n{detail}\n"
                    "Fix its tools in persona config to enable it."
                ),
                response_type=ResponseType.DEV_COMMAND,
            )
            return

        # DP-466: a fresh message to a workspace a long stagr job holds (up to
        # an hour) is refused rather than queued on the lock with no word. It
        # returns before log_user_turn, so nothing reaches history or memory.
        # A continuation is exempt: its approved write already ran.
        if continuation is None and (hold := workspace_hold(persona_name)):
            yield DoneEvent(
                text=f"⏸ {persona_name} is busy: {hold.describe()}. "
                     "Not sent; resend when it's done.",
                response_type=ResponseType.DEV_COMMAND,
            )
            return

        # DP-447 continue: the row being extended, resolved before any turn
        # state so a refusal costs nothing.
        target: Optional[_ContinueTarget] = None
        if continue_turn is not None:
            target, refusal = await self._resolve_continue(
                persona, persona_name, user_identifier, channel, continue_turn,
            )
            if target is None:
                # A refusal of this request as sent: repeating it cannot help.
                yield ErrorEvent(message=refusal, retryable=False)
                return

        ctx = RequestContext(
            persona=persona, persona_name=persona_name,
            user_identifier=user_identifier, channel=channel, message=message,
            server_id=server_id, image_url=image_url,
            history_limit=history_limit, user_display_name=user_display_name,
            local_inference_config=local_inference_config,
            client_messages=client_messages,
            # Fixed before assembly: the prompt stamp and the stored row must
            # carry the same time (DP-431).
            timestamp=timestamp or datetime.now(timezone.utc),
            continue_prefix=target.prefix if target else None,
            continue_row_content=target.content if target else "",
        )

        # DP-113: pin the active turn's scope so engine-side tools (e.g.
        # `recall_memory`) inherit persona/channel/user/server without those
        # showing up as model-callable args. turn_scope guarantees the
        # ContextVar is reset on *every* exit — post-loop exception, an
        # early-breaking consumer (GeneratorExit at a suspended yield), or
        # normal completion — so a stale scope never leaks into the next turn
        # sharing the event-loop context.
        with turn_scope(TurnContext(
            persona_name=persona_name,
            user_identifier=user_identifier,
            channel=channel,
            server_id=server_id,
            memory_mode=persona.get_memory_mode(),
            is_continuation=continuation is not None,
        )):
            try:
                await self.request_builder.prepare_request(
                    ctx, is_retry=is_retry and continuation is None,
                )
            except Exception as e:
                err_id, err_msg = format_internal_error(e, scrub=get_scrubber().scrub)
                logger.error(
                    f"[err {err_id}] prepare_request failed for "
                    f"{user_identifier}: {e}", exc_info=True,
                )
                yield ErrorEvent(message=err_msg, retryable=False)
                return

            if continuation is None:
                # 2. Log user turn (or archive for retry). Done after history is built
                #    (so the freshly-inserted row doesn't show up twice) but before
                #    the LLM call so the user row is always pinned even if the model
                #    errors mid-flight.
                user_ts = ctx.timestamp or datetime.now(timezone.utc)
                if target is not None:
                    # A continue has no user turn; its write target is the row.
                    user_interaction_id = None
                    retry_assistant_id: Optional[int] = target.row_id
                else:
                    try:
                        user_interaction_id, retry_assistant_id = self.turn_persistence.log_user_turn(
                            is_retry=is_retry, persona_name=persona_name,
                            user_identifier=user_identifier, channel=channel,
                            user_display_name=user_display_name, message=message,
                            server_id=server_id, platform_message_id=platform_message_id,
                            timestamp=user_ts, retry_row_id=retry_row_id,
                        )
                    except RetryTargetMismatch:
                        # DP-523: a retry writes this channel's latest row, but
                        # a merged-memory persona's screen can end on another
                        # channel's. Refused before generating, as continue
                        # refuses a row the screen does not end on.
                        yield ErrorEvent(message=(
                            "Nothing to regenerate: the message on screen is not "
                            "this channel's latest message."
                        ), retryable=False)
                        return

                # DP-113 / DP-495: retain through the backend boundary, a block
                # at a time. This turn joins the queue; it is sent with the
                # block that later cuts it out of the prompt (prepare_request
                # may just have cut one). Sending and completion polling run
                # as a background task and never block the LLM call below.
                self.turn_persistence.schedule_flush()
                if user_interaction_id is not None and message and message.strip():
                    self.turn_persistence.queue_retain_safe(
                        interaction_id=user_interaction_id,
                        persona_name=persona_name, channel=channel, untrusted=False,
                    )
            else:
                # 2'. Continuation: the operator's decisions were already
                #     executed and patched into history by the caller, so there
                #     is nothing to apply here and no user row to log. The
                #     synthetic nudge in `message` rode into the wire array via
                #     prepare_request above but is deliberately NOT persisted —
                #     the patched tool entries are the durable record.
                user_interaction_id = None
                retry_assistant_id = None
                # Inherit taint from any resolved park in the batch whose
                # proposing turn or approved execution was tainted, so the
                # summary turn is marked like the turn that proposed it.
                for d in continuation.batch:
                    if d.park.turn_tainted:
                        ctx.turn_tainted = True
                    for src in d.park.taint_sources:
                        if src not in ctx.taint_sources:
                            ctx.taint_sources.append(src)
                if ctx.taint_sources:
                    ctx.turn_tainted = True

            # 3. Tool loop. ToolLoop owns iteration + tool dispatch; this
            #    forwards Token / ToolCallStart / ToolCallResult events,
            #    siphons api_payload into the request cache, collects gated
            #    writes, and unpacks the terminal _LoopFinishedEvent to drive
            #    assistant persistence.
            params = self.request_builder.resolve_generation_params(
                ctx.persona, ctx.local_inference_config,
            )
            params_first_iter = True
            final_text = ""
            response_type = ResponseType.LLM_GENERATION
            tool_context_json: Optional[str] = None
            # What goes to the memory bank when that is not the whole reply.
            # Only the DP-335 exhaustion exit sets it — see `_LoopFinishedEvent`.
            retain_text: Optional[str] = None
            accumulated_parts: List[str] = []
            # DP-434: the turn's thinking, across every iteration, exactly as
            # the user watched it stream. Stored as `reasoning_content`, apart
            # from the reply, so it is shown on reload but never replayed.
            accumulated_reasoning: List[str] = []
            # Writes this turn gated for approval. Registered in the store only
            # after the assistant row commits, since each needs that row's id to
            # patch later — see the park-registration block below.
            parks_this_turn: List[ParkedWrite] = []
            # Writes the duplicate guard suppressed this turn. Registered
            # against the committed row alongside the parks, so their
            # `duplicate_of_pending` entries get corrected when the original
            # proposal resolves.
            dups_this_turn: List[_WriteDuplicateEvent] = []
            # DP-444: where the latest tool step's prose ends. A turn that
            # stops or errors keeps its steps; its reply is only the text
            # written after the last of them, since every step's own prose is
            # already on that step in the context. `stopped_span` is the loop's
            # live history, sealed only if the turn is stopped.
            reply_from = 0
            stopped_span: Optional[_StepBoundaryEvent] = None

            def _already_pending(write_call: Dict[str, Any]) -> Optional[str]:
                """Token of an identical proposal still awaiting the operator.

                Spans both scopes on purpose: parks made earlier in THIS turn
                (not yet in the store — they register only after the assistant
                row commits) and parks still live from earlier turns. The
                cross-turn case is the one that matters most: a continuation
                exists because something was decided, and the model re-reading
                its own still-pending siblings is exactly when it re-proposes.
                """
                identity = write_call_identity(write_call)
                for park in parks_this_turn:
                    if write_call_identity(park.write_call) == identity:
                        return park.token
                for park in self.confirmations.list_for(
                        ctx.user_identifier, ctx.persona_name):
                    if write_call_identity(park.write_call) == identity:
                        return park.token
                return None

            def _already_resolved(
                    write_call: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                """The decided twin of this proposal, if there is a recent one.

                Covers what `_already_pending` structurally cannot: on a
                continuation turn the park being resolved has already been
                taken, so it is in neither scope above — and that is the turn
                where the model is re-reading its own tool span and most likely
                to re-propose. Durable since DP-319, which is why this lookup
                can exist at all.

                CONTINUATION TURNS ONLY, and that scoping is the whole
                correctness argument. Unlike the pending guard, this one
                suppresses with no affordance at all: no park, no
                `PendingConfirmationEvent`, nothing on Discord or the portal.
                Left running on ordinary turns it would answer "restart that
                service again" — four minutes after the first restart hung —
                with "that already happened", silently, for fifteen minutes,
                breaking the property `user_guide.md` states for the pending
                guard ("a persona can legitimately propose the same action
                again later"). A continuation is the only turn nobody asked
                for, so it is the only turn where a re-proposal can be assumed
                to be the model re-reading itself rather than a human meaning
                it.
                """
                if continuation is None:
                    return None
                return self.confirmations.already_resolved(
                    (ctx.user_identifier, ctx.persona_name), write_call,
                )

            # Construct per-call so tests that swap `chat_system.text_engine`
            # post-init still see the new engine; ToolLoop is stateless. The
            # call budget is per persona (DP-428); the guard derives from it.
            tool_loop = ToolLoop(
                self.text_engine, self.tool_manager,
                max_tool_calls=ctx.persona.get_effective_max_tool_calls(),
            )
            try:
                async for ev in tool_loop.run(
                    persona=ctx.persona,
                    conversation_history=ctx.conversation_history,
                    params=params,
                    tools=ctx.tools_for_llm,
                    local_inference_config=ctx.local_inference_config,
                    image_url=ctx.image_url,
                    turn_tainted=ctx.turn_tainted,
                    initial_taint_sources=ctx.taint_sources,
                    pending_lookup=_already_pending,
                    resolved_lookup=_already_resolved,
                    channel=ctx.channel,
                ):
                    if isinstance(ev, _ApiPayloadEvent):
                        self.turn_persistence.store_api_request(
                            user_identifier, persona_name, ev.payload,
                            tools_for_llm=ctx.tools_for_llm if params_first_iter else None,
                            is_first_iteration=params_first_iter,
                        )
                        params_first_iter = False
                    elif isinstance(ev, (TokenEvent, ReasoningEvent)):
                        # A continue with open thinking gets it all as text;
                        # the target routes it back to reasoning (DP-447).
                        for out in target.route(ev) if target else [ev]:
                            if isinstance(out, TokenEvent):
                                accumulated_parts.append(out.delta)
                            else:
                                accumulated_reasoning.append(out.delta)
                            yield out
                    elif isinstance(ev, (ToolCallStartEvent, ToolCallResultEvent)):
                        yield ev
                    elif isinstance(ev, _StepBoundaryEvent):
                        reply_from = len(accumulated_parts)
                        stopped_span = ev
                    elif isinstance(ev, _ToolContextEvent):
                        tool_context_json = ev.tool_context_json
                        ctx.turn_tainted = ctx.turn_tainted or ev.turn_tainted
                    elif isinstance(ev, ToolDeferredEvent):
                        # DP-297: a deferred call, mid-turn. Hold it — the store
                        # registration needs the assistant row id that does not
                        # exist until this turn commits — but surface it now so
                        # an interactive client can render the affordance in
                        # stream order.
                        #
                        # This is where a deferral gets its coordinates, and
                        # they come from `ctx` — the turn that raised it — not
                        # from configuration. Every kind is bound here, so no
                        # kind ever needs to be told where to answer.
                        parks_this_turn.append(ParkedWrite(
                            token=ev.token,
                            write_call=ev.write_call,
                            audit_info=ev.audit_info,
                            confirmation_text=ev.confirmation_text,
                            user_identifier=ctx.user_identifier,
                            persona_name=ctx.persona_name,
                            channel=ctx.channel,
                            server_id=ctx.server_id,
                            kind=ev.kind,
                            turn_tainted=ev.turn_tainted,
                            taint_sources=list(ev.taint_sources),
                        ))
                        if ev.kind == DEFERRAL_KIND_APPROVAL:
                            # Only an approval has something for a human to
                            # decide. Emitting this for every kind would put an
                            # approve/deny affordance in front of the operator
                            # for a node job that nobody is being asked about,
                            # and clicking it would resolve the deferral early.
                            yield PendingConfirmationEvent(
                                text=ev.confirmation_text,
                                write_calls=[ev.write_call],
                                persona_name=ctx.persona_name,
                                token=ev.token,
                                audit_info=ev.audit_info,
                            )
                    elif isinstance(ev, _WriteDuplicateEvent):
                        # Suppressed by the pending-duplicate guard: no
                        # affordance, no audit row — but its history entry will
                        # need correcting when the original resolves.
                        dups_this_turn.append(ev)
                    elif isinstance(ev, ErrorEvent):
                        # The loop died mid-turn. Persist whatever tool calls it
                        # made first — otherwise the next turn shows the model
                        # its own prose with no trace of the call that failed,
                        # and it re-proposes or hallucinates the action.
                        if tool_context_json:
                            # An error only ends an iteration's model call,
                            # after every earlier step has its results, so all
                            # of this turn's gated writes are in that context.
                            self._commit_interrupted_turn(
                                persona_name, user_identifier, channel, server_id,
                                user_interaction_id, retry_assistant_id,
                                reply="".join(accumulated_parts[reply_from:]),
                                reasoning=join_reasoning(accumulated_reasoning),
                                tool_context_json=tool_context_json,
                                parks=parks_this_turn, dups=dups_this_turn,
                                tainted=ctx.turn_tainted,
                            )
                        yield ev
                        return
                    elif isinstance(ev, _LoopFinishedEvent):
                        for out in target.flush() if target else []:
                            accumulated_reasoning.append(out.delta)
                            yield out
                        final_text = target.reply(accumulated_parts) if target else ev.final_text
                        response_type = ev.response_type
                        tool_context_json = ev.tool_context_json
                        retain_text = ev.retain_text
                        ctx.turn_tainted = ev.turn_tainted
                        # Persist back to the conversation cache for stickiness
                        taint_key = (ctx.user_identifier, ctx.persona_name, ctx.channel, ctx.server_id)
                        self.request_builder.set_conversation_taint(taint_key, ev.turn_tainted)
            except asyncio.CancelledError:
                # Client disconnect / abort. Stopping is a normal way to end a
                # turn ("what it has is fine"), so keep everything it did: every
                # tool step, including the one in flight — its calls that
                # returned keep their results, the rest are sealed as cut off —
                # and the text written after the last step. Every gated write
                # received so far has its history entry in that span (the loop
                # appends it before yielding the park), so all of them stay
                # approvable. Then re-raise so the StreamingResponse aborts.
                tool_context_json, stopped_tainted = (
                    seal_stopped_span(stopped_span.history, stopped_span.start)
                    if stopped_span is not None else (tool_context_json, False)
                )
                # A continue (DP-447) keeps the row's original reply and
                # thinking in front of whatever it streamed before the stop.
                if target is not None:
                    accumulated_reasoning.extend(e.delta for e in target.flush())
                    stopped_reply = target.reply(accumulated_parts)
                    stopped_reasoning = target.reasoning(accumulated_reasoning)
                else:
                    stopped_reply = "".join(accumulated_parts[reply_from:])
                    stopped_reasoning = join_reasoning(accumulated_reasoning)
                self._commit_interrupted_turn(
                    persona_name, user_identifier, channel, server_id,
                    user_interaction_id, retry_assistant_id,
                    reply=stopped_reply,
                    reasoning=stopped_reasoning,
                    tool_context_json=tool_context_json,
                    parks=parks_this_turn, dups=dups_this_turn,
                    tainted=ctx.turn_tainted or stopped_tainted,
                    # DP-423 drops a retry's overwritten attempt. Not for a
                    # continue: its row is still the reply the operator kept,
                    # only longer, and the queued retain sends whatever it holds.
                    discard_retry=target is None,
                )
                raise

            # 4. Log/update assistant turn. Original text (including links)
            #    is preserved. Since DP-297 a gated write no longer diverts this
            #    into a separate park-only row: a turn that proposed writes still
            #    ends with real text, so it persists like any other turn and the
            #    proposals hang off that row's tool_context.
            turn_reasoning = target.reasoning(accumulated_reasoning) if target \
                else join_reasoning(accumulated_reasoning)
            assistant_id = self.turn_persistence.commit_or_update_assistant(
                persona_name=persona_name, user_identifier=user_identifier,
                channel=channel, server_id=server_id,
                final_text=final_text, response_type=response_type,
                user_interaction_id=user_interaction_id,
                retry_assistant_id=retry_assistant_id,
                tool_context_json=tool_context_json,
                reasoning_content=turn_reasoning,
            )
            self._register_parks(parks_this_turn, assistant_id)
            self._register_duplicates(dups_this_turn, assistant_id)

            # DP-113: retain assistant turn through the backend boundary.
            # Inherit ctx.turn_tainted so the untrusted bit reaches the
            # store when the LLM consumed attacker-influenced tool output.
            #
            # What is PERSISTED is the whole reply; what is EMBEDDED can be
            # less. `retain_text` is the loop's opt-out for machine-generated
            # text appended to a real answer — today only DP-335's tool-call
            # footer, which is ground truth for the reader but would become a
            # recallable "memory" of tool names and arguments if embedded.
            to_retain = retain_text if retain_text is not None else final_text
            retainable = bool(to_retain and to_retain.strip()) \
                and response_type == ResponseType.LLM_GENERATION
            if assistant_id is not None and retainable:
                # DP-423 / DP-495: queued, not retained — see the user-turn
                # note above. A retry re-queues its row: still waiting, the new
                # attempt simply replaces what will be sent; already in a sent
                # block, that block's document is rebuilt from the canonical
                # rows and replaced (DP-409), so the discarded attempt's facts
                # are deleted rather than kept beside the new ones.
                self.turn_persistence.queue_retain_safe(
                    interaction_id=assistant_id,
                    persona_name=persona_name, channel=channel,
                    untrusted=ctx.turn_tainted,
                    retain_text=to_retain if retain_text is not None else None,
                    source_content=final_text if retain_text is not None else None,
                )
            else:
                # DP-423: a retry that overwrote the row with an attempt that
                # is never retained (footer only, not an LLM reply) must not
                # leave the discarded attempt queued. A retried park keeps its
                # row's text (commit_or_update_assistant), so nothing was
                # written over it.
                self.turn_persistence.discard_overwritten_retry(
                    assistant_id, retry_assistant_id,
                    "" if response_type == ResponseType.PENDING_CONFIRMATION else final_text,
                )

            yield DoneEvent(
                text=final_text if final_text else "",
                response_type=response_type,
                assistant_id=assistant_id,
                user_interaction_id=user_interaction_id,
                reasoning=turn_reasoning,
                # No ephemeral chunk: since DP-297 the turn's own text is
                # persisted normally and each proposal carries its own token on
                # its PendingConfirmationEvent instead.
                ephemeral_chunk_id=None,
            )

    def _commit_interrupted_turn(
            self, persona_name: str, user_identifier: str, channel: str,
            server_id: Optional[str],
            user_interaction_id: Optional[int],
            retry_assistant_id: Optional[int],
            *,
            reply: str,
            reasoning: Optional[str],
            tool_context_json: Optional[str],
            parks: List[ParkedWrite],
            dups: List[_WriteDuplicateEvent],
            tainted: bool,
            discard_retry: bool = True,
    ) -> Optional[int]:
        """Persist a turn that ended early — errored or stopped (DP-444).

        One path for both, because both keep the same thing: the finished tool
        steps (`tool_context_json`, whose assistant entries already carry each
        step's prose) and the text after the last of them as the reply. Saving
        every streamed delta instead put each step's prose in the reply too,
        so the model was sent it twice and the portal showed it glued on.

        Gated writes are registered against the row like a finished turn's:
        each is still a real proposal whose `awaiting_human_approval` entry is
        in this row. The caller passes only the parks inside `tool_context_json`.
        The turn is never retained (DP-423 drops a retry it overwrote; a
        continue, `discard_retry=False`, keeps its row's queued retain).

        `tainted` is set like a finished turn's sticky taint, but only ever
        raised: the saved steps replay their tool results next turn, and an
        untrusted one must not come back unflagged (DP-113).
        """
        if tainted:
            self.request_builder.set_conversation_taint(
                (user_identifier, persona_name, channel, server_id), True,
            )
        row_id = self.turn_persistence.commit_or_update_assistant(
            persona_name=persona_name, user_identifier=user_identifier,
            channel=channel, server_id=server_id,
            final_text=reply,
            response_type=ResponseType.LLM_GENERATION,
            user_interaction_id=user_interaction_id,
            retry_assistant_id=retry_assistant_id,
            tool_context_json=tool_context_json,
            reasoning_content=reasoning,
        )
        if parks or dups:
            self._register_parks(parks, row_id)
            # After the parks: a duplicate can point at a park created earlier
            # in THIS turn, which only became findable by token on the line above.
            self._register_duplicates(dups, row_id)
        if discard_retry:
            self.turn_persistence.discard_overwritten_retry(
                row_id, retry_assistant_id, reply,
            )
        return row_id

    def _register_parks(self, parks: List[ParkedWrite],
                        assistant_id: Optional[int]) -> None:
        """Make this turn's gated writes resolvable, bound to the row that
        holds their `awaiting_human_approval` entries.

        Registration is deliberately deferred to here rather than done when the
        loop emits each park: `parked_assistant_id` is the row this turn is
        only now committing, and a park registered without it cannot be patched
        when it resolves — the operator would approve a write whose history
        entry says "pending" forever.

        The cost is a short window between the surface rendering an affordance
        (mid-stream) and the token becoming resolvable (here). A click inside it
        is refused with "no such pending action" and the operator clicks again;
        it fails closed and never executes the wrong thing.

        A `None` row id fails closed the same way, and for a stronger reason:
        without it there is nothing to patch when the write resolves, so
        registering anyway would let an operator approve an irreversible action
        whose only record — the `awaiting_human_approval` entry — was never
        committed. Dropping the park costs the operator a refused click; keeping
        it costs a write that happened and that history never mentions.
        """
        if assistant_id is None:
            logger.error(
                "Assistant row missing for %d gated write(s); dropping them "
                "rather than making them resolvable against no history entry. "
                "Tokens: %s", len(parks), [p.token for p in parks],
            )
            return
        for parked in parks:
            parked.parked_assistant_id = assistant_id
            self.confirmations.park(parked)

    def _register_duplicates(self, dups: List[_WriteDuplicateEvent],
                             assistant_id: Optional[int]) -> None:
        """Point each suppressed duplicate at the park it was folded into.

        Same deferral as `_register_parks`, and for the same reason: the row id
        does not exist until the turn commits. Without this the duplicate's
        `duplicate_of_pending` entry — which says the action is still awaiting
        the operator — would never be corrected once the original resolves.

        The target park may be in a DIFFERENT row than this one (a re-proposal
        usually arrives a turn later), so the reference is stored on the park
        rather than resolved by scanning this row.
        """
        if assistant_id is None:
            return
        for dup in dups:
            if dup.call_id is None:
                continue
            parked = self.confirmations.pending.get(dup.token)
            if parked is None:
                # Resolved between the guard firing and this turn committing.
                # Its entry is already stale, but there is nothing left to hang
                # the reference on — and the model was told the truth at the
                # time, which is the part that mattered.
                logger.debug(
                    "duplicate for token %s: park already resolved, "
                    "leaving its entry as-is", dup.token,
                )
                continue
            # Through the manager, not by appending to the list directly: the
            # reference has to reach the durable row too, or a restart reloads
            # the park without it and the duplicate's history entry keeps
            # claiming the action is still awaiting an operator forever.
            self.confirmations.note_duplicate_ref(
                parked, assistant_id, dup.call_id,
            )

    async def stream_response(
            self,
            persona_name: str,
            user_identifier: str,
            channel: str,
            message: str,
            *,
            is_retry: bool = False,
            server_id: Optional[str] = None,
            image_url: Optional[str] = None,
            history_limit: Optional[int] = None,
            user_display_name: Optional[str] = None,
            platform_message_id: Optional[str] = None,
            timestamp: Optional[datetime] = None,
            local_inference_config: Optional[Dict[str, Any]] = None,
            client_messages: Optional[List[Dict[str, Any]]] = None,
            origin: Optional[Origin] = None,
            continue_turn: Optional[ContinueTurn] = None,
            retry_row_id: Optional[int] = None,
    ) -> AsyncIterator[GenerationEvent]:
        """Portal-facing streaming entry. Yields TokenEvent /
        ToolCallStartEvent / ToolCallResultEvent / DoneEvent / ErrorEvent.
        Tool-enabled personas are supported as of tool_revamp_v1 — the
        ToolLoop interleaves tool lifecycle events with token deltas in a
        single linear stream.
        """
        # aclosing: if the consumer stops early (client disconnect, break),
        # tearing down this generator must propagate aclose() into the inner
        # _orchestrate so its turn_scope finally runs — a plain `async for`
        # delegation leaves the sub-generator suspended and leaks the scope.
        async with aclosing(self._orchestrate(
            persona_name=persona_name,
            user_identifier=user_identifier,
            channel=channel,
            message=message,
            is_retry=is_retry,
            server_id=server_id,
            image_url=image_url,
            history_limit=history_limit,
            user_display_name=user_display_name,
            platform_message_id=platform_message_id,
            timestamp=timestamp,
            local_inference_config=local_inference_config,
            client_messages=client_messages,
            origin=origin,
            continue_turn=continue_turn,
            retry_row_id=retry_row_id,
        )) as agen:
            async for ev in agen:
                yield ev

    async def generate_response(
            self,
            persona_name: str,
            user_identifier: str,
            channel: str,
            message: str,
            server_id: Optional[str] = None,
            image_url: Optional[str] = None,
            history_limit: Optional[int] = None,
            user_display_name: Optional[str] = None,
            platform_message_id: Optional[str] = None,
            timestamp: Optional[datetime] = None,
            local_inference_config: Optional[Dict[str, Any]] = None,
            origin: Optional[Origin] = None,
    ) -> Tuple[str, ResponseType, Optional[int], Optional[int]]:
        """Non-streaming surface — drains the orchestration kernel into the
        existing 4-tuple. Phase C made this a collect-stream wrapper so
        Discord/Gmail/agents share a single pipeline with the portal.
        """
        logger.warning(
            f"### ChatSystem.generate_response: Received message from {user_identifier} for {persona_name}"
        )
        final_text = ""
        response_type = ResponseType.DEV_COMMAND
        assistant_id: Optional[int] = None
        user_interaction_id: Optional[int] = None
        async with aclosing(self._orchestrate(
            persona_name=persona_name,
            user_identifier=user_identifier,
            channel=channel,
            message=message,
            server_id=server_id,
            image_url=image_url,
            history_limit=history_limit,
            user_display_name=user_display_name,
            platform_message_id=platform_message_id,
            timestamp=timestamp,
            local_inference_config=local_inference_config,
            origin=origin,
        )) as agen:
            async for ev in agen:
                if isinstance(ev, TokenEvent):
                    continue
                if isinstance(ev, DoneEvent):
                    # A reply that was only thinking (out of tokens mid-think)
                    # sends the thinking rather than nothing: these surfaces
                    # have no reasoning fold, and an empty reply is silence.
                    final_text = ev.text or ev.reasoning or ""
                    response_type = ev.response_type
                    assistant_id = ev.assistant_id
                    user_interaction_id = ev.user_interaction_id
                elif isinstance(ev, ErrorEvent):
                    final_text = ev.message
                    response_type = ResponseType.DEV_COMMAND
                    assistant_id = None
                    user_interaction_id = None
        return final_text, response_type, assistant_id, user_interaction_id

    async def stream_resolve_park(
            self, user_identifier: str, persona_name: str, token: str,
            approved: bool, *, note: Optional[str] = None,
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Approve or deny ONE gated write, then summarize (DP-297).

        Single entry point for every surface. The token is mandatory: with
        several writes resolvable per conversation, `(user, persona)` no longer
        identifies one. (It was optional before, on the reasoning that Discord
        keyed off a specific message so a stale token could not arise — true
        only while at most one park existed.)

        Sequence, and why it is this order:

        1. `take()` the park — synchronous, so exactly one caller can win it and
           a double-click cannot execute the write twice.
        2. Acquire the conversation lock, then drain. Whoever holds the lock
           folds in every decision that arrived while it waited, so a flurry of
           approvals yields one summary rather than N racing tool loops over the
           same history.
        3. Execute + patch history for each decision, in approval order.
        4. Run ONE continuation turn on the freshly-rebuilt history.
        """
        async with aclosing(self.stream_resolve_parks(
                user_identifier, persona_name, [(token, approved)], note=note,
        )) as agen:
            async for ev in agen:
                yield ev

    async def stream_resolve_parks(
            self, user_identifier: str, persona_name: str,
            decisions: Sequence[Tuple[str, bool]], *, note: Optional[str] = None,
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Approve or deny SEVERAL gated writes of one conversation as one batch,
        with one continuation reporting them all (DP-528).

        The portal queues the operator's clicks while a reply streams and sends
        them together when it ends. Sent one by one, each would be refused as
        busy behind the previous one's continuation, and each would run its own
        summary turn over the same history. This is `stream_resolve_deferrals`'
        batch (DP-517) for the approval kind: every token is claimed and checked
        exactly as a single resolve checks it (`_claim_approval`), then
        `_stream_settle_batch` queues all but the last before the drain that
        settles the last takes them all.

        A token that cannot be claimed (already answered, expired, another
        conversation's) is skipped; the rest still settle. Only when none can
        is its refusal the reply.
        """
        key = (user_identifier, persona_name)
        claimed: List[Decision] = []
        refusals: List[str] = []
        seen: Set[str] = set()
        for token, approved in decisions:
            if token in seen:
                continue
            seen.add(token)
            parked, refusal = self._claim_approval(token, key)
            if parked is None:
                refusals.append(refusal)
                continue
            claimed.append(Decision(park=parked, approved=approved, note=note))

        if not claimed:
            yield DoneEvent(
                text=" ".join(dict.fromkeys(refusals)) or "No such pending action.",
                response_type=ResponseType.DEV_COMMAND,
            )
            return

        # Some refused, some claimed: the continuation reports the refusals
        # alongside the outcomes, so a click that was dropped is said out loud.
        async with aclosing(self._stream_settle_batch(
                claimed, lambda d: self.confirmations.restore(d.park),
                unapplied=list(dict.fromkeys(refusals)))) as agen:
            async for ev in agen:
                yield ev

    def _claim_approval(
            self, token: str, key: ConversationKey,
    ) -> Tuple[Optional[ParkedWrite], str]:
        """Take the approval park `token` names for conversation `key`, or
        return None and the reason it may not be answered from here."""
        parked = self.confirmations.take(token)

        if parked is None:
            return None, "No such pending action — it was already resolved or it expired."

        if parked.key != key:
            # A token belonging to another conversation must not be resolvable
            # from this one even if the caller somehow knows the hex.
            self.confirmations.restore(parked)
            return None, "No such pending action."

        if parked.kind != DEFERRAL_KIND_APPROVAL:
            # An approve/deny click can only answer a deferral that asked a
            # human a question. Every other kind is answered by the authority
            # that owns the work, and `apply()` would execute the deferred call
            # a SECOND time here — the tool already ran, which is why it is
            # waiting on a job at all. `list_for` does not surface these, so
            # reaching this branch means a caller supplied a token by some other
            # route; it fails closed and restores the deferral.
            self.confirmations.restore(parked)
            logger.warning(
                "park %s: refusing an approve/deny on a %r deferral — that kind "
                "is resolved by its own authority, not by an operator click",
                token, parked.kind,
            )
            return None, "No such pending action."

        if self.confirmations.is_expired(parked):
            self.confirmations.expire(
                parked, PARK_STATUS_EXPIRED,
                "Operator answered after the TTL had passed",
            )
            name = parked.write_call.get("name")
            what = f"That action ({name})" if name else "That action"
            return None, f"{what} expired before it was reviewed."

        if parked.persona_name not in self.personas:
            # Same restore as the wrong-conversation branch above: `take()` has
            # already removed it, and dropping it here would destroy both the
            # proposal and the operator's decision with no audit trail, leaving
            # its history entry reading `awaiting_human_approval` forever with
            # no park left for the duplicate guard to match against.
            self.confirmations.restore(parked)
            return None, "Error: Persona not found."

        return parked, ""

    async def stream_resolve_deferral(
            self, token: str, *, kind: str, status: str, result: Any,
            note: Optional[str] = None,
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Settle a non-approval deferral, then summarize (DP-345).

        The twin of `stream_resolve_park` for the kinds whose answer comes from
        an authority rather than a human: a node job finishing, an agent
        emitting `done`. Everything after the claim is literally the same code —
        see `_stream_settle` — because folding, patching and continuing were
        never approval-specific, and rebuilding them per subsystem is what this
        ticket exists to undo.

        Addressed by TOKEN, like every other kind. The authority is not handed
        some identifier of its own that we then have to map back: derpr mints
        the park token and passes that same string outward as the job id, so
        the thing the node names in its callback IS the park. A second
        namespace plus an index to join it was state this call already had.

        `kind` is what the CALLER EXPECTS to be answering, not a lookup key —
        the claim is `take(token)` and the kind is checked against the row
        afterwards. Both directions fail closed, because a token that resolves
        the wrong mechanism is the failure this whole ticket is about:

        * an `approval` park reached here would execute a human-gated write
          with nobody in the loop;
        * a mismatch against `kind` means the caller believes it is answering
          a different authority than the one that parked this, so its `status`
          and `result` describe some other piece of work.

        Both restore the park rather than dropping it, exactly as the persona
        check below does.

        `status` and `result` are the *re-read* outcome, per DP-343's rule that
        the trigger carries an identifier and never facts: the caller asks the
        authority what happened and passes that in. Nothing here trusts the
        ping's own payload.
        """
        async with aclosing(self.stream_resolve_deferrals(
                [token], kind=kind, status=status, result=result, note=note)) as agen:
            async for ev in agen:
                yield ev

    async def stream_resolve_deferrals(
            self, tokens: List[str], *, kind: str, status: str, result: Any,
            note: Optional[str] = None,
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Settle several deferrals of one kind and one conversation as ONE
        batch: one continuation reports them all (DP-517).

        `_stream_settle`'s lock folds only what is already queued when it
        drains, and claiming a park never suspends, so separate concurrent
        resolves of one conversation's parks are folded or not depending on
        scheduling. A turn whose `codr_shell` and `copy_to_codr` both found
        codr busy then got two continuations, each told its call had not run.
        Here every claimed park but the last is queued first, so the drain
        that settles the last takes them all.

        Each token is claimed and checked exactly as `stream_resolve_deferral`
        does (`_claim_deferral`). A park from another conversation than the
        first claimed is restored, not settled: its decision would sit in a
        queue no drain of this conversation reads."""
        async with aclosing(self.stream_settle_deferrals(
                {t: (status, result) for t in tokens}, kind=kind, note=note)) as agen:
            async for ev in agen:
                yield ev

    async def stream_settle_deferrals(
            self, fresh: Dict[str, Tuple[str, Any]], *, kind: str,
            owed: Sequence[str] = (), note: Optional[str] = None,
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Settle one conversation's deferrals of `kind` as ONE batch with ONE
        continuation (DP-517, DP-518): `fresh` maps each pending token to its
        own (status, result), claimed as `stream_resolve_deferral` does;
        `owed` names settled ones whose continuation is still owed
        (`stream_resume_continuations`). Folding both is the point: settled
        separately, a retry and a new result of one conversation each ran a
        turn, and the second turn was told only half of what happened.

        A decision from another conversation than the first is put back:
        a fresh one restored pending, an owed one owed again."""
        decisions = [Decision(park=p, approved=True, note=note,
                              result=copy.deepcopy(fresh[p.token][1]), outcome_status=fresh[p.token][0])
                     for p in (self._claim_deferral(t, kind) for t in fresh) if p is not None]
        decisions += [d for d in (self.confirmations.take_owed(t, kind) for t in owed) if d is not None]

        def put_back(d: Decision) -> None:
            if d.settled:
                self.confirmations.owe_continuations([d])
            else:
                self.confirmations.restore(d.park)
            logger.error("deferral %s (%s): not in the batch's conversation; put back",
                         d.park.token, kind)

        async with aclosing(self._stream_settle_batch(decisions, put_back)) as agen:
            async for ev in agen:
                yield ev

    async def stream_resume_continuations(
            self, tokens: List[str], *, kind: str,
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Run the continuation turn these settled deferrals still owe (DP-518).

        Each was settled already — its result is in history and its row is
        `resolved` — but the turn reporting it errored, was cut off, or died
        with the process (`ConfirmationManager.owed_of_kind`). Nothing is
        claimed or applied again: the decisions go through `_stream_settle`
        marked `settled`, so they fold with anything else queued for the
        conversation and get ONE continuation, exactly as a fresh settle does,
        and the mark is closed only when that turn completes.

        Only `CONTINUATION_RETRIED_KINDS` are ever owed, so this cannot reach
        an approval. One conversation per call, like `stream_resolve_deferrals`:
        a token from another one is put back, owed as before."""
        async with aclosing(self.stream_settle_deferrals({}, kind=kind, owed=tokens)) as agen:
            async for ev in agen:
                yield ev

    async def _stream_settle_batch(
            self, decisions: List[Decision], put_back: Callable[[Decision], None],
            *, unapplied: Sequence[str] = (),
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Settle `decisions` of one conversation as ONE batch: every one but
        the last is queued before the drain that settles the last takes them
        all (see `stream_resolve_deferrals`). A decision from another
        conversation than the first is handed to `put_back` instead."""
        if not decisions:
            return
        key = decisions[0].park.key
        group = [d for d in decisions if d.park.key == key]
        for d in decisions:
            if d.park.key != key:
                put_back(d)
        async with aclosing(self._stream_settle(
                group[-1], siblings=group[:-1], put_back=put_back,
                unapplied=unapplied)) as agen:
            async for ev in agen:
                yield ev

    def _claim_deferral(self, token: str, kind: str) -> Optional[ParkedWrite]:
        """Take the park `token` names if a deferral of `kind` may settle it,
        else None (restored when it may not; see `stream_resolve_deferral`)."""
        parked = self.confirmations.take(token)
        if parked is None:
            # Already settled (the node retries its ping ~6s apart), expired, or
            # never registered. Not an error, and deliberately silent: there is
            # no conversation to interrupt with a message about a job the model
            # has already been told about.
            logger.info(
                "deferral %s (%s): nothing pending to settle — already "
                "resolved, expired, or never registered", token, kind,
            )
            return None

        if parked.kind == DEFERRAL_KIND_APPROVAL:
            # The mirror of `stream_resolve_park`'s non-approval refusal, and
            # the more dangerous half: an approval park gates an irreversible
            # write behind a human, and settling it here would run it on an
            # authority's say-so with no human having decided anything.
            self.confirmations.restore(parked)
            logger.error(
                "deferral %s: refusing to settle an approval park as a %r "
                "deferral — a gated write is answered by a human, never by an "
                "authority ping", token, kind,
            )
            return None

        if parked.kind != kind:
            # The caller is answering a different authority than the one that
            # parked this, so its `status` and `result` are about other work.
            self.confirmations.restore(parked)
            logger.error(
                "deferral %s: caller expected kind %r but the park is %r; "
                "leaving it pending rather than settling it with another "
                "authority's outcome", token, kind, parked.kind,
            )
            return None

        if parked.persona_name not in self.personas:
            # Restored rather than dropped, exactly as the approval path does:
            # the work really happened, and discarding the deferral would leave
            # its history entry reading `awaiting:<kind>` forever with nothing
            # left to patch it.
            self.confirmations.restore(parked)
            logger.error(
                "deferral %s (%s): persona %r no longer exists; leaving it "
                "pending rather than settling into nowhere",
                token, kind, parked.persona_name,
            )
            return None

        return parked

    async def _stream_settle(
            self, decision: Decision, *, siblings: Sequence[Decision] = (),
            put_back: Optional[Callable[[Decision], None]] = None,
            unapplied: Sequence[str] = (),
    ) -> AsyncGenerator[GenerationEvent, None]:
        """Fold, apply and continue — the half of a resolve that has no kind.

        Split out of `stream_resolve_park` when DP-345 gave the store a second
        kind. Both entry points reach here holding a park they have already
        claimed, and from this point on nothing cares which external event did
        the claiming: the per-conversation lock folds whatever else arrived, each
        decision is applied in isolation, and exactly one continuation turn
        reports the batch.

        Folding across kinds is the part that comes free. A node-job ping that
        lands while an operator is approving something in the same conversation
        joins that batch instead of racing a second tool loop over the same
        history — which the two re-derived wake paths could not do, because they
        entered through `generate_response` and never touched this lock.
        """
        parked = decision.park
        key = parked.key
        mine = [*siblings, decision]
        for d in mine:
            self.confirmations.enqueue(d)

        applied: List[Decision] = []
        lock = await self._acquire_or_put_back(key, mine, put_back)
        try:
            batch = self.confirmations.drain(key)
            if not batch:
                # A continuation that held the lock before us already folded
                # this decision in and acted on it. Nothing left to do.
                return

            # Re-drain after each round. Acquiring an uncontended asyncio.Lock
            # does not suspend, so the winner of a race gets here before the
            # loser has even enqueued — draining once would leave the loser to
            # run a second continuation over the same history. Looping until
            # the queue is empty is what actually folds a flurry of approvals
            # into one summary.
            failed: List[str] = []
            try:
                await self._apply_folded(key, batch, applied, failed)
            except BaseException:
                # DP-518: cancelled mid-batch (an approval's `apply` awaits its
                # tool). What was already applied is settled with no
                # continuation run; without this its owed mark lived only in
                # the DB, invisible to the poller until the next boot.
                self.confirmations.owe_continuations(applied)
                raise

            if failed and not any(d.patched or d.settled for d in applied):
                # Nothing survived — there is no outcome for a continuation to
                # report, so say so directly rather than asking the model to
                # summarize an empty result set. No continuation will run, so
                # none is owed either (DP-518).
                self.confirmations.close_continuations(applied)
                yield ErrorEvent(
                    message="Error processing the confirmed action"
                            f"{'s' if len(failed) > 1 else ''}: "
                            f"{', '.join(failed)}.",
                )
                return

            async with aclosing(self._run_continuation(
                    parked, applied, unapplied=unapplied)) as agen:
                async for ev in agen:
                    yield ev
        finally:
            lock.release()

    async def _acquire_or_put_back(
            self, key: ConversationKey, mine: Sequence[Decision],
            put_back: Optional[Callable[[Decision], None]],
    ) -> asyncio.Lock:
        """Take `key`'s settle lock for the decisions `mine` just queued.

        Stopped while another settle holds it, whatever of `mine` that settle
        has not drained would sit in the queue with its park already taken,
        until some later settle in this conversation applied it unannounced —
        or a restart lost it. Those are put back as they were (DP-528)."""
        lock = self.confirmations.lock_for(key)
        try:
            await lock.acquire()
        except BaseException:
            restore = put_back or (lambda d: self.confirmations.restore(d.park))
            for d in self.confirmations.unqueue(key, mine):
                restore(d)
            raise
        return lock

    async def _apply_folded(self, key: ConversationKey, batch: List[Decision],
                            applied: List[Decision], failed: List[str]) -> None:
        """Apply `batch` and everything drained for `key` after it, appending
        each decision to `applied` (and the name of each that raised to
        `failed`) as it goes, so a caller cut off mid-batch still knows what
        was settled."""
        while batch:
            # `queued`, not `decision`: this loop settles everything the
            # drain folded in, which is not necessarily the decision this
            # call arrived with — and shadowing the parameter here made the
            # continuation's coordinates look like they came from whichever
            # park happened to be last in the batch.
            for queued in batch:
                if queued.settled:
                    # DP-518: applied by an earlier settle whose
                    # continuation did not complete. Applying it again
                    # would re-patch history and, for a kind whose work
                    # ran elsewhere, re-record it; only the turn is owed.
                    applied.append(queued)
                    continue
                # Isolated per decision. A single try around the whole loop
                # abandoned every un-applied sibling: drain() had already
                # popped them from _queued and take() had already removed
                # their parks, so they existed in no structure at all and
                # the operator's approval simply evaporated. One decision
                # that cannot be applied must not silently discard the rest.
                try:
                    await self.confirmations.apply(queued)
                except Exception as e:
                    err_id, _ = format_internal_error(
                        e, scrub=get_scrubber().scrub,
                    )
                    logger.error(
                        f"[err {err_id}] Error settling a "
                        f"{queued.park.kind} deferral for "
                        f"{queued.park.user_identifier}: {e}", exc_info=True,
                    )
                    queued.patched = False
                    failed.append(
                        queued.park.write_call.get("name") or "action")
                applied.append(queued)
            batch = self.confirmations.drain(key)

    async def _run_continuation(
            self, parked: ParkedWrite, applied: List[Decision],
            *, unapplied: Sequence[str] = (),
    ) -> AsyncGenerator[GenerationEvent, None]:
        """The ONE continuation turn reporting `applied`, in `parked`'s
        conversation.

        DP-518: a retried kind's continuation is owed until this turn
        completes, i.e. reaches its `DoneEvent` (the turn's row is committed by
        then). The mark is closed BEFORE that event goes up, so a consumer that
        stops reading at it cannot leave a finished turn owed. Anything else —
        an `ErrorEvent` (the model server down), an exception, a cancel, the
        process dying — leaves it owed, and the kind's authority asks again
        (`stream_resume_continuations`), except an `ErrorEvent` that is not
        `retryable`: that turn would fail the same way again, so it closes
        the mark too. What can repeat is only a turn that
        did not finish; its saved steps (DP-444) are in the history the next
        try reads."""
        completed = False
        try:
            # Every coordinate comes off the park — the turn that raised the
            # deferral — and none from configuration. That is the DP-345
            # invariant: a resume that has to be told where to answer is one
            # whose originating turn was thrown away.
            async with aclosing(self._orchestrate(
                persona_name=parked.persona_name,
                user_identifier=parked.user_identifier,
                channel=parked.channel,
                message=_render_resolution_nudge(applied, unapplied),
                server_id=parked.server_id,
                continuation=_ContinuationState(batch=applied),
            )) as agen:
                async for ev in agen:
                    if isinstance(ev, DoneEvent) and not completed:
                        completed = True
                        self.confirmations.close_continuations(applied)
                    elif isinstance(ev, ErrorEvent) and not ev.retryable and not completed:
                        # The same turn would fail the same way (a refused
                        # request, DERPR's own bug): asking again only
                        # repeats it, every backoff, for the row's lifetime.
                        completed = True
                        self.confirmations.close_continuations(applied)
                        logger.error("continuation for %s failed for good; not owed again: %s",
                                     ", ".join(d.park.token for d in applied), ev.message)
                    yield ev
        finally:
            if not completed:
                self.confirmations.owe_continuations(applied)

    async def resolve_park(
            self, user_identifier: str, persona_name: str, token: str,
            approved: bool, *, note: Optional[str] = None,
    ) -> Tuple[str, ResponseType, Optional[int], Optional[int]]:
        """Non-streaming resolve — drains `stream_resolve_park` into the
        4-tuple Discord expects.
        """
        final_text = ""
        response_type = ResponseType.DEV_COMMAND
        assistant_id: Optional[int] = None
        async with aclosing(self.stream_resolve_park(
            user_identifier, persona_name, token, approved, note=note,
        )) as agen:
            async for ev in agen:
                if isinstance(ev, (TokenEvent, ToolCallStartEvent,
                                   ToolCallResultEvent, PendingConfirmationEvent)):
                    continue
                if isinstance(ev, DoneEvent):
                    final_text = ev.text
                    response_type = ev.response_type
                    assistant_id = ev.assistant_id
                elif isinstance(ev, ErrorEvent):
                    final_text = ev.message
                    response_type = ResponseType.DEV_COMMAND
                    assistant_id = None
        return final_text, response_type, assistant_id, None

    async def provision_persona_memory(self, name: str) -> bool:
        """Provision the Hindsight memory bank for a specific persona.
        Returns whether the bank exists (ensured); a failed patch afterwards
        only logs, as before."""
        from src.memory.backend import HindsightBackend
        if not isinstance(self.memory_backend, HindsightBackend):
            return False
        backend: HindsightBackend = self.memory_backend
        if name not in self.personas:
            return False
        persona = self.personas[name]
        if not persona.get_long_term_memory():
            return False

        try:
            # retain_mission / reflect_mission are honoured only at bank
            # CREATION (ensure_bank → acreate_bank, 409-noop if it exists);
            # observations_mission / enable_observations are seeded here too.
            # DP-255.
            await backend.ensure_bank(
                bank_id=name,
                retain_mission=persona.get_retain_mission(),
                reflect_mission=persona.get_reflect_mission(),
                enable_observations=persona.get_enable_observations(),
                observations_mission=persona.get_observations_mission(),
            )
        except Exception as e:
            logger.warning(f"Could not ensure Hindsight bank for {name}: {e}")
            return False

        await self._patch_retain_chunk_size(backend, name)

        # disposition is LIVE-patchable (apatch_bank_config) so it applies to
        # existing banks without a rebuild, unlike the retain mission. DP-255.
        disposition = persona.get_disposition()
        if not disposition:
            return True
        patch = {f"disposition_{k}": v for k, v in disposition.items()}
        try:
            await backend._get_client().apatch_bank_config(name, patch)
        except Exception as e:
            logger.warning(f"Could not patch disposition for Hindsight bank {name}: {e}")
        return True

    def memory_persona_names(self) -> List[str]:
        """Personas that own a Hindsight bank: long-term memory on. Startup
        provisions these, and a memory rebuild (DP-506) rebuilds these."""
        return [n for n, p in self.personas.items() if p.get_long_term_memory()]

    async def rebuild_persona_memory(
        self, name: str, progress: Optional[Callable[[Dict[str, int]], None]] = None,
    ) -> Dict[str, int]:
        """Purge a persona's Hindsight bank and send its chat history back (DP-506).

        The bank is deleted outright and provisioned again as at startup.
        History goes back through the DP-495 block path, never around it:
        every block on record is sent again (`TurnPersistence.resend_block`),
        and turns no block ever held (from before DP-495) are adopted into
        blocks when they sit below their scope's window start, or queued for
        the next cut when they are still in the prompt. Scopes resolve through
        the persona's current memory mode, as the idle sweep does.

        Returns counts: `blocks` sent, `queued` (left to the regular flush),
        `adopted` blocks, `pending` turns queued in the window. Raises
        RuntimeError when Hindsight is not the backend or stops answering.
        """
        from src.memory.backend import HindsightBackend
        from src.memory.backend.hindsight import HindsightAPIError
        backend = self.memory_backend
        if not isinstance(backend, HindsightBackend):
            raise RuntimeError("memory backend is not Hindsight")
        persona = self.personas.get(name)
        if persona is None or not persona.get_long_term_memory():
            raise RuntimeError(f"persona {name!r} has no long-term memory")
        counts = {"blocks": 0, "queued": 0, "adopted": 0, "pending": 0, "total": 0}

        def report() -> None:
            if progress is not None:
                progress(dict(counts))

        try:
            await backend.delete_bank(name)
        except HindsightAPIError as e:
            if e.status_code != 404:  # a bank never created is already empty
                raise
        # The bank is gone: so is what the ingest_path cache says it holds.
        IngestPathHandler.forget_bank(INGEST_CACHE_DIR, name)
        if not await self.provision_persona_memory(name):
            # Sending now would land in a bank Hindsight creates on the fly
            # with its defaults (no missions, default chunk size).
            raise RuntimeError(
                f"Hindsight bank {name!r} could not be created again; nothing was "
                "resent — run the rebuild again once Hindsight accepts it"
            )

        counts["adopted"], counts["pending"] = await self._adopt_unretained(persona)

        blocks = self.memory_manager.retain_blocks(statuses=("queued", "sent", "done", "failed"),
                                  persona_name=name)
        counts["total"] = len(blocks)
        report()
        for block in blocks:
            outcome = await self.turn_persistence.resend_block(block)
            if outcome == "unreachable":
                raise RuntimeError(
                    f"Hindsight stopped answering at block {block['block_id']} "
                    f"({counts['blocks']} of {counts['total']} sent); run the rebuild "
                    "again once it is back"
                )
            counts["blocks" if outcome == "sent" else "queued"] += 1
            report()
        self.turn_persistence.schedule_flush()
        return counts

    async def _adopt_unretained(self, persona: Persona) -> Tuple[int, int]:
        """Give a rebuild's turns that no block ever held (from before DP-495)
        their place in the block path, scoped by the persona's current memory
        mode as the idle sweep does: below the window start, into adopted
        blocks of REBUILD_BLOCK_TURNS; inside it, queued for the next cut.
        Returns (blocks adopted, turns queued)."""
        mm = self.memory_manager
        name = persona.get_name()
        mode = persona.get_memory_mode()
        legacy = legacy_window(persona.get_base_history_messages())
        by_scope: Dict[str, Tuple[RetainScope, List[Dict[str, Any]]]] = {}
        for row in mm.unretained_turns(name):
            sc = retain_scope(mode, persona_name=name, channel=row["channel"],
                              user_identifier=row["user_identifier"],
                              server_id=row["server_id"], legacy=legacy)
            by_scope.setdefault(sc.key, (sc, []))[1].append(row)
        adopted = queued = 0
        for sc, rows in by_scope.values():
            start, _ = mm.retain_window(sc)
            below = [r["interaction_id"] for r in rows if r["interaction_id"] < start]
            inside = [r["interaction_id"] for r in rows if r["interaction_id"] >= start]
            mm.queue_unretained(inside)
            queued += len(inside)
            for i in range(0, len(below), REBUILD_BLOCK_TURNS):
                if mm.adopt_retain_block(sc, below[i:i + REBUILD_BLOCK_TURNS]) is not None:
                    adopted += 1
            await asyncio.sleep(0)
        return adopted, queued

    @staticmethod
    async def _patch_retain_chunk_size(backend: Any, name: str) -> None:
        """DP-495: chat blocks are sent whole, so the bank should extract them
        in as few chunks as its extractor allows. Live-patchable, so it
        reaches existing banks. Hindsight refuses a chunk size not below its
        server's RETAIN_MAX_COMPLETION_TOKENS; the bank then keeps its
        current size (derpr still splits blocks at this size itself)."""
        try:
            await backend._get_client().apatch_bank_config(
                name, {"retain_chunk_size": HINDSIGHT_RETAIN_CHUNK_SIZE},
            )
        except Exception as e:
            logger.warning(
                f"Could not set retain_chunk_size={HINDSIGHT_RETAIN_CHUNK_SIZE} for "
                f"Hindsight bank {name}: {e}"
            )

    async def retain_maintenance(self, now: Optional[datetime] = None, *,
                                 sweep: bool = True,
                                 since: Optional[datetime] = None) -> None:
        """One pass of block-retain upkeep (DP-495): the idle sweep (when
        `sweep`; `since` as in `idle_retain_sweep`), then send queued blocks
        and poll sent ones."""
        if sweep:
            try:
                await self.idle_retain_sweep(now, since=since)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"Idle retain sweep failed: {e}")
        await self.turn_persistence.flush_blocks()
        await self.turn_persistence.poll_blocks()

    async def idle_retain_sweep(self, now: Optional[datetime] = None, *,
                                since: Optional[datetime] = None) -> None:
        """Trim and retain conversations that went quiet (DP-495).

        48 h idle: the same block cut a new message triggers, down to about
        50 % (nothing below it). 72 h idle: everything still unsent goes as
        one final block, and stays in the prompt. Scopes are every window on
        record plus every scope with turns queued in no block (turns from
        before DP-495), resolved through the persona's current memory mode.

        `since` (the previous sweep) limits the work to scopes whose 48 h or
        72 h mark fell after it: a conversation idle for months is not
        re-planned every pass. None (the boot pass) checks every scope. A
        scope with unsent turns in no block always gets its 72 h check.
        """
        now = now or datetime.now(timezone.utc)
        mm = self.request_builder.memory_manager
        scopes: Dict[Tuple[str, str], RetainScope] = {}
        for w in mm.retain_windows():
            sc = scope_from_row(w)
            scopes[(sc.persona_name, sc.key)] = sc
        unsent: Set[Tuple[str, str]] = set()
        for o in mm.unblocked_retain_origins():
            p = self.personas.get(o["persona_name"])
            sc = retain_scope(
                p.get_memory_mode() if p else MemoryMode.CHANNEL_ISOLATED,
                persona_name=o["persona_name"], channel=o["channel"],
                user_identifier=o["user_identifier"], server_id=o["server_id"],
                legacy=legacy_window(p.get_base_history_messages()) if p
                else RETAIN_LEGACY_WINDOW,
            )
            scopes.setdefault((sc.persona_name, sc.key), sc)
            unsent.add((sc.persona_name, sc.key))

        def crossed(last: datetime, after: float) -> bool:
            mark = last + timedelta(seconds=after)
            return mark <= now and (since is None or mark > since)

        for key, sc in scopes.items():
            # The work below is synchronous (DB reads, token counting): yield
            # between scopes so a long pass — the boot pass checks every
            # scope — never holds the event loop for its whole length.
            await asyncio.sleep(0)
            # Per scope: the caller advances `since` after this pass, so a
            # failure that aborted the loop would skip every later scope's
            # mark for good.
            try:
                last = mm.scope_last_activity(sc)
                if last is None:
                    continue
                if crossed(last, RETAIN_IDLE_TRIM_SECONDS):
                    persona = self.personas.get(sc.persona_name)
                    if persona is not None:
                        self.request_builder.idle_trim(persona, sc)
                final_due = last + timedelta(seconds=RETAIN_IDLE_FINAL_SECONDS) <= now
                if final_due and (crossed(last, RETAIN_IDLE_FINAL_SECONDS) or key in unsent):
                    mm.final_retain_block(sc, now)
            except Exception as e:  # noqa: BLE001 — one scope never stops the sweep
                logger.warning(f"Idle retain sweep failed for {sc.persona_name}:{sc.key}: {e}")

    async def run_retain_maintenance(self) -> None:
        """The retain upkeep loop (DP-495), hosted by AppManager. Its first
        pass runs at once — the boot pass that picks up blocks a restart
        interrupted and conversations that went quiet while the process was
        down; then block sends and polls every
        RETAIN_MAINTENANCE_INTERVAL_SECONDS and the idle sweep every
        RETAIN_IDLE_SWEEP_SECONDS."""
        last_sweep: Optional[datetime] = None
        while not self._retain_stop.is_set():
            now = datetime.now(timezone.utc)
            sweep = last_sweep is None or \
                (now - last_sweep).total_seconds() >= RETAIN_IDLE_SWEEP_SECONDS
            try:
                await self.retain_maintenance(now, sweep=sweep, since=last_sweep)
            except Exception as e:  # noqa: BLE001 — the loop must not die
                logger.warning(f"Retain maintenance pass failed: {e}")
            if sweep:
                last_sweep = now
            try:
                await asyncio.wait_for(self._retain_stop.wait(),
                                       timeout=RETAIN_MAINTENANCE_INTERVAL_SECONDS)
            except asyncio.TimeoutError:
                pass

    def stop_retain_maintenance(self) -> None:
        self._retain_stop.set()

    async def startup(self) -> None:
        """Post-init async startup tasks (e.g. Hindsight memory bank provisioning)."""
        from src.memory.backend import HindsightBackend
        if not isinstance(self.memory_backend, HindsightBackend):
            return
        # Only personas that converse with users get a bank; system personas
        # (model_selector, triage_*, etc.) are single-shot pipeline workers
        # with no accumulating chat history — provisioning would just create
        # empty banks. Gate on `long_term_memory`.
        targets = self.memory_persona_names()
        if not targets:
            return
        logger.info(f"Initializing Hindsight memory banks for {len(targets)} persona(s)...")

        await asyncio.gather(*(self.provision_persona_memory(n) for n in targets))
