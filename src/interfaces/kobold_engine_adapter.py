# src/interfaces/kobold_engine_adapter.py
#
# SECURITY: CodeQL py/stack-trace-exposure is suppressed for this file because
# the kobold web UI is internal-only and tracebacks in responses aid debugging.
# See memory/project/decisions/security/2026-05-27-kobold-stack-trace-exposure.md for rationale.
# If this UI ever becomes externally accessible, re-enable the rule (un-dismiss
# the alerts in GitHub code scanning) and scrub tracebacks from all responses.

import contextlib
import json
import logging
import mimetypes
import os
import re
import secrets
import time

from src.request_builder import PORTAL_MERGED_MODES, AssembledRequest, ContinueTurn

# On Windows, mimetypes seeds from the registry, where `.js` is frequently
# mapped to `text/plain`. Starlette's StaticFiles uses mimetypes.guess_type, so
# the bespoke UI bundle would be served as text/plain and browsers refuse to
# execute the ES module (strict MIME checking) → blank /derpr page. Force the
# correct types at import so the SPA mounts regardless of the host registry.
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("text/css", ".css")
from typing import (
    TYPE_CHECKING, Any, AsyncGenerator, AsyncIterator, Awaitable, Callable,
    Dict, Optional, List, Set, Tuple,
)
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from fastapi import Body, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import httpx
import uvicorn
import asyncio

from config import global_config
from src.chat_system import (
    ChatSystem, DoneEvent, ErrorEvent, GenerationEvent,
    PendingConfirmationEvent, ReasoningEvent, ResponseType, TokenEvent, ToolCallResultEvent,
    ToolCallStartEvent,
)
from src.interfaces import infra_panel, skills_panel
from src.interfaces.memory_rebuild import CONFIRM_PHRASE, MemoryRebuildJob
from src.interfaces.http_protocol import GuardedH11Protocol
from src.interfaces.transcript import build_transcript
from src.interfaces.turn_runs import ReplayGone, TurnRuns
from src.memory.date_extraction import LlmTagger, resolve_ingest_anchor
from src.memory.lite_save import (
    NotALiteSave, export_time_from_filename, parse_lite_save,
)
from src.origin import Origin
from src.proxmox.taskboard import start_taskboard
from src.security.scrubber import get_scrubber
from src.engine.providers import local_backend
from src.engine.providers.local import local_base_url
from src.engine.providers.opencode import channel_ticket, ticket_channel
from src.stagr.codr_ticket import ticket_titles
from src.generation_params import CHAT_TEMPLATE_THINKING, THINKING_LEVELS
from src.personas.store import save_personas_to_file
from src.skills import library as skill_library
from src.skills.delivery import skill_delivery
from src.skills.errors import SkillError
from src.tool_policy import declares_irreversible, default_tool_state, is_automatic
from src.utils.timeutil import iso_utc
from src.interfaces._persona_patch import (
    _KNOWN_PATCH_KEYS_ENGINE as _KNOWN_PATCH_KEYS,
    apply_persona_patch_body,
    get_kobold_extras_for_get,
    rejection_reasons,
)
from src.persona_fields import field_constraints

if TYPE_CHECKING:
    from src.confirmations import ConfirmationManager
    from src.memory.memory_manager import MemoryManager
    from src.memory.backend.base import MemoryBackend
    from src.message_handler import BotLogic
    from src.persona import Persona
    from src.tools.mcp_bridge import McpBridge
    from src.tools.tool_manager import ToolManager

logger = logging.getLogger(__name__)

# Persona names are the routing key and a single dev-command token (the
# `<persona> <command>` surface splits on whitespace), so a new persona's name
# must be a single lowercase [a-z0-9_-] token. Enforced on POST /personas.
_VALID_PERSONA_NAME = re.compile(r"[a-z0-9_-]+")

#: DP-343: the injected node-job completion handler — a job id in, a small
#: outcome dict out. A plain callable for the same reason `LlmTagger` is one:
#: this interface must not import `src.huggingface` to learn what wakes a
#: persona, and the composition root is what knows whether anything does.
JobCompletionHandler = Callable[[str], Awaitable[Dict[str, Any]]]

#: Longest job id the completion route will forward. The node's own gate is
#: 64 characters; this is a cheap upper bound on what a stranger can make derpr
#: put in a log line before the handler's own regex rejects it.
_MAX_JOB_ID = 128


# Deadline for the statusline's own upstream calls. These are polled once a
# second and are pure telemetry, so a backend that accepts the connection and
# then never answers (hung GPU host) must fail fast rather than occupy the poll
# forever — see useKoboldPerf for what an unbounded wait does to the loop.
_PERF_TIMEOUT_S = 5.0


#: Strata `finish` → KCPP `stop_reason` (0 out of tokens, 1 EOS, 2 stop
#: sequence, 3 aborted). A stop sequence and EOS both report "stop" on Strata.
_STRATA_FINISH_TO_STOP_REASON = {"length": 0, "stop": 1, "tool_calls": 1}


#: Build inputs whose change means dist/ must be rebuilt (DP-436).
_PORTAL_BUILD_INPUTS = ("src", "index.html", "package.json", "vite.config.ts")


def _warn_if_portal_stale(ui_root: str, index_html: str) -> bool:
    """Log a warning when a portal build input is newer than the built
    ``dist/index.html``. dist/ is gitignored, so a pull can update the source
    without the bundle; the .githooks/post-merge hook rebuilds it, and this is
    the backstop for checkouts the hook did not cover. Never builds — the
    engine must boot without Node. Returns True if stale."""
    try:
        built = os.path.getmtime(index_html)
    except OSError:
        return False  # not built at all: /derpr serves its own hint
    newest, newest_path = 0.0, ""
    for name in _PORTAL_BUILD_INPUTS:
        path = os.path.join(ui_root, name)
        if os.path.isfile(path):
            candidates = [path]
        else:
            candidates = [
                os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs
            ]
        for c in candidates:
            try:
                m = os.path.getmtime(c)
            except OSError:
                continue
            if m > newest:
                newest, newest_path = m, c
    if newest <= built:
        return False
    logger.warning(
        "DERPR Portal bundle is older than its source (%s); run "
        "'npm run build' in %s",
        os.path.relpath(newest_path, ui_root), ui_root,
    )
    return True


def _perf_from_strata_metrics(body: Any) -> Optional[Dict[str, Any]]:
    """Project a Strata ``GET /metrics`` body onto KCPP's ``/api/extra/perf``
    fields, the contract the statusline reads (DP-417). Strata has no perf
    route; its `live` block is the current run and `requests[0]` the last
    completed one. None if the body is not a Strata metrics sample."""
    if not isinstance(body, dict) or not isinstance(body.get("live"), dict):
        return None
    live = body["live"]
    totals = body.get("totals") or {}
    reqs = body.get("requests") or []
    last = reqs[0] if reqs and isinstance(reqs[0], dict) else {}
    now = float(body.get("time") or time.time())
    busy = live.get("state") in ("reading", "generating", "decode", "prefill")
    read = int(last.get("prompt_read") or last.get("prompt_tokens") or 0)
    out = int(last.get("output_tokens") or 0)
    prompt_s = float(last.get("prompt_ms") or 0) / 1000
    decode_s = float(last.get("decode_ms") or 0) / 1000
    eval_speed = (float(live.get("tok_s") or 0)
                  if (busy and live.get("tok_s") is not None)
                  else float(last.get("decode_tok_s") or 0))
    return {
        "last_process": prompt_s * 1000 / read if read else 0,
        "last_eval": decode_s * 1000 / out if out else 0,
        "last_token_count": out,
        "last_input_count": read,
        "last_process_time": prompt_s,
        "last_eval_time": decode_s,
        "last_process_speed": read / prompt_s if prompt_s else 0,
        "last_eval_speed": eval_speed,
        "last_seed": -1,
        "total_gens": int(totals.get("requests") or 0),
        "stop_reason": (_STRATA_FINISH_TO_STOP_REASON.get(str(last.get("finish")), 3)
                        if last else -1),
        "queue": int(live.get("queued") or 0),
        "idle": 0 if busy else 1,
        "uptime": max(0.0, now - float(totals.get("since") or now)),
        # Busy: seconds into this run. Idle: age of the last completed run.
        "idletime": (float(live.get("elapsed_s") or 0) if busy
                     else max(0.0, now - float(last.get("time") or totals.get("since") or now))),
    }


def _prefill_from_strata_metrics(body: Any) -> Optional[Dict[str, Any]]:
    """Project a Strata ``GET /metrics`` body onto the ``/api/extra/prefill``
    contract (DP-433). Strata tracks live prompt-read and token-generation
    counters directly in its ``live`` object, so no stdout sidecar is needed.
    None if ``body`` is not a Strata metrics sample.
    """
    if not isinstance(body, dict) or not isinstance(body.get("live"), dict):
        return None
    live = body["live"]
    totals = body.get("totals") or {}
    busy = live.get("state") in ("reading", "generating", "decode", "prefill")

    phase_str = str(live.get("phase") or live.get("state") or "").lower()
    if not busy or phase_str in ("idle", "unloaded", ""):
        phase = "idle"
    elif phase_str in ("prefill", "ingest", "prompt", "reading"):
        phase = "prefill"
    elif phase_str in ("generate", "decode", "generating", "thinking"):
        phase = "generate"
    elif (live.get("generated") or 0) > 0:
        phase = "generate"
    elif (live.get("prompt_read") or 0) < (live.get("prompt_total") or 0):
        phase = "prefill"
    else:
        phase = "generate"

    prompt_read = int(live.get("prompt_read") or live.get("prompt_tokens") or 0)
    prompt_total = int(live.get("prompt_total") or live.get("prompt_tokens") or 0)
    generated = int(live.get("generated") or 0)
    gen_total = int(live.get("max_tokens") or 0)
    run = int(totals.get("requests") or 0)
    tok_s = float(live.get("tok_s")) if live.get("tok_s") is not None else None

    return {
        "available": True,
        "phase": phase,
        "processed": prompt_read,
        "total": prompt_total,
        "generated": generated,
        "generate_total": gen_total,
        "run": run,
        "tok_s": tok_s,
    }


_KCPP_PERF_FIELDS = (
    "last_process", "last_eval", "last_token_count", "last_input_count", "last_process_time",
    "last_eval_time", "last_process_speed", "last_eval_speed", "last_seed", "total_gens",
    "stop_reason", "queue", "idle", "uptime", "idletime",
)


def _servers_from_router_status(body: Dict[str, Any]) -> Dict[str, Any]:
    """Project the inference router's ``/router/status`` onto the portal's
    per-server contract (DP-499). Re-projected field by field, so a future
    router field — or a box's URL — never reaches the browser by accident.
    Raises TypeError/ValueError on a non-numeric counter; the route degrades."""
    def _jobs(raw: Any) -> List[Dict[str, Any]]:
        return [{
            "requester": str(j.get("requester") or "unknown"),
            "kind": "background" if j.get("kind") == "background" else "chat",
            "elapsed_s": float(j.get("elapsed_s") or 0),
        } for j in (raw if isinstance(raw, list) else []) if isinstance(j, dict)]

    servers = []
    for b in body["backends"]:
        if not isinstance(b, dict):
            continue
        metrics = b.get("metrics")
        raw_perf = b.get("perf")
        # kcpp's own perf sample, kept to the fields the portal reads (KoboldPerf).
        perf = ({k: float(raw_perf[k]) for k in _KCPP_PERF_FIELDS if k in raw_perf}
                if isinstance(raw_perf, dict) else _perf_from_strata_metrics(metrics))
        age = b.get("sample_age_s")
        state = b.get("state")
        servers.append({
            "name": str(b.get("name") or "?"),
            "primary": bool(b.get("primary")),
            "healthy": bool(b.get("healthy")),
            "state": state if state in ("up", "unloaded", "down") else ("up" if b.get("healthy") else "down"),
            "sample_age_s": float(age) if age is not None else None,
            "model": b.get("model") if isinstance(b.get("model"), str) else None,
            "external_busy": bool(b.get("external_busy")),
            "jobs": _jobs(b.get("jobs")),
            "perf": perf,
            "prefill": _prefill_from_strata_metrics(metrics),
        })
    return {"available": True, "held": _jobs(body.get("held")), "servers": servers}


def _kobold_progress_url() -> str:
    """Base URL of the kcpp-progress sidecar, or "" when not deployed.

    Separate from LOCAL_LLM_URL because the sidecar is a different process on a
    different port — and is optional: every deployment has KoboldCPP, only some
    have the sidecar (see services/kcpp-progress/README.md). It belongs to the
    active local backend (DP-438): after a switch to a box without one this is
    "", so the old box's ingest bar is never shown under the new one.
    """
    return local_backend.active()[0].progress_url or ""


def _channel_source(channel: str) -> str:
    """Derive a coarse source tag from a `channel` string (DP-136 / handoff §10).

    `channel` is a source-agnostic tag on the engine side; the bespoke portal
    groups channels by their originating interface. Web UI channels are tagged
    `web_ui` (or `web_ui:<name>`); Discord/Zammad/Gmail channels carry their own
    conventions. This is a best-effort prefix match for grouping/badge styling
    only — it never gates behavior.
    """
    c = (channel or "").lower()
    if channel_ticket(channel):
        return "tsk"            # a codr ticket's channel (DP-484)
    if c.startswith("web_ui") or c.startswith("web"):
        return "web"
    if c.startswith("discord") or c.startswith("dsc"):
        return "dsc"
    if c.startswith("zammad") or c.startswith("ticket") or c.startswith("zmd"):
        return "zmd"
    if c.startswith("gmail") or c.startswith("email") or c.startswith("gml"):
        return "gml"
    return "web"


def _ticket_labels() -> Dict[str, str]:
    """`CD-001 · <title>` for each queued codr ticket's channel (DP-484). A
    ticket whose folder is gone keeps its channel, shown by its tag."""
    return {ticket_channel(tid): f"{tid} · {title}"
            for tid, title in ticket_titles(global_config.CODR_TASKS_DIR).items()}


class KoboldEngineAdapter:
    """HTTP boundary between the `/derpr` portal and the DERPR engine.

    Phase D split (2026-04-28): the OAI route (`/v1/chat/completions`) is a
    thin SSE transcoder over `chat_system.stream_response` — engine rebuilds
    history from DB, only `derpr_user_text` (or last-user fallback) drives
    the user turn. See memory/project/decisions/portal-ui/2026-04-28-portal-engine-as-source-of-truth.md.

    DP-365 retired the vendored Kobold Lite UI (`/portal`) and the
    kobold-native routes only it called (`/api/v1/generate`,
    `/api/extra/generate/*`, `/tokencount`, version/config probes,
    `/kobold_export`). The kobold-shaped routes that remain are the ones the
    SPA uses.
    """

    # DP-277: POST paths that ARE the data plane (generation, aborts). Everything
    # else non-GET requires the operator token — new mutating routes are born
    # gated, not born open.
    DATA_PLANE_POST_PATHS = frozenset({
        "/chat/completions",
        "/v1/chat/completions",
        # DP-487: the stop button. Chat is data plane, so stopping it is too —
        # an anonymous portal that can start a turn must be able to end it.
        "/v1/chat/cancel",
        # Voice STT uploads (DP-238) mount on this same app via
        # register_voice_web — dictation is data plane like generation; the
        # SPA mic and the /voice PTT page send no operator token.
        "/voice/transcribe",
        "/voice/utterance",
    })
    # DP-500: reads that carry the whole draft, so they POST a JSON body rather
    # than put it in a URL (uvicorn caps the request head at 16 KB). Read-only
    # and open exactly as their GET predecessors were (DP-333's accepted risk).
    DATA_PLANE_POST_RE = re.compile(r"^/api/v1/session/[^/]+/(?:ltm_block|assemble)$")

    def __init__(self, chat_system: ChatSystem, host: Optional[str] = None, port: int = 5003,
                 date_tagger: Optional[LlmTagger] = None,
                 mcp_bridge: Optional["McpBridge"] = None,
                 job_completion: Optional[JobCompletionHandler] = None):
        self.chat_system = chat_system
        # DP-343: handler for the pve node's job-completion ping. None = not
        # wired (no HuggingFace integration, or no ChatSystem given to it), and
        # then the route's auth exemption is not installed either — an unwired
        # instance has no extra surface at all.
        self._job_completion = job_completion
        # DP-240: MCP bridge exposing ToolManager tools to dispatched subagents.
        # None = not wired (default); the mount and its lifespan are skipped
        # entirely, so the route surface is unchanged for a normal deploy.
        self._mcp_bridge = mcp_bridge
        # DP-292: injected LLM date-tagger fallback for document ingest (built +
        # DI'd by the composition root from AgentManager; None = regex-only).
        # Injected as a plain callable so this interface never imports the agent
        # class (interfaces -> agents is a forbidden module boundary).
        self._date_tagger = date_tagger
        # DP-506: the Imports panel's purge-and-rebuild job (one per process).
        self._memory_rebuild = MemoryRebuildJob()
        # DP-277: host from KOBOLD_ADAPTER_HOST (default 0.0.0.0 — the app runs
        # containerized and is reached via Docker port publishing + the Caddy
        # TLS front, so the bind is not the network boundary; the operator
        # token gate protects the surface). See global_config for the rationale.
        self.host = host or global_config.KOBOLD_ADAPTER_HOST
        self.port = port
        self.active_persona: Optional[str] = None
        # DP-492: the in-flight ltm_block recall per (persona, user, channel,
        # server). A newer request for the same key cancels the older one, so
        # draft previews can never stack recalls on Hindsight.
        self._ltm_block_inflight: Dict[Tuple[str, str, str, Optional[str]], "asyncio.Task[Optional[str]]"] = {}
        # DP-277: auto-docs advertise the whole route surface — off.
        self.app: FastAPI = FastAPI(
            title="DERPR Kobold Engine Adapter",
            docs_url=None, redoc_url=None, openapi_url=None,
            lifespan=self._lifespan,
        )

        self._setup_control_plane_auth()

        # No CORS middleware (DP-365): every browser client is same-origin —
        # the /derpr SPA and the /voice page are served by this app, and the
        # Vite dev server proxies. Wildcard CORS existed only so
        # lite.koboldai.net could reach a local instance; without it, a foreign
        # page cannot read any response, including the open GET reads.

        self._http = httpx.AsyncClient(timeout=None)
        # DP-487: portal turns run as tasks that outlive their connection.
        self._turn_runs = TurnRuns()
        self._setup_routes()
        self._setup_skill_routes()
        self._setup_portal()
        self._setup_mcp_bridge()

    @contextlib.asynccontextmanager
    async def _lifespan(self, app: FastAPI) -> AsyncIterator[None]:
        """App lifespan — owns the MCP bridge session manager's task group,
        and on exit stops every running portal turn (DP-487).

        The bridge's StreamableHTTPSessionManager creates its task group in
        run(); handle_request fails outright without it, so this must wrap the
        serving lifetime rather than being started lazily per request.
        """
        try:
            if self._mcp_bridge is None:
                yield
            else:
                async with self._mcp_bridge.lifespan():
                    yield
        finally:
            # DP-487: a running turn no longer dies with its connection, so it
            # must be stopped (and saved) here or it dies unsaved with the loop.
            await self._turn_runs.shutdown()

    def _setup_mcp_bridge(self) -> None:
        """Mount the DP-240 bridge as a raw ASGI sub-app.

        Mounted rather than routed because the MCP SDK owns the whole
        request/response cycle (streamable HTTP), and it authenticates itself:
        the control-plane middleware exempts this prefix because the bridge's
        caller is a *subagent* holding a per-dispatch token, not the operator
        holding DERPR_CONTROL_TOKEN. Two principals, two credentials.
        """
        if self._mcp_bridge is None:
            return
        self.app.mount(global_config.MCP_BRIDGE_PATH, self._mcp_bridge.handle_asgi)
        logger.info("MCP bridge mounted at %s", global_config.MCP_BRIDGE_PATH)

    @staticmethod
    def _extract_control_token(request: Request) -> str:
        """The operator token supplied on a request, or ''."""
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        return request.headers.get("x-derpr-token", "").strip()

    @staticmethod
    def _valid_control_token(supplied: str) -> bool:
        """Constant-time check against DERPR_CONTROL_TOKEN. An empty
        configured token validates nothing (control plane locked)."""
        configured = global_config.DERPR_CONTROL_TOKEN
        if not configured:
            return False
        # Compare bytes: compare_digest raises TypeError on non-ASCII str
        # (headers are latin-1), which would turn a bad token into a 500.
        return secrets.compare_digest(
            supplied.encode("utf-8"), configured.encode("utf-8")
        )

    def _setup_control_plane_auth(self) -> None:
        """DP-277 deny-by-default operator gate for the portal control plane.

        Every non-GET route outside DATA_PLANE_POST_PATHS requires the static
        operator token (DERPR_CONTROL_TOKEN). No token configured = the whole
        control plane answers 401 (fail closed) until the operator sets one.
        Reads stay open; OPTIONS passes for CORS preflight.

        ⚠️ DP-333 — "reads stay open" is broader than it sounds, and is an
        ACCEPTED RISK CONDITIONAL ON A LAN-ONLY DEPLOYMENT, not a claim that
        reads are harmless. The GET exemption below covers
        `/api/v1/persona/{name}` (the persona's system prompt),
        `/session/{p}/assemble` (the fully assembled request),
        `/session/{p}/transcript` (history, plus live park tokens and their
        confirmation text), `/session/{p}/ltm_block`
        (long-term-memory search on a caller-supplied query),
        `/interaction/{id}/versions`, and the Hindsight bank listings (DP-500:
        `assemble` and `ltm_block` are now POSTs, open via DATA_PLANE_POST_RE
        instead of the GET exemption — same exposure) — none of
        which consult a persona's DP-330 `origin_allowlist`, because none of
        them route through `BotLogic.preprocess_message`. The boundary holding
        this closed is the network: `Caddyfile` serves private addresses with
        `tls internal`.

        If that stops being true, the fix belongs HERE, in the exemption — an
        allowlist of genuinely-public GET paths, mirroring how
        DATA_PLANE_POST_PATHS carves out the data plane, so a new route is
        private by omission. Do NOT gate route-by-route: DP-330 shipped an
        authz check that covered some call paths and not others, and the ones
        it missed were a hole rather than a to-do.
        """
        @self.app.middleware("http")
        async def control_plane_auth(request: Request, call_next: Any) -> Any:
            if request.method in ("GET", "HEAD", "OPTIONS"):
                return await call_next(request)
            if (request.url.path in self.DATA_PLANE_POST_PATHS
                    or self.DATA_PLANE_POST_RE.match(request.url.path)):
                return await call_next(request)
            # DP-240: the MCP bridge runs its own per-dispatch token check in
            # its ASGI wrapper, before the MCP SDK is entered. Exempt only when
            # a bridge is actually mounted, so the prefix is not a standing hole
            # in the control plane on instances that never wired one.
            if self._mcp_bridge is not None and (
                request.url.path == global_config.MCP_BRIDGE_PATH
                or request.url.path.startswith(global_config.MCP_BRIDGE_PATH + "/")
            ):
                return await call_next(request)
            # DP-343/DP-355: the pve node's job-completion ping is a bash script
            # on the model host, and it holds no credential at all. Unlike the
            # bridge exemption above, the route does NOT do its own check — it
            # does not need one, because the ping carries no facts: derpr
            # re-reads the job over SSH before it reports anything, so the route
            # cannot be used to assert an outcome. Giving the node
            # DERPR_CONTROL_TOKEN instead would have made it an operator — able
            # to edit personas and approve its own parks — which is why the
            # exemption is a carve-out and not a widening of the operator token.
            # Still gated on a wired handler, so an instance that never deployed
            # the node half has no unauthenticated POST path at all.
            if (
                self._job_completion is not None
                and request.url.path == global_config.MODEL_JOB_CALLBACK_PATH
            ):
                return await call_next(request)
            if not global_config.DERPR_CONTROL_TOKEN:
                return JSONResponse(
                    status_code=401,
                    content={"error": "control plane locked: DERPR_CONTROL_TOKEN is not configured"},
                )
            if not self._valid_control_token(self._extract_control_token(request)):
                return JSONResponse(
                    status_code=401,
                    content={"error": "operator token required (Authorization: Bearer <DERPR_CONTROL_TOKEN>)"},
                )
            return await call_next(request)

    # ------------------------------------------------------------------
    # Engine dependency surface (DP-205).
    #
    # Everything the adapter uses from the engine, enumerated in one place —
    # the routes below address these named seams, never `self.chat_system.*`
    # directly (pinned by test_adapter_engine_surface_is_enumerated). These
    # are read-through properties rather than eager destructuring because the
    # engine REBINDS several of them after construction (`models_available`
    # on every `update_models`, `personas`/`tool_manager` in admin and test
    # paths) — a copy bound at __init__ would go stale. memory_manager's
    # DP-130 transcript/version methods stay direct per the standing decision
    # (no facade over storage).
    # ------------------------------------------------------------------

    @property
    def _personas(self) -> Dict[str, "Persona"]:
        """All routable personas (system personas included) — name → Persona."""
        return self.chat_system.personas

    def _visible_personas(self) -> Dict[str, "Persona"]:
        """User-selectable personas (system personas excluded) for listings."""
        return self.chat_system.visible_personas()

    @property
    def _system_persona_names(self) -> Set[str]:
        """Names persisted as system personas (save_personas_to_file split)."""
        return self.chat_system.system_persona_names

    @property
    def _models_available(self) -> Dict[str, Any]:
        """Live LLM catalog (`what models` source) — rebound by update_models."""
        return self.chat_system.models_available

    @property
    def _memory_manager(self) -> "MemoryManager":
        """Storage: DP-130 transcript, version, suppression + logging methods."""
        return self.chat_system.memory_manager

    @property
    def _tool_manager(self) -> "ToolManager":
        """Tool registry — drives the /tools/catalog route."""
        return self.chat_system.tool_manager

    @property
    def _bot_logic(self) -> "BotLogic":
        """Command layer — dev_command preprocessing (`set`/`what` commands)."""
        return self.chat_system.bot_logic

    @property
    def _memory_backend(self) -> "MemoryBackend":
        """Pluggable semantic/episodic backend — drives the DP-292 import panel
        (bank/document/operation reads + operator ingest). Hindsight implements
        the read/list surface; SQLite raises NotImplementedError, which
        `_run_backend` maps to 501."""
        return self.chat_system.memory_backend

    @staticmethod
    async def _run_backend(coro: Awaitable[Any]) -> Any:
        """Await a memory-backend coroutine, mapping backend failures to clean
        JSON errors instead of 500s (DP-292 import panel).

        - NotImplementedError → 501: the active backend (SQLite) has no
          document/operation surface; the operator must switch to Hindsight.
        - HindsightAPIError    → the upstream status code, verbatim message.
        - httpx transport error → 502: Hindsight/kobold unreachable.
        """
        from src.memory.backend.hindsight import HindsightAPIError
        try:
            return await coro
        except NotImplementedError as e:
            return JSONResponse(
                status_code=501,
                content={"error": f"memory backend has no import surface: {e} "
                                  "(set MEMORY_BACKEND=hindsight)"},
            )
        except HindsightAPIError as e:
            return JSONResponse(status_code=e.status_code, content={"error": e.message})
        except httpx.RequestError as e:
            return JSONResponse(
                status_code=502,
                content={"error": f"memory backend unreachable: {e}"},
            )

    def _import_surface_501(self) -> Optional[JSONResponse]:
        """501 guard for the ingest routes when the active backend has no
        import surface. Unlike the read routes (which raise NotImplementedError
        → 501 via _run_backend), retain_document on the SQLite backend is a
        silent no-op that returns None — so upload/ingest_url would otherwise
        report `accepted` while storing nothing. Mirror the documented "SQLite
        → 501" contract by rejecting up front. (ingest_path keeps its own
        noop-note contract via IngestPathHandler.) Returns a JSONResponse to
        surface, or None when the backend can retain."""
        if self._memory_backend.__class__.__name__ == "SqliteSemanticBackend":
            return JSONResponse(
                status_code=501,
                content={"error": "memory backend has no import surface "
                                  "(set MEMORY_BACKEND=hindsight)"},
            )
        return None

    async def _audit_control_change(self, event_type: str, target: str,
                                    new_state: Dict[str, Any],
                                    metadata: Optional[Dict[str, Any]] = None) -> None:
        """DP-277 Phase 7: append a control-plane mutation to Audit_Log.

        Best-effort — an audit failure must never fail the operator's edit
        (log_audit_event already swallows sqlite errors). operator_id is the
        generic "operator" under the single-shared-token model. Runs the
        sqlite write via to_thread like every other MemoryManager call here —
        never blocking the event loop under the streaming routes."""
        try:
            await asyncio.to_thread(
                self._memory_manager.log_audit_event,
                event_type=event_type,
                operator_id="operator",
                new_state=json.dumps(new_state, default=str),
                reason=f"portal control plane: {event_type}",
                metadata={"persona": target, **(metadata or {})},
            )
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"audit log for {event_type} on {target} failed: {e}")

    @property
    def _confirmations(self) -> "ConfirmationManager":
        """CONFIRM-mode park store — pending map keyed by (user, persona)."""
        return self.chat_system.confirmations

    @property
    def _memory_persona_names(self) -> Callable[[], List[str]]:
        """Personas that own a Hindsight bank — the DP-506 rebuild's targets."""
        return self.chat_system.memory_persona_names

    @property
    def _rebuild_persona_memory(self) -> Callable[..., Awaitable[Dict[str, int]]]:
        """DP-506: purge one persona's bank and resend its history."""
        return self.chat_system.rebuild_persona_memory

    async def _provision_persona_memory(self, name: str) -> None:
        """Dynamic bank provisioning (DP-266)."""
        await self.chat_system.provision_persona_memory(name)

    @property
    def _stream_response(self) -> Callable[..., AsyncIterator[GenerationEvent]]:
        """Live generation kernel — the /v1/chat/completions event source."""
        return self.chat_system.stream_response

    @property
    def _stream_resolve_parks(
        self,
    ) -> Callable[..., AsyncGenerator[GenerationEvent, None]]:
        """Approve/deny continuation stream for a batch of gated writes."""
        return self.chat_system.stream_resolve_parks

    @property
    def _assemble_request(self) -> Callable[..., Awaitable[Optional[AssembledRequest]]]:
        """S5 dry-run assembler (parity inspector) — shares the live builder."""
        return self.chat_system.assemble_request

    @property
    def _get_view_history(self) -> Callable[..., Tuple[List[Dict[str, Any]], str]]:
        """History exactly as the engine would see it (DP-136 transcript seam)."""
        return self.chat_system.get_view_history

    def _last_transcript_id(self, persona_name: str, user_identifier: str,
                            channel: str, server_id: Optional[str]) -> Optional[int]:
        """`interaction_id` of the last persisted chunk `/transcript` would
        render for this view (DP-447 stale-view guard) — same history window,
        same projection, so it is the id the portal's screen ends on."""
        persona = self._personas.get(persona_name)
        if persona is None:
            return None
        raw_history, _ = self._get_view_history(
            persona_name, user_identifier, channel, server_id,
            persona.get_base_history_messages(),
        )
        for chunk in reversed(build_transcript(raw_history)["chunks"]):
            if isinstance(chunk.get("interaction_id"), int):
                return int(chunk["interaction_id"])
        return None

    @property
    def _get_session_memory_block(self) -> Callable[..., Awaitable[Optional[str]]]:
        """Public LTM seam for the client-side ltm_block route."""
        return self.chat_system.get_session_memory_block

    def _persona_to_dict(self, p: "Persona") -> Dict[str, Any]:
        """The persona JSON shape returned by GET /persona/{name} and the
        POST /personas create route — one builder so the two never drift."""
        return {
            "name": p.get_name(),
            "display_name": p.get_name().title(),
            "prompt": p.get_prompt(),
            # raw, not resolved: show the "default" sentinel so a portal
            # round-trip preserves it (DP-227).
            "model_name": p.get_raw_model_name(),
            # resolved: what the turn actually routes to — the portal offers
            # continue (DP-447) only on `local`, which the sentinel can hide.
            "effective_model_name": p.get_model_name(),
            "temperature": p.get_temperature(),
            "top_p": p.get_top_p(),
            "top_k": p.get_top_k(),
            "max_tokens": p.get_response_token_limit(),
            "history_messages": p.get_base_history_messages(),
            "thinking_level": p.get_thinking_level(),
            "memory_mode": p.get_memory_mode().name,
            # DP-523: every portal channel shows one merged conversation, so
            # the channel rail offers no switch.
            "channels_merge": p.get_memory_mode() in PORTAL_MERGED_MODES,
            "max_context_tokens": p.get_max_context_tokens(),
            # None = the global MAX_TOOL_CALLS (DP-428).
            "max_tool_calls": p.get_max_tool_calls(),
            "long_term_memory": p.get_long_term_memory(),
            # DP-491: None = default (MEMORY_MAX_SUMMARIES_IN_CONTEXT / Hindsight's).
            "ltm_max_items": p.get_ltm_max_items(),
            "ltm_max_tokens": p.get_ltm_max_tokens(),
            "ltm_budget": p.get_ltm_budget(),
            "inject_timestamp": p.get_inject_timestamp(),
            "chat_template": p.get_chat_template(),
            "kobold_extras": get_kobold_extras_for_get(p),
            "enabled_tools": p.get_enabled_tools(),
            # READ-path display compat: overrides are re-attached to the served
            # policy block for the portal UI, but ToolPolicy.to_dict/from_dict
            # no longer carry them — writes go through the dedicated
            # `set explicit_overrides` command only (DP-277).
            "tool_policy": {
                **p.get_tool_policy().to_dict(),
                "explicit_overrides": p.get_explicit_overrides(),
            },
            "service_bindings": p.get_service_bindings(),
            "skills": p.get_skills(),
            # DP-567: how this persona's model gets skills; "none" = it cannot.
            "skill_delivery": skill_delivery(p.get_model_name()),
            "security_blocked": p.is_security_blocked(),
            "security_block_reasons": p.get_security_block_reasons(),
            # DP-513: accepted values per field, shown next to the inputs.
            "field_constraints": field_constraints(),
        }

    def _setup_portal(self) -> None:
        @self.app.get("/")
        async def root_redirect() -> RedirectResponse:
            return RedirectResponse("/derpr/")

        # --- DP-132: bespoke "DERPR Portal" web UI (React/Vite build) ---------
        # The only web UI since DP-365 retired the Kobold Lite PoC. The Vite
        # app is built with base="/derpr/" so its asset URLs resolve under the
        # StaticFiles mount below. GET /derpr returns the SPA entry
        # (index.html); the mount serves the hashed JS/CSS assets. If the build
        # output is absent (UI not yet built), /derpr returns a short hint so
        # the engine still boots without the front-end artifacts present.
        derpr_dist = os.path.join(
            os.path.dirname(__file__), "web_assets", "derpr_ui", "dist"
        )
        derpr_index = os.path.join(derpr_dist, "index.html")
        _warn_if_portal_stale(os.path.dirname(derpr_dist), derpr_index)

        @self.app.get("/derpr")
        async def get_derpr_portal() -> HTMLResponse:
            try:
                with open(derpr_index, "r", encoding="utf-8") as fh:
                    return HTMLResponse(fh.read())
            except FileNotFoundError:
                return HTMLResponse(
                    "<h1>DERPR Portal not built</h1>"
                    "<p>Run <code>npm run build</code> in "
                    "<code>src/interfaces/web_assets/derpr_ui</code>.</p>",
                    status_code=503,
                )

        if os.path.isdir(derpr_dist):
            # html=True so the mount serves index.html for /derpr/ and falls
            # back gracefully; assets live under /derpr/assets/*.
            self.app.mount(
                "/derpr",
                StaticFiles(directory=derpr_dist, html=True),
                name="derpr_portal",
            )

    def _setup_skill_routes(self) -> None:
        """The skill library (DP-567), behind the Inspector's Skills tab. The
        read is open like every GET; the rest take the operator token, which
        is the trust decision for text a persona will follow as instructions."""
        get_library = skill_library.get_library

        @self.app.exception_handler(SkillError)
        async def skill_error(request: Request, exc: SkillError) -> JSONResponse:
            return skills_panel.error_response(exc)

        @self.app.get("/api/v1/skills")
        async def list_skills() -> Any:
            sources = await asyncio.to_thread(get_library().sources)
            return {"sources": [skills_panel.source_view(s, self._personas) for s in sources]}

        @self.app.post("/api/v1/skills/sources")
        async def add_skill_source(request: Request) -> Any:
            """Install the skills of a git repository. Body: {"url": str}."""
            try:
                body = await request.json()
            except ValueError:
                body = None
            url = body.get("url") if isinstance(body, dict) else None
            if not isinstance(url, str) or not url.strip():
                return JSONResponse(status_code=400, content={"error": "url required"})
            source = await asyncio.to_thread(get_library().add_git, url)
            await self._audit_control_change(
                "skill_source_add", source.id, skills_panel.audit_state(source))
            return JSONResponse(status_code=201,
                                content={"source": skills_panel.source_view(source, self._personas)})

        @self.app.post("/api/v1/skills/sources/{source_id}/update")
        async def update_skill_source(source_id: str) -> Any:
            source, changed = await asyncio.to_thread(get_library().update, source_id)
            await self._audit_control_change(
                "skill_source_update", source_id, skills_panel.audit_state(source), {"changed": changed})
            return {"source": skills_panel.source_view(source, self._personas), "changed": changed}

        @self.app.delete("/api/v1/skills/sources/{source_id}")
        async def remove_skill_source(source_id: str) -> Any:
            await asyncio.to_thread(get_library().remove, source_id)
            await self._audit_control_change("skill_source_remove", source_id, {"removed": source_id})
            return {"removed": source_id}

        @self.app.post("/api/v1/skills/upload")
        async def upload_skill(file: UploadFile = File(...)) -> Any:
            """Install one SKILL.md from the operator's computer."""
            data = await file.read(skill_library.MAX_SKILL_MD_BYTES + 1)
            skill = await asyncio.to_thread(get_library().add_upload, data)
            await self._audit_control_change("skill_upload", skill.id, {"skill": skill.id})
            return JSONResponse(status_code=201,
                                content={"skill": skills_panel.skill_view(skill, self._personas)})

        @self.app.delete("/api/v1/skills/uploads/{name}")
        async def remove_uploaded_skill(name: str) -> Any:
            await asyncio.to_thread(get_library().remove_upload, name)
            await self._audit_control_change("skill_upload_remove", name, {"removed": name})
            return {"removed": name}

    def _setup_routes(self) -> None:
        @self.app.get("/api/v1/model")
        async def get_model() -> Any:
            return {"result": self._get_current_persona_name()}

        @self.app.put("/api/v1/model")
        async def set_model(request: Request) -> Any:
            data = await request.json()
            new_persona = data.get("model") or data.get("result")
            if new_persona in self._personas:
                self.active_persona = new_persona
                logger.info(f"Switched active persona to: {new_persona}")
                return {"result": self.active_persona}
            return {"error": f"Persona '{new_persona}' not found", "available": list(self._visible_personas().keys())}

        @self.app.get("/v1/models")
        async def list_models() -> Any:
            models = [
                {"id": name, "object": "model", "owned_by": "derpr", "permission": []}
                for name in self._visible_personas().keys()
            ]
            return {"object": "list", "data": models}

        @self.app.get("/api/v1/capabilities")
        async def get_capabilities() -> Any:
            """Feature flags the SPA needs before rendering optional chrome.

            voice_web: whether the /voice/* routes are mounted
            (VOICE_WEB_ENABLED) — the portal hides its mic buttons when the
            backend can't serve them, instead of 404ing on every press.
            """
            return {
                "voice_web": bool(getattr(global_config, "VOICE_WEB_ENABLED", False)),
            }

        @self.app.post("/api/v1/taskboard/start")
        async def taskboard_start() -> Any:
            """Operator-only. Readiness is checked through Caddy, like the board itself."""
            if not await start_taskboard():
                return JSONResponse(status_code=503, content={
                    "error": "Could not start Taskboard. Check the derpr_taskboard container and host access.",
                })
            await self._audit_control_change("taskboard_start", "derpr_taskboard", {"action": "start"})
            return {"status": "starting"}

        @self.app.get("/api/v1/local_backend")
        async def get_local_backend() -> Any:
            """DP-438: which server `model local` talks to, where that choice
            came from (temporary | saved | env | default), and the presets."""
            return local_backend.state()

        @self.app.put("/api/v1/local_backend")
        async def put_local_backend(request: Request) -> Any:
            """Switch the local backend until restart. Body: {"url": str}.
            In-flight requests finish on the old server (get_local_client
            retires rather than closes its client); a tool-calling turn's next
            iteration goes to the new one."""
            try:
                data = await request.json()
            except ValueError:
                return JSONResponse(status_code=400, content={"error": "url required"})
            url = data.get("url") if isinstance(data, dict) else None
            if not isinstance(url, str) or not url.strip():
                return JSONResponse(status_code=400, content={"error": "url required"})
            try:
                backend = local_backend.apply(url)
            except ValueError as e:
                return JSONResponse(status_code=400, content={"error": str(e)})
            # Every `model local` prompt now goes to this host — audit it like
            # the other control-plane mutations (DP-277 Phase 7).
            await self._audit_control_change("local_backend_apply", "local_backend", {"url": backend.url})
            return local_backend.state()

        @self.app.post("/api/v1/local_backend/save")
        async def save_local_backend() -> Any:
            """Persist the temporary backend so it survives a restart."""
            try:
                local_backend.save()
            except OSError as e:
                logger.warning(f"local backend save failed: {e}")
                return JSONResponse(status_code=500, content={"error": "save failed"})
            state = local_backend.state()
            await self._audit_control_change("local_backend_save", "local_backend", {"url": state["url"]})
            return state

        @self.app.delete("/api/v1/local_backend")
        async def reset_local_backend() -> Any:
            """Drop the temporary and saved backend; LOCAL_LLM_URL applies."""
            try:
                local_backend.reset()
            except OSError as e:
                logger.warning(f"local backend reset failed: {e}")
                return JSONResponse(status_code=500, content={"error": "reset failed"})
            state = local_backend.state()
            await self._audit_control_change("local_backend_reset", "local_backend", {"url": state["url"]})
            return state

        @self.app.get("/api/v1/tools/catalog")
        async def get_tools_catalog() -> Any:
            defs = self._tool_manager.get_tool_definitions()
            tools = []
            for t in defs:
                if is_automatic(t):
                    continue
                func = t.get("function", {})
                caps = t.get("capabilities", {})
                tools.append({
                    "name": func.get("name"),
                    "description": func.get("description"),
                    "is_write": bool(t.get("is_write", False)),
                    # DP-497: the Inspector warns before setting an
                    # irreversible tool to allow, and its "on" button enables
                    # each tool at `default_state` (reads allow, writes ask).
                    "irreversible": declares_irreversible(t),
                    "default_state": default_tool_state(t),
                    # null for built-in/local tools (no external service); the UI
                    # groups the catalog by this into collapsible categories.
                    "service_binding": t.get("service_binding"),
                    "capabilities": {
                        "locality": caps.get("locality"),
                        "sensitivity": caps.get("sensitivity"),
                        "produces_untrusted": bool(caps.get("produces_untrusted", False)),
                    }
                })
            return {"tools": tools}

        @self.app.get("/api/v1/persona/{name}")
        async def get_persona(name: str) -> Any:
            if name not in self._personas:
                return JSONResponse(status_code=404, content={"error": f"Persona '{name}' not found"})
            return self._persona_to_dict(self._personas[name])

        @self.app.get("/api/v1/channels")
        async def list_channels(persona: Optional[str] = None) -> Any:
            """List the distinct channels seen in history (DP-136 / handoff §10).

            Drives the bespoke portal's channel list. Each entry carries the raw
            `channel` tag, a derived `source` prefix (web/dsc/zmd/gml) for
            grouping + badge styling, the most recent `last_ts`, and a row
            `count`. Scoped to `persona` when given so the list reflects the
            channels the active persona has been used in. The portal always
            includes a synthetic `web_ui` row so a fresh persona with no history
            still offers a default channel to talk in.
            """
            rows = await asyncio.to_thread(
                self._memory_manager.get_distinct_channels, persona
            )
            labels = (await asyncio.to_thread(_ticket_labels)
                      if any(channel_ticket(r.get("channel")) for r in rows) else {})
            channels = [
                {
                    "channel": r.get("channel"),
                    "server_id": r.get("server_id"),
                    "source": _channel_source(r.get("channel") or ""),
                    "count": r.get("count", 0),
                    # DP-526: normalized — pre-DP-413 rows store naive text
                    "last_ts": iso_utc(r.get("last_ts")),
                    "label": labels.get(r.get("channel") or ""),
                }
                for r in rows
                if r.get("channel")
            ]
            if not any(c["channel"] == "web_ui" for c in channels):
                channels.append({
                    "channel": "web_ui", "server_id": None, "source": "web",
                    "count": 0, "last_ts": None,
                })
            return {"channels": channels}

        @self.app.post("/api/v1/session/{persona}/ltm_block")
        async def ltm_block(
            persona: str,
            query: str = Body(""),
            channel: str = Body("web_ui"),
            user_identifier: str = Body("portal"),
            server_id: Optional[str] = Body(None),
        ) -> Any:
            """Retrieve an LTM memory block for the given persona and query text.

            Returns {"block": "<memory>...</memory>"} or {"block": null} when
            no relevant memories exist or LTM is disabled for the persona.
            The `/derpr` inspector uses it to preview what recall a turn would
            inject. DP-136: `channel`/`user_identifier`/`server_id` are accepted so the
            recalled block is scoped to the active channel (defaults preserve the
            single web_ui/portal behavior).

            DP-500: a read, but POST with a JSON body — the query is the whole
            draft, and in a URL a long draft overran uvicorn's 16 KB request-head
            buffer (400, preview silently gone). Data plane, so no token.

            DP-492: draft previews (non-empty `query`) are single-flight per
            (persona, user, channel, server). The SPA calls this as the user
            types; each call is a full Hindsight recall (~4.5 s on a large
            bank), so unbounded calls pile up and starve the server. A newer
            preview cancels the older one's recall, which closes its Hindsight
            connection, and the older caller gets
            {"block": null, "superseded": true}. Empty-query calls (navigation,
            LTM toggle) are one-shots and never supersede or get superseded.
            """
            if persona not in self._personas:
                return JSONResponse(status_code=404, content={"error": f"Persona '{persona}' not found"})
            recall = self._get_session_memory_block(
                persona_name=persona,
                user_identifier=user_identifier,
                channel=channel,
                server_id=server_id,
                query=query,
            )
            if not query.strip():
                return {"block": await recall}
            key = (persona, user_identifier, channel, server_id)
            prev = self._ltm_block_inflight.get(key)
            if prev is not None and not prev.done():
                prev.cancel()
            task: "asyncio.Task[Optional[str]]" = asyncio.ensure_future(recall)
            self._ltm_block_inflight[key] = task
            try:
                # Awaiting the task directly also cancels it if THIS handler
                # is cancelled, so an abandoned request never leaks a recall.
                block = await task
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if task.cancelled() and current is not None and not current.cancelling():
                    return {"block": None, "superseded": True}
                raise
            finally:
                if self._ltm_block_inflight.get(key) is task:
                    del self._ltm_block_inflight[key]
            return {"block": block}

        @self.app.post("/api/v1/session/{persona}/assemble")
        async def assemble(
            persona: str,
            message: str = Body(""),
            channel: str = Body("web_ui"),
            ltm: bool = Body(True),
            retry: bool = Body(False),
        ) -> Any:
            """Dry-run request assembler — the Raw-req parity inspector source.

            DP-500: POST with a JSON body for the same reason as `ltm_block`.

            Runs the SAME assembly path as a live `/v1/chat/completions` submit
            (history rebuild from DB + LTM injection + token truncation + param
            resolution + system-prompt prepend) with inference OFF, and returns
            exactly what would be sent: {parity, route, model_name, params,
            messages[]} per API_CONTRACTS.md §9. Because `assemble_request`
            shares `prepare_request`, `resolve_generation_params`, and
            `build_wire_messages` with the live kernel, the messages/params it
            returns cannot drift from a live submit *with the same inputs*.

            SCOPE: the parity guarantee holds for the bespoke portal client,
            which is the only caller — it submits as `user_identifier="portal"`
            with persona-default samplers and no `server_id`, exactly what this
            endpoint hardcodes. It is NOT a parity claim for arbitrary clients: a
            different user/server (PERSONAL/SERVER-mode personas) or a
            sampler-overriding OAI client assembles a different
            history window / merges different params, which this dry-run does not
            model. (DP-132 #12 — broadening to accept those inputs is deferred.)

            `ltm` is accepted for API-shape compatibility but assembly follows the
            persona's own `long_term_memory` setting (the engine path has no
            client LTM toggle), so the dry-run mirrors true engine behavior.
            """
            if persona not in self._personas:
                return JSONResponse(status_code=404, content={"error": f"Persona '{persona}' not found"})
            assembled = await self._assemble_request(
                persona_name=persona,
                user_identifier="portal",
                channel=channel,
                message=message,
                is_retry=retry,
            )
            if assembled is None:
                return JSONResponse(status_code=404, content={"error": f"Persona '{persona}' not found"})
            return JSONResponse(content=self._assembled_to_dict(assembled))

        @self.app.get("/api/v1/models/list")
        async def list_all_models() -> Dict[str, Any]:
            # Source from the same in-memory list the `what models` command
            # reads (chat_system.models_available), so the dropdown and the
            # command never diverge. update_models refreshes both.
            avail = self._models_available or {}
            all_m = []
            for sub in avail.values():
                if isinstance(sub, list):
                    all_m.extend(sub)
                else:
                    all_m.append(sub)
            return {"models": sorted(list(set(all_m)))}

        @self.app.get("/api/v1/chat_templates")
        async def list_chat_templates() -> Dict[str, Any]:
            # The instruct presets a persona may name (DP-417: only their
            # thinking switch is used — generation_params.CHAT_TEMPLATE_THINKING).
            # Single source of truth for the persona inspector's chat_template
            # dropdown. Empty/None on a persona = the server's default.
            return {"templates": sorted(CHAT_TEMPLATE_THINKING.keys())}

        @self.app.get("/api/v1/thinking_levels")
        async def list_thinking_levels() -> Dict[str, Any]:
            # DP-552: the values a persona's thinking_level may hold, in order
            # (off → most). Single source for the inspector's dropdown; unset
            # on a persona = the server's default.
            return {"levels": list(THINKING_LEVELS)}

        @self.app.post(global_config.MODEL_JOB_CALLBACK_PATH)
        async def model_job_complete(request: Request) -> Any:
            """The pve node reporting that an install or promotion finished.

            Body: {"job_id": "<id>"} — and deliberately nothing else. derpr
            re-reads the job over its own SSH transport before it tells a
            persona anything, so this route cannot be used to assert an outcome;
            the worst a stranger can do is make derpr read a job document that
            says what it already said (DP-343).

            **Unauthenticated, deliberately (DP-355).** That re-read is what
            makes the ping unforgeable, so a credential here defends nothing it
            does not already defend — it only stops an unauthenticated LAN host
            from spending an SSH round-trip per POST, which is a DoS with much
            cheaper alternatives for anyone already on this LAN. A LAN-only
            accepted risk; see `pre-public-exposure-checklist`.
            """
            if self._job_completion is None:
                return JSONResponse(
                    status_code=503,
                    content={"error": "job completion callback is not wired"},
                )
            try:
                body = await request.json()
            except Exception:  # noqa: BLE001 — a malformed body is a 400
                body = None
            job_id = (body or {}).get("job_id") if isinstance(body, dict) else None
            if not isinstance(job_id, str) or not job_id.strip():
                return JSONResponse(
                    status_code=400,
                    content={"error": "job_id is required"},
                )
            if len(job_id) > _MAX_JOB_ID:
                return JSONResponse(
                    status_code=400, content={"error": "job_id too long"},
                )
            return await self._job_completion(job_id.strip())

        @self.app.post("/api/v1/persona/{name}/reset")
        async def reset_persona_history(name: str) -> Any:
            if name not in self._personas:
                return {"error": "Persona not found"}
            p = self._personas[name]
            p.start_new_conversation()
            return {"result": f"History for {name} reset successfully"}

        @self.app.post("/api/v1/persona/{name}/dev_command")
        async def dev_command(name: str, request: Request) -> Any:
            if name not in self._personas:
                return JSONResponse(status_code=404,
                                    content={"error": f"Persona '{name}' not found"})
            body = await request.json()
            command = body.get("command", "")
            # DP-277: dev_command is a control surface — the route itself is
            # operator-gated (require_operator), so the Origin it forwards
            # asserts operator. Anonymous chat traffic never reaches here; it
            # flows through /v1/chat/completions with a non-operator Origin.
            origin = Origin(transport="portal", channel_id="portal", operator=True)
            try:
                result = await self._bot_logic.preprocess_message(origin, name, "portal", command)
            except Exception as e:
                return {"response": str(e), "mutated": False}
            if result is None:
                return JSONResponse(
                    status_code=400,
                    content={"response": "Not a dev command", "mutated": False},
                )
            if result.get("mutated"):
                save_personas_to_file(self._personas, self._system_persona_names)
            return {"response": result.get("response", ""), "mutated": bool(result.get("mutated"))}

        @self.app.post("/api/v1/persona/{name}/confirm")
        async def confirm_pending(name: str, request: Request) -> Any:
            """Approve or deny ONE gated write for persona `name`.

            The portal calls this after a `derpr-confirm` SSE frame surfaces a
            proposal. The continuation (write execution on approve, denial on
            deny, then the model's summary turn) streams back as SSE using the
            same wire protocol as /v1/chat/completions — so any further
            proposal surfaces as another `derpr-confirm` frame.

            Body: {"approved": bool, "token": "<token from the frame>",
                   "channel": "<optional, default web_ui>"}.

            DP-297 made `token` REQUIRED. It used to be an optional staleness
            check because a persona had at most one parked write, so (user,
            persona) identified it; now several can be pending at once and the
            token is the only thing that says which one the operator answered.
            The portal user is always "portal".

            DP-528: `{"decisions": [{"token": ..., "approved": bool}, ...]}`
            answers several at once — what the portal sends when the operator
            clicked more than one while a reply was streaming. They settle as one
            batch with one continuation (`ChatSystem.stream_resolve_parks`).
            """
            if name not in self._personas:
                return JSONResponse(status_code=404,
                                    content={"error": f"Persona '{name}' not found"})
            body = await request.json()
            raw = body.get("decisions")
            if raw is None:
                raw = [{"token": body.get("token"), "approved": body.get("approved")}]
            if not isinstance(raw, list) or not raw:
                return JSONResponse(
                    status_code=400,
                    content={"error": "decisions must be a non-empty list"},
                )
            decisions: List[Tuple[str, bool]] = []
            for d in raw:
                token = d.get("token") if isinstance(d, dict) else None
                if not isinstance(token, str) or not token:
                    return JSONResponse(
                        status_code=400,
                        content={"error": "token is required — it identifies which "
                                          "pending action is being resolved"},
                    )
                decisions.append((token, bool(d.get("approved"))))

            # DP-487: the continuation runs as a turn like any other, so it
            # outlives the connection too. The park is keyed (user, persona);
            # `channel` only files the run where the portal will look for it.
            channel = body.get("channel") or "web_ui"
            # DP-528: parks are listed persona-wide, so the bar clicked may be
            # another channel's. The continuation answers in the park's own
            # channel (the last one claimed); file the run there too, or
            # /active_turn in that channel cannot find it.
            for token, _ in reversed(decisions):
                park = self._confirmations.pending.get(token)
                if park is not None and park.channel:
                    channel = park.channel
                    break
            turn_key = (name, "portal", channel, None)
            running = self._turn_runs.active(turn_key)
            if running is not None:
                return self._turn_running_response(running)
            client_run_id = body.get("derpr_run_id")
            if self._turn_runs.cancelled_before_start(client_run_id):
                return self._stopped_before_start_response()

            def events() -> AsyncIterator[GenerationEvent]:
                # The generator holds the per-conversation lock across the
                # whole continuation; the run closes it with `aclosing`, so a
                # stop releases the lock at once rather than whenever the
                # asyncgen finalizer runs (a concurrent approve/deny, Discord's
                # reaction handler included, would block until then).
                return self._stream_resolve_parks(
                    user_identifier="portal",
                    persona_name=name,
                    decisions=decisions,
                )

            def to_frames(ev: GenerationEvent) -> List[bytes]:
                return [frame for _label, frame in self._event_to_sse(ev)]

            run = self._turn_runs.start(
                turn_key, "confirm", events, to_frames,
                error_frames=self._error_frames,
                run_id=client_run_id,
            )
            return self._sse_response(self._follow_sse(run, 0))

        @self.app.post("/v1/chat/cancel")
        async def cancel_turn(request: Request) -> Any:
            """Stop a running portal turn (DP-487) — the stop button.

            Dropping the stream used to be the stop; now a turn outlives its
            connection, so stopping is explicit. Returns once the engine has
            saved the stopped turn, so a re-sync right after shows it.
            Body: {"run_id": "<the request's derpr_run_id, or the derpr-run
            frame's>"}. A stop for a run that has not started yet is
            remembered, and that turn is refused when it arrives.
            """
            body = await request.json()
            run_id = body.get("run_id") if isinstance(body, dict) else None
            if not isinstance(run_id, str) or not run_id:
                return JSONResponse(status_code=400, content={"error": "run_id is required"})
            stopped = await self._turn_runs.cancel(run_id)
            return {"stopped": stopped}

        @self.app.get("/api/v1/session/{persona}/active_turn")
        async def active_turn(
            persona: str,
            channel: str = "web_ui",
            user_identifier: str = "portal",
            server_id: Optional[str] = None,
        ) -> Any:
            """The turn running in this conversation, if any (DP-487) — what a
            portal coming back from sleep or a reload re-attaches to."""
            run = self._turn_runs.active((persona, user_identifier, channel, server_id or None))
            return {"run": run.info() if run is not None else None}

        @self.app.get("/api/v1/turns/{run_id}/events")
        async def turn_events(run_id: str, start: int = Query(0, alias="from")) -> Any:
            """Replay a turn's stream from frame `from`, then follow it live
            (DP-487). 404 for an unknown or purged run; 410 when `from` is
            older than the run's replay window."""
            run = self._turn_runs.get(run_id)
            if run is None:
                return JSONResponse(status_code=404, content={"error": "no such turn"})
            start = max(start, 0)
            if start < run.base:
                return JSONResponse(status_code=410, content={
                    "error": {"code": "replay_gone",
                              "message": "This reply is too long to pick up mid-way; "
                                         "it will appear when it finishes."},
                    "derpr_run": run.info(),
                })
            return self._sse_response(self._follow_sse(run, start))

        @self.app.get("/api/v1/session/{persona}/transcript")
        async def session_transcript(
            persona: str,
            max_turns: Optional[int] = None,
            channel: Optional[str] = None,
            user_identifier: str = "portal",
            server_id: Optional[str] = None,
        ) -> Any:
            """DP-130 history contract — the authoritative transcript projection.

            Returns `{"chunks": [...]}` where every chunk carries a
            server-authored `interaction_id` (or `ephemeral=true` for a live
            parked confirmation). This is the single re-sync source for the Lite
            stopgap (DP-131) and the render source for the bespoke UI (DP-132+):
            consumers address chunks by identity, never by story position, so
            the id array can no longer drift on parked/tool-only/abort turns.

            `max_turns` defaults to the persona's sliding-window size. Suppressed
            rows are filtered upstream (invariant C5).

            DP-136 channel scoping: when `channel` is supplied, history is fetched
            through the SAME memory-mode dispatch the live `/v1/chat/completions`
            path uses (`ChatSystem.get_view_history`), so the rendered transcript
            mirrors exactly what the engine would feed the model for that
            (persona, channel) — a CHANNEL-mode persona isolates per channel, a
            GLOBAL-mode persona merges all channels. When `channel` is omitted the
            legacy global-history behavior is preserved (back-compat for the
            single-channel Lite/DP-132 callers).
            """
            if persona not in self._personas:
                return JSONResponse(status_code=404, content={"error": f"Persona '{persona}' not found"})

            p = self._personas[persona]
            limit = max_turns if isinstance(max_turns, int) and max_turns > 0 else p.get_base_history_messages()
            raw_history, mode_used = await asyncio.to_thread(
                self._get_view_history,
                persona, user_identifier, channel, server_id, limit,
            )
            ids = [
                m["interaction_id"] for m in raw_history
                if isinstance(m.get("interaction_id"), int)
            ]
            ids_with_versions = await asyncio.to_thread(
                self._memory_manager.get_ids_with_versions, ids
            )
            # Surface live gated writes (portal session) as trailing ephemeral
            # chunks so a fresh load renders every awaiting-approval affordance.
            # DP-297: a list, not a single object — one conversation can hold
            # several proposals, and dropping all but one would strand the rest
            # with no way to answer them after a reload.
            #
            # No tool_context is attached: since DP-297 each proposal's call and
            # its `awaiting_human_approval` result live in the parked turn's own
            # persisted row, which is already rendered above.
            pending: List[Dict[str, Any]] = [
                {
                    "ephemeral_chunk_id": park.token,
                    "content": park.confirmation_text,
                    # DP-528: where its answer is filed, which can differ
                    # from the channel being viewed.
                    "channel": park.channel,
                    "tool_context": None,
                }
                for park in self._confirmations.list_for(user_identifier, persona)
            ]
            transcript = build_transcript(
                raw_history,
                ids_with_versions=ids_with_versions,
                pending=pending,
            )
            logger.debug(
                "transcript persona=%s channel=%s mode=%s limit=%s rows=%d "
                "chunks=%d pending=%s",
                persona, channel, mode_used, limit, len(raw_history),
                len(transcript["chunks"]), pending is not None,
            )
            return JSONResponse(content=transcript)

        @self.app.get("/api/v1/interaction/{interaction_id}/versions")
        async def list_interaction_versions(interaction_id: int) -> Any:
            """List all stored versions for an interaction, canonical last.

            Portal hydrates `retry_prev_text` / `redo_prev_text` stacks from
            this after seeing `assistant_id` in the stream's derpr event.
            """
            try:
                versions = await asyncio.to_thread(
                    self._memory_manager.list_interaction_versions,
                    interaction_id,
                )
            except Exception as e:
                logger.error(f"list_interaction_versions({interaction_id}) failed: {e}")
                return JSONResponse(status_code=500, content={"error": str(e)})
            if not versions:
                return JSONResponse(
                    status_code=404,
                    content={"error": f"interaction {interaction_id} not found"},
                )

            return {"interaction_id": interaction_id, "versions": versions}

        @self.app.post("/api/v1/interaction/{interaction_id}/select_version/{k}")
        async def select_interaction_version(interaction_id: int, k: int) -> Any:
            """Swap archive position `k` with canonical (0-indexed pre-swap).

            Returns new canonical + refreshed version list so portal can
            re-sync its chevron stacks in one round-trip.
            """
            try:
                result = await asyncio.to_thread(
                    self._memory_manager.swap_interaction_version,
                    interaction_id,
                    k,
                )
            except ValueError as e:
                return JSONResponse(status_code=404, content={"error": str(e)})
            except IndexError as e:
                return JSONResponse(status_code=400, content={"error": str(e)})
            except Exception as e:
                logger.error(
                    f"swap_interaction_version({interaction_id}, {k}) failed: {e}"
                )
                return JSONResponse(status_code=500, content={"error": str(e)})
            logger.debug(
                "select_version id=%s archive_k=%d -> total_versions=%s",
                interaction_id, k, result.get("total_versions"),
            )
            versions = await asyncio.to_thread(
                self._memory_manager.list_interaction_versions,
                interaction_id,
            )
            return {**result, "versions": versions}

        @self.app.patch("/api/v1/interaction/{interaction_id}")
        async def patch_interaction(interaction_id: int, request: Request) -> Any:
            """Update the content of an existing interaction (e.g. on manual edit).

            `raw_think: true` (DP-447) edits a whole assistant turn as one text —
            `<think>` + reasoning + `</think>` + reply — split back into the
            reply and its reasoning. Without it only the reply changes and the
            stored reasoning is left alone (DP-141)."""
            data = await request.json()
            content = data.get("content")
            if content is None:
                return JSONResponse(status_code=400, content={"error": "missing 'content' field"})
            try:
                if data.get("raw_think"):
                    await asyncio.to_thread(
                        self._memory_manager.update_assistant_raw_turn,
                        interaction_id,
                        content,
                    )
                else:
                    await asyncio.to_thread(
                        self._memory_manager.update_interaction_content,
                        interaction_id,
                        content,
                    )
                return {"result": "success", "interaction_id": interaction_id}
            except ValueError as e:
                return JSONResponse(status_code=400, content={"error": str(e)})
            except Exception as e:
                logger.error(f"patch_interaction({interaction_id}) failed: {e}")
                return JSONResponse(status_code=500, content={"error": str(e)})

        @self.app.delete("/api/v1/interaction/{interaction_id}")
        async def delete_interaction(interaction_id: int) -> Any:
            """Soft-suppress an interaction (portal empty-edit / delete flow).

            Idempotent: a second DELETE returns success with `already_suppressed: true`.
            Reply chains stay intact; suppressed rows are filtered from history,
            retrieval, and `/transcript` via `_suppression_filter`.
            """
            try:
                inserted = await asyncio.to_thread(
                    self._memory_manager.suppress_interaction,
                    interaction_id,
                )
            except Exception as e:
                logger.error(f"delete_interaction({interaction_id}) failed: {e}")
                return JSONResponse(status_code=500, content={"error": str(e)})
            return {
                "result": "success",
                "interaction_id": interaction_id,
                "already_suppressed": not inserted,
            }

        @self.app.post("/api/v1/personas")
        async def create_persona(request: Request) -> Any:
            """Create a new user persona from the portal's "+ New persona" form.

            Body: {"name": str, plus any PATCH-able field (prompt, model_name,
            memory_mode, samplers, …)}. The name is the routing key — lowercased
            and restricted to a single [a-z0-9_-] token because the dev-command
            surface splits on whitespace (`<persona> <command>`). A blank prompt
            falls back to the same default as the `add` dev command. After
            construction the body is applied through the shared edit chokepoint
            (so create and PATCH stay identical), then persisted.
            """
            try:
                data = await request.json()
            except Exception as e:
                return JSONResponse(status_code=400, content={"error": f"invalid JSON: {e}"})
            if not isinstance(data, dict):
                return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})

            raw_name = str(data.get("name") or "").strip().lower()
            if not raw_name:
                return JSONResponse(status_code=400, content={"error": "name is required"})
            if not _VALID_PERSONA_NAME.fullmatch(raw_name):
                return JSONResponse(
                    status_code=400,
                    content={"error": "invalid name — use only lowercase letters, digits, '-' and '_' (no spaces)"},
                )
            if raw_name in self._personas:
                return JSONResponse(
                    status_code=409,
                    content={"error": f"Persona '{raw_name}' already exists"},
                )

            from src.persona import Persona  # local import: avoid TYPE_CHECKING-only cycle
            prompt = str(data.get("prompt") or "").strip() or f"you are in character as {raw_name}"
            model_name = str(data.get("model_name") or "").strip() or global_config.DEFAULT_NEW_PERSONA_MODEL
            p = Persona(persona_name=raw_name, model_name=model_name, prompt=prompt)

            rejected: List[str] = []
            apply_persona_patch_body(p, data, rejected)
            unknown = sorted(set(data.keys()) - _KNOWN_PATCH_KEYS - {"name"})

            self._personas[raw_name] = p
            try:
                save_personas_to_file(self._personas, self._system_persona_names)
            except Exception as e:
                # Roll back the in-memory registration so a failed save doesn't
                # leave a phantom persona that vanishes on next restart.
                self._personas.pop(raw_name, None)
                logger.error(f"Persona create save failed for {raw_name}: {e}")
                return JSONResponse(status_code=500, content={"error": "save_failed", "detail": str(e)})
            await self._audit_control_change(
                "persona_create", raw_name,
                {"fields": sorted(set(data.keys()) - {"name"} - set(unknown))},
                {"rejected": rejected, "unknown": unknown},
            )

            # DP-266: dynamically provision bank so early chat doesn't drop
            asyncio.create_task(
                self._provision_persona_memory(raw_name),
                name=f"provision-bank-{raw_name}"
            )

            logger.info(f"Created persona '{raw_name}' (rejected={rejected}, unknown={unknown})")
            return JSONResponse(
                status_code=201,
                content={
                    "result": "created",
                    "rejected_fields": rejected,
                    "rejected_reasons": rejection_reasons(rejected),
                    "unknown_fields": unknown,
                    "persona": self._persona_to_dict(p),
                },
            )

        @self.app.patch("/api/v1/persona/{name}")
        async def patch_persona(name: str, request: Request) -> Any:
            if name not in self._personas:
                return JSONResponse(status_code=404, content={"error": "Persona not found"})
            try:
                data = await request.json()
            except Exception as e:
                return JSONResponse(status_code=400, content={"error": f"invalid JSON: {e}"})
            p = self._personas[name]

            # Numeric setters silently coerce bad input to None / defaults and
            # return the resolved value. Capture rejections so the portal can
            # surface them instead of pretending the save was clean. The apply
            # chokepoint is shared with the POST /personas create route.
            rejected: List[str] = []
            apply_persona_patch_body(p, data, rejected)

            unknown = sorted(set(data.keys()) - _KNOWN_PATCH_KEYS)
            if unknown:
                logger.warning(f"PATCH /persona/{name}: unknown fields ignored: {unknown}")

            try:
                save_personas_to_file(self._personas, self._system_persona_names)
            except Exception as e:
                logger.error(f"Persona save failed for {name}: {e}")
                return JSONResponse(
                    status_code=500,
                    content={
                        "error": "save_failed", "detail": str(e), "rejected_fields": rejected,
                        "rejected_reasons": rejection_reasons(rejected), "unknown_fields": unknown,
                    },
                )
            logger.info(f"Updated and saved persona settings for {name} (rejected={rejected}, unknown={unknown})")
            await self._audit_control_change(
                "persona_patch", name,
                {"fields": sorted(set(data.keys()) - set(unknown))},
                {"rejected": rejected, "unknown": unknown},
            )
            return {
                "result": "success",
                "rejected_fields": rejected,
                # DP-513: the rule each rejected value broke, so the portal
                # can say why instead of naming the key.
                "rejected_reasons": rejection_reasons(rejected),
                "unknown_fields": unknown,
            }

        @self.app.get("/api/v1/infra/status")
        async def infra_status() -> Any:
            """DP-439 INFRA panel reads: pve_status + gpu_status + list_models
            (+ DP-465 sandbox_net_status), each section ok or error on its own.
            Open like every GET (DP-333)."""
            sections = await infra_panel.read_status(self._tool_manager)
            return {
                "enabled": bool(global_config.PVE_TOOLS_ENABLED),
                # DP-536: whether the install form's HuggingFace tools are on.
                "hf_enabled": bool(global_config.HF_TOOLS_ENABLED),
                **sections,
            }

        @self.app.post("/api/v1/infra/lookup")
        async def infra_lookup(request: Request) -> Any:
            """DP-536 INFRA panel lookup: hf_search / hf_files / install_status,
            and the LOGS panel's list_containers / container_logs (DP-540).
            A read with an argument, run on request. Operator-token gated like
            every POST (it reaches HuggingFace and the node); not audited."""
            try:
                body = await request.json()
            except (json.JSONDecodeError, ValueError):
                return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
            lookup, args, error = infra_panel.validate_lookup(body)
            if error is not None or lookup is None:
                return JSONResponse(status_code=400, content={"error": error})
            return await infra_panel.run_lookup(self._tool_manager, lookup, args)

        @self.app.post("/api/v1/infra/action")
        async def infra_action(request: Request) -> Any:
            """DP-439 INFRA panel action. Operator-token gated by the control-plane
            middleware; the operator's click is the approval, so it runs directly
            instead of parking (see src/interfaces/infra_panel.py)."""
            try:
                body = await request.json()
            except (json.JSONDecodeError, ValueError):
                return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
            action, args, error = infra_panel.validate_action(body)
            if error is not None or action is None:
                return JSONResponse(status_code=400, content={"error": error})
            logger.info("INFRA panel action %s %s", action, args)
            result = await infra_panel.run_action(self._tool_manager, action, args)
            await self._audit_control_change(
                "infra_action", args.get("name") or args.get("vmid") or args.get("box") or "node",
                {"action": action, "args": args},
                {"status": result.get("status"), "target": result.get("target")},
            )
            return result

        @self.app.get("/api/extra/perf")
        async def get_perf() -> Any:
            """Backend processing counters, forwarded from KCPP — or, on a
            Strata backend (no such route), projected from its /metrics.

            Deliberately NOT `_forward_get`: its failure mode is a 200 carrying
            the fallback body, and the only honest fallback here is `{}`. An
            empty object passes every truthiness check the statusline makes
            while `idle === 0` reads false — so a *stopped* KCPP renders as a
            healthy idle backend, which is the one thing this line exists to
            tell you apart. Answer with a status the caller can distinguish.

            `timeout` is per-request rather than on the shared client, whose
            `timeout=None` is load-bearing for streaming generations that
            legitimately run for minutes.
            """
            try:
                r = await self._http.get(
                    f"{local_base_url()}/api/extra/perf", timeout=_PERF_TIMEOUT_S
                )
                if r.status_code == 404:
                    # Not KoboldCPP. A Strata backend reports the same facts
                    # on /metrics (DP-417).
                    r = await self._http.get(
                        f"{local_base_url()}/metrics", timeout=_PERF_TIMEOUT_S
                    )
                    projected = _perf_from_strata_metrics(r.json() if r.content else None)
                    if r.status_code == 200 and projected is not None:
                        return JSONResponse(status_code=200, content=projected)
                    logger.warning(f"metrics upstream answered {r.status_code} with an unusable body")
                    return JSONResponse(status_code=503, content={"error": "backend_unreachable"})
                body = r.json() if r.content else None
                # `idle` is the field the portal keys on; a body without it is
                # not a perf sample no matter what status carried it.
                if r.status_code == 200 and isinstance(body, dict) and "idle" in body:
                    return JSONResponse(status_code=200, content=body)
                logger.warning(f"perf upstream answered {r.status_code} with an unusable body")
            except Exception as e:
                # Generic reason to the client — the exception text can carry
                # the upstream URL (memory/project/decisions/security/2026-05-27-kobold-stack-trace-exposure.md).
                logger.warning(f"perf fetch failed: {e}")
            return JSONResponse(status_code=503, content={"error": "backend_unreachable"})

        @self.app.get("/api/extra/prefill")
        async def get_prefill() -> Any:
            """Live prompt-ingestion progress, from the kcpp-progress sidecar —
            or projected from Strata's /metrics ``live`` block (DP-433).

            NOT a KoboldCPP route — KCPP has no API for this. Its `last_*` perf
            fields are frozen for the duration of a run, so the only source of
            per-batch prefill progress is KCPP's stdout, which a sidecar next to
            the model host tails and serves (`services/kcpp-progress`).

            Strata exposes prompt ingestion and decode progress natively in its
            ``GET /metrics`` ``live`` block, so when no sidecar is configured
            (or when running against Strata), this route queries Strata's
            ``/metrics`` and projects it onto the same contract.

            Optional by design: with `KOBOLD_PROGRESS_URL` unset and no Strata
            metrics answering, this reports `available: false` and the portal
            falls back to last-completed counters rather than showing a broken bar.
            """
            base = _kobold_progress_url()
            if base:
                try:
                    r = await self._http.get(f"{base}/progress", timeout=2.0)
                    if r.status_code != 200:
                        return JSONResponse(content={"available": False, "reason": "upstream_error"})
                    body = r.json() if r.content else {}
                    # Re-project rather than passing the sidecar's body through, so
                    # a future sidecar field cannot silently reach the browser.
                    # Inside the `try` on purpose: this is where a sidecar that
                    # answers 200 with a JSON *array*, or a counter as a
                    # non-numeric string, blows up — and the contract this route
                    # promises is that it always degrades to `available: false`,
                    # never that it 500s.
                    if not isinstance(body, dict):
                        raise TypeError(f"sidecar body is {type(body).__name__}, not an object")
                    projected = {
                        "available": True,
                        "phase": str(body.get("phase", "idle")),
                        "processed": int(body.get("processed") or 0),
                        "total": int(body.get("total") or 0),
                        "generated": int(body.get("generated") or 0),
                        "generate_total": int(body.get("generate_total") or 0),
                        "run": int(body.get("run") or 0),
                    }
                    return JSONResponse(content=projected)
                except Exception as e:
                    # Data-plane route: the exception text can carry the upstream URL,
                    # so log it and return a generic reason
                    # (memory/project/decisions/security/2026-05-27-kobold-stack-trace-exposure.md).
                    logger.debug(f"prefill progress sidecar fetch failed: {e}")

            # Strata fallback: no sidecar configured or sidecar unreachable, check /metrics
            try:
                r = await self._http.get(f"{local_base_url()}/metrics", timeout=2.0)
                if r.status_code == 200:
                    strata_projected = _prefill_from_strata_metrics(r.json() if r.content else None)
                    if strata_projected is not None:
                        return JSONResponse(content=strata_projected)
            except Exception as e:
                logger.debug(f"prefill Strata metrics fetch failed: {e}")

            if base:
                return JSONResponse(content={"available": False, "reason": "unreachable"})
            return JSONResponse(content={"available": False, "reason": "not_configured"})

        @self.app.get("/api/v1/inference/servers")
        async def get_inference_servers() -> Any:
            """DP-499: one entry per box behind the inference router, for the
            statusline's per-server rows: the router's own view (health, the
            jobs running there and who they are for, held requests) plus that
            box's counters in the `/api/extra/perf` + `/api/extra/prefill`
            shapes the single-server line already reads.

            The counters come from the router's 3 s poll of each box, not from
            here: the R9700 sits behind a loopback proxy on CT100 that derpr's
            container cannot reach. `prefill` is Strata's live block only: the
            kcpp-progress sidecar (`KOBOLD_PROGRESS_URL`) names no router box, so
            a kcpp row shows last-completed counters, not a live ingest bar.
            `available: false` whenever the local URL
            is not a router (the statusline switch pinned one box) — the portal
            then shows its single row from `/api/extra/perf`."""
            try:
                r = await self._http.get(f"{local_base_url()}/router/status", timeout=_PERF_TIMEOUT_S)
                body = r.json() if r.status_code == 200 and r.content else None
            except Exception as e:
                # Generic reason only: the exception text can carry the upstream URL.
                logger.debug(f"router status fetch failed: {e}")
                return JSONResponse(content={"available": False, "reason": "unreachable"})
            if not isinstance(body, dict) or not isinstance(body.get("backends"), list):
                return JSONResponse(content={"available": False, "reason": "not_a_router"})
            # A router from before DP-499 reports no jobs or metrics: its rows
            # would all read "no metrics", worse than the single line it replaces.
            if not any(isinstance(b, dict) and "jobs" in b for b in body["backends"]):
                return JSONResponse(content={"available": False, "reason": "router_too_old"})
            try:
                return JSONResponse(content=_servers_from_router_status(body))
            except (TypeError, ValueError, AttributeError) as e:
                # A malformed sample (a counter as a non-numeric string) degrades
                # like its sibling routes do, rather than 500ing every poll.
                logger.warning(f"router status could not be projected: {e}")
                return JSONResponse(content={"available": False, "reason": "unreadable"})

        @self.app.post("/chat/completions")
        @self.app.post("/v1/chat/completions")
        async def oai_chat_completions(request: Request) -> Any:
            """Thin SSE transcoder over `chat_system.stream_response`.

            Phase D (2026-04-28): the engine is the single source of truth.
            Client `data["messages"]` is discarded — history is rebuilt from
            DB. Only `derpr_user_text` (or fallback last-user scan for
            non-portal clients) drives the user turn. Retry/edit/delete
            already round-trip via PATCH/DELETE/version routes, so DB == UI.
            See memory/project/decisions/portal-ui/2026-04-28-portal-engine-as-source-of-truth.md.
            """
            data = await request.json()
            is_retry = bool(data.get("derpr_retry"))
            sidecar_user = data.get("derpr_user_text")
            is_stream = bool(data.get("stream"))
            # The request's own `model` wins: the active persona is one
            # engine-wide setting, so a second tab switching it would otherwise
            # route this tab's turn into another persona's conversation (and,
            # with the DP-447 stale-view guard, refuse every send). Clients that
            # name no persona (or a backend model id) keep the active one.
            requested = data.get("model")
            persona_name = (
                requested if isinstance(requested, str) and requested in self._personas
                else self._get_current_persona_name()
            )
            # DP-136 channel scoping: the portal may target a specific channel
            # (and optionally user_identifier/server_id). Defaults preserve the
            # single web_ui/portal behavior. Creating a "new channel" is just
            # submitting the first turn with a fresh `channel` string — the
            # engine's memory_mode then governs isolation (see get_view_history).
            channel = data.get("channel") or "web_ui"
            user_identifier = data.get("user_identifier") or "portal"
            server_id = data.get("server_id") or None

            if isinstance(sidecar_user, str) and sidecar_user.strip():
                user_text: str = sidecar_user
            else:
                user_text = self._find_last_user_content(data.get("messages") or []) or ""

            # Client message array: used only as a non-portal fallback (above)
            # and by the non-stream path; the streaming path discards it so the
            # engine's DB stays the source of truth for history.
            msgs_in = data.get("messages") or []

            # DP-277 chat-box command routing: chat is data-plane (anonymous
            # callers get operator=False and control commands are refused),
            # but a valid operator token on the request elevates the origin so
            # typed dev commands keep working from the operator's own portal.
            # channel/user_identifier above are caller-supplied and carry no
            # authority; only the token does.
            origin = Origin(
                transport="portal",
                channel_id=channel,
                author_id=user_identifier,
                operator=self._valid_control_token(self._extract_control_token(request)),
            )

            # Extract sampling parameters from the OAI request for the local engine
            local_inference_config = {
                "temperature": data.get("temperature"),
                "top_p": data.get("top_p"),
                "top_k": data.get("top_k"),
                "max_tokens": data.get("max_tokens") or data.get("max_completion_tokens"),
                "stop_sequence": data.get("stop"),
            }
            # Kobold sampler extras (KoboldCPP request-field names)
            for k in ("rep_pen", "rep_pen_range", "rep_pen_slope",
                      "min_p", "typical", "tfs", "max_context_length"):
                if data.get(k) is not None:
                    local_inference_config[k] = data[k]

            # DP-447 continue: extend the trailing assistant reply in place.
            # `derpr_think_open` says whether its thinking is still open when
            # the row alone cannot tell (closed thinking, no reply yet);
            # `derpr_continue_id` is the row the screen means to extend.
            continue_turn: Optional[ContinueTurn] = None
            if data.get("derpr_continue"):
                think_open = data.get("derpr_think_open")
                row_id = data.get("derpr_continue_id")
                continue_turn = ContinueTurn(
                    think_open=think_open if isinstance(think_open, bool) else None,
                    row_id=row_id if isinstance(row_id, int) and not isinstance(row_id, bool) else None,
                )

            # DP-523: the row a retry means to replace (or answer) — the last
            # one on the portal's screen. Refused in the kernel when it is not
            # the row the retry would overwrite. Absent = no check.
            raw_retry_id = data.get("derpr_retry_id")
            retry_row_id: Optional[int] = (
                raw_retry_id if is_retry and isinstance(raw_retry_id, int)
                and not isinstance(raw_retry_id, bool) else None
            )

            # DP-487: one running turn per conversation. Checked before the
            # stale-view guard, which would also refuse (the running turn has
            # saved its user row) but with an answer the portal cannot act on:
            # this one carries the run to re-attach to.
            turn_key = (persona_name, user_identifier, channel, server_id)
            running = self._turn_runs.active(turn_key) if persona_name else None
            if running is not None:
                return self._turn_running_response(running)
            client_run_id = data.get("derpr_run_id")

            # DP-447 stale-view guard: the portal says which message its screen
            # ends on. History is rebuilt from the DB, so a stale screen would
            # not corrupt the prompt — but a send, retry or continue would act
            # on a conversation the operator cannot see. Absent = no check
            # (non-portal clients).
            if persona_name and "derpr_expected_last_id" in data:
                expected = data.get("derpr_expected_last_id")
                actual = await asyncio.to_thread(
                    self._last_transcript_id,
                    persona_name, user_identifier, channel, server_id,
                )
                if expected != actual:
                    logger.info(
                        "OAI chat refused: stale view (persona=%s channel=%s "
                        "expected_last_id=%s actual=%s)",
                        persona_name, channel, expected, actual,
                    )
                    return JSONResponse(status_code=409, content={
                        "error": {
                            "code": "stale_view",
                            "message": "The conversation changed since this page loaded it.",
                        },
                        "derpr_last_id": actual,
                    })

            logger.info(
                f"OAI chat -> stream_response (stream={is_stream}, "
                f"retry={is_retry}, continue={continue_turn is not None}, "
                f"persona={persona_name}, user_text_len={len(user_text)})"
            )

            if not is_stream:
                full_text = ""
                reasoning: Optional[str] = None
                assistant_id: Optional[int] = None
                async for ev in self._stream_response(
                    persona_name=persona_name,
                    user_identifier=user_identifier,
                    channel=channel,
                    server_id=server_id,
                    message=user_text,
                    is_retry=is_retry,
                    continue_turn=continue_turn,
                    retry_row_id=retry_row_id,
                    local_inference_config=local_inference_config,
                    client_messages=msgs_in or None,
                    origin=origin,
                ):
                    if isinstance(ev, DoneEvent):
                        full_text = ev.text
                        reasoning = ev.reasoning
                        assistant_id = ev.assistant_id
                    elif isinstance(ev, ErrorEvent):
                        return JSONResponse(
                            status_code=502,
                            content={"error": {"message": ev.message}},
                        )
                message: Dict[str, Any] = {"role": "assistant", "content": full_text}
                if reasoning:
                    # Same field as the stream's deltas (DP-434).
                    message["reasoning_content"] = reasoning
                return JSONResponse(content={
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": message,
                        "finish_reason": "stop",
                    }],
                    "derpr_assistant_id": assistant_id,
                })

            # Optional wire-level dump: set DERPR_DEBUG_SSE_DUMP=1 (or a dir path)
            # to capture the incoming request JSON + every outgoing SSE chunk to
            # a per-request file under <dir>/derpr_sse_<ts>_<persona>.log. Use
            # when the portal swallows a turn so we can replay exactly what hit
            # the wire. Default dir: ./logs/sse_dumps. Zero overhead when unset.
            dump_setting = os.environ.get("DERPR_DEBUG_SSE_DUMP", "").strip()
            dump_fh = None
            if dump_setting:
                dump_dir = dump_setting if dump_setting not in ("1", "true", "TRUE") else "logs/sse_dumps"
                try:
                    os.makedirs(dump_dir, exist_ok=True)
                    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
                    dump_path = os.path.join(
                        dump_dir, f"derpr_sse_{ts}_{persona_name or 'nopersona'}.log"
                    )
                    dump_fh = open(dump_path, "w", encoding="utf-8")
                    dump_fh.write("=== REQUEST ===\n")
                    dump_fh.write(json.dumps({
                        "ts": ts,
                        "persona": persona_name,
                        "is_retry": is_retry,
                        "is_stream": is_stream,
                        "user_text": user_text,
                        "derpr_user_text_sidecar": sidecar_user,
                        "msg_count": len(msgs_in),
                        "roles": [m.get("role") for m in msgs_in],
                        "local_inference_config": local_inference_config,
                        "raw_body": data,
                    }, ensure_ascii=False, indent=2, default=str))
                    dump_fh.write("\n\n=== SSE STREAM ===\n")
                    dump_fh.flush()
                    logger.warning("SSE dump enabled — writing to %s", dump_path)
                except Exception as e:
                    logger.error("SSE dump init failed: %s", e)
                    dump_fh = None

            def _dump_write(label: str, payload: bytes) -> None:
                if dump_fh is None:
                    return
                try:
                    dump_fh.write(f"--- {label} ---\n")
                    dump_fh.write(payload.decode("utf-8", errors="replace"))
                    if not payload.endswith(b"\n"):
                        dump_fh.write("\n")
                    dump_fh.flush()
                except Exception:
                    pass

            def events() -> AsyncIterator[GenerationEvent]:
                # In the Engine Adapter, we DISCARD the client-side message array
                # (msgs_in) to ensure the engine's DB is the source of truth for
                # history. This prevents the 'hollow history' issue where the
                # UI might be empty but the DB has rich context.
                return self._stream_response(
                    persona_name=persona_name,
                    user_identifier=user_identifier,
                    channel=channel,
                    server_id=server_id,
                    message=user_text,
                    is_retry=is_retry,
                    continue_turn=continue_turn,
                    retry_row_id=retry_row_id,
                    local_inference_config=local_inference_config,
                    client_messages=None,  # Explicitly None to force DB history rebuild
                    origin=origin,
                )

            def to_frames(ev: GenerationEvent) -> List[bytes]:
                # Rich diagnostic dump for DoneEvent (dump-only, not a
                # wire frame) — preserved alongside the shared transcoder.
                if dump_fh is not None and isinstance(ev, DoneEvent):
                    _dump_write(
                        "DoneEvent",
                        json.dumps({
                            "assistant_id": ev.assistant_id,
                            "user_interaction_id": ev.user_interaction_id,
                            "response_type": getattr(ev.response_type, "name", str(ev.response_type)),
                            "final_text_len": len(ev.text or ""),
                            "final_text_preview": (ev.text or "")[:500],
                        }, ensure_ascii=False).encode("utf-8"),
                    )
                out = []
                for label, frame in self._event_to_sse(ev):
                    _dump_write(label, frame)
                    out.append(frame)
                return out

            def on_finish(outcome: str) -> None:
                if dump_fh is None:
                    return
                if outcome == "cancelled":
                    _dump_write("CANCELLED", b"stopped / asyncio.CancelledError")
                try:
                    dump_fh.write("\n=== END ===\n")
                    dump_fh.close()
                except Exception:
                    pass

            # DP-487: re-checked here, with no await before start(): the
            # stale-view guard above awaits a thread, and a second send or a
            # stop landing in that window must still be seen.
            running = self._turn_runs.active(turn_key) if persona_name else None
            if running is not None:
                on_finish("refused")
                return self._turn_running_response(running)
            if self._turn_runs.cancelled_before_start(client_run_id):
                on_finish("refused")
                return self._stopped_before_start_response()

            # DP-487: the turn runs as its own task; this response is only its
            # first follower, so a disconnect no longer ends the turn. The
            # engine saves a stopped turn when the task is cancelled (POST
            # /v1/chat/cancel), exactly as it used to on disconnect.
            run = self._turn_runs.start(
                turn_key, "chat", events, to_frames,
                error_frames=self._error_frames,
                continue_id=continue_turn.row_id if continue_turn else None,
                on_finish=on_finish,
                run_id=client_run_id,
            )
            return self._sse_response(self._follow_sse(run, 0))

        # ---------- DP-292 memory import panel ----------
        # Operator inventory + ingest for Hindsight banks. Reads are open
        # (GET); mutations (DELETE/POST) pass the control-plane auth middleware
        # (DERPR_CONTROL_TOKEN). Backend failures map through _run_backend
        # (501 on SQLite, upstream code on HindsightAPIError, 502 on transport).

        @self.app.get("/api/v1/memory/banks")
        async def memory_list_banks() -> Any:
            return await self._run_backend(self._memory_backend.list_banks())

        @self.app.get("/api/v1/memory/banks/{bank_id}/documents")
        async def memory_list_documents(
            bank_id: str,
            q: Optional[str] = None,
            tags: Optional[str] = None,
            limit: Optional[int] = None,
            offset: Optional[int] = None,
        ) -> Any:
            tag_list = [t for t in tags.split(",") if t] if tags else None
            return await self._run_backend(
                self._memory_backend.list_documents(
                    bank_id, q=q, tags=tag_list, limit=limit, offset=offset,
                )
            )

        @self.app.get("/api/v1/memory/banks/{bank_id}/operations")
        async def memory_list_operations(
            bank_id: str,
            status: Optional[str] = None,
            type: Optional[str] = None,
            limit: Optional[int] = None,
            offset: Optional[int] = None,
        ) -> Any:
            # `type` shadows the builtin only in this route's local scope; it is
            # the upstream query-param name (client maps it to op_type).
            return await self._run_backend(
                self._memory_backend.list_operations(
                    bank_id, status=status, op_type=type, limit=limit, offset=offset,
                )
            )

        @self.app.delete("/api/v1/memory/banks/{bank_id}/documents/{document_id:path}")
        async def memory_delete_document(bank_id: str, document_id: str) -> Any:
            # {document_id:path} — relpath keys from ingest_path contain slashes.
            return await self._run_backend(
                self._memory_backend.delete_document(bank_id, document_id)
            )

        @self.app.get("/api/v1/memory/rebuild")
        async def memory_rebuild_status() -> Any:
            """DP-506: the rebuild job's progress, plus the personas a new run
            would rebuild (each loses its whole bank)."""
            return {**self._memory_rebuild.snapshot(),
                    "targets": self._memory_persona_names()}

        @self.app.post("/api/v1/memory/rebuild")
        async def memory_rebuild_start(request: Request) -> Any:
            """DP-506: purge every memory persona's Hindsight bank and send its
            chat history back. Operator-token gated by the control-plane
            middleware; the body must carry `confirm: "PURGE"`."""
            try:
                body = await request.json()
            except (json.JSONDecodeError, ValueError):
                body = None
            if not isinstance(body, dict) or body.get("confirm") != CONFIRM_PHRASE:
                return JSONResponse(
                    status_code=400,
                    content={"error": f'confirm must be "{CONFIRM_PHRASE}"'},
                )
            from src.memory.backend import HindsightBackend
            if not isinstance(self._memory_backend, HindsightBackend):
                return JSONResponse(
                    status_code=501,
                    content={"error": "memory backend is not Hindsight "
                                      "(set MEMORY_BACKEND=hindsight)"},
                )
            if self._memory_rebuild.running:
                return JSONResponse(status_code=409,
                                    content={"error": "a memory rebuild is already running"})
            names = self._memory_persona_names()
            if not names:
                return JSONResponse(status_code=400,
                                    content={"error": "no persona has long-term memory on"})
            # Start before the first await: the `running` check above and the
            # start must not be split by a yield, or two POSTs both pass it.
            started = self._memory_rebuild.start(self._rebuild_persona_memory, names)
            logger.warning("Memory rebuild started from the portal: %s", names)
            await self._audit_control_change("memory_rebuild", ",".join(names),
                                             {"personas": names})
            return JSONResponse(status_code=202, content={**started, "targets": names})

        @self.app.post("/api/v1/memory/banks/{bank_id}/upload")
        async def memory_upload(
            bank_id: str,
            files: List[UploadFile] = File(...),
            tags: Optional[str] = Form(None),
        ) -> Any:
            # md/txt are retained as-is; a KoboldCpp Lite save (.json) is
            # first converted to a transcript (DP-252). Filename-keyed
            # idempotency. PDF deferred. Operator uploads are trusted.
            guard = self._import_surface_501()
            if guard is not None:
                return guard  # SQLite backend: no-op retain would fake success
            base_tags = [t for t in (tags or "").split(",") if t] or ["ingest", "upload"]
            now = datetime.now(timezone.utc)
            tagger = self._date_tagger
            results: List[Dict[str, Any]] = []
            for f in files:
                name = f.filename or "untitled"
                ext = os.path.splitext(name)[1].lower()
                if ext not in (".md", ".txt", ".json"):
                    results.append({"file": name, "status": "rejected",
                                    "reason": "only .md/.txt or a Lite save .json supported"})
                    continue
                raw = await f.read()
                try:
                    content = raw.decode("utf-8")
                except UnicodeDecodeError:
                    results.append({"file": name, "status": "rejected",
                                    "reason": "not valid utf-8"})
                    continue
                fallback_ts = now
                file_tags: List[str] = []
                extra_meta: Dict[str, str] = {}
                if ext == ".json":
                    try:
                        transcript = parse_lite_save(
                            json.loads(content), tz=ZoneInfo(global_config.LOCAL_TZ),
                        )
                    except NotALiteSave as e:
                        results.append({"file": name, "status": "rejected", "reason": str(e)})
                        continue
                    except ValueError:  # JSONDecodeError
                        results.append({"file": name, "status": "rejected",
                                        "reason": "invalid JSON"})
                        continue
                    content = transcript.render()
                    # Undated saves anchor to the export time in the filename,
                    # an upper bound on the conversation (upload time is not).
                    fallback_ts = export_time_from_filename(
                        name, tz=ZoneInfo(global_config.LOCAL_TZ),
                    ) or now
                    file_tags = ["source:kobold-lite"]
                    extra_meta = {
                        "format": "kobold-lite-save",
                        "turns": str(transcript.turn_count()),
                        "reasoning_stripped": str(transcript.reasoning_stripped).lower(),
                    }
                # Anchor to the date the content is about (upload time is the
                # fallback when the body carries no date). DP-292 phase 2.
                ts, date_tags, date_meta = await resolve_ingest_anchor(
                    content, fallback_ts=fallback_ts, clamp_now=now, llm_tagger=tagger,
                    max_chars=global_config.DATE_EXTRACTION_MAX_CHARS,
                )
                metadata = {"source": "upload", "filename": name,
                            "untrusted": "false", **extra_meta, **date_meta}
                res = await self._run_backend(
                    self._memory_backend.retain_document(
                        bank_id, document_id=name, content=content,
                        tags=list(base_tags) + file_tags + date_tags, metadata=metadata,
                        timestamp=ts,
                    )
                )
                if isinstance(res, JSONResponse):
                    return res  # backend error (e.g. SQLite 501) — surface it
                results.append({"file": name, "status": "accepted",
                                "document_id": name,
                                "content_date": date_meta["content_date"],
                                "date_source": date_meta["content_date_source"]})
            return {"bank": bank_id, "results": results}

        @self.app.post("/api/v1/memory/banks/{bank_id}/ingest_url")
        async def memory_ingest_url(bank_id: str, request: Request) -> Any:
            guard = self._import_surface_501()
            if guard is not None:
                return guard  # SQLite backend: no-op retain would fake success
            body = await request.json()
            url = (body.get("url") or "").strip()
            if not url:
                return JSONResponse(status_code=400, content={"error": "url required"})
            tags = body.get("tags") or ["ingest", "url"]
            try:
                resp = await self._http.get(url, timeout=30.0, follow_redirects=True)
                resp.raise_for_status()
            except httpx.HTTPError as e:
                return JSONResponse(status_code=502, content={"error": f"fetch failed: {e}"})
            content = resp.text
            now = datetime.now(timezone.utc)
            ts, date_tags, date_meta = await resolve_ingest_anchor(
                content, fallback_ts=now, clamp_now=now,
                llm_tagger=self._date_tagger,
                max_chars=global_config.DATE_EXTRACTION_MAX_CHARS,
            )
            metadata = {"source": "url", "url": url,
                        "untrusted": "false", **date_meta}
            res = await self._run_backend(
                self._memory_backend.retain_document(
                    bank_id, document_id=url, content=content,
                    tags=list(tags) + date_tags, metadata=metadata, timestamp=ts,
                )
            )
            if isinstance(res, JSONResponse):
                return res
            return {"bank": bank_id, "document_id": url,
                    "status": "accepted", "bytes": len(content),
                    "content_date": date_meta["content_date"],
                    "date_source": date_meta["content_date_source"]}

        @self.app.post("/api/v1/memory/banks/{bank_id}/ingest_path")
        async def memory_ingest_path(bank_id: str, request: Request) -> Any:
            from pathlib import Path as _Path
            from src.tools.ingest_path import IngestPathHandler
            body = await request.json()
            path = (body.get("path") or "").strip()
            if not path:
                return JSONResponse(status_code=400, content={"error": "path required"})
            glob = body.get("glob") or "**/*.md"
            force = bool(body.get("force", False))
            handler = IngestPathHandler(
                self._memory_backend,
                cache_dir=global_config.INGEST_CACHE_DIR,
                date_tagger=self._date_tagger,
            )
            root = _Path(path).expanduser().resolve()
            return await self._run_backend(
                handler.ingest_root(bank_id, root, glob, force)
            )

    @staticmethod
    def _sse_response(body: AsyncIterator[bytes]) -> StreamingResponse:
        return StreamingResponse(
            body,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "Connection": "keep-alive",
            },
        )

    @classmethod
    def _error_frames(cls, message: str) -> List[bytes]:
        return [frame for _label, frame in cls._event_to_sse(ErrorEvent(message=message))]

    @classmethod
    async def _follow_sse(cls, run: Any, start: int) -> AsyncIterator[bytes]:
        """One follower of a turn run (DP-487). A disconnect cancels only
        this generator; the run keeps going."""
        try:
            async for frame in run.follow(start):
                yield frame
        except ReplayGone:
            # Fell behind the replay window — end this follower cleanly; the
            # finished reply is in the transcript.
            for frame in cls._error_frames(
                "Lost the live stream of this reply; it will appear when it finishes."
            ):
                yield frame

    @staticmethod
    def _stopped_before_start_response() -> JSONResponse:
        """409 for a turn whose stop arrived first (DP-487). Nothing ran and
        nothing was written."""
        return JSONResponse(status_code=409, content={
            "error": {"code": "stopped", "message": "Stopped before it started."},
        })

    def _turn_running_response(self, run: Any) -> JSONResponse:
        """409 for a send into a conversation that already has a running turn
        (DP-487): carries the run so the portal attaches instead."""
        return JSONResponse(status_code=409, content={
            "error": {"code": "turn_running",
                      "message": "A reply is still being written in this conversation."},
            "derpr_run": run.info(),
        })

    @staticmethod
    def _event_to_sse(ev: GenerationEvent) -> List[Tuple[str, bytes]]:
        """Transcode one generation event into labelled SSE wire frames.

        Returns (debug_label, frame_bytes) pairs — usually one, but DoneEvent
        and ErrorEvent emit several (optional content delta, id-frame, [DONE]).
        Shared by the chat-completions stream and the confirm-resume stream so
        both speak the same wire protocol; the label feeds the optional SSE dump.
        """
        frames: List[Tuple[str, bytes]] = []

        def delta_frame(field: str, text: str) -> bytes:
            chunk = json.dumps({
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {field: text}}],
            })
            return f"data: {chunk}\n\n".encode("utf-8")

        if isinstance(ev, TokenEvent):
            frames.append(("TokenEvent", delta_frame("content", ev.delta)))
        elif isinstance(ev, ReasoningEvent):
            # The field OpenAI-compatible reasoning servers use (DP-434), so
            # the portal never has to parse thinking back out of `content`.
            frames.append(("ReasoningEvent", delta_frame("reasoning_content", ev.delta)))
        elif isinstance(ev, ToolCallStartEvent):
            payload_obj: Dict[str, Any] = {
                "tool_name": ev.tool_name,
                "arguments": ev.arguments,
                "call_id": ev.call_id,
            }
            if ev.group_id is not None:
                payload_obj["group_id"] = ev.group_id
            frames.append((
                "ToolCallStartEvent",
                f"event: derpr-tool-start\ndata: {json.dumps(payload_obj)}\n\n".encode("utf-8"),
            ))
        elif isinstance(ev, ToolCallResultEvent):
            payload_obj = {
                "call_id": ev.call_id,
                "tool_name": ev.tool_name,
                "result": ev.result,
                "error": ev.error,
            }
            if ev.group_id is not None:
                payload_obj["group_id"] = ev.group_id
            frames.append((
                "ToolCallResultEvent",
                f"event: derpr-tool-result\ndata: {json.dumps(payload_obj)}\n\n".encode("utf-8"),
            ))
        elif isinstance(ev, PendingConfirmationEvent):
            # A write parked for CONFIRM-mode approval. Carries the structured
            # calls + a resume token so the portal can render approve/deny and
            # POST back to /api/v1/persona/{name}/confirm. The terminal DoneEvent
            # that follows ends the stream without echoing this text into the
            # chat bubble — the modal is the canonical surface.
            #
            # Egress scrub: `ev.write_calls` is the RAW call the server keeps
            # in order to execute it on approval, so unlike `ev.text` and
            # `ev.audit_info` (both scrubbed upstream at the write gate) its
            # arguments still hold real secret values. The frame is display
            # only — the portal approves by POSTing back the `token`, never the
            # arguments — so redacting here costs nothing and stops a secret
            # from crossing to a browser that may cache or log it.
            #
            # Scrubs the assembled dict rather than the arguments alone so a
            # field added to this frame later is covered without a second
            # thought; re-scrubbing the already-clean fields is idempotent.
            payload = json.dumps(get_scrubber().scrub({
                "text": ev.text,
                "persona": ev.persona_name,
                "token": ev.token,
                "calls": [
                    {
                        "name": c.get("name"),
                        "arguments": c.get("arguments", {}),
                        "id": c.get("id"),
                    }
                    for c in ev.write_calls
                ],
                "audit_info": ev.audit_info,
            }))
            frames.append((
                "PendingConfirmationEvent",
                f"event: derpr-confirm\ndata: {payload}\n\n".encode("utf-8"),
            ))
        elif isinstance(ev, DoneEvent):
            # Dev-command responses carry their full text on the DoneEvent and
            # emit no TokenEvents (no LLM call), so unlike LLM turns the text was
            # never streamed. Transcode it as a content delta here or the portal
            # shows a blank reply even though the command ran + persisted.
            # A REACTION (DP-449, codr's delivered-into-task ack) is not
            # persisted either, so the portal shows the emoji as this turn's
            # reply the same way; a reload drops it, as nothing stores it.
            if ev.response_type in (ResponseType.DEV_COMMAND, ResponseType.REACTION) and ev.text:
                frames.append(("DevCommandText", delta_frame("content", ev.text)))
            # DP-130 history contract (C3): emit the `event: derpr` id-frame on
            # EVERY terminal turn — including parked writes (assistant_id=None),
            # tool-only, and aborts. Carrying user_id, assistant_id (null when
            # parked), response_type, and a stable ephemeral_chunk_id for the
            # unpersisted confirmation chunk means the client never has to advance
            # an id array positionally, so it can no longer drift vs the visible
            # story. The transcript endpoint is the authoritative re-sync source.
            rtype = getattr(ev.response_type, "name", str(ev.response_type))
            frame = (
                f"event: derpr\n"
                f"data: {json.dumps({'user_id': ev.user_interaction_id, 'assistant_id': ev.assistant_id, 'response_type': rtype, 'ephemeral_chunk_id': ev.ephemeral_chunk_id})}\n\n"
            )
            frames.append(("derpr-id-frame", frame.encode("utf-8")))
            frames.append(("DONE", b"data: [DONE]\n\n"))
        elif isinstance(ev, ErrorEvent):
            err = json.dumps({"error": {"message": ev.message}})
            frames.append(("ErrorEvent", f"data: {err}\n\n".encode("utf-8")))
            frames.append(("DONE", b"data: [DONE]\n\n"))
        return frames

    @staticmethod
    def _find_last_user_content(messages: List[Dict[str, Any]]) -> Optional[str]:
        """Scan messages in reverse for the last role=='user' entry with string content."""
        for msg in reversed(messages):
            if msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return content
            # OAI vision/tool payloads use content=[{type:'text', text:...}, ...]
            if isinstance(content, list):
                parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                joined = "".join(parts).strip()
                if joined:
                    return joined
        return None

    @staticmethod
    def _assembled_to_dict(assembled: "AssembledRequest") -> Dict[str, Any]:
        """Project an AssembledRequest into the API_CONTRACTS.md §9 wire shape.

        Flattens the resolved GenerationParams (universal fields + kobold sampler
        extras the route forwards) into the `params` block, and zips each wire
        message with its provenance `src` tag. `source: engine.dry_run` +
        `matches_live: true` because the assembler shares the live builder.
        """
        p = assembled.params
        flat: Dict[str, Any] = {
            "temperature": p.temperature,
            "top_p": p.top_p,
            "top_k": p.top_k,
            "max_tokens": p.max_tokens,
            "stop": p.stop_sequences or None,
            "seed": p.seed,
        }
        flat.update(p.get_provider_extras("kobold"))

        messages: List[Dict[str, Any]] = []
        for m, src in zip(assembled.messages, assembled.sources):
            content = m.get("content")
            if m.get("tool_calls"):
                # DP-338: an assistant tool-call row may now carry prose too
                # (the plan for the batch). Showing the prose *instead of* the
                # calls hid them on exactly the rows this ticket touched, from
                # a view whose whole job is proving parity with the live wire
                # array — so both are rendered, prose first.
                calls_json = json.dumps(m["tool_calls"])
                content = f"{content}\n{calls_json}" if content else calls_json
            messages.append({
                "role": m.get("role"),
                "content": content if content is not None else "",
                "src": src,
            })

        return {
            "parity": {
                "source": "engine.dry_run",
                "builder": "chat_system.stream_response",
                "matches_live": True,
            },
            "route": assembled.route,
            "model_name": assembled.model_name,
            "params": flat,
            "messages": messages,
        }

    def _get_current_persona_name(self) -> str:
        if self.active_persona and self.active_persona in self._personas:
            return self.active_persona
        default = getattr(global_config, "KOBOLD_DEFAULT_PERSONA", None)
        if default and default in self._personas:
            return str(default)
        return str(next(iter(self._personas.keys()), "assistant"))

    async def start(self) -> None:
        logger.info(f"Starting Kobold Engine Adapter on http://{self.host}:{self.port}")
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="warning",
                                http=GuardedH11Protocol)
        server = uvicorn.Server(config)
        try:
            await server.serve()
        finally:
            await self._http.aclose()


def create_kobold_engine_adapter(
    chat_system: ChatSystem,
    date_tagger: Optional[LlmTagger] = None,
    mcp_bridge: Optional["McpBridge"] = None,
    job_completion: Optional[JobCompletionHandler] = None,
) -> KoboldEngineAdapter:
    return KoboldEngineAdapter(chat_system, date_tagger=date_tagger,
                               mcp_bridge=mcp_bridge, job_completion=job_completion)
