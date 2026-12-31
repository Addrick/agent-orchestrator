import os
from pathlib import Path
from dotenv import load_dotenv

# =============================================================================
# PATH CONFIGURATION
# =============================================================================
# Resolve the project root directory relative to this config file.
# This ensures file paths remain correct regardless of the execution context (local vs Docker).
CONFIG_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = CONFIG_DIR.parent

# Load environment variables from .env file at the project root
load_dotenv(PROJECT_ROOT / ".env")


# Core directories
# DATA_DIR holds every persistent store and every agent workspace. The default
# sits inside the project tree, which is fine on a dev box; the container sets
# DATA_DIR=/data (DP-410) so no workspace has the app's code as an ancestor —
# agy walks up from its cwd looking for a repo root and instruction files, and
# under /app/data that walk reached derpr's own (DP-408).
DATA_DIR = Path(os.environ["DATA_DIR"]).resolve() if os.environ.get("DATA_DIR") else PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"
CREDENTIALS_DIR = PROJECT_ROOT / "credentials"
TEST_DIR = PROJECT_ROOT / "tests"
TEST_DATABASE_DIR = TEST_DIR / "test_data"

# =============================================================================
# ENVIRONMENT DETECTION
# =============================================================================
# Automatically detect if we are running in a test environment (Pytest sets this var)
IS_TESTING = "PYTEST_CURRENT_TEST" in os.environ or os.environ.get("APP_ENV") == "testing"

# If testing, override core directories to ensure isolation within the tests/ folder
if IS_TESTING:
    DATA_DIR = TEST_DATABASE_DIR
    LOGS_DIR = TEST_DATABASE_DIR / "logs"
    # Create test directories immediately to avoid race conditions
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Ensure essential local directories exist
if not IS_TESTING:
    for directory in [DATA_DIR, LOGS_DIR, CREDENTIALS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# FILE PATHS
# =============================================================================
# JSON Configuration Files
PERSONA_SAVE_FILE = DATA_DIR / "personas.json"
MODEL_SAVE_FILE = (DATA_DIR if IS_TESTING else CONFIG_DIR) / "models.json"
DEFAULT_PERSONA_SAVE_FILE = CONFIG_DIR / "default_personas.json"
SYSTEM_PERSONA_FILE = CONFIG_DIR / 'system_personas.json'
# Agent schedules are per-instance (DP-451): the live copy is DATA_DIR's, seeded
# once from the shipped config, so a dev box never inherits prod's daily runs.
AGENTS_SAVE_FILE = DATA_DIR / "agents.json"
DEFAULT_AGENTS_FILE = CONFIG_DIR / "agents.json"
# The codr task queue (DP-481): per instance, so a task is queued or removed
# without a deploy. config/codr_tasks/ ships the test battery, not the queue.
CODR_TASKS_DIR = DATA_DIR / "codr_tasks"

# Application Logging
CHAT_LOG_LOCATION = LOGS_DIR

# Database Paths
_default_db_path = DATA_DIR / ("test_user_memory.db" if IS_TESTING else "user_memory.db")
MEMORY_DATABASE_FILE = os.environ.get("MEMORY_DATABASE_FILE", str(_default_db_path))

# Legacy/Hardcoded test paths (maintained for backward compatibility in existing tests)
TEST_MEMORY_DATABASE_FILE = TEST_DATABASE_DIR / "test_user_memory.db"
TEST_PERSONA_SAVE_FILE = TEST_DATABASE_DIR / "test_personas.json"


# =============================================================================
# INTERFACE FLAGS
# =============================================================================
# Toggles for enabling/disabling specific application interfaces
DISCORD_BOT = True
GMAIL_BOT = False
WEB_INTERFACE = os.environ.get("WEB_INTERFACE", "False").lower() in ("true", "1", "yes", "on")
KOBOLD_PORT = 5002
# Persona served when a portal/OAI client connects without picking one explicitly.
# Overridable with KOBOLD_DEFAULT_PERSONA env var.
KOBOLD_DEFAULT_PERSONA = os.environ.get("KOBOLD_DEFAULT_PERSONA", "test_persona")
UPDATE_MODELS_ON_STARTUP = True

# =============================================================================
# DISCORD CONFIGURATION
# =============================================================================
DISCORD_CHAR_LIMIT = 2000
DISCORD_STATUS_LIMIT = 128
# Most posts one notification (send_dm / send_to_channel) may split into. A longer
# one is not sent; a single warning with its start is posted instead (DP-486).
DISCORD_MAX_POSTS = 5

# Tool budget for one turn. Counts TOOL CALLS EXECUTED, not LLM round trips.
#
# DP-335 moved the counter. It used to bound loop iterations, which meant the
# number bought a different amount of work on every model: a model answering
# one call per message got 10 calls from 10 iterations; a model that batches
# five per message got 50 from the same config value, with no compensation
# anywhere. The budget could not be tuned because it did not denote a fixed
# quantity. Counting calls makes the allowance provider-independent and makes
# batching a pure latency win instead of a silent 5x budget multiplier.
#
# ⚠️ DP-335 wrote here that live `hypr` (agy-flash) "emits exactly one call per
# message". DP-338 falsified that: agy-flash emits as many blocks as the
# persona asks for, and the agy PARSER was keeping only the first — so the
# observed one-call-per-message was derpr's ceiling, not the model's habit.
# The number below still stands (it was never sized on that premise), but do
# not re-derive anything from "hypr can only call one tool at a time".
#
# Sized against hypr's model-provisioning floor, which is the longest routine
# any persona runs: pve_status + gpu_status + list_models + hf_search +
# hf_files + install_model = 6 calls with zero missteps. 15 clears that with
# room for two dead ends (a search that returns nothing useful plus the file
# read that follows it costs ~2 calls each) and still ends the turn.
#
# ⚠️ This does NOT bound how many proposals a turn can emit, and a batch is
# never split to fit. One model response may carry any number of calls; they
# all run, even if the batch crosses the budget, and the turn ends after it.
# That is deliberate — six ticket updates proposed together are one considered
# plan, not runaway behaviour, and truncating a batch would execute half of a
# coherent group for an arbitrary number's sake.
#
# What IS bounded is repetition: `tool_loop.write_call_identity` refuses to park
# a proposal identical to one already awaiting the operator, so a model that
# ignores the "do not re-submit" instruction cannot turn N iterations into N
# copies of the same affordance.
MAX_TOOL_CALLS = 15

# Pure runaway guard: max LLM round trips in one turn, independent of how many
# calls they carry. Separate from MAX_TOOL_CALLS because the two answer
# different questions — that one is "how much work may this turn do", this one
# is "how many times may we talk to the provider before declaring the loop
# stuck".
#
# ⚠️ MAX_TOOL_ITERATIONS is a live limit since DP-404. A call naming a tool the
# persona was not offered is refused with an error result and not charged to
# MAX_TOOL_CALLS (charging it would let injected calls end a turn without
# running anything), so an iteration whose calls are all refused spends no calls
# and `iterations_used <= calls_used` no longer holds. MAX_TOOL_ITERATIONS is
# what bounds a model that keeps emitting un-offered calls. For turns with
# admitted calls, every continuing iteration charges at least one call, so
# MAX_TOOL_CALLS trips first while MAX_TOOL_ITERATIONS > MAX_TOOL_CALLS.
#
# `tests/tools/test_tool_loop.py` pins the ordering invariant, because the day
# MAX_TOOL_CALLS rises past this number the guard silently starts truncating
# ordinary turns.
MAX_TOOL_ITERATIONS = 25

# Floor on a persona's own `max_tool_calls` (DP-428). The override replaces
# MAX_TOOL_CALLS for that persona, and its runaway guard is derived from it
# (`tool_loop.runaway_guard_for`) so the ordering above holds per persona too.
# DP-513 removed the upper cap (was 100): it guarded nothing the derived
# guard doesn't, and it blocked legitimately long agentic turns.
MAX_TOOL_CALLS_MIN = 1
# Max cached API request payloads (for dump commands); FIFO eviction beyond this
MAX_CACHED_API_REQUESTS = 128
# Seconds before a gated write expires unanswered.
#
# DP-297 raised this 300 → 24h. Parking stopped being a blocking modal the user
# is staring at (5 minutes was sized for "answer the prompt in front of you")
# and became a queue an operator works through later.
#
# DP-319 made the store durable (`Parked_Writes`), so this is now the whole
# deadline rather than min(this, process uptime) as it was under DP-297.
PENDING_ACTION_TTL = 24 * 60 * 60
# DP-493: a codr ticket stagr queued waits for codr to finish it, not for a
# human, and a ticket can sit behind others in the queue and run for several
# attempts. Its deferral (kind `codr_ticket`) lives this long instead.
CODR_TICKET_DEFERRAL_TTL = 14 * 24 * 60 * 60

# How long a DECIDED park's row is kept after it resolves.
#
# NOT sized for the duplicate guard, despite being adjacent to it. That guard
# reads nothing older than PARK_REEXECUTION_GUARD_WINDOW (15 minutes), so
# retention could be minutes as far as correctness goes. This is a forensics
# window: a terminal row is the only place that records an irreversible write
# was proposed, who decided it, and how it came out, in a form you can query
# after the fact — a week is how long "what did the bot do to my ticket
# queue on Tuesday" stays answerable. Sizing it off the guard instead would be
# resizing the wrong knob.
#
# The payload is already gone by then: `finalize_parked_write` NULLs the
# arguments and the audit blob at the moment of decision, so what is retained
# is a hash plus an outcome.
PARK_ROW_RETENTION = 7 * 24 * 60 * 60

# How often the retention purge above is allowed to run.
#
# The purge hangs off the lazy expiry sweep, which fires on read (`park`,
# `list_for`) — that is once per write call and once per portal transcript
# load, far too often for a DELETE. This throttles it to something matched to
# a 7-day retention. It ran only at boot before DP-319 review, which meant a
# long-lived process never enforced retention at all.
PARK_PURGE_INTERVAL = 60 * 60

# How long after an APPROVED write actually ran an identical re-proposal is
# answered with its outcome instead of being parked again.
#
# Deliberately short, and deliberately not PENDING_ACTION_TTL. The case being
# closed is narrow: during the continuation turn the model re-reads its own tool
# span and re-proposes the write it just got approved, and approving the second
# park would execute an irreversible action twice. That window is seconds.
#
# Making it a day instead would break a legitimate case DP-297 explicitly
# supports — the operator asking for the same action again on purpose. The
# guard is confined to continuation turns for the same reason: on an ordinary
# turn a repeat request is a request, and suppressing it would answer the
# operator with "that already happened" and no affordance to force it through.
#
# `approved_but_failed` counts as ran (the tool raised *after* it may have had
# an effect). Denied and expired parks are never suppressed: nothing ran, so a
# second proposal is a new request, not a double execution.
PARK_REEXECUTION_GUARD_WINDOW = 15 * 60

# DP-118: `ingest_path` agent tool — global kill switch + hash-cache location.
# Set INGEST_PATH_ENABLED=0 to disable the tool everywhere. Per-persona gating
# still happens via `enabled_tools`; this is the emergency off-switch.
INGEST_PATH_ENABLED: bool = os.environ.get("INGEST_PATH_ENABLED", "1").lower() in ("1", "true", "yes", "on")
INGEST_CACHE_DIR: Path = Path(os.environ.get("INGEST_CACHE_DIR", str(DATA_DIR / "ingest_cache")))
# Channel ID for specific debug outputs (loaded from env for security)
DISCORD_DEBUG_CHANNEL = int(os.environ.get("DISCORD_DEBUG_CHANNEL", "0"))

# DP-277: static operator token for the portal's control plane (persona
# PATCH/create, dev_command, confirm, interaction edits — every non-GET
# adapter route outside the data-plane allowlist). Presented as
# "Authorization: Bearer <token>" (or X-Derpr-Token). Compared with
# secrets.compare_digest. EMPTY = control plane LOCKED (fail closed): set
# this env var to enable portal-side configuration at all. Never inject
# this value into any prompt, persona, or tool result.
DERPR_CONTROL_TOKEN = os.environ.get("DERPR_CONTROL_TOKEN", "")

# DP-277: bind address for the kobold engine adapter (:5003). Defaults to
# 0.0.0.0 because in the prod deploy the app runs INSIDE a container and its
# port is reached via Docker publishing (`-p 5004:5003`) from the Caddy TLS
# front — a container-loopback bind would make the published port unreachable
# (see memory infrastructure/derpr-caddy-voice-https-5003-5004). The network
# boundary here is Docker port publishing + Caddy, not the app bind. Override
# to 127.0.0.1 only for a bare-metal/loopback-fronted deploy.
KOBOLD_ADAPTER_HOST = os.environ.get("KOBOLD_ADAPTER_HOST", "0.0.0.0")

# DP-277: Discord origins allowed to run control-plane dev commands
# (add/delete/set/trust/untrust/remember/update_models). Entry format:
# "server_id[/channel_id[/author_id]]", comma-separated; missing or "*"
# components match anything at that level. Parsed by
# src.origin.parse_operator_allowlist; matched against gateway-asserted ids
# (unforgeable), never message content. Unset = no Discord origin is an
# operator, so Discord control commands are refused.
OPERATOR_ALLOWLIST = os.environ.get("OPERATOR_ALLOWLIST", "")

# Channels where the bot passively logs content but does not reply unless prompted
AMBIENT_LOGGING_CHANNELS = ["general", "random", "development"]

# =============================================================================
# GMAIL & PUBSUB CONFIGURATION
# =============================================================================
# Credentials paths (overridable for Docker secrets)
GMAIL_CREDENTIALS_FILE = os.environ.get("GMAIL_CREDENTIALS_FILE", str(CREDENTIALS_DIR / "credentials.json"))
GMAIL_TOKEN_FILE = os.environ.get("GMAIL_TOKEN_FILE", str(CREDENTIALS_DIR / "token.json"))

# Google Cloud Pub/Sub settings for Gmail watch
GMAIL_PROJECT_ID = os.environ.get("GMAIL_PROJECT_ID", "derpr-production")
GMAIL_PUBSUB_TOPIC = os.environ.get("GMAIL_PUBSUB_TOPIC", "projects/derpr-production/topics/gmail-watch")
GMAIL_PUBSUB_SUBSCRIPTION_ID = os.environ.get("GMAIL_PUBSUB_SUBSCRIPTION_ID", "gmail-watch-sub")

# Email Security Filters
BLOCK_EXTERNAL_SENDER_REPLIES = True
ALLOWED_SENDER_LIST = [
    "tech-ops.it"
]

# =============================================================================
# LLM ENGINE SETTINGS
# =============================================================================
DEFAULT_MODEL_NAME = "gemini-3.1-flash-lite"
DEFAULT_ULTRAFAST_MODEL_NAME = "gemini-2.5-flash-lite"
# Model a freshly created persona gets (Discord `add`, portal POST /personas)
# when none is given. Separate from DEFAULT_MODEL_NAME, which also backs the
# "default" sentinel and fallbacks for existing personas.
DEFAULT_NEW_PERSONA_MODEL = "local"
# Resolved by the "default_agent_model" sentinel in persona model_name —
# the one knob that moves every agent/system persona pointed at it together.
DEFAULT_AGENT_MODEL = "agy-flash"
DEFAULT_PERSONA = "You are a helpful LLM assistant."

# Token generation limits
DEFAULT_TOKEN_LIMIT = 4096

# Context window limits (number of messages). DP-495: history is trimmed by
# the token budget in blocks (RETAIN_TRIM_*), so the message-count caps are
# ceilings that normally never bind. A low cap still works (one-shot personas);
# a cap that binds trims in blocks too (down to half the cap), so the prompt
# start stays fixed between trims.
DEFAULT_HISTORY_MESSAGES = 1000
GLOBAL_HISTORY_MESSAGES = 1000  # Hard cap for history sent to APIs

# DP-495 block trimming. When a new user message takes the prompt past
# RETAIN_TRIM_HIGH of the prompt budget (max_context_tokens - tokens), the
# oldest history is cut as one block sized to bring it to RETAIN_TRIM_LOW. The
# block is retained whole and stays in the prompt until Hindsight reports its
# extraction complete.
RETAIN_TRIM_HIGH = 0.9
RETAIN_TRIM_LOW = 0.5
# A scope idle this long is trimmed in the background (same cut, to LOW).
RETAIN_IDLE_TRIM_SECONDS = 48 * 3600
# A scope idle this long has its remaining unsent turns retained as a final
# block; those turns stay in the prompt.
RETAIN_IDLE_FINAL_SECONDS = 72 * 3600
# Background retain maintenance: block delivery + extraction polling every
# tick, the idle sweep every RETAIN_IDLE_SWEEP_SECONDS. First tick at boot.
RETAIN_MAINTENANCE_INTERVAL_SECONDS = 60
RETAIN_IDLE_SWEEP_SECONDS = 900
# A block Hindsight refuses (a deterministic 4xx; Hindsight is up) is retried
# on its own backoff, doubling from MIN to MAX, forever. Once it has been
# refused for RETAIN_REFUSED_PROMPT_SECONDS it leaves the prompt (still queued).
RETAIN_REFUSED_BACKOFF_MIN_SECONDS = 60
RETAIN_REFUSED_BACKOFF_MAX_SECONDS = 3600
RETAIN_REFUSED_PROMPT_SECONDS = 3600
# The window size DP-423 used for a persona with no `context` of its own; a
# scope first seen after DP-495 starts its prompt where that window did.
RETAIN_LEGACY_WINDOW = 15
# How much of the conversation before a block (or block part) rides along in
# the Hindsight item `context` as labelled background. Keep it small: Hindsight
# stores `context` on every fact extracted from the item and prepends it to
# each rerank candidate at recall, so this sets the per-candidate cost and
# drowns the fact itself when large. 4000 made a 300-candidate rerank ~17x
# slower (2.4s -> 42s on dt21) (DP-505). The block already holds its own turns;
# this only has to resolve the first reply's references.
RETAIN_CONTEXT_TAIL_CHARS = 500

# Total per-persona context budget (prompt + reserved response). Same semantic
# as KoboldCPP's `max_context_length`. Old persona configs without the field
# default here. Under the 262144 most models are served with, because one turn's
# tool calls keep adding to the prompt after it was cut to fit.
DEFAULT_MAX_CONTEXT_TOKENS = 256000

# API Error Handling
EMPTY_RESPONSE_RETRIES = 3
EMPTY_RESPONSE_RETRY_DELAY = 2

# =============================================================================
# INTERNAL HELPER PERSONAS
# =============================================================================
# Persona name for model selection helper
MODEL_SELECTOR_PERSONA_NAME = "model_selector"
# Persona name for tool selection helper
TOOL_SELECTOR_PERSONA_NAME = "tool_selector"

# =============================================================================
# --- Zammad Bot Configuration ---
# =============================================================================
ZAMMAD_POLL_INTERVAL = 10
ZAMMAD_TRIAGE_TAG = "autotriaged"
TRIAGE_GLOBAL_HISTORY_COUNT = 5
TRIAGE_USER_HISTORY_COUNT = 3
TRIAGE_MAX_CONTEXT_CHARS = 100000  # ~25k tokens

TRIAGE_SCOUT_NAME = "triage_scout"
TRIAGE_SUMMARIZER_NAME = "triage_summarizer"
TRIAGE_ANALYST_NAME = "triage_analyst"
TRIAGE_FILTER_NAME = "triage_filter"


# DP-288 Phase 1: content classification + phishing quarantine
CONTENT_CLASSIFIER_NAME = "content_classifier"
CLASSIFIER_MAX_CONTENT_CHARS = 8000
SECURITY_REPORT_TAG = "security-report"      # user-reported phishing
PHISHING_SUSPECT_TAG = "phishing-suspect"    # ticket itself may be a phish
QUARANTINE_TAGS = (SECURITY_REPORT_TAG, PHISHING_SUSPECT_TAG)
PHISHING_SUSPECT_MIN_CONFIDENCE = 0.6  # below this a suspect verdict is note-only

# DP-292 Phase 2: content-date anchoring for document ingest.
# Regex extraction always runs; the LLM fallback (date_tagger persona) fires
# only when regex finds no date and DATE_TAGGER_ENABLED is on.
DATE_TAGGER_NAME = "date_tagger"
DATE_TAGGER_ENABLED: bool = os.environ.get("DATE_TAGGER_ENABLED", "1").lower() in ("1", "true", "yes", "on")
DATE_EXTRACTION_MAX_CHARS = 20000  # body head scanned for dates / sent to tagger
# Persisted set of already-reported unmatched date-format shapes, so the tagger
# DMs the operator once per novel format (not once per document).
DATE_FORMAT_REPORTS_FILE: Path = Path(
    os.environ.get("DATE_FORMAT_REPORTS_FILE", str(DATA_DIR / "date_format_reports.json"))
)
# IANA zone for every time shown to a person or a model, and for wall-clock
# times that carry no zone of their own (Lite's injected timestamps, DP-252;
# `daily_at`, DP-412). Read through src/utils/timeutil.py, never from the host
# clock. The dockerfile's TZ must name the same zone (DP-413).
LOCAL_TZ: str = os.environ.get("LOCAL_TZ", "America/New_York")

ZAMMAD_BOT_EMAIL = "autotriage@bot.local"
ZAMMAD_BOT_FIRSTNAME = "autotriage"
ZAMMAD_BOT_LASTNAME = "LLM"

# =============================================================================
# --- Dispatch Agent Configuration ---
# =============================================================================
DISPATCH_POLL_INTERVAL = 30
DISPATCH_TRIAGE_TAG = ZAMMAD_TRIAGE_TAG  # tickets must have this tag
DISPATCH_DISPATCHED_TAG = "ai_dispatched"  # tag applied after dispatch
DISPATCH_PERSONA_NAME = "dispatch_analyst"

# =============================================================================
# --- Reminder Agent Configuration ---
# =============================================================================
REMINDER_POLL_INTERVAL = 3600  # Default to 1 hour
REMINDER_STALE_THRESHOLD_HOURS = 24
REMINDER_SENT_TAG = "ai_reminder_sent"

# =============================================================================
# --- Managr Agent Configuration (DP-280, Phase 0: read-only) ---
# =============================================================================
MANAGR_PLANNER_NAME = "managr_planner"
MANAGR_STALE_ANALYST_NAME = "managr_stale_analyst"
MANAGR_PATTERN_ANALYST_NAME = "managr_pattern_analyst"
MANAGR_BOARD_TICKET_LIMIT = 50
MANAGR_MAX_BOARD_CHARS = 60000   # cap on the board snapshot fed to personas
MANAGR_MAX_BRIEF_CHARS = 8000    # cap on each analyst brief fed to the planner
# Detail tier (DP-288 Phase 2): a subset of open tickets gets an expanded
# fetch (first article + last two) so the planner reasons over real content,
# not just title-lines. Prioritized stale-first (oldest last_update). Tickets
# under any QUARANTINE_TAGS tag are excluded unconditionally — bait text must
# never reach the planner prompt (the whole point of Phase 1).
MANAGR_DETAIL_TICKET_LIMIT = 20  # open tickets given the expanded content fetch
MANAGR_MAX_ARTICLE_CHARS = 600   # per-article clip within the detail tier
# Peer agents whose recent actions are summarized into the board snapshot
MANAGR_PEER_AGENTS = ("zammad_bot", "dispatch", "reminder")
MANAGR_PEER_ACTION_LIMIT = 5
# Phase 1 proposal queue (DP-282)
MANAGR_PROPOSAL_TTL_DAYS = 7          # GC for pending rows managr stops reaffirming (DP-290)
MANAGR_MAX_PROPOSALS_PER_CYCLE = 10   # cap on proposals stored per planning cycle
# Self-managing queue (DP-290): pending proposals injected into the
# proposal-extraction call for reaffirm/revise/withdraw dispositions.
# Separate budget from the reviewed-outcomes section so pending rows never
# crowd out the denials the planner learns from.
MANAGR_PENDING_PROPOSAL_LIMIT = 15
# Standing orders (DP-281)
MANAGR_STANDING_ORDERS_LIMIT = 20     # newest active orders injected per planning cycle
# =============================================================================
# --- Long-Term Memory Configuration ---
# =============================================================================
MEMORY_RETRIEVAL_ENABLED = True
MEMORY_MAX_SUMMARIES_IN_CONTEXT = 5
# Hindsight recall is token-budgeted, not k-limited: without an explicit
# max_tokens, HindsightBackend.recall asks for k * this (DP-491 names it).
LTM_TOKENS_PER_ITEM = 500

SEMANTIC_BACKEND = os.environ.get("SEMANTIC_BACKEND", "sqlite") # Literal["sqlite", "hindsight"]
HINDSIGHT_URL = os.environ.get("HINDSIGHT_URL", "http://localhost:8888")
HINDSIGHT_LLM_MODEL = os.environ.get("HINDSIGHT_LLM_MODEL", "qwen2.5-32b")

# Local SQLite state the Hindsight backend keeps alongside the remote service.
# These MUST default under DATA_DIR (the mounted volume in docker-compose):
# they previously derived their path from the source tree, which put them in
# the image layer, so every CI/CD rebuild silently discarded them — including
# every operator "this memory unit is untrusted" flip and its audit trail.
# See DP-303.
HINDSIGHT_OVERRIDE_DB = os.environ.get(
    "HINDSIGHT_OVERRIDE_DB", str(DATA_DIR / "hindsight_overrides.db")
)
HINDSIGHT_DOC_SCOPE_DB = os.environ.get(
    "HINDSIGHT_DOC_SCOPE_DB", str(DATA_DIR / "hindsight_doc_scope.db")
)

# DP-495: per-bank `retain_chunk_size` (characters), sent in every persona
# bank's config and used as derpr's own split size for an oversized chat
# block. Hindsight 1.2.0 requires the SERVER's
# HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS to be greater than this number
# (it compares tokens to chars; config.py validate_retain_completion_token_budget),
# and that value is sent to the extractor as max_tokens. KoboldCpp clamps a
# max_tokens >= 80% of its context and then trims the prompt from the FRONT to
# fit, so the chunk must leave room: prompt (~4k) + chunk/3 + max_tokens <= ctx.
# 40000 chars with max_tokens 41000 fits a 65536-token extractor.
HINDSIGHT_RETAIN_CHUNK_SIZE = int(os.environ.get("HINDSIGHT_RETAIN_CHUNK_SIZE", "40000"))

LOCAL_LLM_URL = os.environ.get("LOCAL_LLM_URL", "http://localhost:5001/v1")

# Base URL of the optional kcpp-progress sidecar (services/kcpp-progress), which
# serves live prompt-ingestion counters KoboldCPP exposes only on stdout. Empty
# = not deployed; GET /api/extra/prefill then reports available:false and the
# portal statusline falls back to last-completed counters (DP-311).
KOBOLD_PROGRESS_URL = os.environ.get("KOBOLD_PROGRESS_URL", "")

# DP-438: quick-pick targets for the portal's local-backend switch. JSON list of
# {"label", "url", "progress_url"?}; `progress_url` is that box's kcpp-progress
# sidecar, so the ingest bar follows the swap. Any URL can still be typed in.
# Parsed (and validated) by src/engine/providers/local_backend.py.
LOCAL_LLM_PRESETS = os.environ.get("LOCAL_LLM_PRESETS", "") or "[]"
# Where the portal's "Save" persists the chosen local backend (DP-438). Absent =
# nothing saved; LOCAL_LLM_URL applies.
LOCAL_BACKEND_FILE = os.environ.get("LOCAL_BACKEND_FILE", str(DATA_DIR / "local_backend.json"))

# =============================================================================
# --- API Rate Limiting ---
# =============================================================================
# All limits are overridable via environment variables so they can be adjusted
# without a redeploy if a provider quietly changes their quotas.
# Note: Google Search Grounding has a separate quota not tracked here —
# the 429 short-circuit handles grounding overruns.
#
# Gemini 2.5 (confirmed 2026-03): 5 RPM, 20 RPD
RATE_LIMIT_GEMINI_25_RPM = int(os.environ.get("RATE_LIMIT_GEMINI_25_RPM", "5"))
RATE_LIMIT_GEMINI_25_RPD = int(os.environ.get("RATE_LIMIT_GEMINI_25_RPD", "20"))
# Gemini 3.1 (confirmed 2026-03): 15 RPM  (other gemini-3.x models have quota 0)
RATE_LIMIT_GEMINI_3_RPM  = int(os.environ.get("RATE_LIMIT_GEMINI_3_RPM",  "15"))
# Gemma 3 free tier (confirmed 2026-04): 30 RPM
RATE_LIMIT_GEMMA_3_RPM   = int(os.environ.get("RATE_LIMIT_GEMMA_3_RPM",   "30"))
# Gemma 4 free tier (confirmed 2026-04): 15 RPM
RATE_LIMIT_GEMMA_4_RPM   = int(os.environ.get("RATE_LIMIT_GEMMA_4_RPM",   "15"))
RATE_LIMIT_GEMMA_4_RPD   = int(os.environ.get("RATE_LIMIT_GEMMA_4_RPD",   "1500"))
RATE_LIMIT_GEMMA_4_TPR   = int(os.environ.get("RATE_LIMIT_GEMMA_4_TPR",   "256000"))

# OpenAI and Anthropic — set generously; adjust if you hit 429s on those providers.
RATE_LIMIT_OPENAI_RPM    = int(os.environ.get("RATE_LIMIT_OPENAI_RPM",    "60"))
RATE_LIMIT_ANTHROPIC_RPM = int(os.environ.get("RATE_LIMIT_ANTHROPIC_RPM", "50"))

# Antigravity (agy) local runtime — runs on the user's OAuth tier via the local
# binary, so the ceiling is the OAuth account's, not a free API quota. Kept
# conservative; the spawn-per-call cost is the practical limiter.
RATE_LIMIT_AGY_RPM       = int(os.environ.get("RATE_LIMIT_AGY_RPM",       "15"))

# Workspace persistence settings for the agy provider
AGY_PERSISTENT_WORKSPACES = os.environ.get("AGY_PERSISTENT_WORKSPACES", "True").lower() in ("true", "1", "yes", "on")
AGY_WORKSPACE_MODE = os.environ.get("AGY_WORKSPACE_MODE", "persona") # 'persona' or 'global'
AGY_WORKSPACES_DIR = DATA_DIR / "workspaces"

# DP-425: `agy --effort` for a persona with no thinking_level. Passed on every
# call so agy's settings.json model ("… (High)") never decides it; high effort
# deliberated past the 120 s call timeout on a plain hypr request, 3/3 retries.
AGY_DEFAULT_EFFORT = os.environ.get("AGY_DEFAULT_EFFORT", "low")

# Run agy under its built-in OS-level sandbox (--sandbox: nsjail on Linux,
# sandbox-exec on macOS). Defense-in-depth while the prompt still forbids
# agy's own tools; required before that restriction is ever lifted.
AGY_SANDBOX = os.environ.get("AGY_SANDBOX", "True").lower() in ("true", "1", "yes", "on")

# Claude Code (cc) local runtime (DP-222) — `cc-*` models route through the
# local `claude -p` headless CLI on the user's OAuth/subscription tier, running
# as an autonomous agent with its OWN sandboxed tools (vs the agy route, which
# clamps tools off and uses derpr's <tool_call> text protocol). Structural
# parity with the agy provider: subprocess-per-call, one-shot, per-persona
# persistent workspace, dedicated rate limiter. Unlike agy (platform-agnostic
# since DP-324) cc is POSIX-only while CC_SANDBOX is on, since the confinement
# it depends on is Seatbelt/bubblewrap.
RATE_LIMIT_CC_RPM = int(os.environ.get("RATE_LIMIT_CC_RPM", "15"))

# Workspace persistence (mirrors the AGY_* knobs). CC_WORKSPACE_DIR is an
# explicit override (absolute path) — set it to the derpr checkout to talk to
# Claude Code about its own codebase from any interface; otherwise per-persona
# scratch dirs under DATA_DIR/workspaces are used.
CC_PERSISTENT_WORKSPACES = os.environ.get("CC_PERSISTENT_WORKSPACES", "True").lower() in ("true", "1", "yes", "on")
CC_WORKSPACE_MODE = os.environ.get("CC_WORKSPACE_MODE", "persona")  # 'persona' or 'global'
CC_WORKSPACES_DIR = DATA_DIR / "workspaces"
CC_WORKSPACE_DIR = os.environ.get("CC_WORKSPACE_DIR")  # explicit absolute override, or None

# Run claude with --dangerously-skip-permissions (yolo) bounded by Claude
# Code's built-in OS sandbox (Seatbelt/bubblewrap). When CC_SANDBOX is on, the
# settings block below is passed via `--settings`; root is permitted because
# skip-permissions' root check is waived inside a recognized sandbox.
CC_SANDBOX = os.environ.get("CC_SANDBOX", "True").lower() in ("true", "1", "yes", "on")
# Unprivileged containers (e.g. the derpr Docker deploy) cannot mount a fresh
# /proc for bubblewrap; this bind-mounts the container's existing /proc instead.
# Only safe when the outer container already provides isolation.
CC_SANDBOX_WEAKER_NESTED = os.environ.get("CC_SANDBOX_WEAKER_NESTED", "False").lower() in ("true", "1", "yes", "on")
# Comma-separated domains the sandboxed Bash tool may reach (no domains are
# pre-allowed by default; headless runs cannot answer a domain prompt, so
# network-needing tasks must list domains here).
CC_SANDBOX_ALLOWED_DOMAINS = [
    d.strip() for d in os.environ.get("CC_SANDBOX_ALLOWED_DOMAINS", "").split(",") if d.strip()
]
# Cap on agentic turns for one headless run (--max-turns). 0/empty = no cap.
CC_MAX_TURNS = int(os.environ.get("CC_MAX_TURNS", "0"))
# Force cc-*/fixr `claude` subprocesses onto the Claude SUBSCRIPTION instead of
# the metered API. In `-p` mode the CLI prefers ANTHROPIC_API_KEY over the
# subscription OAuth token, so an inherited key (the in-process Anthropic
# provider needs one) silently bills the API. When True (default) we strip the
# API-key vars from the CLI child env so it uses CLAUDE_CODE_OAUTH_TOKEN /
# stored `/login` creds. Set False to keep API-key billing (escape hatch).
# NB: with this on, a host WITHOUT a provisioned CLAUDE_CODE_OAUTH_TOKEN makes
# the CLI fail auth (fail-loud) rather than bill the API.
CC_USE_SUBSCRIPTION = os.environ.get("CC_USE_SUBSCRIPTION", "True").lower() in ("true", "1", "yes", "on")
# Comma-separated tool allowlist for the UNSANDBOXED path (CC_SANDBOX=False).
# `--dangerously-skip-permissions` (yolo) is passed ONLY when the OS sandbox is
# the safety boundary (CC_SANDBOX=True). Without the sandbox — e.g. a native
# Windows smoke — yolo would be bare, so the engine drops it and instead passes
# these tools via `--allowedTools` (Claude Code's OS-independent permission
# system). Empty = no tools pre-allowed (default-deny; headless can't prompt, so
# tool-needing actions are refused — safe, and enough to smoke that the CLI
# runs and returns text).
CC_ALLOWED_TOOLS = [
    t.strip() for t in os.environ.get("CC_ALLOWED_TOOLS", "").split(",") if t.strip()
]

# opencode (DP-448) — `opencode*` models hand the turn to a remote `opencode serve`
# over HTTP: an autonomous agent with its own tools, one persistent session and
# workspace per persona, both living on the sandbox host. Unset URL = route refused.
OPENCODE_SERVER_URL = os.environ.get("OPENCODE_SERVER_URL", "").rstrip("/")
OPENCODE_SERVER_USERNAME = os.environ.get("OPENCODE_SERVER_USERNAME", "opencode")
OPENCODE_SERVER_PASSWORD = os.environ.get("OPENCODE_SERVER_PASSWORD", "")
# Parent of the per-persona workspace dirs, as a path ON THE SANDBOX host.
OPENCODE_WORKSPACES_ROOT = os.environ.get("OPENCODE_WORKSPACES_ROOT", "/home/agent/work").rstrip("/")
# One turn is a full agentic run, so it gets far more than an API call.
OPENCODE_CALL_TIMEOUT_SECONDS = float(os.environ.get("OPENCODE_CALL_TIMEOUT_SECONDS", "1800"))
RATE_LIMIT_OPENCODE_RPM = int(os.environ.get("RATE_LIMIT_OPENCODE_RPM", "15"))

# stagr (DP-456) — the setup VM: a second `opencode serve` that derpr only runs
# shell commands on (no LLM there). Its LAN and WAN are switches, off by default
# (DP-465: LAN on host derpr, WAN = its proxy instance in CT110). Unset URL = the stagr
# tools refuse. Same username as the codr server.
STAGR_SERVER_URL = os.environ.get("STAGR_SERVER_URL", "").rstrip("/")
STAGR_SERVER_PASSWORD = os.environ.get("STAGR_SERVER_PASSWORD", "")
# Where stagr_shell runs, and what paths in the stagr tools are relative to.
STAGR_WORKDIR = os.environ.get("STAGR_WORKDIR", "/home/agent/work").rstrip("/")
# How much of a command's output the model gets back (the middle is cut).
STAGR_OUTPUT_CHARS = int(os.environ.get("STAGR_OUTPUT_CHARS", "20000"))

# --- DP-240: MCP bridge — derpr tools for dispatched subagents ----------------
# A derpr-hosted MCP server (src/tools/mcp_bridge.py) mounted on the kobold
# engine adapter, letting a *capable* dispatched subagent call ToolManager tools.
# Off by default: default fixr dispatches are unchanged and never see it.
#
# Gated (write/irreversible) calls are NOT executed by the bridge — they become
# `call_derpr_tool` proposal rows for human approval. See
# memory/project/decisions/security/2026-07-23-mcp-gate-is-the-proposal-queue.md.
MCP_BRIDGE_ENABLED = os.environ.get("MCP_BRIDGE_ENABLED", "False").lower() in ("true", "1", "yes", "on")
# Tools exposed over the bridge. Default-deny: an empty list exposes NOTHING, so
# enabling the bridge without choosing tools is inert rather than permissive.
# DP-240 ships proving the path with read-only fixr tools; DP-241 adds docker.
MCP_BRIDGE_TOOLS = [
    t.strip() for t in os.environ.get("MCP_BRIDGE_TOOLS", "inspect_agents").split(",") if t.strip()
]
# Path the bridge mounts at on the engine adapter app.
MCP_BRIDGE_PATH = os.environ.get("MCP_BRIDGE_PATH", "/mcp")
# Absolute URL the *subagent* uses to reach the bridge. The subagent runs in a
# sandbox, so it cannot rely on the adapter's own bind address — this is the
# address from the child's perspective, and its host must also appear in
# CC_SANDBOX_ALLOWED_DOMAINS or the sandbox blocks the connection.
MCP_BRIDGE_PUBLIC_URL = os.environ.get("MCP_BRIDGE_PUBLIC_URL", "")

# --- DP-227: fixr base clone + per-dispatch worktrees -------------------------
# The "fixr" supervisor dispatches one detached coding agent per bug. Each agent
# runs in an isolated `git worktree` off a PRISTINE base clone of derpr's OWN
# repo (only ever `git fetch`ed, never reset/cleaned while worktrees attached),
# so parallel dispatches can't corrupt each other. The dispatch tool
# (src/self_edit/clone_manager.py) creates the worktree and points the cc-*
# engine workspace at it; engine.py stays transport-only.
#
# CC_FIXR_CLONE_DIR  — absolute path of the persistent BASE clone. Worktrees
#                      live under <CC_FIXR_CLONE_DIR>/worktrees/<bug-id>.
#                      Default: DATA_DIR/fixr_clone.
# CC_FIXR_REPO_URL   — repo to clone. None => derive from `git remote get-url
#                      origin` of the running checkout at clone time.
# CC_FIXR_BASE_REF   — ref each per-dispatch worktree branches off (origin/master).
#
# LIVE-RUN PREREQUISITES (do NOT hardcode secrets here):
#   - add `github.com,api.github.com` to CC_SANDBOX_ALLOWED_DOMAINS so the
#     sandboxed run can fetch/push and reach the GitHub API, and
#   - provide a GitHub token via the `GH_TOKEN` env var (read straight through
#     to the inherited child `gh`/`git` environment) — set it in the host
#     `.env`/an Actions secret, never in source or chat.
CC_FIXR_CLONE_DIR = os.environ.get("CC_FIXR_CLONE_DIR") or str(DATA_DIR / "fixr_clone")
# SQLite file persisting the fixr agent registry so in-flight agents survive a
# derpr restart (DP-233). On load, RUNNING/WAITING rows are marked ORPHANED.
CC_FIXR_REGISTRY_DB = os.environ.get("CC_FIXR_REGISTRY_DB") or str(DATA_DIR / "fixr_registry.db")
CC_FIXR_REPO_URL = os.environ.get("CC_FIXR_REPO_URL")  # None => derive from origin
CC_FIXR_BASE_REF = os.environ.get("CC_FIXR_BASE_REF", "origin/master")

# Supervisor wiring (the woken fixr persona + dispatched-agent model).
# CC_FIXR_PERSONA  — persona name the event bridge wakes on agent events.
# CC_FIXR_CHANNEL  — channel the bridge files fixr's woken turns under (memory scope).
# CC_FIXR_MODEL_ARG — `claude --model` arg for DISPATCHED coding agents (not the
#                     supervisor; the supervisor's model is its persona config).
# CC_FIXR_DISCORD_CHANNEL — channel id for fixr's orphaned-agent digest after a restart.
CC_FIXR_PERSONA = os.environ.get("CC_FIXR_PERSONA", "fixr")
CC_FIXR_CHANNEL = os.environ.get("CC_FIXR_CHANNEL", "fixr")
CC_FIXR_MODEL_ARG = os.environ.get("CC_FIXR_MODEL_ARG", "opus")
CC_FIXR_DISCORD_CHANNEL = os.environ.get("CC_FIXR_DISCORD_CHANNEL", "")

# --- DP-314: the notes repo, linked into every cc-* workspace -----------------
# CLAUDE.md tells whoever reads it to navigate `memory/` (the Viking L0/L1/L2
# tree) and to WRITE decisions and root-cause findings back into it. That
# instruction was a lie for every cc-* instance: `memory/` is gitignored in this
# repo, so the deployed image — built in CI from a checkout — has never carried
# a copy, and a persona workspace is a bare directory with no CLAUDE.md either.
#
# ONE shared clone, symlinked in as `memory/` (option A). Concurrent dispatches
# can therefore race on `main`; accepted because memory writes are append-mostly
# to distinct files and two agents rarely run at once. The alternative — a notes
# worktree and branch per dispatch — adds a second PR to every run.
#
# Writable, deliberately: a read-only mount would make the memory protocol
# unfollowable. The link points OUT of the workspace, so the clone's real path is
# also added to the sandbox's `filesystem.allowWrite` (see src/utils/cc_sandbox.py)
# — without that the OS sandbox denies the write and the agent sees a bare EACCES.
#
# CC_NOTES_ENABLED  — master switch. Off => no link, no CLAUDE.md seeding.
# CC_NOTES_DIR      — the one shared clone. Under DATA_DIR so it survives
#                     container recreation on the mounted ./data volume.
# CC_NOTES_REPO_URL — None => derive from `git remote get-url origin` in the
#                     running checkout's own memory/ (developer boxes have it;
#                     the container does not, so the deploy must set this).
# CC_NOTES_BRANCH   — branch to track. The notes repo uses `main`, not `master`.
#
# LIVE-RUN PREREQUISITES: same as CC_FIXR_* above — `github.com,api.github.com`
# in CC_SANDBOX_ALLOWED_DOMAINS, and a GH_TOKEN in the environment. The notes
# repo is PRIVATE, so unlike the fixr base clone even the initial clone needs
# the token.
CC_NOTES_ENABLED = os.environ.get("CC_NOTES_ENABLED", "True").lower() in ("true", "1", "yes", "on")
CC_NOTES_DIR = os.environ.get("CC_NOTES_DIR") or str(DATA_DIR / "notes")
CC_NOTES_REPO_URL = os.environ.get("CC_NOTES_REPO_URL")  # None => derive from memory/ origin
CC_NOTES_BRANCH = os.environ.get("CC_NOTES_BRANCH", "main")

# Direct subagent ↔ Discord channel (DP-230). Each dispatched agent gets its own
# THREAD under one auto-silenced parent channel; a human talks straight to the
# agent in-thread (question → human → answer_agent) with NO fixr LLM turn.
# CC_FIXR_AGENTS_CHANNEL_ID — Discord channel id under which per-agent threads are
#   created. Empty/0 => the direct-channel feature is OFF (events still wake fixr).
#   The channel must be pre-created (we do not auto-create channels).
# CC_FIXR_IDLE_MINUTES — minutes an unanswered `question` waits in-thread before
#   falling back to a (rare) fixr wake to auto-answer or kill the agent.
# CC_FIXR_PROGRESS_DEBOUNCE_SECONDS — coalesce window for bursty `progress`
#   events so the thread isn't one Discord message per event (rate-limit-safe).
CC_FIXR_AGENTS_CHANNEL_ID = os.environ.get("CC_FIXR_AGENTS_CHANNEL_ID", "")
CC_FIXR_IDLE_MINUTES = float(os.environ.get("CC_FIXR_IDLE_MINUTES", "10"))
CC_FIXR_PROGRESS_DEBOUNCE_SECONDS = float(
    os.environ.get("CC_FIXR_PROGRESS_DEBOUNCE_SECONDS", "1.5")
)

# Voice command pipeline (DP-238). All default-off: with VOICE_ENABLED false the
# subsystem only exposes the text-callable timer tools — no voice channel is
# joined and the optional voice deps (discord-ext-voice-recv, Moonshine) are
# never imported.
# VOICE_ENABLED — master switch for the always-listening Discord capture path.
#   NOTE: Discord voice RECEIVE is currently impossible — Discord's mandatory DAVE
#   end-to-end encryption (negotiated by discord.py >= 2.7.0) means received Opus
#   is E2E-encrypted and no Python lib can decrypt it. Use VOICE_WEB_ENABLED.
#   See memory codebase/dp238-discord-voice-recv-dead-dave-e2ee.md.
#   Because the receive path is dead, VOICE_ENABLED alone no longer makes the bot
#   join a voice channel — the join is additionally gated behind the explicit
#   VOICE_DISCORD_EXPERIMENT flag below so a stray VOICE_ENABLED can't autojoin.
# VOICE_DISCORD_EXPERIMENT — opt-in escape hatch to actually join the Discord voice
#   channel (e.g. a Stage-channel decryption experiment). Default off. Leave unset.
# VOICE_WEB_ENABLED — browser/phone push-to-talk capture at GET /voice on the web
#   interface (:5003). Records while a button is held, POSTs the utterance to
#   /voice/utterance → STT → keyword intent → timer. Needs WEB_INTERFACE on and,
#   for the fired-timer ping, VOICE_NOTIFY_CHANNEL_ID set.
# VOICE_DISCORD_CHANNEL_ID — voice channel id the bot joins to listen.
# VOICE_NOTIFY_CHANNEL_ID — text channel id a fired timer announces in (falls
#   back to the source voice channel id when unset).
# VOICE_STT_MODEL — Moonshine tier: "base" (default) or "tiny".
# VOICE_WAKEWORD — optional gate word an utterance must contain to be routed.
# VOICE_VAD_SILENCE_MS — trailing silence (ms) that closes a spoken utterance.
VOICE_ENABLED = os.environ.get("VOICE_ENABLED", "False").lower() in ("true", "1", "yes", "on")
VOICE_DISCORD_EXPERIMENT = os.environ.get("VOICE_DISCORD_EXPERIMENT", "False").lower() in ("true", "1", "yes", "on")
VOICE_WEB_ENABLED = os.environ.get("VOICE_WEB_ENABLED", "False").lower() in ("true", "1", "yes", "on")
VOICE_DISCORD_CHANNEL_ID = os.environ.get("VOICE_DISCORD_CHANNEL_ID", "")
VOICE_NOTIFY_CHANNEL_ID = os.environ.get("VOICE_NOTIFY_CHANNEL_ID", "")
VOICE_STT_MODEL = os.environ.get("VOICE_STT_MODEL", "base")
VOICE_WAKEWORD = os.environ.get("VOICE_WAKEWORD", "")
VOICE_VAD_SILENCE_MS = int(os.environ.get("VOICE_VAD_SILENCE_MS", "700"))

# Proxmox management tools (DP-262). Bot-callable ops over SSH to the pve node:
# node/guest reboot + start/stop and swapping the active koboldcpp model on the
# GPU container's :5001. All destructive tools are is_write → parked for human
# confirmation. Default-off: with no reachable key/host the tools register but
# every call returns a clear error (they never crash startup).
#
# PVE_TOOLS_ENABLED — master switch. When false the ProxmoxIntegration still
#   registers (so the startup-wiring contract holds) but tool calls short-circuit
#   with a "disabled" error instead of attempting SSH.
# PVE_SSH_HOST / PVE_SSH_USER — the Proxmox node the tools drive (NOT a guest).
#   pct/qm/systemctl/reboot all run here; the node reaches its own guests.
# PVE_SSH_KEY — path (inside the derpr container) to the private key mounted
#   read-only from the host's ~/.ssh/pve_derpr. Register this ref in the vault so
#   the egress scrubber redacts it (DP-225). Blast radius should be bounded on
#   the pve side with a forced-command authorized_keys entry (fast-follow).
# PVE_SSH_TIMEOUT — seconds before an SSH op is abandoned (ConnectTimeout + hard
#   asyncio wait). Keeps a hung node from stalling the tool loop.
# PVE_SSH_BIN — the ssh client to run, for both node targets; default is the one
#   on PATH. Windows' own ssh.exe (9.5p2) can hang before it connects when derpr
#   starts it, and every call then times out (DP-560). There, name Git's:
#   C:/Program Files/Git/usr/bin/ssh.exe
# PVE_MODEL_HOST_VMID — the inference container ids, comma-separated (DP-534).
#   Only gpu_status uses it, to read the card through whichever one is running.
#   Which container runs which engine, for list_models and set_active_model, is
#   the node's own registry: services/pve/engines.json (DP-538).
#
# ⚠️ There is deliberately NO unit map here (DP-332). There used to be —
# PVE_MODEL_UNITS, a JSON friendly-name → systemd-unit object — and it was config
# asserting what the box contains while the box was the actual authority. It
# drifted silently in both directions, and no test could catch either because
# every test injected its own map:
#   - a unit here that no longer existed  → list_models silently omitted it;
#   - a unit on the box that was NOT here → set_active_model never disabled it, so
#     it kept :5001 and `enable --now` on the target failed to bind.
# The second one is how the map was found stale (DP-329): the unit actually
# serving :5001 was unmapped, so list_models called every model inactive and no
# swap could ever succeed. Nothing errored. The units are now enumerated per call
# by the node (`derpr-models list`). Do not reintroduce a map, not even as an
# optional override: an override that is empty in production is a filter nobody
# tests, and it re-creates direction two.
PVE_TOOLS_ENABLED = os.environ.get("PVE_TOOLS_ENABLED", "False").lower() in ("true", "1", "yes", "on")
PVE_SSH_HOST = os.environ.get("PVE_SSH_HOST", "")
PVE_SSH_USER = os.environ.get("PVE_SSH_USER", "root")
PVE_SSH_KEY = os.environ.get("PVE_SSH_KEY", "/run/secrets/pve_derpr")
PVE_SSH_TIMEOUT = float(os.environ.get("PVE_SSH_TIMEOUT", "20"))
PVE_SSH_BIN = os.environ.get("PVE_SSH_BIN") or "ssh"
PVE_MODEL_HOST_VMID = os.environ.get("PVE_MODEL_HOST_VMID", "101,102,103")

# The SECOND node target (DP-465): host `derpr`, where the sandbox boxes (codr-vm,
# stagr-vm) and their firewalls live. Its own key, gated on that host by
# services/sandbox-net/derpr-net-wrapper, which admits only the LAN switch
# (`agent-net`) and its drift check. Same user, timeout and PVE_TOOLS_ENABLED
# switch as the first; neither key reaches the other host.
# Unset means not configured: SSHRunner refuses to run, and never falls back to
# the first host (DP-328).
PVE_NET_SSH_HOST = os.environ.get("PVE_NET_SSH_HOST", "")
PVE_NET_SSH_KEY = os.environ.get("PVE_NET_SSH_KEY") or "/run/secrets/pve_derpr_net"

# HuggingFace model provisioning (DP-265). Read-only HF Hub API searches plus a
# parked `install_model` that hands ONE node-side script the repo/file/name and
# the size+sha256 derpr itself read from HF. Rides the same SSH transport as the
# proxmox tools (PVE_SSH_*) — the second key (PVE_NET_SSH_*, DP-465) is for the
# sandbox network switch only.
#
# HF_TOOLS_ENABLED — master switch for hf_search/hf_files/install_model/
#   install_status. The HuggingFaceIntegration always registers (startup-wiring
#   contract) and every call short-circuits with a clear error when this is off.
#   Default-off for the same reason PVE_TOOLS_ENABLED is: an instance that has
#   not deployed the node-side script must not be able to park an install that
#   can only fail.
# HF_API_BASE — HF Hub API root. Overridable so a test or a mirror can point
#   elsewhere; never build a URL from a model-supplied string against a
#   different host.
# HF_HTTP_TIMEOUT — seconds for one HF API read. These are metadata calls only
#   (search + file tree); the multi-GB download happens on the node, detached
#   under systemd-run, and is never held open by the tool loop.
# HF_SEARCH_LIMIT_MAX — ceiling on hf_search's `limit`. A model asking for 500
#   results is asking to fill its own context with untrusted text.
# HF_FILES_LIMIT_MAX — ceiling on how many gguf rows hf_files republishes. Same
#   reasoning as the search cap and it is the same kind of text: a sharded repo
#   publishing every quant is thousands of tokens of attacker-authored paths and
#   digests in one tool result. Higher than the search cap because a legitimate
#   repo really does carry dozens of quants and the model has to choose between
#   them. Elision is reported in the payload, never silent — an undisclosed cut
#   is the same defect as a half-walked tree.
HF_TOOLS_ENABLED = os.environ.get("HF_TOOLS_ENABLED", "False").lower() in ("true", "1", "yes", "on")
HF_API_BASE = os.environ.get("HF_API_BASE", "https://huggingface.co")
HF_HTTP_TIMEOUT = float(os.environ.get("HF_HTTP_TIMEOUT", "20"))
HF_SEARCH_LIMIT_MAX = int(os.environ.get("HF_SEARCH_LIMIT_MAX", "20"))
HF_FILES_LIMIT_MAX = int(os.environ.get("HF_FILES_LIMIT_MAX", "60"))

# PubMed search (DP-501) — the `pubmed_search` tool, via NCBI E-utilities.
# NCBI_API_KEY (secret, .env only) — optional; lifts NCBI's limit from 3 to 10
#   requests/s. Registered in the credential vault so the egress/log scrubber
#   redacts it: NCBI only accepts it as a URL query parameter, and httpx logs
#   request URLs.
# NCBI_EMAIL — optional contact address NCBI asks clients to send alongside
#   `tool=`; unset sends none.
# PUBMED_API_BASE — E-utilities root, overridable for tests/mirrors.
# PUBMED_SEARCH_LIMIT_MAX — ceiling on `max_results`, same reasoning as
#   HF_SEARCH_LIMIT_MAX: each hit carries a third-party abstract.
# PUBMED_ABSTRACT_MAX_CHARS — per-abstract cut; a cut is flagged in the hit.
NCBI_EMAIL = os.environ.get("NCBI_EMAIL", "")
PUBMED_API_BASE = os.environ.get("PUBMED_API_BASE", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils")
PUBMED_HTTP_TIMEOUT = float(os.environ.get("PUBMED_HTTP_TIMEOUT", "20"))
PUBMED_SEARCH_LIMIT_MAX = int(os.environ.get("PUBMED_SEARCH_LIMIT_MAX", "20"))
PUBMED_ABSTRACT_MAX_CHARS = int(os.environ.get("PUBMED_ABSTRACT_MAX_CHARS", "3000"))

# Node job completion callback (DP-343). The node's install and promote jobs are
# detached under systemd-run — they outlive the SSH call that started them, so
# nothing inside derpr is awake when one finishes. Both node scripts POST the
# JOB ID (and nothing else) to MODEL_JOB_CALLBACK_PATH when a job reaches `done`
# or `failed`; derpr re-reads the job over its own SSH transport and resolves the
# DP-345 `node_job` deferral parked under that id, which resumes the turn that
# started the job.
#
# The route is UNAUTHENTICATED, and that is the whole design (DP-355). It carries
# no facts: the body is a job id, and `JobCompletionBridge.handle` re-reads the
# job over derpr's own SSH transport and ignores a state that is not terminal. So
# a forged or replayed ping cannot assert an outcome — which means a credential
# on this route would not be defending anything the re-read does not already
# defend. It shipped with one anyway (DP-343's MODEL_JOB_CALLBACK_TOKEN), argued
# for on exactly that already-dead threat; the only property it really bought was
# making an unauthenticated LAN host unable to spend an SSH round-trip per POST,
# a denial-of-service anyone on this LAN has cheaper ways to cause. Deleted
# rather than kept as belt-and-braces, because its cost was never the ~40 lines
# of code: it was a shared secret to generate, chmod, sync across two hosts and
# never rotate, and it is what left DP-343 undeployed for a day.
#
# ⚠️ This is a LAN-only accepted risk, indexed with the rest of them in
# `pre-public-exposure-checklist`. If derpr is ever exposed beyond the LAN, this
# route needs a credential AND TLS, and neither is a one-line change.
#
# MODEL_JOB_ALERT_CHANNEL_ID — Discord channel id the resumed persona's reply is
#   posted into, via the NotificationRouter's `discord_channel`. Empty = the
#   turn still runs (and can still park) but nothing is announced.
#
# There is deliberately NO MODEL_JOB_WAKE_PERSONA / _CHANNEL / _USER. DP-343
# had all three, because it entered the turn from nowhere and had to be told
# which conversation to answer in. The job id is now the token of a DP-345
# deferral whose row already carries the persona, channel and user of the turn
# that started the job — so naming them here could only ever disagree with it.
MODEL_JOB_CALLBACK_PATH = "/api/v1/model_job/complete"
MODEL_JOB_ALERT_CHANNEL_ID = os.environ.get("MODEL_JOB_ALERT_CHANNEL_ID", "")

# =============================================================================
# --- MCP Client (DP-268) ---
# =============================================================================
# Consume external MCP tool servers (streamable-HTTP transport). Discovered
# tools register into the normal tool system under mcp__<server>__<tool> with
# restrictive default security metadata; personas must explicitly list them
# (never included by the ['*'] wildcard) and bind mcp:<server>.
#
# MCP_ENABLED — master switch. When false the mcp management tools
#   (add/remove/list_mcp_server[s]) still register so the startup-wiring
#   contract holds, but every call short-circuits with a "disabled" error and
#   no configured server is connected at startup.
# MCP_SERVERS_FILE — persisted server config (written by add_mcp_server,
#   hand-editable for per-tool security overrides). Lives in data/ (gitignored)
#   like personas.json.
# MCP_CONNECT_TIMEOUT / MCP_CALL_TIMEOUT — seconds before a server connect /
#   a single tool call is abandoned (keeps a hung server out of the tool loop).
# MCP_RECONNECT_INTERVAL — seconds between hot-reload maintenance passes
#   (reconnect dead servers; re-discover toolsets after tools/list_changed —
#   the notification wakes a pass immediately, the interval is the fallback).
#   <= 0 disables the loop: dead servers then degrade to per-call errors
#   until restart.
MCP_ENABLED = os.environ.get("MCP_ENABLED", "False").lower() in ("true", "1", "yes", "on")
MCP_SERVERS_FILE = Path(os.environ.get("MCP_SERVERS_FILE", str(DATA_DIR / "mcp_servers.json")))
MCP_CONNECT_TIMEOUT = float(os.environ.get("MCP_CONNECT_TIMEOUT", "30"))
MCP_CALL_TIMEOUT = float(os.environ.get("MCP_CALL_TIMEOUT", "120"))
MCP_RECONNECT_INTERVAL = float(os.environ.get("MCP_RECONNECT_INTERVAL", "60"))

# The skill library (DP-567): installed skill folders and the list of where
# they came from (`skills.json`). Written by the portal's Skills tab.
SKILLS_DIR = Path(os.environ.get("SKILLS_DIR", str(DATA_DIR / "skills")))

# Models
EMBEDDING_MODEL = 'gemini-embedding-001'
EMBEDDING_DIMENSION = 3072

# Rate Limits (Google AI Studio tracks embeddings *per item*, not per HTTP request)
GEMINI_EMBEDDING_001_RPM = 100
GEMINI_EMBEDDING_001_TPM = 30000
GEMINI_EMBEDDING_001_RPD = 1000
