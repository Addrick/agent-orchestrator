# Mechanism Ledger

**What this is for:** `architecture.md` is indexed by module, `user_guide.md` by
user-facing behavior, `capability_map.md` by capability-in-English. A re-derived
implementation is invisible to all three, and we have the receipts: the
capability map was created 2026-07-27 (DP-302), and DP-343 shipped a fourth copy
of the deferred-tool-result pipeline on 2026-08-22 — twenty-six days later,
*while filling in a capability-map row and recording `by design`*.

The control fired, produced a verdict, and the verdict was wrong. Two reasons,
and this file exists to fix the second one:

1. **Self-report cannot catch self-blindness.** Every other index is authored at
   write time by the author of the new code. Recognizing your code as a second
   implementation is exactly what you failed to do by writing it.
2. **The index key is wrong.** DP-343's author searched *"wake a persona on a
   non-user event"*, found `_wake_fixr`, compared against it, and ruled. The real
   sibling was filed under *"park a write call for human approval"* — different
   English, same machine. `capability_map.md` records the lesson ("search for the
   implementation with the most shared **mechanism**, not the most similar
   description") but is itself indexed by description, so it cannot obey it.

**English clusters by purpose. Duplicates cluster by mechanism.**

So this file is keyed on mechanism: five mechanical facts per row, all readable
off the source.

| column | question |
|---|---|
| **trigger** | what starts it |
| **durable store** | what survives a restart, and where |
| **idempotency** | what makes it exactly-once |
| **resumes / consumes** | what picks the work back up |
| **gate** | what may refuse it |

Two rows with the same shape and different module names *are* a duplicate. No
judgment call, no English, no author self-report. Read the shape, not the names.

**Regenerate, don't maintain.** Every column is derivable from source, so when
this file disagrees with the code, the code wins and this file gets rebuilt.
Rot here is cheap; rot in a hand-authored index is what produced DP-343.

**Scope:** `src/`. Rows are grouped into families; families are the unit of
comparison. A new subsystem that parks, schedules, stores, notifies, retries, or
spawns belongs in one of these families — if it doesn't fit any, that is itself
worth a second look before writing it.

Verified against `066d08d` (2026-08-23). **Re-checked 2026-09-17 at `7b87083`** — the
tickets merged since (DP-360–365) are infra, eval-harness and error-message changes that do
not touch mechanism families A–F, and `python scripts/arch_audit.py similar concepts`
surfaces no near-duplicate pair that `capability_map.md` has not already classified. ⚠️ That
is a **probe**, not a regeneration — see the caveat at the foot of this file: the ledger is
hand-maintained and **no regeneration script exists**. `arch_audit.py`
works at the *name* level that this file's own false-positive section calls the wrong one.

**Re-checked 2026-10-01 at `d1c514a`** (DP-252, 379, 382, 402–404, 406–410 merged since). Still a
probe, not a regeneration. What it found, none of it yet folded into the tables below:

- **Family A gate column** — a parked write is now also gated on the offered set:
  `ToolManager.execute_tool(name, offered, …)` refuses a tool the persona was not given, and
  `ConfirmationManager.apply` re-derives that set at approval time (DP-404).
- **Finding C1 was overstated** — `expire_stale_proposals` is also called from
  `proposals/service.py` (three call sites), not only `ManagrAgent`. The point that stands:
  there is still no *boot* pass.
- **No family covers writes into Hindsight**, and there are now four: the live `retain_turn`,
  the retry `replace_session` (DP-409), `retain_document` from upload / URL / `ingest_path` /
  Lite import (DP-252), and `scripts/backfill_hindsight.py`. `capability_map.md` has the
  rows; nobody has laid them out by mechanism.
- **A same-shape pair with no row** — "check and repair an external CLI's on-disk config before
  each spawn": `agy.ensure_agy_agent` (DP-408) and `agy.ensure_agy_image_rule` (DP-410), which
  DP-410's own commit message calls the same shape, plus `notes_workspace.seed_claude_md`.
- **`arch_audit.py similar` pairs with no verdict in the map:** `stream_agy` / `stream_cc`
  (0.87), `TextEngine._stream_local_response` / `LocalProvider.stream` (0.60),
  `SqliteSemanticBackend.get_action_steps` / `MemoryToolHandler._drill_down_memory` (0.59), and
  `RequestBuilder.fetch_raw_history` / `scope_tags.recall_scope_tags` (0.57, new with DP-407).
- **Line references below have drifted**; trust the symbol, not the number
  (`_update_core_memory` is at `tool_manager.py:438`, `MAX_INFLIGHT_SSH` has no leading
  underscore and lives in `proxmox/ssh.py`).

**Re-checked 2026-10-08 at `fcf317e`** (DP-412–418, 420 merged since). Still a probe. Found:

- **No family covers one-shot reports to the operator at startup**, and there are now three,
  each finding its destination differently: managr's boot cycle (`startup_notification_targets`
  → `ManagrAgent._resolve_recipient`, DP-412), the node-artifact drift check
  (`main._debug_channel_id`: `DISCORD_DEBUG_CHANNEL`, else agents.json `recipients.debug`,
  DP-418/420) and `fixr_orphan_notify` (the fixr channel from config). "The debug channel" is
  now resolved by two separate pieces of code — and `discord_bot.on_message` excludes only the
  env-var one, which prod does not set. Recipient resolution is five copies
  (`capability_map.md` *Resolve who to notify*).
- **`TextEngine._stream_local_response` / `LocalProvider.stream` is gone** — DP-417 deleted the
  first; the pair no longer appears in `arch_audit.py similar concepts`. `stream_agy` /
  `stream_cc` (0.87) still stands without a verdict.
- Family D's **LLM provider** row: the local provider is now an `AsyncOpenAI` client through
  `openai.stream_chat_completions` (DP-417), gated by nothing (its key is a placeholder).

**Re-checked 2026-10-15 at `f85ed94`** (DP-419, 421, 423–425, 428–430 merged since). Still a probe. Found:

- **DP-423 adds a durable outbound queue with confirmed delivery** — trigger: window eviction or
  24 h idle, checked lazily on every turn **plus a boot pass** (`main.py`,
  `turn_persistence.schedule_flush`); store: `Pending_Retain`; idempotency: upsert on
  `interaction_id` with a `generation` counter so a stale flush cannot dequeue a re-queued
  attempt; resumer: `TurnPersistence.flush_retains` → `retain_turn_confirmed`; a refused row
  stays and is retried on a later flush. No row in families A–F has this shape yet.
- **Finding C1 is now false as worded** — `flush_idle_sessions` also pairs a lazy sweep with a
  boot pass, so the park sweep is no longer the only one. The proposals asymmetry still stands.
- **The Hindsight-writers note above is stale** for the live path: chat turns are now the
  deferred, confirmed flush, not a direct `retain_turn`.
- DP-424, 425 and 428 add nothing that defers, retries or resumes; DP-421's unit guard is
  host-side, outside this ledger's `src/` scope.

**DP-495 note (2026-11-04, hand-written — no regenerator exists).** DP-423's queue row above is
replaced. Trigger: a block cut (90 % watermark on a fresh message, a binding count cap, 48 h idle)
or the 72 h final block; store: `Pending_Retain` (+ `block_id`, `sent_generation`), `Retain_Window`
(pinned start, block counter), `Retain_Block` (status, `request_id`, `op_ids`); idempotency: the
block's `request_id` is Hindsight's `operation_id` (a resubmit returns the original op) and members
are marked sent at the generation read; resumer: `TurnPersistence.flush_blocks` (after every turn
and from `ChatSystem.run_retain_maintenance`, whose first pass is the boot pass) and
`poll_blocks` (operation status → `done`, the block leaves the prompt); gate: none. The poller's
nearest shape is the `CodrAgent` tick (poll a remote's durable record on an interval); recorded
`unreviewed` in `capability_map.md` *Hold local state until a remote service finishes accepted work*.

**Re-checked 2026-11-12 at `3c6d650` (weekly review; a probe of what DP-497–511 changed, not a
regeneration).** Corrections to the probes above:

- **`scripts/backfill_hindsight.py` is gone** — DP-506 deleted it (`57bbe61`). Its replacement is
  the portal's purge-and-rebuild job, `interfaces/memory_rebuild.py` → `ChatSystem.rebuild_persona_memory`
  (one job at a time, `confirm: "PURGE"`, personas serially). Hindsight writers are still four:
  `retain_turn` / the DP-495 block retain, `replace_session` (DP-409), `retain_document` and the
  DP-506 rebuild. Still no mechanism row lays them out.
- **The 2026-10-08 "debug channel resolved two ways" and "recipient resolution is five copies"
  findings are fixed** — DP-422 unified both (`main._debug_channel_id` feeds `on_message`'s
  exclusion; `capability_map.md` *Resolve who to notify* is `single`).
- **Still missing** (listed by the 2026-10-29 review, needs a session with the source open): the
  codr/stagr mechanisms — codr's queue on `DATA_DIR/codr_tasks` with stagr as second writer,
  the opencode session per ticket (DP-484), retry-on-failed-check (DP-482), SandboxNet LAN/WAN.

---

## A · Work that outlives the turn that started it

The DP-345 family. A tool call whose real answer arrives after its turn ended.

| trigger | durable store | idempotency | resumes / consumes | gate |
|---|---|---|---|---|
| Model calls a tool under ask (read or write, DP-497) | `Parked_Writes` (`kind='approval'`) | row claim (`take`) | `stream_resolve_parks` → `_stream_settle_batch` → `_stream_settle` → one continuation turn per batch (DP-528) | `ToolPolicy.requires_approval` (the persona's saved allow/ask); human approve/deny |
| Model calls `install_model` or `set_active_model` (DP-538); node job detaches under `systemd-run` | `Parked_Writes` (`kind='node_job'`), token **is** the job id | row claim (`take`) | `stream_resolve_deferral` → `_stream_settle` → one continuation turn | `HF_TOOLS_ENABLED` (install, and reading any job's status), `PVE_TOOLS_ENABLED` (swap); the inbound ping is unauthenticated (DP-355) |
| `CodrAgent` tick finds codr idle with an open task (DP-449) | the opencode session on the sandbox: `derpr_auto` metadata on the turn's user part (task, attempt, nudges, start, `result`); outcomes in `Agent_Actions` (`task_attempt`); DP-488: the ticket's work on the sandbox as git state (`worktrees/<id>` on `ticket/<id>`, merged into `projects/<p>` main on pass) and one line per attempt in codr's `memory/tickets/<id>.md` | `result` patched onto the user part **before** the action is logged and posted; each `notify_adam` call's part id logged as a `notify_relay` row before it is posted (never written onto the assistant part — opencode sends that metadata to the model); a skipped / blocked ticket's notice logged as a `ticket_notice` row (ticket + message hash) before it is posted; worktree and project creation are create-if-absent, so a retry or restart reuses them | the next `CodrAgent` tick (watch → finish → check, merge) | `start_tasks`; `workspace_lock`; loop guard (abort / nudge once; DP-518: a stall the model server's is not counted); DP-488: `depends_on` (`queue_states`), the hidden check gates the merge; DP-518: a turn ended by a retryable provider `APIError` records no attempt and resumes in the same session once `GET <pool_url>/models` answers and the session is not busy (`_outage` → `_carry_on`, `outage`/`paused` in `derpr_auto`), or ends `outage_timeout` after `max_outage_seconds`; DP-519: manual `pause()` marks `pause` in `derpr_auto` before aborting parent + busy child sessions (`_abort_tree`), holding the queue with no timeout until explicit operator `resume()` (`_carry_on`, `result="paused"`, refused on `TurnContext.is_continuation` turns) |
| stagr's `queue_codr_task` succeeds, approved or run unprompted (DP-493, DP-497) | `Parked_Writes` (`kind='codr_ticket'`), token **is** the ticket ID; re-parked by `_maybe_redefer` after a click, or parked by `tool_loop._settled_call` when stagr's tool policy lists it under `allow`; DP-518: `continuation_owed` on the resolved row until stagr's turn completes | row claim (`take`); the continuation: `take_owed` (sync pop) + the mark closed at its `DoneEvent` | `CodrAgent._wake_waiting` each tick (ticket in a final state) → `stream_resolve_deferral` → `_stream_settle` → one continuation turn; an owed one (errored, cut off, or across a restart via `rebuild_from_store`) joins its conversation's wake (`_wake_conversations` → `stream_settle_deferrals` → `_stream_settle`; backoff in memory, given up after 24 h failing or at once on a non-retryable error) | the codr ticket's final state (`queue_states`); human approve/deny unless the persona's tool policy lists it under `allow` |
| stagr's `codr_shell` / `copy_to_codr` finds codr busy (DP-517) | `Parked_Writes` (`kind='codr_idle'`), token `codr-idle-<hex>` minted by `stagr/handler._codr_busy` | row claim (`take`); one wake per conversation claims all its parks, with any owed ones, and queues them before the drain (`ChatSystem.stream_settle_deferrals`), so a turn's several get one continuation — not left to the lock, whose folding is best-effort | `CodrAgent._wake_idle_waiters` on a tick that sees codr idle → `stream_settle_deferrals` → `_stream_settle` → one continuation turn; an owed one (DP-518, as for `codr_ticket`) is asked again only on an idle tick | codr idle (no busy session, no open task turn, `workspace_lock` free); no ticket starts while it runs (`_waking`); a park the resolve restores is not woken again (`_unsettled`) |
| ⚠️ fixr agent emits an event (`self_edit/integration.py:307`) | **none** — nothing durable | **none** — in-process only | `_wake_fixr` → `ChatSystem.generate_response` (a *new* turn, not a continuation) | none |

**DP-487 is not a row here, and not a deferral.** A portal turn that outlives its
*connection* (`interfaces/turn_runs.TurnRuns`) shares none of the columns: no durable
store (an in-process frame buffer, gone on restart by design), no claim, and no
resumer turn — the same turn keeps running and a client re-attaches to its stream.
Its nearest shape is family B's in-process task-in-a-dict (`TimerService`), keyed by
run id, with one running run per conversation key as its idempotency.

**The codr row is `by design`, not a fifth deferral (DP-449).** Its shape differs on the
columns that matter: no derpr turn is waiting (nothing to continue through `_stream_settle`),
and the durable store already exists on the remote server, so a `Parked_Writes` row would be a
second copy of state opencode holds. Nearest sibling by consumer: `ReminderAgent` in family B
(the agent's own interval loop). It is also not `_wake_fixr`: that starts a derpr chat turn
through `ChatSystem`; this one starts the remote agent's own turn and derpr only watches it.

**Finding A1 — `_wake_fixr` is the implementation DP-345 did not converge.**
`src/deferral_kinds.py:33` names it explicitly and defers it to future work
("`CC_FIXR_PERSONA` / `CC_FIXR_CHANNEL` are the same defect in fixr and go the
same way *when fixr moves onto this mechanism*"). That is an honest scope call,
but `capability_map.md` records the row's verdict as `single`, which overstates
it: the *mechanism* is single, a second *implementation* is still live. Three
concrete consequences, all visible in the shape above:

- **Coordinates come from config, not the turn** — `global_config.CC_FIXR_PERSONA`
  and `CC_FIXR_CHANNEL`. This is the invariant `deferral_kinds.py` states in bold
  and the exact defect that got `MODEL_JOB_WAKE_PERSONA/_CHANNEL/_USER` deleted.
- **It enters via `generate_response`, so `continuation is None`** — which per
  `capability_map.md` means `_orchestrate` **persists the synthetic wake text as a
  durable USER row**. DP-345 called this out as a live bug and removed it from the
  node-job path. It is still present here.
- **Nothing is durable and nothing is exactly-once**, so a restart mid-event loses
  the wake with no trace.

**Finding A2 — the empty `durable store` / `idempotency` cells are the tell.**
Not "fixr is sloppy" — a row with holes in columns its siblings fill is the
mechanical signature of a re-derivation, and it reads off the table without
anyone having to describe either implementation in English. This is the whole
thesis of the file: the shape found it, not the name.

---

## B · Fire once at a future time

| trigger | durable store | idempotency | resumes / consumes | gate |
|---|---|---|---|---|
| `set_timer` tool (`voice/tools.py:69`) | none — `voice/timer.TimerService`, in-memory | timer id, in-process | `TimerService.schedule` task | voice enabled |
| Proposal sets a Zammad `pending reminder` state | Zammad ticket state (external) | ticket id | Zammad, then `ProposalExecutor` | proposal approval |
| `ReminderAgent` | agent store | polling window | agent's own interval loop | agent schedule |
| ⚠️ fixr question goes unanswered (`self_edit/integration.py:325`) | none — bare `asyncio.create_task` + `asyncio.sleep` | `_idle_timers` dict, in-process | `_idle_fallback` → `_wake_fixr` | none |

**Finding B1 — this family has four implementations; `capability_map.md` lists
three.** `_arm_idle` / `_idle_fallback` (`CC_FIXR_IDLE_MINUTES`) is a fourth
"fire once at a future time", absent from the row. It shares its whole shape with
`TimerService` — a sleep task in a dict keyed by id, lost on restart — and neither
one knows the other exists. The map's row is already marked `unreviewed`, so this
does not contradict a recorded decision; it widens the audit queue by one.

---

## C · Expire / GC stale state

| trigger | durable store | idempotency | resumes / consumes | gate |
|---|---|---|---|---|
| Open the INFRA panel | browser preference `infra_status_cache` with in-memory fallback | replace snapshot on successful read | `InfraPanel` validates the snapshot and refreshes it on mount | cached status is marked stale until refreshed |
| Read of the park store | `Parked_Writes` | `_take_expired` row claim | `sweep_expired` (+ `rebuild_from_store` boot pass, `purge_parked_writes` retention throttled by `PARK_PURGE_INTERVAL`) | — |
| Read of the proposal store | `Proposals` | status transition | `expire_stale_proposals` (lazy sweep on read) | — |
| fixr tool call | `fixr_agents` | — | `_prune_agents` / `dispatcher.prune` | — |
| In-memory growth | none | — | LRU caps (`MAX_CONVERSATION_TAINTS`, `MAX_CACHED_API_REQUESTS`) | — |

**Finding C1 — the park sweep is the only one with a boot pass.** DP-319 learned
that a lazy sweep only walks what is loaded, so a durable row the process never
loaded is one it never expires. `expire_stale_proposals` is the same idiom over
the same kind of durable store and has no boot pass. Whether `Proposals` needs
one is a real question, not a foregone conclusion — but the asymmetry is not
recorded anywhere as deliberate. Same `unreviewed` row in the capability map.

---

## D · Doors to the outside, and their gates

| trigger | outbound call | concurrency cap | error shape | gate |
|---|---|---|---|---|
| pve tool (`proxmox/handler.py:234`) | `SSHRunner.run` | `Semaphore(_MAX_INFLIGHT_SSH=4)` | `{"status": "error", ...}` | `PVE_TOOLS_ENABLED`, checked **inside `_run`** |
| HF tool (`huggingface/handler.py:247`) | `run_node_command` — the same door (DP-348, D1 below) | shared `Semaphore(_MAX_INFLIGHT_SSH=4)` | same dict shape | `PVE_TOOLS_ENABLED` in the door, plus `HF_TOOLS_ENABLED` per tool |
| LLM provider | provider SDK / `httpx` per provider; local = `AsyncOpenAI` via `openai.stream_chat_completions` (DP-417) | per-provider | provider exceptions | API key (local: none) |
| Hindsight | `httpx.AsyncClient` | — | `HindsightAPIError` | health probe |
| kcpp adapter | `httpx.AsyncClient` | — | `httpx.RequestError` | — |
| MCP server | `ClientSession` | — | reconnect loop | `MCP_ENABLED` |
| Skill library add / update (`skills/library.py`, DP-567) | `git fetch` over https via `git_support.run_git` | one change at a time (library lock) | `SkillError` → 400 | operator token on the route; no tool reaches it |

**Finding D1 — RESOLVED (DP-348, merged).** There is now **one** node door:
`proxmox.ssh.run_node_command`, imported by both `huggingface/handler.py` and
`proxmox/handler.py`, so the in-flight cap that bounds pve traffic bounds HF
traffic too and the enable check cannot be forgotten per-tool. Pinned by
`tests/integration/test_node_transport_gate.py`.

Kept as a row because the *shape* of the defect is the reusable lesson:
`HFToolHandler._run` had been a near-verbatim copy of `ProxmoxToolHandler._run`
(same try / `SSHError` / `returncode` / result-dict shape) minus the semaphore and
minus the in-`_run` enable check. Two doors through one wall with different gates
is invisible to a capability map — both authors would describe their row honestly
and differently. Putting the check in `_run` is structurally stronger than putting
it at each call site, for the same reason `validate_tool_capabilities` beats a
test.

---

## E · Durable-record identity and outcome

| trigger | store | identity rule | consumer | gate |
|---|---|---|---|---|
| Model proposes a write | pending parks | `tool_loop.write_call_identity` (name + canonicalized args, call id excluded) | `pending_lookup` closure | — |
| Continuation turn re-proposes | `Parked_Writes` history | `write_call_identity_hash` → `identity_digest` | `ConfirmationManager.already_resolved` via `resolved_lookup` | `PARK_REEXECUTION_GUARD_WINDOW`, continuation turns only |
| Any tool returns | — | `tool_manager.tool_error()` | tool-loop card colour **and** `ConfirmationManager.apply` → `Decision.ok` | — |

Healthy family — one canonicalizer, one digest beside it, one failure predicate.
Recorded as the fix for two independent re-derivations of `result.get("error")`
(DP-323). Kept here as the **reference shape**: when a new mechanism needs an
identity rule or a success test, this is the row it should match.

---

## F · Second write door into the memory store

| trigger | store | path | gate |
|---|---|---|---|
| Normal memory write | `Memory_Summaries`, `vec_Memory_Summaries` | `MemoryManager` methods | — |
| Consolidation | same | `memory/backend/sqlite.py`, `memory/memory_consolidation.py`, `agents/sqlite_consolidator.py` | — |
| ⚠️ `update_core_memory` tool (`tools/tool_manager.py:417`) | same | **raw SQL through `memory_manager._lock` + `memory_manager._get_connection()`** | tool registration only |

**Finding F1 — `MemoryToolHandler` reaches through two private members of
`MemoryManager` to write its tables directly.** Both the `UPDATE Memory_Summaries`
and the `INSERT OR REPLACE INTO vec_Memory_Summaries` that keeps the vector index
consistent are re-implemented at the tool layer. Any invariant `MemoryManager`
enforces on that pair — and the embedding/row pairing is exactly such an
invariant — is enforced in two places now, one of which is a tool handler.
Four writers of the same table pair in total.

---

## Known false positive, kept deliberately

`self_edit/integration.py:58` declares `async def send_to_channel(self, channel_id: int, content: str) -> bool`
— byte-identical signature to `interfaces/discord_bot.py:68`. It is a `Protocol`
(`DiscordThreadClient`), i.e. correct structural reuse, not a second
implementation.

Kept in the file because it is the counterexample that justifies the method:
**name-and-signature matching flags this; mechanism-shape matching does not.**
The Protocol has no store, no idempotency rule, and no gate — every mechanism
column is empty because it is a type, not a machine. `scripts/arch_audit.py similar`
works at exactly the level that produces this false positive, which is part of
why it never caught DP-343.

---

## Open rows, worst first

1. **A1** — `_wake_fixr`: third live deferral implementation; config-sourced
   coordinates, no durable row, no exactly-once, and it persists its synthetic
   wake text as a durable user row. Named as future work in `deferral_kinds.py`;
   `capability_map.md`'s `single` verdict should read `single mechanism, one
   implementation outstanding` until it lands.
2. **F1** — tool-layer raw SQL through `MemoryManager` privates.
   `MemoryToolHandler._update_core_memory` (`tools/tool_manager.py`) calls
   `memory_manager._get_connection()` and issues its own `UPDATE Memory_Summaries`
   + `INSERT OR REPLACE INTO vec_Memory_Summaries`. Four writers of that table pair.
3. **B1** — fourth "fire once at a future time"; capability-map row lists three.
   `_arm_idle` / `_idle_fallback` (`self_edit/integration.py:325`).
4. **C1** — proposal expiry has no boot pass where the structurally identical
   park expiry does. `confirmations.rebuild_from_store` runs at boot
   (`bootstrap/__init__.py:129`); `expire_stale_proposals` is driven from
   `ManagrAgent` (`agents/managr_agent.py:624`) and `proposals/service.py` — on a managr run
   or a proposals API call, never at boot.

**Closed:** **D1** — one node door as of DP-348 (see §D).

> ⚠️ **Re-verify before acting on any row here.** This file is hand-maintained (no regeneration script exists — see the caveat at the top), so a row states what was true when it was last re-checked. D1 sat in this
> list claiming "fixed, unmerged" for ten days after DP-348 merged. A1, B1, C1 and F1
> were each re-confirmed live in `origin/master` on 2026-09-03; D1 was not.
