# User Guide

This document describes the user-facing behavior of the bot. It serves as both a reference for end users and a living spec for new features — describe behavior here before implementing it.

## Interfaces

### Discord

**Persona routing:** Messages are matched to personas in two ways:
1. **Prefix:** Start your message with a persona name followed by a space (e.g., `joy create a ticket for...`). The prefix is stripped before processing.
2. **Channel name:** If no prefix matches, the bot checks if the channel name starts with a persona name (case-insensitive). The full message is sent.

If neither matches, the message is ignored (unless in an ambient logging channel).

**Dev commands:** Commands like `set`, `what`, `detail`, etc. are handled before the LLM is invoked. Responses are sent as threaded replies on the original message (auto-archive after 60 minutes). Mutating commands (e.g., `set model`) also add a checkmark reaction.

**Confirmation flow:** When the LLM requests a write tool:
1. The turn **keeps going** — the model can do more work and propose more writes
2. After the reply, the bot posts one message per proposed action with checkmark/X reactions
3. React to approve or deny **any** of them, in any order — they are independent
4. Each decision executes (or refuses) that one action, then the persona reports what happened
5. Timeout: 24 hours, and it survives a restart of the bot

A turn can therefore end with several proposals waiting at once. Approving one does
not touch the others, and answering the third before the first is fine. The
persona's reply to an approval may itself propose more actions, which appear as
new messages with their own reactions.

**Results that arrive later.** Waiting for your approval is one case of a more
general thing: a tool call whose real answer arrives after the turn has ended.
The turn never hangs. It finishes with the call marked as still waiting, and when
the answer finally comes — you click approve, or some job the persona started
reports back — the persona picks that conversation up again and tells you what
happened, **in the channel you were talking in**, as an ordinary reply.

Two consequences worth knowing:

- **You will never be asked to approve something nobody asked you about.** Only
  proposed writes get an approve/deny affordance. A call waiting on a job that is
  already running has no decision in it for you to make, so no button appears.
- **If several answers land close together, you get one reply covering all of
  them**, not one per answer.

Answers that arrive this way today: your own approve/deny, a model install or
cold-tier promotion finishing on the inference host, a codr ticket stagr queued
reaching its final outcome, and codr becoming free after stagr found it busy (the
last two are described under stagr below). A dispatched coding agent (fixr) still
reports through its own path.

- **A reply about a codr ticket, or about codr becoming free, is not lost to an
  outage or a restart (DP-518).** stagr's reply to one of those answers is the
  part that moves the work on (it queues the next ticket), so derpr keeps track
  of whether that reply actually happened. If it did not — the model server was
  down and the reply errored, or derpr restarted halfway through it — the codr
  agent asks stagr for it again on a later tick, until one completes, and never
  again after one has. It gives up, and tells you, once the reply has kept
  failing for `max_reply_retry_seconds` (default 24 hours), or at once when the failure would repeat (the model server refused the request,
  e.g. the context is too long). If another result for the same conversation
  arrives meanwhile, stagr gets one turn covering both. The answer itself was already written into the
  conversation the first time, so a second try does not repeat the work; stagr
  only gets its turn. A model install's reply is not retried this way: nothing
  polls for it once the node has reported, and the install's outcome is in the
  conversation for your next message either way. Approvals are never retried: a
  write you approved runs once, whatever happens to the reply after it.

**Ambient logging:** Messages in configured channels (default: "general", "random", "development") are logged to the database under persona "ambient" without triggering any response. Useful for building conversational context.

**Debug channel exclusion:** Messages in the resolved Discord debug channel (`DISCORD_DEBUG_CHANNEL` when set, else `config/agents.json` `recipients.debug`) are ignored by Discord response handling (`on_message`), ensuring automated diagnostic and startup reports do not trigger bot replies.

**Message deletion:** Deleting a message in Discord automatically suppresses it from future LLM context (the DB row is flagged, not deleted).

**Character limits:** Messages over 2000 characters are automatically split across multiple messages.

**Status:** Bot status shows `as persona1, persona2, ... eye-emoji` (truncated at 128 chars). During generation, status briefly shows the active persona name.

### Gmail (Proof of Concept)

> **Note:** The Gmail interface is a proof of concept and has not been fully designed. The behavior described here reflects current implementation but is subject to significant change.

**Persona routing:** Extracted from the recipient email prefix (e.g., `support-joy@example.com` routes to persona "joy"). Falls back to default persona if unparseable.

**Current behavior:**
- CONFIRM mode is automatically downgraded to AUTONOMOUS (no interactive approval possible via email)
- No conversation persistence (messages are not logged to the database)
- Only processes emails from allowed senders (configurable via `BLOCK_EXTERNAL_SENDER_REPLIES` and `ALLOWED_SENDER_LIST`)
- Uses Google Pub/Sub watch on INBOX for near-instant processing

### Web Portal

The web portal is the React UI at `/derpr` (next section), served by the FastAPI adapter (`KoboldEngineAdapter`) on the same port; `/` redirects to it. It talks to the engine over the OpenAI-style `/v1/chat/completions` route — the engine rebuilds history from the database, applies the persona's template and budget, and persists every turn.

> **The Kobold Lite portal is gone (DP-365).** The customised Kobold Lite UI that used to live at `/portal` has been removed, together with the kobold-native generation routes only it used (`/api/v1/generate`, `/api/extra/generate/stream`, `/api/extra/generate/check`, `/api/extra/tokencount`), its version/config probes, and its savefile export (`/api/v1/session/{persona}/kobold_export`). A KoboldCPP-native client should talk to KoboldCPP directly; an OpenAI-style client can use `/v1/chat/completions`.

The persona's **Memory Scope** (`memory_mode`) sets what retrieval searches:

| Mode | What memories are searched |
|------|---------------------------|
| `CHANNEL_ISOLATED` (default) | Only turns from `channel=web_ui`. Portal turns are logged as of Phase 2.3a, so this returns portal-only history. |
| `PERSONAL` | All turns attributed to the portal user, across all channels for this persona. |
| `SERVER_WIDE` | All turns for this persona in any channel that shares a server context. |
| `GLOBAL` | All turns across all channels and servers for this persona. Use this to surface Discord / email / Zammad history immediately. |

**Portal conversation logging (Phase 2.3a):** Portal turns are persisted to `message_history` with `channel="web_ui"` (or the channel picked in the channel rail). Each submit writes a user row before generation; the streamed assistant reply is written on stream close with `reply_to_id` linking back to the user row. Aborted generations preserve the partial assistant buffer (see *Stopped and errored turns* below). Clicking **Retry** on the prior response archives the old assistant content into `Interaction_Edit_History` and overwrites the canonical row in place with the new reply — no new user row is created on retry, and `reply_to_id` linkage is preserved. LTM retrieval on subsequent turns therefore surfaces portal-originated content alongside Discord / email / Zammad history.

**Version chevrons (Phase 2.3b):** The `<` / `>` chevrons on the most recent assistant message navigate between regeneration attempts. Every attempt is persisted — retries no longer overwrite history — and the L0 embedding travels with the content so retrieval reflects whichever version is currently canonical. There is **no client-side undo limit**; the full regen history is retained in the database for as long as the interaction exists. The chevrons are inert on the first generation (no regens yet). On each stream, the adapter emits an SSE `event: derpr` frame immediately before `[DONE]` carrying the canonical `assistant_id`; the portal uses it to fetch the version list and rebuild the chevron stacks.

**Editing and deleting messages (Phase 2.4):** Editing a portal turn from the inline edit UI propagates the new content to the DERPR DB via `PATCH /api/v1/interaction/{id}`. The L0 embedding is invalidated on edit so the next batch from `SqliteConsolidator` re-encodes against the updated text; the row is also re-queued for L1 summarization (`parent_summary_id` is cleared). Saving an empty edit deletes the message: a soft-suppression flag is recorded server-side via `DELETE /api/v1/interaction/{id}`, after which the row no longer appears in the transcript, sliding-window history, or LTM retrieval. Reply chains are left intact (no nulling of `reply_to_id`); orphaned assistant turns whose paired user row was deleted still segment cleanly. Toggling the chevrons back and forth between two contents does not grow the archive — repeat-content swaps reuse the existing archive row instead of inserting a duplicate.

**History contract (Phase 4.1):** Every turn on the `/chat/completions` stream now ends with a server-authored `event: derpr` frame carrying `{user_id, assistant_id, response_type, ephemeral_chunk_id}` — emitted even when a turn proposes writes for approval, runs tools only, or produces no text. (Before DP-297 a turn that gated a write had no text of its own, so it reported `assistant_id: null` plus an `ephemeral_chunk_id`; such a turn now persists normally, and each proposal carries its own token on its `derpr-confirm` frame instead.) A companion `GET /api/v1/session/{persona}/transcript` returns the ordered conversation as identity-addressed chunks (each carries an `interaction_id`, or `ephemeral: true` — one such chunk per pending approval, so a reload renders every proposal still awaiting an answer). Together these let a client address each message by its server identity instead of its position in the story, so edit/delete reliably target the right row even after a parked-write or tool-only turn.

**Tool-enabled personas in the portal (tool revamp v1):** A persona with `enabled_tools` set can run over the portal SSE stream — token deltas and tool calls interleave in a single linear stream with no drain-and-restart. While the model is invoking a tool, the portal renders an inline card showing the tool name, JSON arguments, and the result/error. CONFIRM-mode write-tool gating is honored: each proposed write surfaces in the bespoke portal transcript as its own pending row with an inline **approve & run / deny** bar (resolved via `POST /api/v1/persona/{name}/confirm`, which now **requires** the proposal's `token` and streams the continuation over the same SSE protocol); several can be open at once and are answered independently. **Approvals show up as they are proposed and can be answered all at once (DP-528):** the approve/deny bar appears in the streaming reply the moment the model proposes the write, not after the turn ends. You can click it straight away, and you can click approve or deny on several proposals in a row without waiting for anything. A click made while a reply is still streaming (the turn that proposed it, or the reply to an earlier approval) is marked **queued**; click the same button again to take it back. When the stream ends, every queued answer is sent together, the approved writes run, and the persona writes **one** reply covering all of them instead of one reply per click. The endpoint takes the batch as `{"decisions": [{"token": "…", "approved": true}, …]}`, as well as the single `token` + `approved` form. Queued answers live in the page: reload before the stream ends and they are dropped, and the proposals are still pending. They are held, not sent, while a failed or stopped reply is on screen, so the error stays readable; dismiss that reply (or send the next message) and they go. Answers queued for another persona wait until you open that persona again. A proposal listed in one channel but raised in another is answered in its own channel, and the reply lands there. If a queued answer can no longer be applied when the batch is sent (for example, it expired while the reply streamed), the persona's reply says it was not applied. It does not drop silently. The adapter emits structured `event: derpr-tool-start` / `event: derpr-tool-result` SSE frames carrying `{tool_name, arguments, call_id}` and `{call_id, result, error}` for the portal to render.

### Bespoke DERPR portal (`/derpr`)

A React UI served at `GET /derpr` on the same adapter, driving the OpenAI-style `/chat/completions` SSE route with identity-addressed transcript re-syncs (`GET /api/v1/session/{persona}/transcript`).

**Send feedback (DP-214):** your message appears in the transcript immediately on send, tagged `sending…`, and the assistant row shows an animated typing indicator until the model produces its first token or tool call. When the turn completes, both transient rows are replaced by the authoritative transcript rows. On a failed turn the dismissed error re-syncs the transcript, so the user turn (persisted before generation) stays visible. Note: personas on non-local models currently deliver their response in one piece — true token streaming for cloud providers is tracked as DP-215–217.

**Math formulas (DP-566):** LaTeX in a message is typeset once the reply finishes; while it streams you see the source. Inline math is `$…$` or `\(…\)`. Display math, centred on its own line, is `$$…$$`, `\[…\]`, or a bare `equation`, `align`, `alignat` or `gather` environment (starred or not). LaTeX inside code blocks and inline code is left as written. Two `$` signs in one paragraph are read as math, so write `\$` for a price.

Personas with `history_messages: 0` always render an empty transcript — the portal mirrors exactly what the engine would feed the model, and a zero-window persona feeds it nothing.

**Stopped and errored turns (DP-444).** **A stop that beats the save keeps your message (DP-476):** if you stop a turn before the engine has written your message (an accidental send cancelled straight away), nothing was saved, so the portal puts the text back in the composer instead of dropping it. The same happens when the engine can't be reached after the stop. Stopping a reply keeps it: "stop, what it has is fine" is a normal way to end a turn, and a stopped turn you don't want can be deleted or retried. What is kept is everything the turn did. Every tool step is saved with its thinking, its prose and its calls, exactly as a completed turn would save them, including a step whose calls were still running when you stopped. Each call is saved with the outcome it actually had: a call that had returned keeps its real result; a call still running is cut off and marked as *outcome unknown*, because some calls that run without approval change things (setting or cancelling a timer), so the model is told to check rather than assume either way; a write the step proposed but had not yet queued is marked *not executed*, because a write never runs inside a turn. The reply is only the text written after the last step. A turn that dies on an error is saved the same way, if it got as far as a tool step. Either way, the model sees on the next turn exactly what the portal shows after a reload, with no step prose repeated in the reply. Every write the turn had already proposed stays pending and can still be approved or denied, as after an error. A turn that ran tools but wrote no text afterwards still shows its tool cards after a reload, because the model is still sent that tool history. ⚠️ **Retry** regenerates the newest reply that has text or thinking, so on a stopped turn that has only tool cards it adds a fresh reply after them rather than replacing the turn. Delete it first if you want it gone. A retry that is itself stopped or errors after running tools, before writing any text, replaces the retried reply with its own tool cards; the earlier version stays reachable through the version arrows.

**A reply keeps going when the page loses its connection (DP-487).** Losing the connection no longer ends the turn: a phone screen going dark, a tab closed or reloaded, or a network drop all leave the reply generating on the server, and it is saved when it finishes exactly as if you had watched it. Come back to the conversation while it is still running and the portal picks the reply up live — it replays what you missed (tool cards, thinking, text) and keeps streaming from there; come back after it finished and it is simply in the transcript. Only **■ stop** ends a turn early, and it behaves as described above. The same holds for the reply that follows approving or denying a proposed write. While a reply is running in a conversation, a send in that conversation shows the running reply instead of starting a second one. Two limits: an engine restart still ends every running turn (each keeps what it had, as if stopped), and a reply larger than the replay buffer (32 MB of stream) cannot be picked up mid-way — the portal says so, and the finished reply appears in the transcript.

**Follow scroll + drafting (DP-218):** the transcript auto-follows new content (sent messages, stream frames, completed turns) while you're at the bottom; scrolling up to read history releases the follow, and returning to the bottom re-arms it. The composer stays editable during a response so you can draft your next message mid-stream — Enter won't send until the turn finishes (the SEND button is replaced by ■ stop while streaming). **On a phone or tablet (touch screen), Enter is a newline** — there is no Shift+Enter on a touch keyboard, so sending is the SEND button only, and the Enter/⇧Enter hint is hidden (DP-476).

**Editing an assistant reply with its thinking, and continuing it (DP-447):** the ✎ edit button on an assistant message opens one raw box holding the whole turn: `<think>` + the thinking + `</think>` + the reply (just the reply, if it had no thinking — type a `<think>` block in to give it some; thinking with no reply yet shows without `</think>`, because it is still open). Edit any of it and save; the text is split back into thinking and reply on the `</think>`. Deleting the `</think>` (or never closing the block) leaves the whole text as thinking; deleting the whole block removes the thinking. A message with tool steps still edits its reply only: its thinking is spread across the steps.

When the conversation ends on an assistant message, **SEND becomes ▶ CONTINUE** (until you type something into the composer — then it's SEND again, which starts a new turn as usual). Continue makes the model pick up *exactly* where that message stops, in its own words, and appends what it writes to the same message — no new message, no new version under the `<` / `>` chevrons. What it continues from depends on how the message ends:

- **Thinking left open** — a reply stopped mid-think, or an edit that removed `</think>`: the model keeps thinking.
- **Thinking closed** — the model writes (or keeps writing) the reply after `</think>`. This is how you break a thinking loop: edit the stuck message, cut the thinking where the model had already worked out its answer, add `</think>`, and continue.
- **No thinking** — the reply text is continued as-is; type the start of the answer you want ("Sure — the three steps are:") and continue.

A message whose thinking is closed but whose reply is still empty is only distinguishable from an open one while the page is open: the edit box's **save & continue** carries it through. After a reload, continuing such a message reopens its thinking.

Continue works **only with `model local` served by KoboldCPP**, on messages **without tool steps**, and runs **without tools**; CONTINUE is not offered on other models or tool-step messages. **Strata can't continue a reply** — it treats the message as finished and would write a new answer — so while Strata is the live local server a continue is refused with a message saying so, and nothing changes. (The button still shows: which server answers `:5001` can change without the page knowing.) It relies on the model's chat template opening the thinking block itself when the reply starts — true of the Qwen 3.x family, which this was verified on — and honours the persona's thinking switch (`chat_template *-nothink`, `thinking_level`). Stopping a continue keeps what it wrote so far, like stopping any reply.

**Two browsers on one conversation (DP-447):** every send, retry and continue tells the engine which message your screen ends on. If the conversation has moved on since your page last loaded it — you sent a message from another computer, say — the engine refuses the turn instead of acting on a conversation you can't see, the transcript reloads, and a banner says so; your draft stays in the composer to send again. The transcript also reloads whenever the tab regains focus. Edits made elsewhere to the message your screen ends on are not detected (it is still the same message); the reload on focus shows them.

**Persona selection persistence (DP-219):** your last-selected persona is remembered client-side (browser `localStorage`) and restored on page load, surviving engine restarts. The engine's own active-persona slot (`PUT /api/v1/model`) remains runtime routing state only — it is not persisted server-side; on boot the portal pushes the saved selection back to the engine so requests that don't name a persona route to it. A chat request that does name one (the portal always sends its persona as `model`) goes to that persona, so two tabs on different personas each keep their own conversation — switching persona in one tab never redirects the other's sends (DP-447). If the saved persona no longer exists, the portal falls back to the engine's default.

**Create a persona (DP-231):** a **`+ new`** button beside the persona picker opens a create dialog. It captures the essentials — name (the routing key, lowercase `[a-z0-9_-]` only, no spaces), system prompt, model, memory mode, temperature, max tokens, and history window. Name is the only required field; a blank prompt/model falls back to the engine defaults (the prompt defaults to `you are in character as <name>`, matching the `add` dev command). On create the persona is persisted (`POST /api/v1/personas` → `personas.json`) and the portal switches to it, so the full **Inspector** — including the Tools tab for service bindings and tool policy — is immediately available to finish configuring it. A duplicate or malformed name is rejected with the engine's error shown inline.

**Bulk tool toggles (DP-231, DP-497):** the Inspector's **Tools** tab has a *set all tools* row (off · on · allow · ask) that flips every tool at once, plus the same four buttons in each service-group header — useful when configuring a freshly created persona that should start with most tools on (or off). **on** enables each tool at its default: reads **allow**, writes **ask** (see [Allow vs ask](#allow-vs-ask)). Setting an irreversible tool to **allow**, one at a time or in bulk, first asks you to confirm and names the irreversible tools. Changes still save through the same `set tool_policy` path that revalidates the security composition. Service groups start **collapsed** on load (DP-430) — click a group header to expand it; the header still shows its tool count and how many are allowed/ask.

**Skills tab (DP-567):** next to **Tools**, the Inspector's **Skills** tab lists the skill library grouped by where each skill came from, with an on/off switch per skill, on/off for a whole source, and **Add skill**, **update** and **remove**. See [Skills](#skills).

**Channel rail (DP-136 6b):** the left rail lists every channel the active persona has history in, grouped by originating interface (Web UI / Discord / Zammad / Gmail). Clicking a channel re-scopes the transcript and the next submit to it. **`+ new`** points the view at a fresh `web_ui_*` tag; no row exists until the first submit, which materializes the channel in the DB (and the rail).

**Timestamps (DP-526):** each message's header shows when it was saved — the time alone for today, `Mon 14:05` within the last week, the date otherwise; hover it for the full date and time. Each channel in the rail shows when its last message was saved beside its message count. Times are in your browser's time zone. A message still streaming, or a parked write awaiting approval, has no time until it is saved. Display only: the timestamps are not added to what the model reads (user turns already carry their own `[Wed 2026-10-15 14:05]` prompt stamp, DP-431, unchanged).

**Channels only separate conversations for a channel-isolated persona (DP-523).** For a portal session, `GLOBAL`, `PERSONAL` and `SERVER_WIDE` memory all show one merged conversation whichever channel is picked, so picking one changes nothing you can see. Under those modes the rail says so (`<mode> memory: every channel shows one merged conversation`), its channels are listed but cannot be picked, `+ new` is hidden, and the portal stays on `web_ui`. A channel saved from before is dropped back to `web_ui` when the persona loads. Switch the persona to `CHANNEL_ISOLATED` to use separate channels again.

**Retry replaces the reply on screen, or does nothing (DP-523).** The portal tells the engine which message it means (the last one with text or thinking; a reply showing only tool cards is skipped, as Retry always has), and the engine regenerates only if that is also the newest message it would overwrite or answer for this channel. If they differ, the retry is refused with a message and nothing is generated or written. Before this, a merged-memory persona viewed from a non-`web_ui` channel streamed the new reply and then saved it over that channel's own old reply, which was off screen, so the regenerated text looked like it had vanished. The overwritten versions are in that row's version history.

**UI-state persistence (DP-273):** beyond the persona selection above, the portal remembers the rest of your client-side layout across reloads via browser `localStorage` — the three panel collapse toggles (nav rail / channel rail / inspector), the active Inspector tab, the advanced-sampler fold, and the **active channel per persona** (each persona restores its own last-used channel instead of resetting to the default). Every restored value is validated against what currently exists: a saved channel that no longer appears in the persona's channel list (deleted, or a `+ new` channel that was never sent to) resets gracefully to `web_ui`, and a stale Inspector tab falls back to the persona tab — no blank/error state. Sampler values and toggles are *not* stored here; they live on the persona server-side and are re-fetched on load.

**On a phone or small tablet (DP-557):** in a window 900 px wide or less (or a large phone held sideways) the portal switches to a one-column layout. The nav rail becomes a tab bar along the bottom (CHAT, MEMORY, INFRA, LOGS, TASKS; docks still marked "soon" are left out). The channel rail and the Inspector become drawers over the conversation: open them with `◧` / `◨` at the top right, and close them with the same button or by tapping outside. Picking a channel closes its drawer. Drawers always start closed, and opening one does not change your saved desktop panel folds. While the on-screen keyboard is open the tab bar hides and the composer sits directly above the keyboard. Wide code blocks, tables and formulas scroll sideways inside their message at any width. On any touch screen the message buttons (edit, del, retry, regen) are always visible, since there is no hover. The top bar shows the persona picker, `+` (new persona) and the operator token (`op` when set, `locked` when not); an amber dot there means the engine is offline. On a phone held sideways the backend statusline and context budget are hidden to leave room for the conversation.

**Backend statusline (DP-311):** a thin row under the top bar reports what the local model backend is doing, polled from `GET /api/extra/perf` (1s while a generation is in flight, 5s idle). The adapter reads KoboldCPP's own `/api/extra/perf`; on a Strata backend, which has no such route, it translates Strata's `/metrics` into the same fields (DP-417), so the line reads the same on either server. It shows, left to right: **state** — `idle`, or `generating · <elapsed>` with a pulsing marker, plus `queue N` when requests are waiting; **ingest** — prompt tokens the last completed generation ingested, with its prefill time and rate; **gen** — tokens produced, decode rate, and `total` (prefill + decode) wall time for that generation; **stop** — why the last generation ended (`EOS`, `stop sequence`, `out of tokens`, `aborted`) and how long ago, with the exact clock time on hover; and, right-aligned, completed generation count and backend uptime.

**Switching the local server (DP-438):** the leftmost chip, `⇄ <name>`, names the server `model local` is talking to — a preset's label, or `host:port`. Click it to switch: type any URL (or pick a preset to fill it in) and press **apply**. The switch takes effect for the next local request: a request already streaming finishes on the old server, and a reply mid-way through tool calls sends its next step to the new one. An applied switch is **temporary** — the chip says `unsaved` and the engine returns to `LOCAL_LLM_URL` when it restarts. **save** keeps it across restarts; **reset** drops both and goes back to `LOCAL_LLM_URL`. All three need the operator token. A preset can also carry its box's `kcpp-progress` sidecar, so the live ingestion bar follows the switch; a typed-in URL has none and falls back to Strata's `/metrics` (KoboldCPP shows last-completed counters). Presets come from `LOCAL_LLM_PRESETS`, a JSON list of `{"label", "url", "progress_url"?}`; none are shipped.

The line reflects the *backend*, not your tab: a generation started from Discord, an agent, or another browser shows as busy here too.

**Live ingestion bar (needs the `kcpp-progress` sidecar for KoboldCPP; native on Strata).** KoboldCPP publishes per-batch prefill progress in **no API** — every `last_*` field on `/api/extra/perf` is frozen for the duration of a run. The counters exist only on KoboldCPP's stdout (`Processing Prompt [BATCH] (8192 / 24310 tokens)`). Where the optional `services/kcpp-progress` sidecar is deployed alongside the model and the engine has `KOBOLD_PROGRESS_URL` set, the statusline shows a live bar — `ingesting · 15.9s   ingest 10.2k/24.3k tok ▓▓▓░░ 42%` — advancing in `blasbatchsize` steps (visible jumps, roughly every 3s on the 40B; that is the true granularity, not a rendering artifact). Decode progress (`gen 17/400 tok`) comes from the same source. **On Strata (DP-433)**, prompt ingestion, token decode progress, and instantaneous decode speed (`tok_s`) are published natively in `GET /metrics` under its `live` block; the adapter projects these automatically onto `/api/extra/prefill` and `/api/extra/perf` without requiring any sidecar.

Without the sidecar (and on a non-Strata backend) the line degrades silently to last-completed counters: no bar, no error, and the poll backs off to once a minute after the engine reports it is not configured (it re-probes rather than giving up for good, so a tab left open across an engine restart that adds the sidecar picks the bar up on its own). Setup and the mandatory `stdbuf -o0` unbuffering of KoboldCPP are documented in `services/kcpp-progress/README.md` — without that, progress records (which end in CR, not LF) sit in a stdio buffer and arrive in 20-30 second clumps.

**The stop reason blanks to `…` mid-generation.** KoboldCPP resets `stop_reason` to `0` when a run *starts*, so a running generation would otherwise misreport itself as "out of tokens". The real value appears when the run completes.

If the backend stops answering, the line turns amber and reads `backend unreachable` while keeping the last known numbers — a dropped poll is not evidence that the counters changed. This covers KoboldCPP being down, not just the engine: a backend that cannot be reached is reported as unreachable rather than as an idle backend with empty counters. The live bar and decode chip disappear for the duration — last-known is not live, and a frozen bar next to an "unreachable" label would contradict itself.

**INFRA panel (DP-439):** the nav rail's **INFRA** dock opens an operator view of the Proxmox node. It is the same machinery `hypr` drives, called directly — the panel runs the existing `proxmox` tools (`pve_status`, `gpu_status`, `list_models` to read; `start_guest`, `stop_guest`, `reboot_guest`, `set_active_model`, `reboot_node` to act) and the `huggingface` ones (`hf_search`, `hf_files`, `install_status` to read; `install_model` to act, DP-536), so a button and a `hypr` request can never disagree about what a guest is called or which models are switchable. It shows:

- **Host strip** — the model being served, node uptime and load, and VRAM used / total on each GPU card, with a compact refresh button (`↻ Refresh`) and the time of the last read. The last successful status is cached in this browser (`localStorage`), so reopening the panel or reloading shows it straight away (`cached HH:MM:SS · refreshing…`) while a live read runs. Reads refresh every 15 s while the view is open and stop when you leave it.
- **Guests** — every container and VM with its vmid, name, kind and status (and a lock, if Proxmox reports one). A running guest offers **stop** and **reboot**; a stopped one offers **start**.
- **Models** — every installed model that can serve `:5001`, on **every inference engine**: koboldcpp (CT101), Strata (CT102, one engine per model family), and Radiance and Paiton vLLM (both CT103, one at a time). Rows are grouped by base model family (e.g. `Qwen 4`, `Qwen 3.8`, `Flash-Next`, `Glimmer`, `NemoChonk`, `Inkling`) in one compact table with collapsible group headers (folds are remembered in this browser; the header shows a green dot if the active model is inside, and the group's top decode speed when collapsed). Each row shows the model and its file, its engine and container, size, context size and KV precision, and a `cold` or `pinned` mark where one applies. The group holding the serving model comes first, then the rest by fastest decode speed. A stopped container's models are listed too, with a line under the table saying when they were last read. Any row that is not active offers **activate**, whichever container it lives in (DP-538): the confirm names the containers that go down and come up, and the swap then runs as a job (below). A unit that cannot start is named under the table with the reason, such as a missing model file. A cold koboldcpp model promotes first, so activation returns `promoting` and takes minutes; the confirm prompt says so, and hovering the `cold` pill explains it.
- **Speed and battery columns (DP-556)** — **decode** (generation) and **prefill** (prompt reading) in tok/s, each as the lowest to highest speed measured on the R9700, with a bar that compares it against the fastest model in the list. Hover a value for the prompt sizes, the settings and the date. The rows were not all measured the same way, so read the hover text before trusting a small gap. **battery** is the share of right answers in the kcpp-ops model battery; hover for the score per question set, and a `loops` mark means the model got stuck repeating itself. The sets are small and the slower models were asked fewer questions, so a few points' difference means little. A dash means nobody has measured it. The numbers are kept by hand in `config/model_benchmarks.json`: add a model's entry after benchmarking it. A unit whose model file name or size has changed shows dashes until it is measured again.
- **reboot node** — at the foot of the guest list, separate from the per-guest buttons.
- **Install a model (DP-536)** — `hypr`'s HuggingFace provisioning (`hf_search`, `hf_files`, `install_model`, `install_status`) as a form, folded until you open it, so a preset model can be added without a conversation. Type a search (only repos tagged `gguf` are returned — the official upstream repo of a model never is; pick the community quant whose `base_model:` tag matches) and pick a repo; its gguf files are listed with size and sha256 (a file with no sha256 cannot be installed, and neither can one part of a split gguf, marked `split` — the installer downloads a single file). Pick a file, then give the unit a **name** (lowercase letters, digits, dashes — it becomes `koboldcpp-<name>.service`), a **context size** (default 8192) and a **KV precision** (`q8` usual, `f16` only with room to spare, `q4` only when nothing else fits). The current VRAM free/total sits beside the form; size against a model already in the list of similar weight rather than by arithmetic. **install** asks for the usual inline confirm, naming the repo, file, bytes and sha256, then starts the download on the node. The approved sha256 goes with the request: if the file changed on HuggingFace in between, nothing is installed and the panel says so; otherwise the result line shows the digest enforced.
- **Model jobs** — every install, activation and cold-model promotion the panel started is listed with its state (`running` / `done` / `failed`), step, bytes downloaded and, on failure, the reason. Running jobs re-read every 15 s with the rest of the panel; **check** re-reads one now and **forget** drops it from the list (the job on the node is unaffected). The list is kept in this browser only. A finished install lands **disabled**: it shows up in **Models** on the next read, and switching `:5001` to it is a separate **activate**. A finished promotion likewise needs **activate** again. A finished **activation** means `:5001` answered with the model loaded, and shows the VRAM it took. The activated model's container is also the one the node starts after a reboot (DP-549); a failed one says which step failed and whether the previous model is back.

Every action needs the operator token (it is a `POST`, so the [control plane](#portal-control-plane-dp-277) gates it), and every action asks for an inline confirm naming exactly what it will do before it runs — `stop_guest` is a hard power-off, `set_active_model` takes `:5001` down while the new model loads, and stopping the guest that hosts derpr stops this portal. The click **is** the approval: unlike a `hypr` request, a panel action is not parked, because the human who would approve the park is the one who clicked. Each action is recorded in the audit log (`infra_action`, with the tool, its arguments and the result status). Without a token the panel is read-only and the buttons are disabled with a hint to paste one.

If Proxmox access is disabled (`PVE_TOOLS_ENABLED` unset, or no host key mounted) the panel says so instead of showing empty tables. Like every portal read, the panel's status route is open to anyone who can reach `:5003` — see the table under [Portal Control Plane](#portal-control-plane-dp-277). The install form's searches and job reads are not: they reach HuggingFace and the node on demand, so they go through a `POST` (`/api/v1/infra/lookup`) and need the operator token like an action, without an audit row. If the HuggingFace tools are off (`HF_TOOLS_ENABLED` unset) the install section says so.

**Taskboard (DP-550)** — Choose **TASKS** on the navigation rail of the Docker
portal to open Taskboard. If the board is offline, **Start Taskboard** starts its
container on the portal host. This requires your derpr operator token. The panel
waits for Taskboard to answer and then opens it automatically. Switching tabs
leaves it running. Use Taskboard’s own **Auth** button for ticket edits.

Use the HTTPS portal on port 5003. The direct engine port does not serve the board.
See [Taskboard setup](../services/taskboard/README.md) for the one-time installation.

**LOGS panel (DP-540):** the nav rail's **LOGS** dock shows the docker containers on the production docker host (CT100) and their logs, so you don't need SSH to read one. It is read-only: nothing here starts, stops or enters a container.

- **Containers**: every container, running or not, by name, with docker's own status under it (`Up 9 days (healthy)`). A green dot means running; hover for the image. The list is read when you open the panel and when you press **Refresh list**.
- **Log**: pick a container to read its newest lines (**last** 200 to 5000, default 500), with docker's timestamps shown in your browser's time zone. With **follow** on, the log is read again every 5 seconds, except while the browser tab is hidden. The view stays on the newest line unless you scroll up; then the lines you are reading stay put until they drop out of the last N. One read returns at most about 1 MB, so very long lines can mean fewer lines than you asked for.
- **Filter**: text in the filter box keeps only the lines that contain it, and `!text` hides them instead (`!proxmox ssh` quiets derpr's own log). Case is ignored. It searches only the lines already read.

Reading logs needs the operator token, unlike most portal reads, because logs hold customer mail, prompts and web requests. The API keys in derpr's credential vault (OpenAI, Anthropic, Google, Zammad, NCBI), and text shaped like an `sk-…` key, a Zammad `Token token=…` header or a bearer token, are replaced with `[REDACTED:…]`. Any other secret shows as printed: one only another container knows, and derpr's own Discord token, operator token and opencode passwords. Logs go back only as far as docker keeps them (4 files of 25 MB per container) and are deleted when a container is recreated; older ones are in the [archive](../services/archive/README.md). The panel needs `PVE_TOOLS_ENABLED`, the second node key (`PVE_NET_SSH_KEY`) and `derpr-docker-logs` on host `derpr` (`services/sandbox-net/README.md`); without them it shows the error.

**Slash dev-commands:** a portal message starting with `/` is routed to the dev-command endpoint instead of the LLM — e.g. `/set temperature 0.8` or `/what models` runs the same command surface Discord uses, and the response renders as a dismissible inline row (mutating commands also refresh the Inspector). The composer hints this live (`leading / = dev-command`); there is currently no escape for sending a literal chat message that starts with `/` (the draft is trimmed before the check).

**LTM recall toggle:** the composer's **LTM recall** chip controls whether long-term-memory retrieval runs for this persona (it saves through `long_term_memory` on the persona, so it persists). When on, a fold button next to the chip shows the size of the `ltm_block` the engine would prepend to your message (`▸ 412 tok`, or `no recall` before one returns). The preview is collapsed by default; clicking the button opens it in its own box docked just above the composer, outside the transcript, because it belongs to the message you are writing, not to the history (DP-511). Drag the box's top edge up to make it taller (the conversation shrinks to make room) or down to make it shorter; text past that height scrolls inside the box. The height you drag to is remembered in this browser. Typing re-fetches the preview, but the transcript never moves: the box only changes size when you drag it. The CONTEXT ↦ LLM view still shows the block inline, where it lands in the prompt. It is re-fetched as you type so the preview mirrors the per-message recall recomputed at submit. It refreshes 400 ms after you stop typing, with at most one recall in flight: if you keep typing while one runs, only your latest draft is sent once it returns, so on a large bank the preview can lag your typing by a few seconds (DP-492). Switching persona or channel drops a pending preview. Loading a persona shows its transcript straight away; the LTM preview fills in a few seconds later when its recall returns, instead of holding the whole page on "loading transcript…" until then (DP-498). The persona pane's **long-term memory** section tunes that recall (DP-491): `ltm_max_items` (how many memories go into each message), `ltm_max_tokens` and `ltm_budget` (Hindsight only). Empty fields use the default. They save through the same persona PATCH and match the `set ltm_*` dev commands.

**What a persona field accepts is shown under it (DP-513).** Fields with a rule that the input box can't show (`max_tool_calls`, the `ltm_*` settings) have a short hint under them, such as `whole number ≥ 1; empty = global default (15)`. The engine supplies the hints, so they always match what it enforces. If a save includes a value the engine refuses, the rest of the save still applies. The status line names each refused field and what it needed, for example `saved the rest; not applied — max_tool_calls (needs whole number ≥ 1)`. A refused field keeps its previous value. Apart from those floors, the numeric persona settings have no upper limit.

**Voice availability:** the mic (hold-to-talk), *voice auto-send*, and *listen* (always-listening dictation) controls appear only when the browser supports audio capture **and** the engine reports `voice_web` in `GET /api/v1/capabilities` (i.e. `VOICE_WEB_ENABLED` is set and the `/voice/*` routes are mounted). With voice disabled server-side the controls are hidden rather than failing on every press.

### Local model server requirements

`model local` talks to the server at `LOCAL_LLM_URL` (or whichever server the statusline's switch selected, DP-438) over the OpenAI chat-completions API (DP-417), and that server applies the model's own chat template and parses its tool calls. Strata does this out of the box. **A KoboldCPP server must be started with both `--jinja` and `--jinja_tools`** (`"jinja": true, "jinja_tools": true` in a `.kcpps` file): with `--jinja` alone KoboldCPP falls back to its own built-in format for every request that carries tools — nearly all of derpr's — and without either flag it uses that format for everything. Units written by `install_model` include both flags. Stopping a reply (the portal's stop button) stops the turn, which closes its connection to the model server, and both servers abort the generation on disconnect. Closing the *portal's* connection does not stop a reply (DP-487). The portal statusline tracks local processing metrics live for both KoboldCPP and Strata (DP-417, DP-433, DP-435).

**More than one server behind `:5001` (DP-483).** The default `LOCAL_LLM_URL` is a router that spreads work over the R9700 and, when Adam has started it, dt21, so two conversations (stagr and codr, or codr and its subagents) generate at the same time instead of queueing. There is nothing to configure in a client, and it behaves like this:

- **A conversation stays on the box that holds its prompt cache.** A big conversation would otherwise spend minutes re-reading its prompt after every hop.
- **It moves only to avoid waiting.** If its box is busy and another box is free, it moves there and re-reads once. A big conversation moves only to a box with nothing else in progress (idle for 2 minutes), so it never pushes out another conversation that is between steps; otherwise it waits its turn. Waiting happens in the router, so a request goes to whichever box frees up first that the rules allow, rather than being stuck in one box's queue.
- **A new conversation takes the box that disturbs the least,** the R9700 first when both are quiet.
- **Clients don't need to know the model's name (DP-549).** derpr and codr send `local`. The router replaces a generation request's `model` with the id the chosen box serves, as its `/v1/models` reports it. vLLM servers such as Paiton answer 404 for any other id and can't be given an alias, so without this every request to them would fail. Strata and koboldcpp ignore the field, and Radiance serves both names, so nothing changes for them.
- **Sampling defaults follow the selected model (DP-543).** The router fills missing sampler settings from the served model's profile. Explicit values win. Set `reasoning_effort` to `none` or `off`, or `chat_template_kwargs.enable_thinking` to false, for the non-thinking preset. A missing preset leaves sampling up to the server. Successful koboldcpp installs import thinking defaults from the repository's `generation_config.json` when available. See the router README to add model-card settings.
- **dt21 is used only while it serves the same model as the R9700, fully loaded.** The router never loads a model on dt21 by itself: starting and stopping it stays Adam's choice (Start Menu "Strata Flash-Next 5001"). While dt21 is off, or the R9700 runs a different model, everything goes to the R9700 as before.
- **Hindsight's memory jobs use the R9700 only when no one is chatting (DP-405B).** Hindsight reaches the router on a second port (`ROUTER_BACKGROUND_PORT`, off unless set). On that port the rules are different:
  - A job runs only on a box that is running Strata, Radiance or Paiton vLLM (all three stop a generation within half a second of its caller hanging up), has no chat in flight or queued, and has had no chat for the hold-off (`ROUTER_BACKGROUND_HOLDOFF_S`, the 2 minutes above by default). If chat is the reason a job can't run, the router refuses it at once with a 503, and Hindsight's own load balancer gives it to another worker. Since DP-533 (2026-12-04) the R9700's default engine is Radiance (CT103); it takes Hindsight jobs under the same rules, one at a time. Paiton vLLM (CT103, DP-549) takes them the same way since its cancel-on-disconnect was measured on 2026-12-16.
  - **Jobs queue behind each other, not behind chat (DP-524).** Strata runs one request at a time. When the only thing in the way is another Hindsight job, a new job waits in the router and starts when the one ahead of it finishes, oldest first. If chat arrives while jobs are waiting, they are refused with a 503 the same way. Before DP-524, Hindsight's second concurrent call was refused even with no chat anywhere. When the R9700 was Hindsight's only live worker, every retry failed within seconds, Hindsight dropped the call that was running on Strata, and nothing was ever extracted.
  - **Chat always wins.** If a chat request arrives while a Hindsight job is generating on that box, the router closes the job's connection, and Strata stops generating within about half a second. Hindsight gets a 503 and retries, and the chat starts straight away.
  - Hindsight never gets half an answer. The router holds the whole reply and sends it on only once it is complete. A job cut off in any way arrives as an error, never as a shortened success.
  - Every Hindsight job sent to Strata carries `"strata_checkpoint": false`. Strata then does not keep the job as a conversation, so a burst of jobs cannot push a chat out of Strata's conversation cache. Without the flag, a 9.6k-token chat was read again from scratch (5 s) after five extraction calls. With it, the chat's next turn reused 9,630 of 9,650 tokens (0.15 s).
  - Chat clients keep using the normal port and never see Hindsight's pool.
- **A server error is the reply, not a sign the box is down (DP-405B).** An error the model server sends back is passed through unchanged, and your conversation stays where its cache is. Example: Strata's 502 when an answer fails the JSON format the client asked for. Only a server that does not answer at all makes the router move the conversation.
- **A Strata restart keeps the conversation in progress (DP-405B, CT102).** On stop, Strata saves the live conversation to disk, and on start it restores it once the model has loaded. The next turn then continues without re-reading the prompt, which takes about 50 s at 130k tokens. Conversations parked in RAM are still lost on a restart. Install steps are in `services/strata/README.md`.
- **If a box dies before a reply starts, the request goes to the other one.** A reply already streaming is not re-sent; it fails, as it did with one server.

`GET http://CT100_IP:5001/router/status` shows each box's state, and every response carries an `X-Inference-Backend` header naming the box that served it. The statusline's backend switch still pins derpr to one box directly, bypassing the router.

**One statusline row per server, with who asked (DP-499).** While derpr talks to the router, the portal statusline shows one row for each box that is up (the primary always gets a row: `down` when it cannot answer, `model not loaded` when it answers with its model unloaded, so an outage stays visible). Each row carries the same chips as the single-server line (state, ingest, gen, stop, gens/uptime), read from that box, plus **who the work is for**:

- the **persona** whose turn it is (`stagr`, `derpr`, …), sent by the engine on every local request as an `X-Inference-Requester` header;
- `codr` for codr and its subagents (set in codr's opencode provider config);
- `hindsight` for a memory job on the background port;
- `external` when the box is busy with work that did not come through the router (Adam using dt21 directly);
- otherwise the caller's IP address — any other client can name itself by sending `X-Inference-Requester`.

Requests the router is holding for a free box appear on the first row as `waiting: codr 12s, stagr 3s`. These numbers come from the router's own poll of each box, every 3 s, so a row can lag a box by up to that much; a row whose sample is over 10 s old, or a missed poll of the router, shows as stale rather than switching views. A KoboldCPP box's row has no live ingest bar (the `kcpp-progress` sidecar is tied to one URL, not to a router box), only its last-completed counters. A box busy with work that bypassed the router counts as busy for routing too, on KoboldCPP as well as Strata. With the switch pinned to a single box (or a router older than DP-499), the statusline goes back to the single row described above.

**Thinking models (DP-434).** A model's thinking is kept apart from its reply. The portal shows it in collapsible reasoning folds, live and after reload, in the order the model produced it (DP-437): when a reply uses tools, each step's thinking gets its own fold just above the tool calls it led to, and any thinking after the last tool result sits below the tool cards, above the reply. The portal follows the order the model saw rather than merging steps for neatness. Text the model writes beside its tool calls — "checking the node and the card first" — is shown the same way (DP-440): under that step's thinking, just above its calls, live and after reload, not glued onto the final reply. The model reads that text back on every later turn, so you see it too. (On `agy-*` personas it appears once the reply finishes, because agy does not stream.) Replies saved before DP-437 still show all their thinking in one fold above the tools; Discord and other chat surfaces get the reply alone (or the thinking, if the model ran out of room before answering). Older messages that stored their thinking inside the reply are converted once at startup and look the same. During one reply the model still sees its own thinking from earlier tool-call steps, but once the reply is done its thinking is never sent back to it on later turns, and is never retained to long-term memory. The portal still shows that earlier thinking. This is the one intentional difference between what you see and what the model sees on later turns.

### Memory imports panel (DP-292)

The nav rail's **`◈ MEMORY`** dock opens a full-page **Imports** panel for managing the documents in a Hindsight memory bank. It is an **operator tool**, not a chat surface: reads (bank list, document list, operation status) are open, but every mutation (upload, ingest, delete) requires the operator control token set in the top bar — without it the panel is read-only and mutating actions show a "control token required" notice.

- **Bank picker:** select which Hindsight bank to work in (personas map to banks). The dropdown shows each bank's fact count.
- **Add documents — three sources:**
  - **Upload** `.md` / `.txt` files, or **KoboldCpp Lite session saves** (`.json`), multiple at once. Other file types, `.json` files that aren't a Lite save, and non-UTF-8 content are rejected per-file with a reason; PDF is deferred. Each file is keyed by its filename, so re-uploading the same name **replaces** that document rather than duplicating it.
- **Lite session saves (DP-252).** A save downloaded from KoboldCpp's Lite UI is converted to a plain `User:` / `Assistant:` transcript before it is handed to Hindsight:
  - **Reasoning traces are stripped.** Anything between the save's own thinking tags (`<think>` … `</think>` by default) is removed, including a trace whose opening or closing tag is missing; a turn that was only reasoning disappears.
  - **Only the conversation is kept.** Lite's memory, author's note, world info, alternate branches, and every saved setting (which can hold API keys) are never sent.
  - **Instruct mode only.** A save made in Lite's chat mode is rejected with a reason rather than guessed at.
  - **Timestamps.** When Lite's *inject timestamps* option was on, user turns start with a stamp like `[9/18/2026, 01:44 AM]`. The importer recognises that exact (US-locale) shape and rewrites it as `[2026-09-18 01:44]`, so the regular date anchoring below picks it up. The stamps carry no timezone; they are read in the engine's local zone (`LOCAL_TZ`, default `America/New_York`). A save with no recognisable stamps anchors to the export time in its filename (`…_6_30_2026__7_32_26_PM.json`) instead of the upload time. Relative references in the prose ("two weeks later") are not interpreted.
  - A whole session is **one document**, anchored to its most recent stamp.
  - The document is tagged `source:kobold-lite`.
  - **Fetch URL** — the engine fetches the URL server-side and ingests the body text, keyed by the URL.
  - **Ingest server path** — walk a file or directory on the engine host by glob (default `**/*.md`). Unchanged files are skipped via a per-bank content hash; re-run is idempotent.
- **Documents table:** lists the bank's documents with derived-unit counts and last-updated time; the **✕** button deletes a document and its derived memory units (with a confirm prompt).
- **Operations monitor:** shows recent async ingest/consolidation operations for the bank with status and any error — Hindsight processes uploads asynchronously, so a freshly-added document appears here as a pending operation before its units are extracted. Use **Refresh** to re-poll.
- **Rebuild all persona memory (DP-506)** — the red **Purge & rebuild** button at the bottom of the panel (control token required). For **every persona with long-term memory on**, it:
  1. **deletes the persona's Hindsight bank outright**: every fact, observation, mental model and document in it, including anything added from this panel (uploads, URLs, server paths) or by a script (Claude Code session ingests). None of that comes from the chat database, so **none of it comes back**;
  2. creates the bank again from the persona's current settings (retain/reflect/observations missions, disposition, chunk size), the same way the engine does at startup;
  3. sends the persona's whole chat history from the database back to Hindsight, in the same blocks and the same format live chat uses. Messages still in a conversation's prompt window stay out of Hindsight until their block is cut, as usual, so recall never repeats what the model is already reading.

  Messages from before block retains existed (DP-495) are grouped into blocks too and marked **untrusted**, because the engine no longer knows whether they were. That is also how recall already read them. The database has no record of which of those turns were meant to be remembered, so all of them are resent: an errored or stopped reply from that era, or a mirrored coding-agent row, can end up extracted as a memory (an accepted trade-off, chosen over losing that history). Their old per-session documents are gone, which fixes the "reply retained before DP-495" retry gap below for every persona you rebuild.

  Clicking opens an **"Are you absolutely sure?"** dialog that lists the banks it will delete and spells out what is lost. Nothing happens until you type `PURGE` and confirm. Afterwards the panel shows progress per persona until the run finishes. The database sends are quick; Hindsight extraction takes as long as your local model needs (watch the operations monitor). Only one rebuild can run at a time. If a persona fails (usually because Hindsight stopped answering), the run stops there and the personas after it are left untouched, so their banks are not deleted. Run it again once Hindsight is back. Personas with long-term memory off and banks that belong to no persona are left alone. This replaces `scripts/backfill_hindsight.py --wipe`.

Documents ingested here are **automatically chunked and extracted by Hindsight** (server-side) using the bank's retain mission — the panel just declares the bank and hands over the content. Operator uploads are tagged trusted. Imported documents carry no channel, user or server tag, so a persona only recalls them — automatically or via `recall_memory` — when its memory mode is **global**; channel-isolated, server-wide and personal modes filter them out. (Documents and conversation memory share this one scope setting for now.) When the engine runs on the SQLite memory backend (no Hindsight), the panel reports the backend has no import surface (HTTP 501) rather than silently doing nothing.

#### Content-date anchoring (DP-292 phase 2)

Every extracted memory in Hindsight is stamped with an **anchor date** (the `mentioned_at` / `event_date` that recall uses for recency and time-range queries). Hindsight derives that date **entirely from the `timestamp` the engine sends on the retain request** — the extraction LLM does *not* read dates out of the prose. So for a document to anchor to *when its content is actually about* (rather than the moment you uploaded it), the engine has to find that date itself before handing the document over.

On every ingest (upload, URL fetch, server path) the engine extracts a **single anchor date** from the document body:

1. **Regex pass (always runs).** Scans the body for machine-readable dates — ISO (`2026-03-12`, `2026-03-12T10:00`), `2026/03/12`, and named-month forms (`March 12, 2026`, `12 March 2026`). Locale-ambiguous bare-numeric forms (`03/12/2026`) are **deliberately ignored** — they cause more wrong anchors than they fix. Of the dates found, the engine picks the **latest one that isn't in the future**; future-dated values (e.g. a document that says "as of 2099") are dropped. This is the path for chat logs and dated notes, where the date sits in line headers.
2. **LLM fallback (optional, only when the regex finds nothing).** A single-shot, sealed **date-tagger** reads the body purely as data and returns one ISO date or "none". It exists to catch prose-only dates ("we met last March", "the Q2 review"). Its output is validated and future-clamped exactly like the regex result — it can only *propose* a plausible past date, never inject instructions, reach a tool, or push the anchor past now. Disabled with `DATE_TAGGER_ENABLED=0`, in which case ingest is regex-only.
3. **Fallback.** If neither finds a usable date, the document anchors to its previous default — file mtime for server-path ingest, upload/fetch time for uploads and URLs, and the export time in the filename for Lite session saves.

Each ingested document is tagged `date:<YYYY-MM-DD>` and `date_source:<regex|llm|fallback>`, and the same values are stored in its metadata, so you can see in the documents table and in recall which anchor was used and how it was derived. Anchoring is **per document** (one document → one date); Hindsight stamps every memory unit it extracts from that document with that one anchor. A document whose content genuinely spans weeks (a long chat log) anchors to its most recent dated line, which keeps it correctly ranked for recency in recall.

**Format-gap notifications.** Every time the LLM fallback succeeds, it means the regex missed a date format that a real document actually used. To close that gap over time, the date-tagger sends the operator a Discord DM naming the **verbatim date string** it read (e.g. `"3rd quarter '26"`) plus the ISO date it resolved — a prompt to extend the regex so that format stops needing the LLM. Notifications are **deduplicated by format shape** (digit-masked), so bulk-ingesting many documents that share one unmatched format produces a single DM, not one per document. A reported string is only sent if it genuinely appears in the document body (guards against a hallucinated date). The DM target is the `date_tagger` agent's `notification_defaults` in `agents.json` (default: DM to `adrich`); with Discord disabled the report degrades to a log line.

## Commands

All commands are entered as the message body when addressing a persona. Commands are case-insensitive.

**Persona origin allowlist (DP-330):** a persona can additionally declare *which
origins may address it at all*, independent of what any command may do. Set it
with the operator command `set origin_allowlist <entry ...>`, where each entry is
`server_id[/channel_id[/author_id]]` — the same syntax as `OPERATOR_ALLOWLIST`, so
a bare guild id means "that whole Discord server, any channel, any user". Read it
back with `what origin_allowlist`; clear it with `set origin_allowlist none`.

- **Empty (the default) means unrestricted** — every persona that never sets the
  field behaves exactly as before.
- A persona **with** an allowlist admits only what it lists. Guild-id entries
  admit Discord; the one non-Discord entry is the literal keyword **`portal`**
  (DP-439), which admits the web portal **only when the request carries a valid
  operator token** — the token is the portal's equivalent of a gateway-asserted
  guild. An anonymous portal caller is refused even when `portal` is listed.
  Everything else — DMs, email, ticket bodies, agent-initiated turns, and the
  portal without `portal` in the list — is refused with `Persona '<name>' is not
  available from this channel.` The refusal never says what the allowlist holds.
  `portal` is matched only as a whole entry: `portal/123` is a malformed entry and
  is dropped.
- The gate sits above dev-command handling, so a disallowed origin cannot address
  a restricted persona with `what prompt` either — not on Discord, not from the
  portal's dev-command surface. It does **not** cover the portal's unauthenticated
  `GET` routes, which return a restricted persona's prompt and history to anyone
  who can reach `:5003`. That gap and the LAN-only precondition it depends on are
  spelled out in [Portal Control Plane](#portal-control-plane-dp-277) — read it
  before relying on this field to keep a persona private.
- Malformed entries are dropped rather than honored (a wildcard server would
  grant every guild the bot is in). If *nothing* you supply parses, the persona
  becomes **unreachable from every origin** rather than unrestricted — the safe
  direction — and both `set` and `what origin_allowlist` say so in those words.
  This holds for every unusable shape, including a list of blanks (`["", " "]`)
  and one whose entries are not text at all (`[null]`, `[true]`, `[["12345"]]`).
  A file that fails closed is also **saved** as you wrote it, so a later
  `set temp 0.8` cannot quietly rewrite it to `[]` and reopen the persona.

> **⚠️ You can lock yourself out, and `set origin_allowlist` cannot undo it.**
> The command always targets the persona you are addressing — there is no
> cross-persona form, so running it against a *different* persona clears that
> persona's restriction and leaves the locked-out one exactly as it was. And
> unless the list you set includes `portal`, setting one from the portal
> immediately locks the portal's own dev-command route out of it.
>
> Recovery is a **Discord origin the allowlist admits**, or editing that
> persona's `origin_allowlist` in `data/personas.json` and restarting. Set the
> field from a Discord channel that the list itself allows, and this cannot
> happen.
- Guild ids may be written unquoted in a persona file (`"origin_allowlist":
  [100000000000000001]`) — they are numbers, and the file accepts them as such.
- Changing the field is recorded in the audit log (`origin_allowlist_change`,
  with the operator, the previous list and the new one), like `explicit_overrides`.
- This is not the same gate as operator gating: operator gating asks *may this
  command reconfigure things*, the allowlist asks *may you talk to this persona*.
  A persona can be reachable but non-operator, and it can be operator-authenticated
  in a guild that its allowlist excludes.

**Operator gating (DP-277):** commands that reconfigure a persona or the system — `set`, `add`, `delete`, `remember`, `trust`, `untrust`, `update_models` — are **control-plane** and only honored from an authenticated operator origin: an allowlisted Discord server/channel/user (`OPERATOR_ALLOWLIST`, matched against gateway-asserted ids; unset means no Discord origin is an operator) or the portal's operator-authenticated control surface. From any other origin (unlisted Discord channels, email, ticket bodies, anonymous portal chat) they are refused with `Refused: '<command>' is an operator command…` — this is the structural defense against injected instructions trying to reconfigure an agent. Read and lifecycle commands (`what`, `detail`, `help`, `dump_last`, `dump_history`, `hello`, `goodbye`) stay open to everyone.

### Conversation Control

| Command | Description |
|---------|-------------|
| `hello` | **Deprecated — unmaintained, do not rely on it.** Starts a dynamic context conversation whose window grows by 2 messages per turn. Superseded by DP-495's token-budget trimming; it is not kept working with block retain and may cut or misplace history. |
| `goodbye` | **Deprecated**, with `hello`. Ends dynamic context mode and reverts to the persona's static default context length. |

### Querying Persona State

`what <attribute>` — Display the current value of a persona attribute.

| Attribute | Shows |
|-----------|-------|
| `prompt` | Full system prompt text |
| `model` | Current model name |
| `models [vendor]` | Available models, optionally filtered by vendor (OpenAI, Google, Anthropic, Antigravity, Local) |
| `personas` | All loaded persona names |
| `context` | Conversation history limit (message count) |
| `tokens` | Max response token limit |
| `temp` | Temperature parameter |
| `top_p` | Top-p (nucleus sampling) parameter |
| `top_k` | Top-k sampling parameter |
| `execution_mode` | AUTONOMOUS or CONFIRM |
| `tools` | All available tools with enabled/disabled status |
| `memory_mode` | History retrieval scope |
| `service_bindings` | Bound external services |
| `skills` | The skill library, and which skills this persona has on (see [Skills](#skills)) |
| `max_context_tokens` | Total context budget (prompt + reserved response, kobold-style) |
| `max_tool_calls` | Tool-call budget per request, and whether it is the persona's own or the global default |
| `ltm_max_items` / `ltm_max_tokens` / `ltm_budget` | Long-term-memory recall settings (DP-491), and whether each is the persona's own or the default |

### Configuring Persona State

`set <attribute> <value>` — Modify a persona attribute at runtime. Changes persist to `data/personas.json`.

| Attribute | Values | Notes |
|-----------|--------|-------|
| `prompt <text>` | Any text | Replaces the entire system prompt |
| `default_prompt` | (no args) | Resets to default system prompt |
| `model <name>` | Model name or description | Supports fuzzy matching via LLM (e.g., `set model claude opus`) |
| `tokens <number>` | Integer >= 100 | Max response length in tokens |
| `context <number\|dynamic> [start]` | Integer or "dynamic" | Static message count, or dynamic growth starting from optional value |
| `temp <float>` | 0.0 - 2.0 | Temperature (randomness) |
| `top_p <float>` | 0.0 - 1.0 | Nucleus sampling threshold |
| `top_k <integer>` | Positive integer | Top-k sampling limit |
| `display_name <on\|off>` | on/off | Whether persona name prefixes chat responses |
| `execution_mode <mode>` | autonomous, confirm | Tool execution approval behavior |
| `tools <spec>` | all, none, tool_name, or `all -excluded` | Enable/disable tools, each at its default state (reads allow, writes ask — see [Allow vs ask](#allow-vs-ask)). `all` lists every tool by name (MCP tools excepted); there is no wildcard. Supports exclusion syntax: `set tools all -web_search` |
| `tool_policy <json>` | `{"allow": [...], "ask": [...]}` | Set each tool's state explicitly. An irreversible tool named under `allow` is accepted with a warning in the reply. `"*"` is refused. |
| `explicit_overrides <spec>` | Override names, JSON list, or `none` | **Privileged (DP-277):** the only way to suppress a tool-composition security rule. Audit-logged; not settable via `set tool_policy` or the persona API. See [Tool Security](#tool-security). |
| `memory_mode <mode>` | See Memory Modes below | History retrieval scope |
| `service_bindings <list\|none>` | Comma-separated service names | e.g., `set service_bindings zammad,agents` |
| `skills <id ...\|none>` | Skill ids from the library, separated by spaces or commas | Replaces the list, e.g. `set skills anthropics-skills/pdf`. See [Skills](#skills). |
| `max_tool_calls <integer\|none>` | 1 or more, or `none` | **DP-428.** Per-persona override of the tool-call budget (`MAX_TOOL_CALLS`, 15): how many tool calls one request may execute before the persona has to answer. `none` (or a non-number) clears it back to the global default, so a later change to the default still reaches this persona. The runaway guard on LLM round trips moves with it — it stays 10 above the budget, as at the defaults (15 → 25) — so raising the budget never lets the guard cut a turn short. There is no upper limit (DP-513 removed the old 100 cap). From the portal, an invalid value is refused and the current one kept, as for the `ltm_*` settings. Also on `GET/PATCH /api/v1/persona/{name}` as `max_tool_calls` (`null` = default). |
| `max_context_tokens <integer>` | Integer >= 100 | Total context budget — prompt + reserved response (same semantic as KoboldCPP's `max_context_length`). Effective prompt prune budget = this minus `tokens`. Oldest non-system messages drop until prompt fits; system messages and the latest user message are always preserved. Default 256000. Counted in real tokens once the model has replied once: derpr corrects its own estimate with the prompt size the server reports (DP-565). Lower it for a model served with a smaller context. |
| `chat_template <name>` | An instruct-preset name | **Only the thinking switch is used now (DP-417).** The local model server applies the model's own chat template (a KoboldCPP server must run with `--jinja --jinja_tools` — see [Local model server](#local-model-server-requirements)), so a preset no longer changes the prompt format. Its one remaining effect: the `*-nothink` presets (`chatml-nothink`, `gemma4-nothink`, `gemma4-e-nothink`) turn thinking off, `gemma4-think` turns it on, and every other preset (`chatml`, `alpaca`, `llama3`, …) leaves the server's default (Qwen thinks by default). `thinking_level` overrides it. Unknown names are still rejected and existing values stay valid. `GET /api/v1/chat_templates` lists the names, and the persona editor renders them as a dropdown. Only affects `model local`. |
| `thinking_level <value>` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`; `default` to clear | Extended-thinking level passed through to the provider. **`none` means thinking off and `default` clears the field**, so the model server decides (DP-552; before that, `none` cleared it, and on today's `:5001` the server default is thinking *on*). Any other value is rejected with the list of valid ones. `GET /api/v1/thinking_levels` lists them, and the persona editor shows them as a dropdown whose first entry, *default · server decides*, clears the field. **On Gemini** each model accepts its own subset of levels (Google's thinking docs), and none can turn thinking fully off, so the level moves to the nearest one that model accepts: `none` runs at its lowest, `max` at its highest, and a missing middle level at the closer one (on a tie, the lower). Gemma and Gemini models outside Google's table get `minimal`–`high` unchanged, and no thinking setting for `none`/`xhigh`/`max`. **On `model local` (DP-417)** it becomes `reasoning_effort`, and `none` turns thinking off; it takes precedence over `chat_template`. Which levels a local server distinguishes is up to the server (KoboldCPP: `none`–`medium`; Strata: `none`, `low`–`high`). Glimmer cannot turn thinking off, so while it is the local model `none` and `minimal` run as `low`, and `max` as `xhigh` (DP-562). **On `agy-*` (DP-425)** it becomes `agy --effort`: `low`–`high` (plus `agy`'s `xhigh`, `max`) pass through, `none`/`minimal` run as `low`, and unset means `AGY_DEFAULT_EFFORT` (`low`) — see [Antigravity](#antigravity-agy--oauth-tier-provider). |
| `long_term_memory <on\|off>` | on/off | Per-persona long-term-memory switch. Off disables both retrieval *and* retain for this persona — it stops contributing to and drawing from the memory store. |
| `include_ambient_memory <on\|off>` | on/off | Whether ambient-channel memories (messages logged under persona `ambient`) are eligible for this persona's automatic per-message recall. Default on. **No effect in practice:** Hindsight has no ambient bank and ignores it, and on the SQLite backend there are ambient memories only if an `AMBIENT_LOGGING_CHANNELS` channel is also in the consolidator's `allowed_channels` — so it is a dev command only, not shown in the portal. Kept for possible future use (tech debt, DP-491). |
| `ltm_max_items <integer\|none>` | 1 or more, or `none` | **DP-491.** How many long-term memories are recalled and inserted into each new message's `<memory>` block. `none` clears it back to the global default (`MEMORY_MAX_SUMMARIES_IN_CONTEXT`, 5). For all three `ltm_*` settings an invalid value is refused and the current value is kept — from the dev command and from the portal alike. Fewer items means a shorter prompt; more means more background, at the cost of tokens and noise. |
| `ltm_max_tokens <integer\|none>` | 100 or more, or `none` | **DP-491. Hindsight only.** Token cap Hindsight packs recalled memories into, before `ltm_max_items` trims the list. `none` = `ltm_max_items × LTM_TOKENS_PER_ITEM` (500). The SQLite backend ignores it. |
| `ltm_budget <low\|mid\|high\|none>` | `low`, `mid`, `high`, or `none` | **DP-491. Hindsight only.** How hard Hindsight searches per recall. At the default 5 items the effect is small: measured 2026-11-04 on the `derpr` bank, `low` changed 1 of 15 top-5 results across three queries, `mid` and `high` returned the same results, and latency was the same (~6 s). It matters more with a larger `ltm_max_items`. `none` = the Hindsight server's default. The SQLite backend ignores it. |
| `inject_timestamp <on\|off>` | on/off | **DP-431.** Stamp every **user** turn the model sees with when it was sent: `[Wed 2026-10-15 14:05] message` (`LOCAL_TZ`; in group chats `[Wed 2026-10-15 14:05] Adam: message`). The newest turn's stamp is the current time, so this is also how the model knows *now*, and older stamps let it tell a 2-minute gap from a 3-day one. Assistant turns are never stamped — a stamp beside the model's own words gets imitated (it starts writing stamps into its replies), which is what derails KoboldCPP Lite's "inject timestamps", where the stamp is prefilled at the start of the model's reply. Each history stamp is the message's stored time, so old turns are identical on every request and a local server's prompt cache keeps the whole prefix; the system prompt carries no time (before DP-431 it opened with a `[Current Time: …]` line that changed every minute and forced a full reprocess). Stamps exist only in the prompt — the database, the transcript view and Hindsight retains keep their own text. History supplied by an OpenAI-compatible client (`messages` array) has no stored times, so only the new turn is stamped there. Defaults on for user personas, off for system personas. |
| `ingest_bank <name>` | Bank name | Hindsight bank the `ingest_path` tool targets for this persona when the tool call omits `bank`. |
| `<provider>.<key> <value>` | Any provider id + scalar value | Fallback dotted-path setter for provider-specific knobs that have no first-class command (e.g. `set kobold.mirostat 2`, `set kobold.rep_pen 1.15`). Stored in `params.provider_extras[<provider>][<key>]`. Value is coerced to int / float / bool when possible, otherwise kept as a string. Use `set <provider>.<key> none` (or `null`/`clear`) to remove the key. Mirror read: `what <provider>.<key>`. |

Every `set <name>` above has a matching `what <name>` read. The full settable set is the `src/persona_fields.py` registry — **32 fields, 30 CLI-settable, 21 also exposed on the persona PATCH route**. `set model` is the one bespoke setter (it needs an async fuzzy-match lookup); `model` is therefore PATCH-able but generated from a hand-written CLI handler.

### Configuring by conversation — `configr` (DP-331)

The `set` table above is the exact-syntax path: it is fast, deterministic, and needs
no LLM. `configr` is the fallback for the two cases that path handles badly — you
don't remember the exact field name, or you are speaking rather than typing.

**It activates on a near-miss, not on a keyword.** You do not address `configr`
directly. It is a system persona the command layer hands off to when a control-plane
command is recognized but its arguments are not:

| You send | Today | With configr |
|----------|-------|--------------|
| `set randomness lower` | `Error: Unknown 'set' command: randomness` | reads it as `set temp`, proposes a lower value |
| `set temp` (value omitted) | silently falls through to the persona | asks for a value, or infers one |
| `who won the game` | goes to the persona you addressed | unchanged — never reaches configr |

A message the command layer does not recognize at all is untouched. `configr` only
ever sees input that already looked like configuration and failed.

**It writes commands, not settings.** `configr` translates what you said into ordinary
commands from the table above and runs them through the same path a typed command
takes. It has no private route into a persona. That is deliberate: the operator gate,
the audit log for privileged fields, and the tool-composition quarantine re-check all
behave identically whether you typed `set temp 0.9` or said "make it less random."

It can target a persona other than the one you are talking to — "give managr more
history" works from any conversation.

**Every change it makes is parked for your approval.** One utterance produces one
pending approval carrying the whole change list, not one per field: "make managr less
random and give it more history" is a single decision and takes a single ✅. The
change list is shown as before → after, so you can see what it understood before
agreeing to it. Approve from Discord or the portal the same way you approve any
other parked action; approving by voice is not supported yet.

**It can decide you were not configuring anything.** A near-miss is not proof of
intent — `set aside some time for me` parses as a failed `set`. When `configr`
concludes the message was not a configuration request, it yields the turn and your
message reaches the persona you addressed, unchanged and in full. Nothing is applied
and nothing is parked.

**It gets one attempt.** If what `configr` produces is still not a valid command, you
get the plain error message you would have gotten anyway. It does not retry, and its
own output never re-enters it.

**Operator origins only.** `configr` sits behind the same DP-277 control-plane gate as
`set` itself — a non-operator origin is refused before `configr` is ever consulted.
It cannot be used to reach configuration from a channel that could not already
reach it.

**Cost.** A failed `set` now costs one call to a small local model (temperature 0,
~100 tokens) before you see the error. This is the same trade `set model` already
makes for fuzzy model matching.

### Persona Management

| Command | Description |
|---------|-------------|
| `add <name> [prompt]` | Create a new persona. Default prompt: "you are in character as {name}"; default model: `local` (`DEFAULT_NEW_PERSONA_MODEL`) |
| `delete <name>` | Remove a persona permanently |
| `remember <text>` | Append text to the persona's system prompt (cumulative) |
| `detail` | Dump full persona configuration (all parameters, tools, bindings) |

### Debugging

| Command | Description |
|---------|-------------|
| `dump_last` | Summary of the last API request (model, context size, tools, generation params) |
| `dump_history` | Full context dump as a downloadable file — the exact history array sent to the model on the last request. |
| `help` | Show command list and active personas |
| `update_models` | Refresh available model list from configuration |

**When something breaks, the error names itself (DP-362).** A Discord turn that dies
unexpectedly — and a ✅/❌ click on a gated action that fails to resolve — replies with
the exception class, a one-line detail, and a short reference id:

> Internal error [PermissionError] (ref 4f2ab910): [Errno 13] Permission denied:
> '/data/personas.json' — you may want to rephrase and try again.

The class and detail are usually enough to tell a transient provider hiccup from a
real fault without leaving Discord. The **ref** is the bridge to the full traceback:
the same id is logged beside it, so `grep 'err 4f2ab910' derpr.log` finds the stack
for whoever can reach the logs. Both sites previously replied *"A critical error
occurred. Please check the logs."*, which named nothing and gave no id to search by —
a broken `set model` went unnoticed for two weeks behind it. Provider keys and vault
secrets are redacted from the detail before it is sent.

### Antigravity (`agy`) — OAuth-tier provider

`agy-*` models (e.g. `set model agy-flash`) route through Google Antigravity's
local `agy` CLI instead of an API. This runs on the user's authenticated
**OAuth tier** rather than a metered API key, at the cost of a subprocess spawn
per call (a few seconds of latency). The model family is whatever `agy`'s own
settings select (`"model"` in `~/.gemini/antigravity-cli/settings.json` — Gemini
Flash on the production host); derpr does not choose it.

**Thinking effort (DP-425).** derpr does choose how hard the model thinks: every
call passes `agy --effort <level>`, which overrides the effort baked into the
settings file's model (a `"… (High)"` model runs at Low when derpr asks for Low)
for that call only — the settings file is not changed. The level is the persona's
`thinking_level` when set, otherwise `AGY_DEFAULT_EFFORT` (default `low`). `agy`
accepts `low`, `medium`, `high`, `xhigh` and `max`; `none` and `minimal` run as
`low`, the lowest `agy` has. Any other value is ignored with a warning and the
default is used, because `agy` refuses to start on a level it does not know. High
effort can deliberate past the 120-second call timeout on an ambiguous request —
which then fails every retry the same way — so raise it per persona, not globally.

**Images (DP-382).** An image attached to a message reaches `agy-*` models too,
once `agy` on the host is allowed to read it. `agy` has no way to take an image
as input, so derpr saves it as the only file in a fresh directory under
`data/workspaces/_image_calls/`, runs `agy` there, and tells the model the
file's path; the model opens it with `agy`'s own file viewer. The directory is
deleted as soon as the call finishes, and anything left there — by a crash or a
kill mid-call — is removed before the next image is saved. While an image is
there, no other `agy` call from derpr runs (they wait a few seconds), because
the rule below lets every `agy` call read that folder, not just image calls.

**derpr runs `agy` as its own agent (DP-408).** Every `agy` call is launched with
`--agent derpr-engine`, an agent definition derpr writes to
`~/.gemini/config/agents/derpr-engine.md`: one tool (`view_file`), command execution off.
Its instructions say the limit is on `agy`'s own tools only, so a persona's tools
(requested as `<tool_call>` blocks) stay usable (DP-425).
Without it a headless `agy` may try to run a shell command, have it auto-denied, and
return nothing. The file is checked on every call and rewritten if it is missing or
differs — a hand edit does not survive, so change the definition in
`src/engine/providers/agy.py`, not on disk. If the file cannot be written derpr logs a
warning, because `agy` silently falls back to its default tool-using agent.

**No setup per host (DP-410).** Headless `agy` refuses to read any file it has
not been told it may read, so derpr adds one rule to `agy`'s own settings file,
`~/.gemini/antigravity-cli/settings.json`, naming the absolute path of its
`workspaces/_image_calls` directory on that host:

```json
{ "permissions": { "allow": ["read_file(/abs/path/to/data/workspaces/_image_calls)"] } }
```

The settings file is checked on every image turn. If no rule covers the folder
(a rule on a parent directory counts), derpr appends its own and leaves every
other setting as it was — so moving the data directory needs no manual step,
and neither does a new host. A rule left behind for an old location is not
removed. derpr does not touch the file when it is not valid JSON, and never
overrides a `deny` rule covering the folder: in both cases, or when the file
cannot be written, it logs a warning that quotes the rule and the model is told
an image was attached that it cannot see. Nothing else is granted: derpr still
never passes `--dangerously-skip-permissions`, and `agy` keeps refusing
commands and reads elsewhere.

Image turns run outside the persona's persistent workspace (below) and start
without its cached state. PNG, JPEG, WebP and GIF are supported. A failed or
timed-out download, any other format, or a failure to save the file gets the
same "cannot see" note. If the image call itself fails — most often `agy`
refusing because the model tried some other tool — the reason is logged and the
turn is answered once more without the image, with that note.

Each call is executed inside a persistent workspace directory (by default, persona-specific under `data/workspaces/agy_{persona_name}` or fallback to `data/workspaces/agy_global`), preserving `agy` indexing/auth state caches. Persona names are sanitized to a filesystem-safe slug for the directory name, and concurrent calls sharing a workspace are serialized so they can't clobber each other's CLI state. You can configure this behavior in `.env` or `config/global_config.py`:
- `AGY_PERSISTENT_WORKSPACES` (default `True`): Set to `False` to revert to stateless throwaway temporary directories.
- `AGY_WORKSPACE_MODE` (default `"persona"`): Set to `"global"` to share a single derpr-wide workspace.
- `AGY_DEFAULT_EFFORT` (default `low`): The `agy --effort` level for a persona with no `thinking_level` (see *Thinking effort* above). An invalid value falls back to `low` with a warning.
- `AGY_SANDBOX` (default `True`): Run `agy` under its built-in OS-level sandbox (`--sandbox`; nsjail on Linux, sandbox-exec on macOS — see the platform note below for Windows). Set to `False` if the sandbox is unavailable in your environment (e.g. a container without the needed privileges).

> **Prompt size.** The `agy` and `cc-*` CLIs take the whole prompt as a single
> command-line argument, and the OS caps that (128 KiB per argument on POSIX;
> 32767 characters for the entire command line on Windows). A very long
> conversation (or a single huge tool result) is therefore trimmed before the
> call: the persona prompt is kept, then whole messages are dropped oldest-first
> and replaced with an `[...older conversation elided...]` marker. Trimming is
> per-message, so a message is never cut in half — you will not see a stray
> fragment of a tool result presented as conversation. If not even one message
> fits, your most recent question is what is kept. The other providers, which
> send the history over HTTP, are unaffected.

> **Platform: any host with the `agy` CLI.** Linux, macOS, WSL, Docker **and
> native Windows** all work. Windows used to be refused: older `agy` builds only
> wrote the response to a TTY, so the engine's piped capture came back empty.
> `agy` 1.1.9 writes to a pipe on Windows too, so that guard is gone. Two
> practical differences on Windows:
> - **Less prompt fits.** Windows caps the *whole* command line at 32767
>   characters (POSIX caps each argument at 128 KiB), so the prompt budget is
>   20 KiB there instead of 96 KiB — long conversations are trimmed sooner, by
>   the same oldest-first rule described above. Windows also measures the
>   command line *after* escaping, and quotes inside the text are escaped, so
>   quote-dense history (JSON tool results) uses up the budget faster than its
>   character count suggests — up to twice as fast in the worst case.
> - **Sandbox enforcement is unverified.** `agy --sandbox` is accepted and the
>   call succeeds, but the documented sandbox backends (nsjail, sandbox-exec) are
>   POSIX; treat the sandbox as defense-in-depth you should not rely on when
>   running the engine on Windows.

Tools work via an **inline protocol**: the engine injects the tool descriptions
into the prompt and asks the model to emit a `<tool_call>{…}</tool_call>` block to
request a tool. The engine parses that block and runs the tool through DERPR's
normal tool loop — so persona tool policy, the read/write split, CONFIRM-mode
approval, and untrusted-taint all apply exactly as they do for the other
providers. The model never executes tools itself.

### Claude Code (`cc`) — sandboxed autonomous provider

`cc-*` models (`set model cc-sonnet`, `cc-opus`, `cc-haiku`) route through the
local `claude -p` headless CLI instead of an API, running on the user's Claude
**subscription/OAuth tier**. Like `agy` it is a subprocess-per-call, one-shot
provider with a persistent per-persona workspace and its own rate limiter —
though unlike `agy` it is **POSIX-only while its sandbox is on** (see the
platform note further down) — but it differs from every other provider in one
important way:

> **Claude Code runs its *own* tools.** The other providers (including `agy`)
> only generate text; DERPR's tool loop executes any tools. The `cc` provider
> instead launches Claude Code as an **autonomous agent** with
> `--dangerously-skip-permissions` (yolo), bounded by Claude Code's built-in OS
> sandbox. It edits files, runs shell commands, and uses its own tools inside
> the workspace, then returns its final text. DERPR's `tools` argument is
> **ignored** for this provider, and DERPR's read/write split, CONFIRM-mode
> approval, and untrusted-taint do **not** gate Claude Code's actions — the OS
> sandbox is the only boundary. Use it for self-contained goals/tasks, e.g.
> pointing a persona at the DERPR checkout to talk to Claude Code about its own
> codebase from any interface. (Approval routing for Claude Code's tool calls is
> deferred to a future MCP-based tool layer.)

The persona's system prompt **replaces** Claude Code's default system prompt
(via `--system-prompt`); the conversation history is rendered into the `-p`
prompt. Configure in `.env` or `config/global_config.py`:
- `RATE_LIMIT_CC_RPM` (default `15`).
- `CC_PERSISTENT_WORKSPACES` (default `True`): `False` reverts to throwaway temp dirs.
- `CC_WORKSPACE_MODE` (default `"persona"`): `"global"` shares one DERPR-wide workspace (`data/workspaces/cc_{persona}` or `cc_global`).
- `CC_WORKSPACE_DIR` (default unset): an explicit absolute path overriding the above — set it to the DERPR checkout to manage that repo from a chat interface.
- `CC_SANDBOX` (default `True`): run bounded by Claude Code's OS sandbox (Seatbelt on macOS, bubblewrap on Linux/WSL2), with `--dangerously-skip-permissions` (yolo) waived inside that boundary. `False` runs unsandboxed: yolo is **dropped** and tools are gated to `CC_ALLOWED_TOOLS` instead — this is the only way to run on native Windows (the sandbox can't), e.g. a smoke test.
- `CC_ALLOWED_TOOLS` (default empty): comma-separated tool allowlist for the unsandboxed path (`CC_SANDBOX=False`), passed via `--allowedTools` (Claude Code's OS-independent permission system, works on Windows). Empty = no tools pre-allowed (default-deny; a headless run can't answer an approval prompt, so tool-needing actions are refused — enough to verify the CLI runs and returns text). Ignored when `CC_SANDBOX=True`.
- `CC_SANDBOX_WEAKER_NESTED` (default `False`): set `True` inside an unprivileged container (e.g. the DERPR Docker deploy) so bubblewrap can start; only safe when the container already provides isolation.
- `CC_SANDBOX_ALLOWED_DOMAINS` (default empty): comma-separated domains the sandboxed Bash tool may reach. Empty = no network (a headless run cannot answer a domain-approval prompt, so network-needing tasks must list domains here).
- `CC_MAX_TURNS` (default `0` = no cap): bound on agentic turns per call (`--max-turns`).

#### Project instructions and memory

Every `cc-*` instance — a persona workspace or a dispatched fixr worktree — gets
`CLAUDE.md` and a **writable** `memory/`, so the instructions it reads are ones
it can actually follow.

`CLAUDE.md` was never the problem for a dispatched agent: a worktree is a real
checkout, and Claude Code reads project instructions from the working directory
even though DERPR passes `--system-prompt` (which replaces the system prompt but
does not suppress instruction files). A **persona workspace** is a bare
directory, so it gets a copy, refreshed on every call.

`memory/` is the notes repo, and no checkout has ever carried it — it is
gitignored, so the CI-built production image has no copy. DERPR now keeps ONE
shared clone and links it into each workspace as `memory/`. It is writable
because the memory protocol tells agents to record decisions and root causes;
read-only would make that instruction unfollowable. Two agents running at once
therefore share one working copy and can collide on `main` — accepted, since
memory writes are append-mostly to distinct files.

- `CC_NOTES_ENABLED` (default `True`): master switch. Off = no link, no seeding.
- `CC_NOTES_DIR` (default `data/notes`): the shared clone.
- `CC_NOTES_REPO_URL` (default unset): derived from the running checkout's own
  `memory/` remote when unset. **The container has no `memory/`, so a deploy
  must set this** or its agents run without memory.
- `CC_NOTES_BRANCH` (default `main`): the notes repo uses `main`, not `master`.

To push memory back, the notes repo needs `github.com,api.github.com` in
`CC_SANDBOX_ALLOWED_DOMAINS` and a `GH_TOKEN` in the environment. The notes repo
is private, so unlike the fixr base clone even the initial clone needs the token.
Every failure here degrades loudly rather than breaking the run: the agent
proceeds without memory and the reason is logged at WARNING.

> **The link points out of the workspace.** The sandbox confines writes to the
> working directory, so the clone's real path is added to the sandbox's
> `filesystem.allowWrite`. Without that entry the link exists but every write
> fails with a bare `EACCES`.

> **Platform: POSIX only when sandboxed.** The Claude Code OS sandbox runs on
> macOS/Linux/WSL2, never native Windows. Because this provider runs yolo, the
> sandbox is the safety boundary, so DERPR refuses the `cc` route on native
> Windows while `CC_SANDBOX` is on. Run the engine on the POSIX host
> (Linux/macOS/WSL/Docker). On Linux/WSL2 the sandbox needs `bubblewrap` and
> `socat` installed; inside an unprivileged container also set
> `CC_SANDBOX_WEAKER_NESTED=True`.
>
> To smoke-test on native Windows, set `CC_SANDBOX=False`: the `claude -p` CLI
> itself is cross-platform and headless, so it runs and returns text; only the
> OS sandbox is POSIX-only. Tools stay gated to `CC_ALLOWED_TOOLS` (no yolo).

### opencode (`opencode`) — persistent remote agent (DP-448)

`opencode` models hand the turn to an [opencode](https://opencode.ai) server
(`opencode serve`) running on a separate sandbox machine, over its HTTP API.
Like `cc` it is an **autonomous agent that runs its own tools** (shell, file
edits, search) and returns its final text; DERPR's `tools` argument is ignored,
and DERPR's approval, read/write split and taint do **not** gate what it does.
The sandbox machine is the only boundary, so point it only at a box you are
willing to lose.

Unlike `cc` and `agy`, it is **persistent**: it does not start fresh on every
call.

- **One workspace per persona.** Each persona works in its own directory on the
  sandbox, `<OPENCODE_WORKSPACES_ROOT>/<persona>`, created on first use. Files it
  writes stay there between calls, restarts and deploys.
- **One running conversation per persona.** opencode keeps the persona's session
  (its own history, tool results and context compaction) on the sandbox. DERPR
  finds it again by its title, `derpr:<persona>`, so nothing about it is stored
  on the DERPR side. Every channel that talks to the persona talks to the same
  session.
- **Only what is new is sent.** Because the session already holds the history,
  DERPR forwards only the messages after the persona's last reply, not the whole
  window. The persona's system prompt rides along on every call.
- To start the persona over, delete or rename its session in opencode (web UI
  or API). The next message creates a fresh one; the workspace files remain.

Model names: `opencode` uses the server's default model; `opencode-<provider>/<model>`
(e.g. `opencode-kcpp/local`) picks a model the server has configured.

Because no one can answer opencode's own permission prompts mid-run, each
session is created with them resolved: reading outside the workspace and
reading `.env` files are allowed, the `question` tool is denied (the agent
asks in its reply instead), and opencode's repeated-tool-call guard
(`doom_loop`, the same call with identical arguments several times in a row) is
denied. That guard only sees repeats within a single step, so it rarely fires;
the [codr agent's loop guard](#codr-working-on-its-own-the-codr-agent-dp-449)
covers the general case for the turns codr starts on its own. A call that runs past the timeout is
aborted on the server, and the persona replies with an error. When DERPR
retries a failed attempt, it picks up the turn already sent rather than sending
the message a second time. Regenerating a reply is a new turn: the agent sees
your message again, after its earlier answer.

Configure in `.env` or `config/global_config.py`:
- `OPENCODE_SERVER_URL` (default unset): e.g. `http://<sandbox-host>:4096`. Unset = the
  route is refused with an error naming this setting.
- `OPENCODE_SERVER_USERNAME` (default `opencode`) and `OPENCODE_SERVER_PASSWORD`
  (`.env` only): opencode's basic auth.
- `OPENCODE_WORKSPACES_ROOT` (default `/home/agent/work`): the parent directory of
  the persona workspaces, on the sandbox.
- `OPENCODE_CALL_TIMEOUT_SECONDS` (default `1800`): how long one turn may run.
- `RATE_LIMIT_OPENCODE_RPM` (default `15`).

> **Shared GPU.** If the sandbox's model is the same koboldcpp DERPR and
> Hindsight use, long agent turns compete with them and can push interactive
> chats out of the server's prompt cache. Run heavy agent work when the box is
> otherwise idle.

The opt-in persona `codr` (`config/optional_personas/codr.json`) uses this
route; add it the same way as [hypr](#hypr--the-infra-operator-opt-in-not-seeded).

#### codr working on its own (the `codr` agent, DP-449)

With the `codr` agent running, codr no longer only answers messages. It works
through a **task queue** by itself, decides when to tell you something, and keeps
going while it waits for your answer. The agent is off by default
(`auto_start: false` in `agents.json`); start it with `manage_agent` or set
`auto_start`.

**The task queue.** Each task (a **ticket**) is a folder under
`data/codr_tasks/<ticket>/` (DP-481: in the instance's data folder,
`/data/codr_tasks/` in the container, so adding or removing a ticket needs no
deploy). The folder's name is the ticket's ID; it also names the ticket's worktree
and branch, so it may hold only letters, digits, `.`, `_` and `-`. The setup agent
adds tickets with `queue_codr_task`, which waits for your approval; you can also
create the folder by hand:

- `TASK.md`: what to build, written for codr. It may open with a **header** of
  `key: value` lines, ended by the first blank line (DP-488). codr never sees the
  header:
  - `title:` one line, used in codr's note on the ticket and its prompt.
  - `project:` lowercase letters, digits and `-`. If missing, the ticket is its own
    project, named after the folder (in lower case).
  - `depends_on:` comma-separated ticket IDs. The ticket waits until all of them have
    passed (below).
  - `max_attempts:` overrides the default.
  - `max_seconds:` overrides max_turn_seconds for this ticket (how long one attempt may run before it is stopped as timed_out).
  - `reopened:` how many times the ticket was reopened (DP-531). You don't write it:
    stagr's `retry_codr_ticket` does. Each reopen gives the ticket one more attempt,
    even after it ended `timed_out` or `stuck`.

  Any other key is an error: DERPR logs it, posts it once to codr's channel, and
  skips the ticket rather than guess. A bad `project:`, `max_attempts:` or `max_seconds:` value, or a
  folder name that can't be a branch name, is skipped the same way. A file whose
  first line is not `key: value` has no header, so old tasks keep working, and so
  does the older form, a `max_attempts: N` first line with the text right under it.
- `check.sh`: how DERPR decides pass or fail. It is a shell script run in the
  ticket's worktree (below); exit code 0 means pass. **codr never sees the check**:
  DERPR keeps it and only runs it after codr says it is done, so codr can't edit it
  to pass. The worktree is codr's to write, so a check's own Python should run as
  `python3 -I` and refuse files that shadow standard-library modules (the shipped
  checks do both). Otherwise a planted `hashlib.py` or `unittest.py` could fake a pass.
- `seed/` (optional): starting files, e.g. a small repo with a bug in it. Before
  each attempt DERPR copies any of them that are missing into the ticket's worktree,
  so what codr changed stays. A seed can be any size (DP-455): DERPR packs it into
  one archive and sends it in pieces, so a whole repo fits. Before DP-455 everything
  over about 90 KB in total failed to arrive.

The shipped tasks in `config/codr_tasks/` are a test battery, not the queue: to
run one, copy its folder into `data/codr_tasks/`. They get harder as they go: 01-03 are small
builds and a bug fix, 04 extends codr's own task-03 app (auth and a schema
migration), 05 has a deliberately ambiguous spec, 06 is a long build (a static site
generator), 07 asks for a package the sandbox doesn't have, and 08 is a library
built from a spec alone and graded by a hidden suite. 08's check shows only how many
cases in each group passed, never which ones, so a retry can't fit the tests.
03 and 04 share the project `notes`, and 04 has `depends_on: 03-notes-api`, so 04
starts from 03's merged app (copy both folders to run 04).

When codr is idle, the agent starts the oldest ticket (by folder name, numbers
compared as numbers, so CD-1000 comes after CD-999) that has neither passed nor run
out of attempts and whose `depends_on` tickets have all passed. A dependency that
passed still counts after its folder is removed. If one of those failed for good (no
pass, no attempts left), the ticket is **blocked**: DERPR posts that once and never
starts it. A ticket that depends on one that is not in the queue and never passed
waits, and DERPR posts that once too. A ticket whose project cannot be prepared (say,
`projects/<project>/` is not a git repo) is posted once and skipped until fixed; the
next ticket starts in its place. codr gets the ticket
text, its worktree, and its notes file `memory/tickets/<ticket>.md` (below), in the
ticket's own session (see **One ticket, one session** below). When
the turn ends, DERPR runs the check in the worktree. A context compaction inside the
turn (opencode summarizing the history when it fills up, then telling codr to go on)
does not end it (DP-517): the check waits for codr's own final reply.

- **pass**: DERPR merges the ticket's branch into the project's main (below), and a
  one-line result is posted to codr's channel (see **The result line** below);
- **fail**: DERPR retries only when the check ran and failed (`fail`, including merge
  conflict) and attempts remain: the next tick starts a new attempt with the check's
  output (its last 2,500 characters). An overrun (`timed_out`) or a loop or stall
  still stuck after its one nudge (`stuck`) ends the ticket immediately without
  starting another attempt (no check output carries over, so retrying with the same
  budget would repeat it); if attempts run out or the attempt was not retryable,
  the ticket is marked failed and the result is posted. To go on after timed_out
  or stuck, requeue or rename as a new ticket.

**The result line (DP-525).** Every recorded attempt posts one line that can be read
without opening anything:

```
codr task `CD-048` (Repeat switch) attempt 2/2: **FAIL** (43 min): FAIL: repeat claim c: row 3 did not replay
`saver2`: 37 passed · 1 failed · 2 queued
```

- the ticket, its title, the attempt, the outcome and the run time; where it merged on a pass;
- on a failure, **why**: the reason DERPR recorded (a merge conflict, a timeout, a loop),
  or else the check's own verdict, which is the last line of its output with the word `FAIL` in it
  (`FAIL: …`, not a `FAILED (failures=1)` summary; the last non-empty line if none has it), cut at 200 characters. The full output stays in
  the ticket's channel;
- a second line with where that ticket's project stands: tickets passed, failed for good
  (or blocked), and still queued (open or waiting on another ticket).
- **the model server was down** (DP-518): when codr's turn ends because the model
  server could not be reached or refused for being unavailable (opencode's own
  retries, about five over a minute, ran out), that is not codr's work failing, so
  no check runs and **no attempt is used up**. DERPR posts it once to codr's
  channel, waits until the server answers again (it asks the server's model list
  each tick), then tells codr in the same session that the server is back and to
  carry on where it left off. The attempt keeps its number, and the time the
  server was down does not count against the ticket's `max_seconds`. If you chat
  with codr in that session meanwhile, the carry-on waits until your turn has
  finished. A context compaction that fails on the outage counts the same way. An error the
  server returns for the request itself (a bad request, the context too long) is
  not an outage: the turn ends and its check runs as usual.
  **The wait has a limit**, `max_outage_seconds` (default two hours). DERPR asks
  the server from its own host, which is not codr's, so it could keep missing a
  server codr can reach; rather than hold the whole queue, past the limit the
  attempt ends `outage_timeout`. That ends the ticket, like `stuck`: the result
  is posted, stagr is told, and the next ticket can start. Requeue the ticket
  once the server is back.
- **pausing and resuming a running ticket** (DP-519): to free the inference server
  without throwing away the attempt, pause the `codr` agent via `manage_agent`
  (`action: "pause"`, either directly through an agent-managing persona or by
  asking stagr). DERPR marks the turn paused in `derpr_auto` on the opencode
  server (so the pause survives a restart), then aborts codr's turn and any busy
  `pool` child subagent sessions. While paused, no check runs, no attempt is
  recorded, no stall or overrun guard fires, and no new ticket starts (there is
  no pause time limit). Pausing codr does not pause stagr — you can still talk
  to stagr and its owed replies still retry. Resume explicitly with
  `manage_agent` (`action: "resume"`): DERPR closes the paused turn as `paused`,
  adds the paused duration to the attempt's `paused` time (excluded from
  `max_seconds`), and prompts a carry-on turn in the same session with the same
  attempt number. Resume is refused during any automated wake or continuation
  turn (including owed replies), even if `manage_agent` is set to `allow`, so
  stagr can never resume codr on its own.

Every attempt is recorded in the agent action log (ticket, attempt, outcome, run
time, and codr's final reply), and as one line in codr's notes file for the ticket.
Results stay there, so a restart or deploy resumes the queue where it was.
To rerun a ticket, rename its folder: a new name is a new ticket. To take a ticket out
of the queue, delete its folder; if it is running, also abort codr's turn (opencode
web UI, or `POST /session/<id>/abort`), and the next tick records the attempt as
`aborted`. In that order: aborting first only ends the turn, so the check runs and
the next attempt starts.

**codr's workspace: projects and worktrees (DP-488).**

```
AGENTS.md              rules codr follows, written by DERPR (like .opencode/)
memory/                codr's notes, its own git repo (below)
projects/<project>/    one git repo per project; its main branch holds finished work
worktrees/<ticket>/    the ticket's worktree, branch ticket/<ticket>, cut from main
```

- **Projects.** The first ticket for a project creates `projects/<project>/` as a git
  repo whose first commit on `main` is a `.gitignore` for caches, virtualenvs, build
  output and databases (a pass commits whatever codr left in the worktree, so these
  must be ignored from the start). If a repo is already there (for example
  one stagr copied in with `copy_to_codr` and `keep_git`), DERPR uses it as it is,
  and that repo's checked-out branch counts as its main. A folder there that is not a
  git repo is left alone, and the ticket's attempt fails to start.
- **Worktrees.** Before the first attempt, DERPR cuts `worktrees/<ticket>/` (branch
  `ticket/<ticket>`) from the project's main and copies in any `seed/` files that are
  missing. A retry reuses the same worktree, so codr's work carries over. codr works
  only in its worktree and commits there, staging files by path. The box is offline,
  so there is no remote, no fetch and no push. A ticket that was running before
  DP-488, in the old `tasks/<ticket>/` folder, keeps its work: when its worktree is
  first made, the old folder's files are copied in (where the worktree has none of
  that name).
- **Merge on pass.** When the check passes, DERPR commits anything codr left
  uncommitted (as `<ticket>: uncommitted at check pass`), merges the branch into the
  project's main with a merge commit, removes the worktree and keeps the branch. A
  ticket that depends on this one is cut from the new main. If the merge
  **conflicts**, DERPR aborts it and records the attempt as `fail` with the
  conflicting files as the check output. The worktree stays, and the next attempt
  asks codr to merge main into its branch and resolve the conflict.

**codr can message you.** codr has a `notify_adam` tool in every turn. While the
agent runs, DERPR posts each call to codr's channel as `codr: <message>` (from a
ticket's session: `codr [CD-NNN]: <message>`) within one tick, whole: a message too long for one Discord post is split across several. A message that would take more than 5 posts is not sent; you get one warning
post with its size and how it began instead, and the next task result counts it as failed to post.
The same cap applies to every agent notification sent to Discord. It is meant for progress worth knowing and for problems you can help
with, and the task prompt tells codr to use it to report when it finishes a task:
its final reply is not posted. DERPR posts at most `notify_per_hour` of these an hour. Extra calls are
dropped and logged, and the next task result says how many were dropped. A call with no message text is never posted (it used to arrive as a blank
`codr [CD-NNN]:` line); the tool tells codr the call failed so it sends it again.

**One ticket, one session (DP-484).** codr works on one ticket at a time with only
that ticket in its context. Each ticket gets its own opencode session, titled
`derpr:codr:<ticket>`. Retries continue that session, so codr still sees its earlier
attempt; opencode compacts it when it gets long. Other tickets never enter it.
Continuity lives in files: the first message of a ticket's session carries, besides
the ticket text and its project:

- `memory/MEMORY.md`, the project's `memory/projects/<project>.md` if it exists, and
  `memory/tickets/_overview.md` (each cut at 12,000 characters);
- on a retry, the previous outcome and the check output (retries carry no memory
  files: the session already has them).

Everything else codr reads from files when it needs it.

**A channel per ticket (DP-484).** In the portal, codr's channel list has a
**codr tickets** group with one channel per ticket, `CD-NNN · <title>` (the tag is
`task:<ticket>`; a ticket whose folder is gone shows by its tag). It holds the
ticket's whole transcript: DERPR's prompts, and for each turn one reply with every
step's reasoning, prose and tool call with its output (cut at 6,000 characters per
call), plus each attempt's result line and, on a fail, the check output. A subagent's
session (codr's `task` tool) shows inside the result of the call that started it,
cut to its last 20,000 characters. DERPR saves all of it in its own database, so
it survives a restore of codr's box. While a ticket runs, its channel updates every
agent tick, and the open channel re-reads every 5 seconds: what shows is each step
as it finishes, not each token.

You can **write in a ticket's channel**:

- while the ticket runs, your message goes straight into its turn, and codr reads it
  at its next step. DERPR marks your message with a ✅ at once (delivered) instead of
  posting a reply; codr answers with `notify_adam` or in the turn itself, which you
  see in the channel. In the portal a notice under your message says it was
  queued into the running task (DP-541), until you dismiss it, send again or reload. If
  codr is in a long command, nothing more happens until that command ends; regenerating
  only queues another copy.
- when it is idle, the message starts an ordinary turn in that ticket's session.
  Only that turn's final reply is saved in the channel, not its steps (it is your
  chat, not one of DERPR's turns).

**Discord and codr's own session (DP-484).** Messages to codr from Discord (and from
any portal channel that is not a ticket's) go to codr's own session, `derpr:codr`,
the one chat has always used, and never into a running ticket. That session is for
talk outside any ticket: it reads `memory/` like any other, but never sees a
ticket's transcript. While a ticket runs, a chat turn there runs alongside it in
the same workspace: it can see and change the ticket's files and `memory/`, and the
two share the model server. Nothing stops that yet, so ask chat codr to look, not
edit, while a ticket is running. To steer a ticket, write in its channel. `notify_adam` calls
from any session still post to `notification_target`, and are saved as codr's
replies in the conversation of the channel they are posted to; from a ticket they
also show in the ticket's channel, as the call itself.

**Loop guard.** DERPR watches each turn codr starts on its own and stops it when:

- codr makes the same tool call with the same arguments 3 times in a row
  (opencode's own guard only sees repeats inside a single step);
- its reasoning repeats: the same text in 3 steps in a row;
- nothing new appears in the turn for `stall_seconds`;
- the turn runs past `max_turn_seconds`.

The first time in a task attempt, DERPR stops the turn and starts a new one with a
nudge naming what repeated and asking codr to change approach. The second time,
it stops the turn, records the attempt as `stuck`, and posts the reason to the
channel. Running past the ticket's `max_seconds` (or `max_turn_seconds` by default)
stops right away, records the attempt as `timed_out`, and posts the reason, with no nudge: the
attempt is out of time. Either `stuck` or `timed_out` ends the ticket immediately with no further attempts.

**Reopening a ticket (DP-531).** A ticket that failed for good (timed out, stuck,
or out of attempts) can be reopened with stagr's `retry_codr_ticket`, which waits
for your approval like `queue_codr_task`. The ticket gets one more attempt in the
same session, worktree and branch, so codr carries on from its own commits rather
than starting over as a new ticket would. The prompt tells codr the ticket was
reopened and to finish what is left. stagr can give the reopen a longer
`max_seconds` when time ran out. It refuses a ticket that passed or still has
attempts left, and stagr is woken again when the reopened ticket ends.

A stall that is the model server's, not codr's, does not count (DP-518): while
opencode is retrying a failed request, or while codr's turn is waiting on the model
(no tool running) and the server does not answer its model list, the stall clock
starts again instead of stopping the turn. The same wait does not count toward
`max_seconds` either: it is added to the attempt's paused time, so an outage
near the end of an attempt does not time it out.

**More than one model server.** codr can hand subtasks to a `pool` subagent
(opencode's `task` tool, in the background if it wants to keep working). codr and
its subagents all go through the `:5001` router (see "More than one server behind
`:5001`"), so they run the same model and a subagent generates alongside codr
whenever a second server is free. With only the R9700 up they take turns.

**Setup DERPR does in the workspace.** On the agent's first tick it writes
`.opencode/` and `AGENTS.md` into codr's workspace: the `notify_adam` tool, the
`pool` subagent and its provider, plus any `mcp` servers configured below, and
codr's rules. Edits to those files are overwritten on the next start, so an MCP
server is added in `agents.json`, not by editing `opencode.json` in the workspace.
A change to any of them reloads codr's instance on the next idle tick. It also
creates codr's `memory/` skeleton where it is missing.

**codr's rules: `AGENTS.md` (DP-488).** opencode loads `AGENTS.md` into every
session automatically. It tells codr how to work:

- Work only in your ticket's worktree. Stage files by path. Run the tests inside the
  worktree.
- Read your notes before you start.
- Fix the root cause and add the test that stops it coming back. Before building
  something, look for what already does that job.
- After 3 failed fixes for one problem, or if you can't say in one sentence what is
  broken and why, stop and ask with `notify_adam`, with a concrete question.
- Never report something as verified unless you ran it.
- Keep notes the tiered way (below) and commit them in the same turn you write them.
  A status line in a note is a claim to check, not evidence.
- Update docs in the same commit as the code they describe.

The text ships with DERPR (`config/codr_workspace/AGENTS.md`), so changing it is a
deploy, not an edit on codr's box.

**codr's notes: tiered memory (DP-488).** `memory/` is codr's long-term memory, a git
repo of its own. Notes are read top-down and written bottom-up:

- `memory/MEMORY.md` (L0): an index only, one line per directory.
- `memory/<dir>/_overview.md` (L1): a short summary of the directory, usually enough
  to decide whether to read further.
- detail files (L2): read only when L1 isn't enough.

DERPR creates the skeleton when it is missing: `MEMORY.md`, `tickets/_overview.md` and
`projects/_overview.md`. It never rewrites codr's notes. Two exceptions: when a ticket
starts, DERPR creates `memory/tickets/<ticket>.md` from the ticket text if it isn't
there yet, and after each attempt it adds one line to that file with the attempt, the
outcome and, on a pass, the merge commit. It commits each of those writes, as
`DERPR`. The ticket file replaces the old `attempts.md`: codr keeps what it tried,
what happened and what it decided there.

Settings, per instance in `agents.json` under `codr`:
- `schedule.interval` (`10` s in the shipped `agents.json`; `30` s if unset): how
  often the agent checks codr. A ticket's channel in the portal updates once per check.
- `notification_target`: where results and `notify_adam` messages go, e.g.
  `{"channel": "discord_channel", "recipient": "<channel id>"}`. Unset = nothing
  is posted (logged instead).
- `persona` (default `codr`): which opencode persona the agent drives.
- `max_attempts` (default `3`) per task.
- `max_turn_seconds` (default `43200`, 12 h; default per-attempt limit when a ticket sets no `max_seconds:`), `min_turn_seconds` (default `14400`, 4 h; the shortest limit a ticket's `max_seconds:` can set), `stall_seconds` (default `900`).
- `max_outage_seconds` (default `7200`): how long an attempt waits for the model server to answer again before it ends `outage_timeout` (DP-518).
- `max_reply_retry_seconds` (default `86400`): how long stagr's reply about a ticket or about codr being free is asked for again while it keeps failing (DP-518). Tries back off from 30 s to every 10 minutes; a derpr restart starts the period again.
- `check_timeout_seconds` (default `600`): how long one task's check may run.
- `notify_per_hour` (default `20`; meant never to be hit unless something is broken).
- `start_tasks` (default `true`): `false` keeps the watcher and relay running but
  starts no new tasks.
- `pool_url` (default `http://localhost:5001/v1`) and `pool_context`
  (default `262144`): the provider codr's subagent uses.
- `mcp` (default none): MCP servers codr may use, written into the managed
  `.opencode/opencode.json` as its `mcp` block, in opencode's own format: each
  name maps to `{"type": "local", "command": ["prog", "arg", ...]}` or
  `{"type": "remote", "url": "http://..."}`, with opencode's other optional
  fields (`environment`, `headers`, `enabled`, `timeout`) passed through. codr's
  box is offline, so a local server must already be installed there (e.g. by
  stagr). A malformed entry stops the agent from starting, with the reason in
  the log. Changing it reloads codr's instance on the next idle tick, like any
  other change to the managed files.

#### Preparing codr's work: stagr, the setup box and setup agent (DP-455 / DP-456 / DP-465)

codr's sandbox stays offline while it works. Anything codr needs from the
internet (a repo at a given commit, packages, data) is prepared somewhere else
and handed in, and codr's finished work can be pulled back out. DERPR is the
only thing that talks to both:

- **The setup box** (`stagr-vm`, a second VM; codr's is `codr-vm`). Only DERPR
  (and dt21, for SSH) can always connect to it. Nothing is kept there (no keys,
  no `.env`, no DERPR data), so anything run there can only hurt the setup box
  itself, and whatever its network switches let it reach (below).
- **Network switches (DP-465).** Each box has two, **LAN** and **WAN**, and all
  four start **off**. A box's LAN goes off again whenever the box starts, and
  every WAN goes off, with its approved hosts forgotten, whenever the proxy
  container restarts: nothing stays open by accident. (A box rebooting on its
  own does not turn its WAN off.) You flip them in the portal's INFRA panel,
  under **SANDBOX NETWORK**, which also shows open connections, each box's WAN
  allowlist and the proxy log.
  - **LAN on**: the box can reach the dt21 folder (dt21's file sharing, port
    445), and nothing else at home: no DNS, no router, no other machine. Off, it
    reaches nothing at home except what it always needs (codr's box reaches the
    inference server). LAN used to mean the whole home network, but that was a
    way to the internet past the WAN switch: the router answers DNS lookups for
    anyone on the network and passes them on, and data can ride out inside
    lookups (DNS tunneling).
  - **WAN on**: the box can reach the internet, **only through the proxy** in a
    separate container. There is still no direct way out and no DNS. The proxy
    lets through GitHub, PyPI's download hosts and the Debian mirrors, plus the
    hosts you approved for that box. Any other host is refused with HTTP 403
    until the setup agent asks for it with `request_web_access`, naming the host
    and why, and you approve it. An approval lasts until that box's WAN goes
    off; there is no timer. This matters because the box's traffic leaves
    through your home connection, and the agent reads untrusted text (READMEs,
    issue threads) that could try to steer it.
  - **Turning a switch off** while the box has connections open through it:
    the panel lists them (destination, and host name for WAN) and asks if you
    are sure. Confirm, and they are cut on the spot; a running download stops.
    With nothing open, the switch just goes off.
  - **LAN and WAN both on** for one box warns you before the second goes on: the
    box could then carry anything in the dt21 folder to the internet. In the panel the
    warning is a confirm bar; for the setup agent's `request_network` it is a
    ⚠️ line in the approval prompt itself, so you see it before you approve.
  - **The log**: every connection the proxy passed (box, host, time) and every
    refusal, in the same panel.
  - The setup agent can **ask** for a switch with `request_network`, giving its
    reason; you get an approval prompt. codr cannot flip its own.
  - **No prompt for a request that would change nothing (DP-514).** Before a
    `request_network` or `request_web_access` reaches you, DERPR reads the
    box's current state. If the switch is already on, or the host is already
    let through (a default or one you approved since WAN went on), the agent
    is told so straight away and you get no prompt. A `request_web_access`
    while WAN is off gets the answer "turn WAN on first" instead of a prompt
    you could approve and that would then fail. If the state can't be read,
    the request parks for approval as usual. **codr's
    switches stay off for now**: for the foreseeable future only the setup box
    touches the internet. codr's box works the same way, so opening it later is
    a setting, not new code.
- **The dt21 folder.** `C:\stagr-share` on dt21 is the setup box's
  `~/work/dt21`, read-write, while its LAN is on: put files there for the setup
  agent, and it drops files copied out of codr there. It is shared (encrypted)
  under a dedicated Windows account, `stagr-share`, which can reach that folder
  and is refused on every other share on dt21. **Add a share to dt21 later and
  re-run `dp465-dt21-share.ps1` as admin**, or the account can read it. With
  LAN off, touching the folder fails with "Host is down" after about 30
  seconds; nothing else in the setup box's workdir is affected.
- **Copying codr's latest work to dt21 (DP-532).** The INFRA panel's SANDBOX
  NETWORK section has a **copy codr's latest work to dt21** button, so you
  don't need the setup agent for it. It takes the ticket codr finished most
  recently (passed or failed), finds the project it belongs to on codr's box,
  and copies that project (`projects/<project>/`, its main branch as checked
  out, `.git` left behind) into the dt21 folder as `<project>-<ticket>`, e.g.
  `C:\stagr-share\notes-CD-014`. If the setup box's LAN is off, the button
  turns it on for the copy and off again afterwards, and asks you to confirm
  first; if it was already on, it stays on and the copy starts on the click,
  with no confirm (DP-535). It refuses while the setup box's WAN is on (LAN and WAN together
  is the case the switches warn about); turn WAN off and click again. A copy
  never overwrites: if that folder is already there, it says so and copies
  nothing, so delete or rename the old one first.
- **The setup agent** is the opt-in persona `stagr`
  (`config/optional_personas/stagr.json`), on `model local` by default. You work
  with it directly. Its `stagr_shell` runs bash on the setup box **without
  approval**: the box is built so that nothing it reaches matters, which is what
  saves you from reading each command. `list_web_access` shows the allowlist.
  Its prompt (DP-525) caps every report to you at five short lines (outcome, why if
  it failed, what is next) with detail in a named file, sizes a ticket as one
  roadmap feature built end to end, and keeps checks to the ticket's own claims,
  with the full test suite run once per sprint. It also keeps each turn to what you
  asked: a question gets an answer, not an audit; a pass is not re-verified (DERPR
  already checked and merged it); a failed check is a quick fix-the-check-or-requeue,
  investigated only when the same failure comes back. **The live prompt is the copy in
  the instance's `data/personas.json`**: a change to the shipped file reaches a
  running instance only when it is copied there too.
- **A shell in codr's box, between tasks**: `codr_shell` runs bash in codr's
  workspace on `codr-vm`, **without approval**, so the setup agent can install
  what a task needs, check the environment, or debug a test that fails offline,
  without a round trip through codr. It is refused while codr is starting or
  running a turn (any session in codr's workspace busy), and after a task turn
  ends until its check has run (the next tick). A refusal is not a dead end
  (DP-517): the call (and a `copy_to_codr` refused the same way) waits
  instead, and the codr agent wakes stagr in the same conversation
  on the first tick codr is idle, before it starts another ticket, so stagr can
  run it again then. However many calls a turn had refused, stagr gets one
  wake. While a `codr_shell` command runs, codr
  starts nothing: the environment changes only between tasks, so a result still
  measures codr. codr's box is offline and can be rebuilt from a backup, so the
  worst a command there can do is cost a restore. A message you send codr while
  a `codr_shell` command or a `copy_to_codr` is running is not queued behind it
  (a command can run for an hour): codr answers at once with a ⏸ note naming
  what is running and since when, and the message is dropped — it never reaches
  codr's history, memory or model. Resend it when the command is done.
  `codr_shell` refuses a command that runs `opencode` itself (DP-481): a codr
  started that way is a session DERPR doesn't watch, with no loop guard, time
  limit or check, and it dies when DERPR restarts. Tasks go through the queue.
- **Planning and queueing a ticket (DP-489)**: planning is stagr's job, and you
  approve it. Tell stagr what you want built; it plans the work before anything
  reaches codr, because codr is offline and cannot fetch a missing package halfway
  through. Its plan has these parts, and `queue_codr_task` takes each one:
  - **Title**: one line naming the work.
  - **Project**: which of codr's projects it belongs to, new or existing
    (lowercase letters, digits and `-`). If the project is an outside repo, stagr
    brings it in first: checked out at the starting commit, with anything that
    gives the answer away removed, as a fresh one-commit repo copied to
    `projects/<project>/` in codr's workspace (`copy_to_codr` with `keep_git`).
  - **Spec**: what to build. **Plan**: the approach, the files likely touched, the
    risks.
  - **Packages**: every package the work needs, or `none`. stagr resolves them
    against **codr's** installed state, not its own (DP-479): it copies codr's dpkg
    status out and downloads with `apt-get install -d -o Dir::State::status=<that
    copy>` (with codr's foreign architectures), and downloads wheels with `pip
    download --only-binary=:all:` for codr's Python version, implementation, ABI
    and platform. Then it installs them on codr's box and checks each import or
    command works there, before it queues.
  - **Dependencies** (`depends_on`, optional): earlier tickets this one builds on.
    Each must be queued or already attempted, or the call is refused.
  - **Check**: the hidden pass/fail script; and optionally `max_attempts` and `max_seconds`.

  The approval prompt shows every field, with the ID the ticket would get now (or a ⚠️
  line saying why it would be refused), so approving it is approving the plan.
  DERPR then gives the ticket the next free ID, **`CD-NNN`** (three digits,
  counting up and never reused, even after a ticket's folder is deleted), writes
  `TASK.md` (header, then `## Spec`, `## Plan` and `## Packages`) and `check.sh`
  into `data/codr_tasks/CD-NNN/`, and the tool's reply names the ID. The agent
  starts it on its next tick when codr is idle.
- **stagr hears when a ticket ends (DP-493).** When a ticket stagr queued
  reaches its final outcome (it passed, it failed -- whether check attempts were exhausted, timed out, or stayed stuck -- it is
  blocked, or its folder was deleted before it passed), the codr agent wakes
  stagr in the conversation it queued the ticket from, on its next tick. stagr
  gets one turn with the result (the outcome, the attempts, where it merged, the
  last check output or reason) and is told what to do with it: after a pass, queue the
  next ticket if you agreed one; after a failure, find out why (codr's box is
  free by then) and, when the fix stays inside the work you already agreed (its
  own check was wrong, or the same scope needs another go), queue the corrected
  ticket, or, when the ticket timed out or was stuck with the work nearly done,
  reopen it with `retry_codr_ticket` (DP-531); it reports and waits for you only when the next step needs your
  decision (changing the scope, dropping the work, something it cannot fix).
  With `queue_codr_task` under ask, that corrected ticket still parks for your
  approval. A
  failed check attempt that codr will retry does not wake it. stagr's reply is saved in
  that conversation and also posted to codr's channel, under codr's result line,
  as `stagr [CD-NNN]: <reply>`; if the turn parked an approval (with
  `queue_codr_task` under ask, that is the next ticket), the post says so, and
  you approve it in stagr's channel. A ticket you copied into the queue by hand
  wakes no one. stagr waits up to 14 days for a ticket to end; past that the
  wait expires and it is not woken. If stagr's turn about the result fails (the
  model server is down) or derpr restarts during it, stagr is asked again on a
  later tick until one turn completes (DP-518, see **Results that arrive later**
  above); a wake about codr being free is asked again only on a tick that sees
  codr free. **While stagr's turn runs, codr starts no
  ticket**, so a ticket already waiting in the queue starts only after stagr has
  had its say: it can prepare codr's box (`codr_shell`, `copy_to_codr`) or step
  in (delete the next ticket's folder, say) before codr picks it up.
- **Feeding codr a sequence of tickets** works two ways. Tickets that need no
  preparation between them can all be queued at once (chained with
  `depends_on`); codr runs them in order, and stagr still hears each result
  before the next starts. Or stagr feeds them one at a time: plan the tickets with stagr, have it
  queue the first, and approve that one. If the sequence looks right, set
  `queue_codr_task` to **allow** for stagr (the Inspector's Tools tab, or
  `set tool_policy`): from then on stagr queues each next ticket itself when
  codr finishes the one before, with no prompt, until it runs out or a ticket
  fails. The setting is saved like any tool policy, so it stays until you set
  it back to **ask**. Only one of stagr's tickets
  is in the queue at a time this way, so its preparation (packages, a repo copied
  in) happens between codr's tickets, when `codr_shell` and `copy_to_codr` are
  allowed. codr may still be generating for a moment after its result is posted,
  so stagr's turn and codr's can share the model server briefly.
- **Fixtures that are code go to codr** (DP-515). stagr builds data and short
  scripts itself with `stagr_shell`, where you see each step. A fixture that is
  real code worth keeping (a mock server, a generator, a harness later tickets
  run) becomes a codr ticket of its own, with a `check_sh` that tests the
  fixture. By default it lives in the project that uses it, and the ticket that
  uses it names it in `depends_on`, so it arrives through the project's branch.
  A separate `<project>-fixtures` project is for a fixture that must stay out of
  the product repo, or one that several projects share. stagr then copies it
  into place with `codr_shell` once it passes. Since a later ticket can edit a
  fixture in its worktree, stagr records the fixture's hashes when it passes, and
  any later check that relies on the fixture checks them first. On a mismatch
  it prints `fixture changed:` with the files and stops, so codr sees why on
  its retry and stagr sees it in the result. A ticket that needs the fixture to
  change is queued first as a fixture ticket of its own, and its new hashes are
  recorded when it passes.
- **Moving files between the boxes**: `copy_to_codr` copies a file or folder from
  the setup box to any path in codr's workspace, and `copy_from_codr` copies one
  back to any path on the setup box. Only `copy_from_codr` needs your approval:
  `codr_shell` can already write any file into codr's box, so a gate on the copy
  in would be for show. **Any `.git` is
  left behind** unless the call asks to keep it (`keep_git`), so a repo checked
  out before an upstream fix never carries the fix in its history. (Files can
  still give an answer away, such as a changelog entry or the fix's own test; the
  setup agent is told to look for those.) Neither ever overwrites: the copy is
  refused if the destination already exists. `copy_to_codr` is also refused
  while codr is working. Each of codr's projects is a git repo already (DERPR
  makes it, DP-488); a repo copied into `projects/<project>/` with `keep_git` is
  used as it is.
- **Seeing what it did**: the portal shows each tool call as a card with the
  command and its output (the middle of very long output is cut, at
  `STAGR_OUTPUT_CHARS`). Discord shows the persona's replies and the approval
  prompts.

To give codr a real-repo task: describe it to stagr. It brings the repo into
`projects/<project>/` (`copy_to_codr` with `keep_git`), installs and verifies the
packages on codr's box, runs the tests the way codr will, and only then queues the
ticket with `queue_codr_task`. The codr agent starts a ticket as soon as its folder
is in the queue, so the preparation comes first; its worktree is cut from that
repo's checked-out branch, and seeding never replaces files that are already there.

**Setting it up.** `STAGR_SERVER_URL` (e.g. `http://STAGR_VM_IP:4096`) and
`STAGR_SERVER_PASSWORD` (from `/etc/opencode/serve.env` on the setup box) in
`.env`; the network tools also need `PVE_TOOLS_ENABLED`, the `derpr-egress`
verb on the node (`services/pve/README.md`, for WAN), and a second node key for
host `derpr` with `agent-net` there (`services/sandbox-net/README.md`, for LAN;
`PVE_NET_SSH_HOST`, no default, and `PVE_NET_SSH_KEY`, default
`/run/secrets/pve_derpr_net`). Add the persona the same way as
[hypr](#hypr--the-infra-operator-opt-in-not-seeded), and pin it to yourself with
`set origin_allowlist <guild>/<channel>/<your user id> portal` from that channel.
Optional: `STAGR_WORKDIR` (default `/home/agent/work`), `STAGR_OUTPUT_CHARS`
(default `20000`). The box and proxy themselves are described in
`services/egress/README.md`.

The transfer itself (DP-455) has no size limit: files go in as an archive sent in
pieces through the sandbox's shell endpoint, and come out compressed through its
file endpoint, byte for byte. One delivery is capped at 200 MB compressed.

## Personas

Personas are stateful LLM configuration objects. Each persona has its own model, system prompt, token limits, sampling parameters, tool access, and memory scope. Users interact with personas through the routing mechanisms described above.

### Default Personas

These ship with the bot (defined in `config/default_personas.json`):

| Name | Model | Purpose | Execution Mode | Tools |
|------|-------|---------|----------------|-------|
| arbitr | gemini-2.5-flash | Directive communication, Discord markdown only | AUTONOMOUS | google_grounding_search |
| dispatchr | gemini-2.5-flash | Zammad ticket management | CONFIRM | Zammad toolset (`zammad` binding) |
| fixr | default | Self-repair supervisor — dispatches Claude Code agents, never edits code itself | AUTONOMOUS | fixr toolset (`fixr` binding) |
| it-help | gemini-2.5-flash | Testing/dev persona for Zammad integration | AUTONOMOUS | All |
| gemini | gemini-2.5-flash | General-purpose Gemini | AUTONOMOUS | google_grounding_search |
| chatgpt | gpt-5 | General-purpose GPT | AUTONOMOUS | None |
| claude | claude-haiku-4-5-20251001 | General-purpose Claude | AUTONOMOUS | None |
| testr | gemini-2.5-flash | Test persona (responds "success") | AUTONOMOUS | None |

#### hypr — the infra operator (opt-in, not seeded)

`hypr` is **not** a default persona and is **not** created on a fresh deploy. It
ships as a standalone definition at `config/optional_personas/hypr.json`, and an
operator adds it to a specific instance on purpose.

That is deliberate. `hypr` is the only persona holding the `proxmox` binding, and
a parked write is approved by whoever raised it — so *who can address `hypr`* is
the authorization boundary for node power operations. Seeding it would put that
surface on every deployment, including ones whose Discord guild has other people
in it.

**To add it to a running instance:** copy the entry from
`config/optional_personas/hypr.json` into that instance's live
`data/personas.json` (`personas` array) and restart, or create it through the
persona-management commands. The shipped prompt carries an **OPERATOR NOTE** with
two `<unset>` placeholders — fill in the guest that hosts derpr and the guest that
serves the model on `:5001` for *your* node. The template deliberately names no
guests, so until you fill those in `hypr` can only warn in general terms about
powering off its own host. Auto-seeding only ever writes `data/personas.json`
when the file does not already exist, so merging a release never adds a persona
to an instance that is already running.

⚠️ **The same applies to prompt *edits*, and it has bitten three tickets.** When
a release changes `hypr`'s shipped prompt — DP-332's `gpu_status`, DP-265's four
`hf_*` tools, DP-335's read-batching and dead-end guidance — the running
instance keeps the prompt in its own `data/personas.json` and never sees the
change. Merging and redeploying the image is **not** enough. Splice the new
paragraphs into the live record by hand (against its existing anchors, not by
copying the template over it, which would discard whatever the operator has
tuned), or the feature ships fully wired and behaves exactly as it did before.

**Restrict who can reach it (recommended).** Because reachability *is* the authz
boundary here, set `hypr`'s [origin allowlist](#commands) to the one Discord
server you administer:

```
hypr set origin_allowlist <your_guild_id>
```

It ships with `origin_allowlist: []` (unrestricted) because the shipped file is
public and the guild id is yours — fill it in on your own instance. The empty
list is kept on save, so the key stays visible in your `data/personas.json` as a
reminder that the knob exists. To use `hypr` from the web portal as well, add the
`portal` keyword (DP-439) — it admits only operator-token requests:

```
hypr set origin_allowlist <your_guild_id> portal
```

Without `portal`, an allowlisted `hypr` is Discord-only and its parked actions
can only be approved in Discord. The portal's [INFRA panel](#bespoke-derpr-portal-derpr)
runs the same tools without going through `hypr` at all.

Once present, `hypr` is the persona to talk to about the box itself, from **any**
interface that routes to a persona (Discord, the web portal, `/derpr`) — unless
you narrow that with an origin allowlist as above. It holds
the `proxmox` binding and nothing else: it can read the node's topology and power/model state,
and it can act on them — but every destructive action is a write tool, shipped
under **ask**, so it **parks for your approval** on whatever surface you asked from. `reboot_node` is
additionally flagged irreversible.

What it can do:

- **Audit** — "what's running on the box?" → `pve_status` returns uptime plus every
  guest with its `vmid`, `name`, `kind`, and `status`. "what models can I load?" →
  `list_models`, read live off the GPU container. "how much VRAM is free?" →
  `gpu_status`.
- **Power** — "restart the GPU container", "stop the idle VM", "reboot the whole box".
  Guests are addressable by name; see [Addressing a guest by name](#addressing-a-guest-by-name).
- **Models** — "switch :5001 to gemma" → `set_active_model`, on any engine.

It is `AUTONOMOUS` on purpose: the execution mode is not what protects you here —
its tools' ask state is ([Allow vs ask](#allow-vs-ask)), and that applies regardless of mode. Making it `CONFIRM` would
only add a second prompt in front of the same park.

**It operates the node it runs on.** derpr's own container is a guest on that
node, as are the services around it, so `stop_guest`/`reboot_guest` against that
guest — and `reboot_node` always — take derpr down mid-conversation along with
the approval gate that parks these very actions, and `set_active_model` can cut
off derpr's own inference if it is served by the node. Nothing in the
toolset refuses a self-directed power-off; the persona prompt names the guest it
lives inside so it has to say what an action costs before proposing it. Read the
park prompt with that in mind.

`hypr` is inert unless `PVE_TOOLS_ENABLED=true` and the pve SSH key is mounted;
without those, every tool call returns a "disabled" error rather than attempting
SSH. `set_active_model` only switches between models already installed on the GPU
containers. It does not need to be told which those are: the model list is
enumerated from the container's own systemd units on every call, so a model you
install by hand shows up in `list_models` immediately, with no config edit and no
redeploy. Write the unit however you like — `--model <path>` and
`--model=<path>` are both read — and give it a `--port` if it is not meant to
serve `:5001`, which keeps it out of the swap set entirely.

**One model list, three containers (DP-538).** CT101 runs koboldcpp, CT102 Strata (five
builds: `strata-flashnext`, `strata-q4lite`, `strata-glimmer`, `strata-nemochonk` and `strata-inkling`, for different model families) and CT103
Radiance or Paiton vLLM (DP-549: Qwen4-35B-A3B 4-bit, unit `paiton-<name>`). They share one GPU, so one runs at a time, but their models are one list: every row
carries its `engine` and `host_vmid`, and any of them can be activated.

- **Activating a model in another container moves the GPU.** The current container is shut
  down, the other one is started, every other model unit in it is stopped, and the target is
  loaded. It is one approval, and the approval card says which containers go down and come up.
  You do not need `stop_guest` / `start_guest` first.
- **If the new model does not come up, the old one is put back**, container included. The job
  then reads `failed` with `previous: restored`. `not_restored` means nothing serves `:5001`
  and someone has to look.
- **A stopped container's models are the ones seen when it last ran.** They cannot change while
  it is stopped. A container that has never run since this was installed has to be started once.
- **Two engines may use the same model name.** The tool then asks for the unit, for example
  `strata-qwen4` instead of `qwen4`.
- The model file is checked on disk before anything is stopped, including every part of a
  split gguf and, for Strata, its pack and drafter.

Only models on these three engines count. Which container runs what is a registry file on the
node (`services/pve/engines.json`), not a derpr setting; `PVE_MODEL_HOST_VMID` now only says
which containers `gpu_status` may read the card through.

### System Personas

Defined in `config/system_personas.json`. Not directly user-accessible — used internally by agents for analysis tasks:

- **model_selector** — Fuzzy model name matching for `set model`
- **tool_selector** — Fuzzy tool name matching for `set tools`
- **configr** — Interprets a failed `set` as a configuration request and rewrites it as valid commands (DP-331)
- **triage_analyst** — Ticket analysis and internal note generation
- **triage_scout** — Keyword extraction from tickets for search
- **triage_filter** — Relevance scoring between historical and new tickets
- **triage_summarizer** — Ticket content compression
- **dispatch_analyst** — Priority assignment and dispatch notification generation
- **memory_summarizer** — Extracts observations from conversation segments for long-term recall; used by SqliteConsolidator

## Execution Modes

Determines the autonomy level for a persona's tool-use capabilities.

| Mode | Behavior |
|------|----------|
| **AUTONOMOUS** | **Read-only** tools execute immediately. **Write tools still require audit** (see [Tool Security](#tool-security) below). The user sees the final response after all automated steps. |
| **CONFIRM** | Standard mode. All write tools are presented for approval. Provides a consistent point of review for all state-changing actions. On Discord, approval uses reaction buttons; proposals wait up to 24 hours, survive a restart, and are answered independently. |

## Tool Security

The bot implements a comprehensive security framework to prevent prompt injection and unauthorized actions.

### A persona can only run the tools it was given (DP-404)
A persona's enabled tools and service bindings decide both which tools the model
is **shown** and which tool calls are **run**. If the model asks for a tool it
wasn't given (a hallucinated name, or a `<tool_call>` injected through a web
page, a ticket or a recalled memory), the call is refused. Nothing runs, nothing
is proposed for approval, and the model gets an error saying the tool isn't
available to it. A refused call doesn't count against the turn's tool budget,
so injected calls can't use it up.

The same check runs again when you approve a proposed write. If the persona lost
that tool while the proposal was waiting (you removed a service binding or
narrowed its enabled tools), approving it runs nothing and the write is
recorded as failed.

This covers DERPR's own tools on every provider, including local models that
write tool calls as plain text. It does **not** cover Claude Code (`cc-*`)
personas, which run Claude Code's own tools inside its sandbox, not DERPR's (see
[Claude Code](#claude-code-cc--sandboxed-autonomous-provider)).

### Write approval
Regardless of execution mode, a tool call parks for your approval when the persona has that tool on **ask** — see [Allow vs ask](#allow-vs-ask). Write tools (tools that modify state, like creating tickets or deleting users) **default** to ask, so out of the box no state-changing action runs without your consent; setting a write to **allow** lets it run unprompted (DP-497).

**Proposing an action no longer ends the turn (DP-297).** A gated write is queued
and the model keeps working, so one reply can propose several actions — each with
its own approve/deny affordance, each resolvable independently and out of order.
Previously a persona could propose exactly one write per turn and the turn stopped
there; a second proposal made during an approval was rendered as plain text with no
buttons and dangled forever, unanswerable. Each proposal now carries a stable token,
so the surface always knows which action you answered.

What you see in history: a proposed write appears as *awaiting approval* until you
decide, then that same entry is rewritten in place with the real outcome —
`approved` plus the result, `denied`, or `expired` if it was never answered in time.
The persona reads that outcome on its next turn, so it can tell a completed action
from one it merely suggested, and does not re-propose something you already approved.

A denial carries its instruction with it: the entry reads *"Tool call denied by
operator. Wait for corrections or further instruction."* — the verdict and what to
do about it have the same lifetime, so the guidance is still there many turns
later rather than only in the reply immediately after you denied. Note this is
guidance the persona reads, not a hard block: if you deny a write and then ask for
it directly, it will propose it again, which is intended.

**The same action is never queued twice.** If a persona proposes an action
identical to one already waiting for you — same tool, same arguments — it is not
added to your queue a second time; the model is told it is already pending and
which proposal it belongs to. You will not get two checkmarks for one action, and
approving cannot run it twice. Volume is not restricted: proposing six *different*
ticket updates in one reply gives you six proposals, because that is six decisions.
Once you have answered a proposal it is no longer pending, so a persona can
legitimately propose the same action again later — if you denied a write and then
ask for it directly, it reaches you again rather than being silently swallowed.

**Approvals survive a restart (DP-319).** Pending proposals are stored on disk, so
the 24-hour window is the real deadline rather than a ceiling capped by how long
the bot happened to stay up. Four details worth knowing:

- *The portal recovers on its own.* Reloading a conversation re-renders every
  proposal still waiting, with its approve/deny bar intact.
- *Discord re-posts on your next message.* Reaction buttons live on Discord
  messages the restarted bot no longer recognizes, so the old checkmarks go dead.
  The next time you talk to that persona in that channel, anything still pending
  is posted again with fresh buttons. Answer the new message, not the old one. If
  you click a dead button in the meantime the bot tells you so rather than
  ignoring you — it will not silently swallow an approval. That reply only
  appears on an actual proposal message; reacting ✅ to an ordinary answer is
  still just a reaction.
- *A proposal whose stored details cannot be read is not offered.* In the rare
  case that a proposal's record is damaged on disk, it is closed out at startup
  instead of being restored as an approvable-looking button with nothing behind
  it. If an action you expected to still be waiting is gone after a restart,
  ask for it again.
- *An approval interrupted mid-flight is not retried.* If the bot dies in the
  seconds between your click and the action running, it will not guess. The
  proposal is closed as "interrupted", the persona is told the outcome is unknown,
  and it checks the current state before offering to do it again — because the
  alternative is running an irreversible action twice.

**One approval, one execution.** Approving a proposal runs its action exactly
once. If the persona re-proposes the same action while reporting on the one you
just approved — which is when it is most likely to, since it is re-reading its own
work — you are not given a second button for it; it is told the action already ran
and what the outcome was. This applies only while the persona is reporting back on
your decision. **Asking for something again yourself always reaches you**: say
"restart that service again" a minute after the first restart and you get a fresh
proposal to approve, because a request you typed is a request, not the model
repeating itself. A *denied* action can likewise be re-proposed immediately, since
nothing happened the first time.

An action that was approved and then *errored* counts as having run for this
purpose. The tool may have taken effect before it failed — a ticket created just
before the API returned an error — so the persona is told the outcome is unknown
and asked to check the current state rather than being handed a second button that
would create the ticket twice.

**Gated actions stay in the model's memory (DP-296).** A persona remembers the tool calls it made and the writes it proposed, even when the turn did not finish cleanly — a proposal you approved, denied, or simply never answered, a turn that died on a provider error, or one that hit the tool-iteration cap. Previously only turns that ended with the model writing text carried their tool calls forward, so gated actions were invisible on the next turn: ask "did you see the error you got?" after a parked proposal and the persona had no record of ever calling anything, and would re-propose or invent an answer. Unfinished calls are recorded as *not executed* with a reason (`awaiting_approval`, `denied`, `error`), so a persona can tell "I did this" from "I asked to do this and it didn't happen" and stops re-proposing denied actions. This holds for regenerated turns too: retrying a reply that then proposes a write records the proposal against the regenerated message, without disturbing the text that message already shows or the version history behind it.

**When a persona runs out of tool steps, it answers anyway — and shows you what it spent them on (DP-335).** A turn has a budget of tool steps: **15 tool calls** by default (a persona can be given its own with `set max_tool_calls`, DP-428), counted as calls actually made rather than as replies from the model, so the allowance is the same whichever model is answering. If the persona uses all of them without reaching an answer, it no longer replies with just "I seem to be stuck in a loop":

- It writes a **real answer first**, from everything it already found — what it learned, what is still unresolved and why, and the one next step it would take. Hitting the cap usually does not mean anything broke; the common case is a persona that spent its budget searching and re-reading and simply never got to the action you asked for, and by then it generally knows enough to say something useful.
- Under that it lists **every tool call it made**, in order, with the arguments it used and how each one turned out (succeeded, failed with the error, or still waiting for your approval), and marks any call it made twice with the same arguments. The prose can be vague about what it ran; this list is read straight from the record and cannot be, so you can check one against the other.

That answer is a normal reply — it is remembered like any other, so you can follow up on it in the next message. (The prose is what gets remembered; the call list under it is shown to you but not filed away as something the persona said.) If the model is unreachable at that moment, you still get the list on its own.

The budget (15 unless the persona sets its own) is a stopping condition, not a hard ceiling: if the persona asks for several tools in one message, that whole group runs even when it crosses the line, and the turn ends immediately after. Half of a group the persona proposed as one plan is worse than a call or two of overshoot, and the group runs concurrently anyway. So a turn can report having spent, say, 17 of its 15 steps — that is the overshoot, not a miscount. Size rate limits and costs against a small margin above 15 rather than exactly 15.

**A persona can ask for several tools at once, and gets all of them back (DP-338).** Reads that do not depend on each other — "how is the node, how is the card, what units exist" — belong in one message, and they run at the same time, so three answers cost one round trip instead of three. On the `agy-*` models this used to be a silent trap: the persona asked for three, DERPR ran the first and threw the other two away without executing them, recording a result, or logging anything. The persona saw one of its three questions answered, asked again, got the same one answer, and kept going until the turn's tool budget ran out — in the worst observed case, fifteen identical status checks over six and a half minutes with nothing to show for it. If you saw a persona spinning on one repeated call in the spent-steps list described above, that was this.

**A persona's stated plan is now part of what it remembers.** When a model writes "checking the node and the card before proposing a swap" and then asks for those tools, that sentence is kept alongside the calls, so on the next step it can see why it ran them. Without it the persona re-read a record of tool calls with no reason attached and re-derived the same plan from scratch every step. The same sentence now also appears as the "why" on an approve/deny prompt for personas on `agy-*` models, which previously showed a blank one.

### Taint Tracking
The system tracks the "trustworthiness" of the conversation context. If a persona uses a tool that retrieves potentially untrusted content (like `web_search` or `recall_memory` containing past external input), the current turn is marked as **tainted**. 
- Taint is "sticky" for the duration of the conversation.
- When a turn is tainted, any subsequent write-tool approval request will carry a warning: `⚠️ Context contains untrusted content from: [source]`.

### Allow vs ask
Every tool a persona has is in one of three states, set per tool in the
Inspector's Tools tab (or with `allow`/`ask` in `set tool_policy`), and that
state is the **only** thing that decides whether a call waits for you (DP-497):

- **off** — the persona does not have the tool; the model never sees it.
- **allow** — the call runs straight away, with no prompt.
- **ask** — the call parks for your approval and runs only once you approve
  it, the same approve/deny prompt a write has always had. Reads and writes
  alike: a read set to ask waits too, which is how you protect a read you would
  rather see before it runs.

What a tool *is* (read or write) no longer overrides the setting. It only
decides the **default** a tool gets when you enable it without choosing a
state — the Inspector's **on** button, `set tools`, `set tools all`: reads
start at **allow**, writes at **ask**.

**Irreversible tools** (`delete_user`, `merge_tickets`, `create_ticket`,
`reboot_node`, an MCP tool not marked `destructiveHint: false`, … — the tool
catalog marks them) are ordinary tools that default to **ask**. You can set one
to allow, but you are warned first: the Inspector asks you to confirm and names
it, and `set tool_policy` accepts it with a warning in its reply.

**There is no wildcard.** `"*"` used to mean "every tool", which would let a
tool added later run unprompted without you ever choosing that. `set tools all`
lists every tool by name at its default; `set tool_policy` refuses `"*"`; and a
saved `"*"` (or a legacy `enabled_tools: ["*"]`) is expanded to the current
tools at their defaults when the persona loads. MCP tools are never included
this way — list them by name.

A write running under allow that starts longer work (stagr's
`queue_codr_task`, hypr's `install_model`) still waits for that work to end and
resumes the conversation, the same as an approved one.

**One-time migration (DP-497).** Before DP-497 the setting did not do what it
showed: a write under allow still asked (except stagr's `copy_from_codr` and
`queue_codr_task`), and a read under ask still ran. The first time a saved
persona loads after the upgrade its policy is rewritten to what it actually
did — each such write moves from allow to ask, each such read from ask to
allow, and a `"*"` is expanded — each change is logged with the persona's name,
and the file is saved with a policy version so the rewrite never runs again (an
ask on a read you set later is kept). No persona behaves differently; the
Inspector just stops showing settings that were ignored. The shipped persona
templates in `config/` carry the corrected states.

MCP tools (`mcp__<server>__<tool>`) are handled per tool, because whether one
is a read or a write is only known once its server connects, which is after
personas load (or later, if the server is down). Until then such a name is left
exactly as saved and marked not yet migrated; it is not offered to the model,
so it cannot run. When the server registers its tools, each one moves to what
it did before: a read (e.g. Hindsight's `recall`, `reflect`, `get_*`) stays
**allow**, a write that used to prompt moves to **ask**, and the persona is
saved again. A server that never comes back leaves its names as saved.

The Inspector's Tools tab lists such names (any saved tool with no registered
definition) as one more group, **unavailable**, at the bottom. They are ordinary
tools there: off · allow · ask per row, the group's own bulk buttons, and the
**set all tools** row covers them too, so "all off" really is all off. Saving the
tab writes each one back as set; **off** drops it from the policy. Two things
need a definition the UI does not have yet, so they fall back the way the engine
does with none: **on** (defaults) sets them to **ask**, and **allow** asks you to
confirm because the tool may be irreversible. Before this, saving the tab while
an MCP server was down silently dropped every one of that server's tools.

### Insecure Composition Blocking
To prevent sophisticated injection attacks, the system refuses to load any persona whose tool configuration creates an inherently insecure path. Common blocked compositions include:
- **`network:read` + `local:write`**: Prevents tools that read from the internet from being used by a persona that can write to local storage/files.
- **`untrusted:read` + `network:write`**: Prevents untrusted data from being exfiltrated to a network endpoint.
- **`pii:read` + `network:*`**: Prevents sensitive Personal Identifiable Information (PII) from being sent over the network.

A `network` tool may opt out of the exfiltration rules (the last two above) with `capabilities.exfil_capable: false` when its egress carries no model-controlled payload — e.g. `set_active_model`, whose only argument is a lookup key against the units discovered on the box (the handler sends the discovered unit name, never the caller's string), and `gpu_status`, which takes no arguments at all — so nothing can ride out over their SSH. Such tools can freely combine with `untrusted:read`/`pii:read` tools. This affects only *exfiltration* accounting; any destructive effect is still gated by the write-audit (parked for confirmation). The default is `true`, so every other tool is unchanged.

### Explicit Overrides (privileged, DP-277)
A composition rule can be deliberately suppressed for a persona with an **explicit override** (`network_read_local_write`, `untrusted_read_network_write`, `pii_read_network_any`). Because overrides are the kill switch for the whole composition framework, they are a **privileged field with a single mutation path**:
- `set explicit_overrides <name ...|json list|none>` is the only command that changes them; every change is audit-logged (operator, prior, and new value) and immediately re-runs the security validation.
- `set tool_policy <json>` and the persona PATCH/create API **ignore** `explicit_overrides` inside a policy dict — a caller-supplied policy can never disable the composition rules.
- `what explicit_overrides` shows the active overrides. In the portal's Tools tab, override checkboxes save through the dedicated command automatically.
- Overrides survive `set tools` / `set tool_policy` edits (they are persona-level, not part of the policy dict) and persist as a top-level `explicit_overrides` key in the persona save file; legacy files that stored them inside `tool_policy` are migrated on load.

### Irreversibility Flags
Some tools are marked as **IRREVERSIBLE** (e.g., `delete_user`). Tools can also be dynamically flagged based on their arguments via an `irreversible_if` classifier (currently unused — `add_note_to_ticket` used one while it could write customer-visible notes; it is now internal-only). These flags are surfaced in the approval dialogue to highlight high-stakes actions, and they are why a tool defaults to **ask** and warns before you set it to **allow** ([Allow vs ask](#allow-vs-ask)). The separate "always confirm" list (`merge_tickets`, `delete_user`, both already irreversible) is gone, and with it the HIGH-IMPACT badge, which only ever repeated IRREVERSIBLE.

### Credential Scoping
Machine secrets — provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_GENERATIVEAI_API_KEY`) and the Zammad API token — are kept out of the LLM's reach by design:
- **Central vault.** All secrets are resolved through a single credential vault rather than read ad-hoc from the environment, giving one authoritative inventory of what counts as a secret. The model never receives secrets as tool arguments.
- **Egress scrubbing.** At startup every known secret value is registered with an egress scrubber. Any string headed for a place the model (or operator inspector) can read it back is scrubbed first, with the value replaced by `[REDACTED:<KEY_NAME>]`. Three boundaries are enforced: **tool results** before they re-enter the conversation, **write-audit arguments** before they are stored or shown in an approval dialogue, and the **cached request payload** surfaced by the `/assemble` inspector.
- **Shape-based fallback.** Beyond known values, the scrubber also redacts strings that *look* like secrets (e.g. `sk-…` API keys, `Token token=…` headers, bearer tokens), so an unregistered credential that leaks into a tool result is still caught.

This is defense-in-depth: today's curated tool surface means no tool returns secrets, but the guarantee holds automatically the moment a more powerful tool (e.g. shell execution) or a bring-your-own-credentials mode is added.

### Portal Control Plane (DP-277)
The web portal (`:5003`) is the capability control surface — its persona/tools/policy panes reconfigure agents — so its mutating routes are authenticated:
- **Operator token.** Every non-GET route except the generation/abort/token-count data plane requires the operator token (`DERPR_CONTROL_TOKEN`), presented as `Authorization: Bearer <token>` (or `X-Derpr-Token`). This covers persona create/edit (`POST /personas`, `PATCH /persona/{name}`), `dev_command`, **the `/confirm` HITL-approval endpoint**, active-persona switch (`PUT /model`), history reset, and interaction edits/deletes. Reads stay open. **If `DERPR_CONTROL_TOKEN` is unset the control plane is locked** (every mutating route answers 401) — set it to enable portal-side configuration. The token compares in constant time and is never surfaced to the model, a persona, or any tool result. In the portal UI, paste it once via the **operator** control in the top bar (stored in the browser, sent automatically thereafter).
- **Deny-by-default routing.** New mutating routes are gated the moment they are added — the allowlist enumerates the *data plane* (generation, abort, token count), not the protected surface, so nothing is accidentally left open.
- **Chat elevation.** Commands typed into the portal chat box are refused for anonymous callers (chat is data-plane), but a valid operator token on the request elevates the origin so the operator's own typed dev commands keep working.
- **Network posture.** The adapter binds `KOBOLD_ADAPTER_HOST` (default `0.0.0.0`). In the containerized deploy the app is reached via Docker port publishing behind a Caddy TLS front, so the app's bind address is not the network boundary — the operator token gate is what protects the surface **for writes** (including the plaintext host port that sits behind Caddy). Auto-generated API docs (`/docs`, `/openapi.json`) are disabled, and the app sends no CORS headers at all (DP-365) — every browser client is same-origin, so a page on another site cannot read the portal's responses.

> ### ⚠️ Reads are not authenticated — the portal must stay on a trusted network (DP-333)
>
> "Reads stay open" above is literal: the operator-token middleware exempts
> **every** `GET` — plus the two draft-preview reads, which are POSTs because the draft
> is too long for a URL (DP-500) — so anyone who can reach `:5003` can read, with no credential:
>
> | route | what it returns |
> |---|---|
> | `GET /api/v1/persona/{name}` | the persona's full configuration, **including its system prompt** |
> | `POST /api/v1/session/{p}/assemble` | the exact assembled system prompt, rebuilt history and resolved parameters a live submit would send |
> | `GET /api/v1/session/{p}/transcript` | the conversation transcript, plus any live parked action's confirmation text and token |
> | `POST /api/v1/session/{p}/ltm_block` | long-term-memory retrieval for a **caller-supplied query** — i.e. arbitrary search over stored memories |
> | `GET /api/v1/interaction/{id}/versions` | per-message edit history |
> | `GET /api/v1/memory/banks…` | Hindsight bank and document listings |
> | `GET /api/v1/skills` | the skill library: sources, commits, descriptions, and which personas use each skill |
> | `GET /api/v1/infra/status` | the Proxmox node's guest inventory, VRAM and switchable models (DP-439) — and each call runs SSH reads against the node |
>
> There is no per-persona check on these, so a persona restricted with an
> [origin allowlist](#commands) is as readable as any other. **The allowlist
> gates who may *address* a persona; it does not gate these reads.**
>
> This is an **accepted risk, valid only while the portal is LAN-only.** The
> shipped deployment satisfies that: `Caddyfile` serves
> `PORTAL_HOST:5003` (`localhost` unless set) with `tls internal` — a private address and a private CA,
> no public hostname, no ACME certificate, no tunnel. `docker-compose.yml` also
> publishes the app's plaintext port on host `:5004`, which is likewise
> LAN-only and likewise unauthenticated for reads.
>
> **Revisit this before any of the following:** giving the host a public
> interface or a port-forward; putting a public hostname or ACME certificate in
> the `Caddyfile`; running a tunnel (Cloudflare/ngrok/Tailscale Funnel) to
> `:5003` or `:5004`; or hosting a persona whose prompt or history would matter
> to someone on the far side. Reads carrying the same authorization as writes is
> a real change — the `/derpr` portal issues these `GET`s with no token today
> and would need to gain one.
>
> Note that a read cannot *change* anything: writes, `dev_command`, and the
> `/confirm` approval endpoint are all `POST`/`PATCH`/`PUT` and remain
> token-gated. Approving a parked action from the portal still requires
> `DERPR_CONTROL_TOKEN`; approving one from Discord still requires the account
> that raised it.

Discord control commands use the separate `OPERATOR_ALLOWLIST` (see [Commands](#commands)); the two operator surfaces feed the same authorization gate, differing only in how each transport authenticates the origin.

## Memory Modes

Determines which conversation history is loaded into the LLM context window.

| Mode | Scope | Typical Use |
|------|-------|-------------|
| **CHANNEL_ISOLATED** | Messages in the current channel only (server-aware) | Default. Keeps conversations separate per channel. |
| **SERVER_WIDE** | All messages across the Discord server for this persona | Cross-channel awareness within a team. |
| **PERSONAL** | All messages from the current user, across all channels | Per-user continuity regardless of channel. |
| **GLOBAL** | All messages for this persona, all servers/users | System-wide knowledge. |
| **TICKET_ISOLATED** | Messages tied to a specific Zammad ticket | Ticket-focused context without chat history bleed. |

History is always limited by message count (default: 15, hard cap: 30), not by token count.

## Tools

Tools are capabilities the LLM can invoke during a conversation. Available tools depend on the persona's `enabled_tools` list and `service_bindings`.

### General Tools

| Tool | Type | Description |
|------|------|-------------|
| `web_search` | Read | Search the web via DuckDuckGo. Params: `query`, `max_results` (default 5). |
| `pubmed_search` | Read | Search PubMed via NCBI E-utilities (DP-501). Params: `query` (PubMed syntax: `[tiab]`, `[au]`, `[dp]`, `[pt]` tags, AND/OR/NOT), `max_results` (default 5, capped by `PUBMED_SEARCH_LIMIT_MAX`, default 20), `sort` (`relevance` or `date`). Each hit: PMID, title, first 6 authors, journal, year, DOI, abstract (cut at `PUBMED_ABSTRACT_MAX_CHARS`, default 3000, and flagged `abstract_truncated`), and `full_text_url` when the free PMC full text exists. Needs no account; set `NCBI_API_KEY` in `.env` to raise NCBI's limit from 3 to 10 requests/s, and optionally `NCBI_EMAIL`. |
| `google_grounding_search` | Special | Enables Google's native search grounding. Gemini models only. |
| `run_python` | Read | Run a short Python 3 script and get its output back (DP-522): arithmetic, statistics, dates, unit conversion, checking a formula. Params: `code` (at most 32 KB; `print` what you want back), `timeout_seconds` (default 30, at most 120). Returns `exit_code` and `output` (stdout and stderr together, the middle of very long output cut); `exit_code` 124 means it hit the time limit. Any persona can be given it, and it runs without an approval prompt — see below for why that is safe. Needs `STAGR_SERVER_URL`; with it unset the tool answers with an error. |

#### `run_python`: where the code runs, and why it needs no approval (DP-522)

The script runs on stagr's setup VM, but never as stagr: each call is a fresh, throwaway
process under a separate `compute` user with **no network at all** (not LAN, not WAN,
whatever stagr's switches say — it has only a loopback interface), no view of `/home`, a
read-only system, its own empty `/tmp` that is deleted when the call ends, 512 MB of memory,
one CPU and a hard time limit. Nothing it writes survives the call, and nothing it reads can
leave the box, which is why it can run unapproved: the worst a bad script can do is waste its
own time limit. Two calls run at a time across all personas; a third waits its turn.

What it has: Python 3 and its standard library (`math`, `statistics`, `fractions`,
`decimal`, `datetime`, `itertools`, `json`, `re`, …), plus whatever Python packages are
installed system-wide on stagr's box. It cannot install packages or fetch anything.

Not a vault: the script's text passes through stagr's box on its way in, so do not put a
secret in one.

Prefer it over doing arithmetic in the model's head: give a persona `run_python` in its
`enabled_tools` and it can check its own numbers.

### Zammad Tools (requires `service_bindings: ["zammad"]`)

**Read:**
| Tool | Description |
|------|-------------|
| `get_ticket_details` | Fetch full ticket data by user-facing ticket number |
| `search_tickets` | Search using Zammad query syntax |
| `search_user` | Find user by email or name |

**Write:**
| Tool | Description |
|------|-------------|
| `create_ticket` | Create a new support ticket |
| `update_ticket` | Modify ticket state, priority, owner, tags |
| `add_note_to_ticket` | Write an internal note (never customer-visible; a customer-facing reply tool will come later, classified as egress) |
| `create_user` | Register a new customer |
| `update_user` | Modify user details |
| `delete_user` | Remove a user (irreversible) |

### Agent Tools (requires `service_bindings: ["agents"]`)

| Tool | Type | Description |
|------|------|-------------|
| `get_agent_status` | Read | View running state, deploy counts, error rates for agents |
| `get_agent_history` | Read | Recent action log with optional ticket/customer filters |
| `lookup_agent_history` | Read | Dereference one action series by `action_id` — returns the root row plus its child steps and context tags. Used to recover a full trajectory after a memory recall surfaces an `action_id:<n>` reference from a bridged agent experience. |
| `manage_agent` | Write | Start, stop, restart, pause, or resume an agent (pause/resume are supported by agents with resumable work, e.g. `codr`; other agents refuse them. `resume` is refused during automated wake/continuation turns.) |

### Notify Tool (requires `service_bindings: ["notify"]`)

**Any persona can message you.** A persona with the `notify` binding and
`notify_adam` in its tools can send you a message while it works, without ending
its turn. It is meant for personas that work on their own (stagr, fixr, a planner):
a concrete question they are blocked on, or something you need to know now.

| Tool | Type | Description |
|---|---|---|
| `notify_adam` | Send (ungated) | Post `message` to the persona's notify target as `<persona>: <message>`. The persona does not wait for an answer. |

- **Where it goes** is set in `agents.json`, never by the persona:

  ```json
  "notify": {
    "per_hour": 20,
    "targets": {
      "default": {"channel": "discord_dm", "recipient": "adrich"},
      "stagr":   {"channel": "discord_channel", "recipient": "debug"}
    }
  }
  ```

  A persona uses the entry under its own name, or `default` if it has none. Each
  entry has the same shape as an agent's `notification_targets` entry, and
  `recipient` is a key from the `recipients` block (or a literal id).
- **It is saved** as that persona's reply in the conversation it was posted to when
  the target is a Discord channel. A DM is posted and not saved.
- **Your answer** is an ordinary message in that conversation. The turn that called
  the tool is not waiting for it.
- **The persona is told whether it was sent.** It is not sent, and the persona is
  told why, when: the message is empty; the persona has already sent `per_hour`
  messages (default 20) in the last hour; no target resolves (an `agents.json`
  without a `notify` block is this case); the target's channel is not connected;
  or the target is the conversation the turn is already in, where the persona
  should simply answer in its reply.
- **Approval:** it runs without asking by default. Put `notify_adam` under `ask` in
  a persona's tool policy to approve each message.
- ⚠️ **Point a target only at somewhere you alone read.** The tool is exempt from the
  tool-combination rules (a persona that reads web pages or tickets may still have
  it) because the persona cannot choose the destination. A persona misled by what
  it read could still repeat that content into its target, so a shared channel is
  the wrong target for a persona that reads private data.

codr has the same tool under the same name, delivered differently (it runs inside
opencode): see "codr can message you" above. Its target is the `codr` agent's
`notification_target`.

### fixr Tools (requires `service_bindings: ["fixr"]`)

The `fixr` supervisor persona (`claude-opus-4-8`) repairs DERPR's own code. It
does **not** edit code itself — it **dispatches** detached Claude Code coding
agents (one per bug, each in an isolated `git worktree` off a pristine base
clone of the repo) and is **woken by their log events** to coordinate and
report. Report a bug to `fixr`; it dispatches an agent (after you approve), the
agent diagnoses → fixes → tests → opens a PR, and **a human reviews and merges**
— the agent never merges or pushes master.

| Tool | Type | Description |
|------|------|-------------|
| `dispatch_fix` | **Write (parked)** | Spawn a coding agent for one bug in an isolated worktree. The **only** always-gated fixr tool — it parks for your approval before any agent runs. One agent per bug. |
| `inspect_agents` | Read | List dispatched agents + status (running/waiting/done/error/killed), branch, PR url, last event. |
| `answer_agent` | Write (ungated) | Resume a *waiting* agent (one that asked a question) with a decision, headless via `claude --resume`. |
| `kill_agent` | Write (ungated) | Stop a stuck/runaway agent's process + event bridge; optionally drop its worktree. |
| `prune_agents` | Write (ungated) | Reap finished agents: delete the on-disk worktrees of terminal agents (done/error/killed/orphaned) and archive their records (kept for audit, hidden from the default list). Prune one by `agent_id` or bound by `max_age_hours`. Skips any bug with a still-active agent. |

Only `dispatch_fix` is confirmation-gated ("gate every dispatch; dial the rest
later"); the coordination + reporting tools run ungated so the woken supervisor
isn't approval-prompted on every agent event. Autonomy is bounded by the
dispatch gate **and** the human-merge PR boundary.

fixr reports to you with `notify_adam` (above), so the persona also needs the
`notify` binding; its messages go to the `fixr` entry under `notify.targets`, or to
`default`. (Its own `send_discord` tool was removed in DP-512: it had been sending
on a channel name nothing was listening on, so nothing was posted.)

An agent signals its supervisor through its final message: `FIXR_QUESTION:` (I
need a decision), `FIXR_DONE: <pr-url>` (finished), `FIXR_ERROR:` (blocked). A
per-agent event bridge tails the agent's log, maps it to a common event schema,
and wakes `fixr` on those events.

Config knobs: `CC_FIXR_CLONE_DIR` (base clone path; worktrees live under
`<clone>/worktrees/<bug>`), `CC_FIXR_BASE_REF` (default `origin/master`),
`CC_FIXR_MODEL_ARG` (dispatched-agent model, default `sonnet`),
`CC_FIXR_DISCORD_CHANNEL` (channel for the notice listing agents lost to a restart). A live run also
needs `github.com,api.github.com` in `CC_SANDBOX_ALLOWED_DOMAINS` and a scoped
`GH_TOKEN` in the host env (never in chat).

#### Talking directly to an agent (DP-230)

When `CC_FIXR_AGENTS_CHANNEL_ID` is set to a Discord channel id, each dispatched
agent gets its **own thread** under that channel. The thread is the agent's live
transcript — progress (coalesced), questions (highlighted), and the final
done/error summary stream into it. **Reply in the thread to talk straight to the
agent**: your message routes to `answer_agent` (`claude --resume`) with **no
`fixr` LLM turn** in the loop — a human↔agent round-trip, not a relayed one. The
thread confirms what happened: a ✅ ack when your answer resumes the agent, or a
⚠️ notice with the reason if it can't (e.g. the agent isn't waiting — only an
agent that asked a `question` and parked is resumable; a reply while it's still
working or after it finished is rejected, not silently spawned as a second run).
A `//` prefix is a note-to-self (gets a 📝 reaction, not sent to the agent).
Only text is forwarded — an attachment-only reply gets a ⚠️ notice to type your
answer, never a silent drop.

If a `question` goes unanswered for `CC_FIXR_IDLE_MINUTES` (default 10), `fixr`
is woken as a fallback to answer or kill the agent. When
`CC_FIXR_AGENTS_CHANNEL_ID` is unset, agent questions wake `fixr` directly as
before (the feature is off). The parent channel must be pre-created. Extra knobs:
`CC_FIXR_PROGRESS_DEBOUNCE_SECONDS` (progress-coalesce window, default 1.5). The
agent's thread "face" is the hidden `fixr-agent` system persona (identity/routing
only — it never generates an LLM reply).

#### Agent lifecycle after the happy path (DP-237)

Agents that leave the happy path are no longer silent or leaky:

- **Restart recovery.** A derpr restart marks every in-flight (running/waiting)
  agent `orphaned` — its detached process + bridge didn't survive, so it can't be
  resumed. On the next startup `fixr` posts a "⚠️ derpr restarted — this agent was
  lost, redispatch?" notice into each orphan's thread and one digest to the fixr
  channel. **Recovery is human-decided** (redispatch with `dispatch_fix`); there
  is no automatic respawn.
- **Worktree + record cleanup.** Terminal agents' worktrees pile up on disk and
  their records clutter `inspect_agents`. Call `prune_agents` to reap the
  worktrees and soft-archive the rows (kept for audit). Archived agents are
  hidden from `inspect_agents` by default — pass `include_archived: true` to see
  them. Pruning a bug that still has an active agent is refused (a re-dispatch
  reuses the same worktree path). When an agent is pruned its thread is locked +
  archived so stale replies visibly hit a closed thread.

### Voice / Timer Tools (requires `service_bindings: ["voice"]`)

Countdown timers, usable two ways with one shared service:

- **Spoken (browser/phone push-to-talk)** — when `VOICE_WEB_ENABLED`, open
  `http://<host>:5003/voice`, hold the button, and say "set a timer for 10
  minutes" (or "…for the pasta"). On release the clip is transcribed locally and,
  if it's a timer command, scheduled; the page echoes back what it heard and the
  timer it set. When it fires it announces in `VOICE_NOTIFY_CHANNEL_ID`, pinging
  whoever set it. A cheap local keyword match handles this — no LLM call per
  utterance. The page uses the browser's native mic API (works on phones too); no
  app to install.
- **Dictation in the portal** — the derpr web UI (`/derpr`) has a hold-to-talk mic
  button next to Send (when `VOICE_WEB_ENABLED`). Holding it records, and on release
  the clip is transcribed and the text dropped into the composer to edit and send —
  so the LLM (which owns the timer tools) acts on it, not a keyword match. A "voice
  auto-send" toggle (off by default, remembered per browser) sends the transcript
  immediately once you trust the transcription. Needs a secure context for mic
  access (localhost / HTTPS / the tailscale-cloudflared path).
- **Always-listening dictation** — the same UI has a "listen" toggle that opens a
  continuous mic stream (WebSocket); the server detects when you stop talking and
  drops each spoken phrase into the composer (or auto-sends it, honouring the same
  toggle). It's a hot mic only while the toggle is on — there's no auth, so it
  trusts the LAN/tailscale network like the rest of the portal. Phrase boundaries
  are silence-based, so a long pause mid-sentence can split a phrase (tunable via
  `VOICE_VAD_SILENCE_MS`).
- **Typed** — the same tools are LLM-callable from any text conversation, so a
  persona can set/list/cancel timers in chat too.

A fired timer announces **back through the channel it was set in**: a timer set
from the derpr portal (by dictation or typing) fires back **in that same portal
conversation** — it appears as a ⏰ chat line and plays a short beep, streamed to
the browser over an SSE back-channel (`GET /voice/alarms`), with no Discord
channel involved. A timer set in a Discord text channel announces there; if a
turn carries no usable channel, it falls back to `VOICE_NOTIFY_CHANNEL_ID`.

> **Why not listen in a Discord voice channel?** It's no longer possible. Discord
> made end-to-end encryption (the DAVE protocol) mandatory on all voice channels
> in 2026, and no Python library can decrypt received audio. The
> `VOICE_ENABLED`/`VOICE_DISCORD_CHANNEL_ID` Discord-capture path is kept behind
> the same internal seam but is inert. Use the push-to-talk page instead.

| Tool | Type | Description |
|------|------|-------------|
| `set_timer` | Read | Start a countdown. `duration` is natural language ("10 minutes", "30 seconds", "1 hour"); optional `label`. Fires back in the channel it was set in (the portal conversation for a web turn, the Discord channel for a Discord turn, else `VOICE_NOTIFY_CHANNEL_ID`). |
| `list_timers` | Read | List pending timers with remaining time and ids. |
| `cancel_timer` | Read | Cancel a pending timer by `timer_id` (from `list_timers`). |

Speech-to-text uses Moonshine on CPU (purpose-built for short voice commands),
so it never contends with the GPU serving the local LLM. Config: `VOICE_WEB_ENABLED`
(push-to-talk page), `VOICE_NOTIFY_CHANNEL_ID` (where a fired timer pings),
`VOICE_STT_MODEL` (`base`/`tiny`), `VOICE_WAKEWORD`. The inert Discord-capture
path also reads `VOICE_ENABLED`, `VOICE_DISCORD_CHANNEL_ID`, `VOICE_VAD_SILENCE_MS`.
All default-off.

### Proxmox Tools (requires `service_bindings: ["proxmox"]`)

Manage the Proxmox host that runs the stack: reboot the node or a guest, start/stop
a guest, and swap which koboldcpp model serves `:5001` on the GPU container. Every
action executes over SSH to the pve node (`pct`/`qm`/`systemctl`/`reboot`); all
**destructive** tools are write tools, shipped under **ask**, so they **park for your approval** before
running (`reboot_node` is additionally flagged irreversible). Read tools ship
under allow and run straight through. Like every tool, each follows its
allow/ask setting ([Allow vs ask](#allow-vs-ask)).

| Tool | Type | Description |
|------|------|-------------|
| `pve_status` | Read | Node uptime plus every guest as **structured data** — `vmid`, `name`, `kind` (`ct`/`vm`), `status`, `lock` — alongside the raw `pct list` / `qm list` text. This is the infra-topology audit: one call answers "what exists and what's up". |
| `list_models` | Read | Every model that can serve `:5001`, on every engine and container, and which one is active (`state: active`). The list is **discovered**, not configured: the node reads the model units of each container, so a unit installed since the last deploy appears and a removed one disappears. Each row has `name`, `unit`, `engine`, `host_vmid`, `file`, `size_bytes`, `tier`, `contextsize` and `quantkv`. The last two are the box's own evidence about what the card holds: a unit that has been serving `:5001` has demonstrated that its context fits, and two units compare as anchors only at the same KV precision. Both are omitted when the unit does not state them. `hosts` says which container is running and, for a stopped one, when its models were last read (`as_of`). A unit that could not start is in `skipped`, with the `problem`. A unit on a port other than `:5001` (an embedding or draft server) is not a model and is not shown. |
| `gpu_status` | Read | Live VRAM per card on the GPU container, read straight from the card's sysfs: `vram_total_mib`, `vram_used_mib`, `vram_free_mib`. The card index is discovered too. **Mind which budget you are computing.** Free MiB is the headroom beside the model that is already loaded, so it is the right number for growing the *running* model's context. It is the wrong number for a swap: stopping the current unit releases everything it holds, so a `set_active_model` candidate is sized against total minus what stays resident. Size a swap against free MiB and you will rule out models that fit comfortably. Overcommitting does not raise an error — it spills to GTT and decode throughput roughly halves, so a unit that "started fine" can be why the box went slow. |
| `reboot_node` | **Write (parked, irreversible)** | Reboot the metal — takes down every guest on it. Last resort. |
| `reboot_guest` | **Write (parked)** | Reboot one guest, by `name` or by `vmid`. |
| `start_guest` | **Write (parked)** | Start a stopped guest, by `name` or by `vmid`. |
| `stop_guest` | **Write (parked)** | Hard-stop a running guest (power-off, not graceful shutdown), by `name` or by `vmid`. |
| `set_active_model` | **Write (parked)** | Make one model the active one on `:5001`, whichever engine and container it lives in. Pass a `name` from `list_models`, or the row's `unit` when two engines share a name. The approval card says what stops and which containers go down and come up. **It starts the swap, it does not finish it:** the result says `state: "activating"` with a `job_id`, and the node does the rest. `install_status` reports `done` only once `:5001` answered with the model loaded. If the target's file is missing nothing is touched, and if the new model does not come up the previous one is put back. Units serving another port are left alone. A cold model returns `state: "promoting"` instead and does not swap. |

#### Addressing a guest by name

The three guest tools accept **either** `name` (the guest's hostname as `pve_status`
reports it, case-insensitive) **or** `vmid` (the numeric id). At least one is
required.

- `kind` is optional when addressing by name — the lookup determines whether the
  guest is a container or a VM.
- `kind` is **required** with a bare `vmid`. Proxmox ids are unique across CTs
  and VMs, but *derpr* cannot tell which CLI (`pct` or `qm`) owns an id without
  asking the node — and guessing wrong on a power-off is not worth risking.
- Passing **both** `name` and `vmid` is allowed but they must refer to the same
  guest; if they disagree the call is refused rather than silently acting on the
  `vmid` while the approval prompt shows the `name`.
- An unknown name is refused with the list of names that do exist. A name held by
  both a CT and a VM is refused as ambiguous until you add `kind`.
- If a listing itself failed (`pct list` or `qm list` errored), a name that did
  not match is reported as **not confirmable**, not as absent — on a power path
  "could not tell" and "does not exist" are different answers.
- Names are resolved **locally**, from parsed `pct list` / `qm list` output — a
  name is never sent to the node. Only the resolved digits cross the SSH boundary,
  so the argv/metacharacter guard in `proxmox/ssh.py` still sees nothing but
  integers and config-pinned unit names.
- Resolution happens at **execution** time (after you approve the park), and the
  result echoes the `vmid`, `kind`, and `name` actually acted on, so the audit
  record shows the resolved target rather than only what the model typed.

Disabled by default. Enable with `PVE_TOOLS_ENABLED=true` and mount the pve SSH
key into the container. Config knobs: `PVE_SSH_HOST`/`PVE_SSH_USER`/`PVE_SSH_KEY`/
`PVE_SSH_TIMEOUT` / `PVE_SSH_BIN` (the node + how to reach it; on Windows, if every call
ends in `ssh timed out`, set `PVE_SSH_BIN=C:/Program Files/Git/usr/bin/ssh.exe`; `PVE_SSH_HOST` has no default, and until it is
set every call returns "node address is not configured") and `PVE_MODEL_HOST_VMID` (GPU
container id whose systemd units bind `:5001`). When disabled, every tool call
returns a clear "disabled" error instead of attempting SSH.

Two more reads sit behind this binding for the portal's LOGS panel only, and no
persona is given them: `list_containers` and `container_logs` (DP-540). A log can
hold anything a customer or website sent, so `container_logs` counts as untrusted
and as customer data: giving it to a persona that also holds network tools outside
this binding (as `hypr` does) quarantines that persona.

There is deliberately **no model list to configure**. There used to be — a
`PVE_MODEL_UNITS` map of friendly name → systemd unit — and it was config
asserting what the box contained while the box was the actual authority. It
drifted silently in both directions: a unit listed here but since removed was
quietly omitted, and a unit on the box but missing from the map was never
disabled, so it kept `:5001` and every swap failed to bind with nothing reporting
an error. The units are enumerated from `systemctl list-unit-files` on
`PVE_MODEL_HOST_VMID` on every call instead. Only units matching
`koboldcpp-<name>.service` are recognised — a bare `koboldcpp.service`, or
anything else on the container, is neither listed nor touched.

That name match is where the recognised set *starts*, not where it ends. A unit can be a perfectly real
`koboldcpp-<name>.service` and still have nothing to do with `:5001` — an
embedding server, a draft model for speculative decoding, a helper you wrote by
hand and pointed at another port. The old config map could never name one of
those; discovery reads whatever is on the box. So the swap looks at each unit's
`--port` (koboldcpp's own default is `5001`, so a unit that names no port counts
as competing) and stops only the ones actually holding the endpoint. Anything on
another port is left running, and is left out of `list_models` for the same
reason: the list you choose from and the set that gets stopped are the same set.

If a unit that had to stop doesn't stop — `systemctl disable --now` can hang long
enough on a busy container for the SSH call to be cut short — the swap **stops
there and tells you**, rather than starting the new model into a port the old one
still holds. Systemd would report that second start as a success, and `:5001`
would go on serving the previous model with nothing anywhere saying so. The cost
of stopping is that units already shut down stay shut down, so `:5001` may be
serving nothing until a swap succeeds; the message says as much.

⚠️ **The friendly name is now the unit stem**, so it changed for existing units:
`koboldcpp-fable-q6xl.service` is `fable-q6xl`, not the `fable` the old map
happened to call it. The name a model passes comes from `list_models` in the same
turn, so nothing has to be updated — but if *you* have a name memorised from
before, check `list_models` rather than assuming.

#### Stale node scripts are reported at startup (DP-418)

Half of every Proxmox and HuggingFace tool runs on the node itself: the scripts in
`services/pve/` (the SSH wrapper, the model installer, the tier script, the unit
template, the gguf header reader, and the egress script). Those are copied to the node **by hand**, so
CI cannot tell when the node is running older copies than the container.

So each time derpr starts, it hashes the copies it shipped with and asks the node
for the sha256 of its own. If any differ, are missing, or can't be checked, one
message goes to the **Discord debug channel** naming
each file, and the fix: redeploy `services/pve/` per its README. When everything
matches, nothing is posted.

- It only runs when the Discord interface is running, `PVE_TOOLS_ENABLED` is on and a debug channel is known: the
  `debug` entry under `recipients` in `config/agents.json` (the same one managr's
  boot report posts to), or `DISCORD_DEBUG_CHANNEL` if set, which takes priority.
  Messages in this resolved debug channel are ignored by Discord response handling
  (`on_message`).
  With PVE tools on and neither set, derpr logs a warning that the check is off.
- "Can't be checked" includes the node refusing the hash request. That happens
  when the node's wrapper is older than DP-418, so it reads as stale too.
- It reports and nothing more. It never redeploys and never blocks startup.

### stagr Tools (requires `service_bindings: ["stagr"]`, DP-456)

The setup agent's tools. How they fit together, and why the shell needs no
approval: [Preparing codr's work](#preparing-codrs-work-stagr-the-setup-box-and-setup-agent-dp-455--dp-456--dp-465).

| Tool | Approval | What it does |
|---|---|---|
| `stagr_shell` | no | Run bash on the setup box; returns exit code and output |
| `list_web_access` | no | Both switches of the setup box, and the hosts its WAN lets through: defaults and approved |
| `request_web_access` | yes | Allow one more host until the setup box's WAN goes off |
| `request_network` | ask: yes · allow: no | Ask to turn the setup box's LAN or WAN on, with a reason |
| `stagr_read_file` | no | Read a text file in the setup box's workdir as numbered lines (`offset`, `limit`) |
| `stagr_edit_file` | no | Replace one exact, unique piece of text in a setup-box file (or create a new file) and return the diff |
| `codr_shell` | no | Run bash in codr's workspace; while codr is working it waits, and stagr is woken when codr is idle (DP-517); codr waits while it runs |
| `codr_read_file` / `codr_edit_file` | no | The same two, in codr's workspace, under `codr_shell`'s rule: while codr is working they wait, and stagr is woken when codr is idle |
| `copy_to_codr` | no | Copy a setup-box file or folder to a new path in codr's workspace (`.git` left behind unless `keep_git`) |
| `copy_from_codr` | ask: yes · allow: no | Copy a file or folder from codr's workspace to a new path on the setup box (same `.git` rule) |
| `queue_codr_task` | ask: yes · allow: no | Queue a planned codr ticket (title, project, depends_on, spec, plan, packages, check, max_attempts, max_seconds); DERPR gives it the next `CD-NNN` and the reply names it. stagr is woken with the ticket's final outcome (DP-493) |
| `retry_codr_ticket` | ask: yes · allow: no | Reopen a ticket that failed for good for one more attempt in the same session and branch, optionally with a new max_seconds (DP-531). stagr is woken when it ends again |

**Reading and editing files (DP-516).** The two `*_read_file` / `*_edit_file`
pairs give stagr a reviewable way to change a file instead of a `sed` or heredoc
in a shell call. An edit names the file, the exact text it replaces and the new
text. It is refused unless that text occurs exactly once, so it never changes
a place stagr didn't mean. Its result is a unified diff, which is what you read
in the portal. With empty `old_text` it creates a file that does not exist yet.
Paths are relative to the box's workdir (`/home/agent/work` on the setup box,
codr's workspace on codr's); anything outside it stays a shell job. An edit
keeps the file's permissions and refuses a symlink or a file that is not UTF-8
text. The shells still do everything else, and every command stays visible.

Two more tools sit behind the same binding for the portal's INFRA panel only,
and no persona is given them: `sandbox_net_status` (both boxes' switches,
allowlists, open connections, proxy log) and `set_sandbox_net` (flip any
switch of either box; the operator's click is the approval).

**ask or allow (DP-496, DP-497).** stagr ships with `copy_from_codr`,
`queue_codr_task`, `retry_codr_ticket`, `request_network`, `request_web_access` and
`manage_agent` (scoped to `codr` only, DP-519) under **ask**:
each call waits for your approval. Set one to **allow** in the Inspector's
Tools tab (or with `set tool_policy`) and stagr runs it straight away, with no
prompt — the same rule as every other tool ([Allow vs ask](#allow-vs-ask)).
The choice is saved with the persona and survives a restart. A
`queue_codr_task` run without a prompt still wakes stagr when its ticket ends.
Even with `manage_agent` set to **allow**, `resume` is refused on any wake,
owed-reply, or continuation turn: codr resumes only from your explicit message
or approval.

### HuggingFace Model Tools (requires `service_bindings: ["huggingface"]`)

Find a gguf on HuggingFace and provision it onto the model host, so it *becomes*
one of the choices `list_models` offers and `set_active_model` can switch to.
These are the companion to the Proxmox tools above and ride the same SSH key and
the same node — there is no second credential and no second host.

| Tool | Type | Description |
|------|------|-------------|
| `hf_search` | Read | Search HuggingFace for repos that publish gguf, most-downloaded first: repo id, downloads, likes, gated flag, tags. A hit means the *repo* is tagged as containing gguf, not that any particular file exists — follow up with `hf_files`. Results are third-party text, so this tool is flagged as producing untrusted content and taints the turn. |
| `hf_files` | Read | One repo's gguf files with the exact **byte size** and **sha256** the Hub publishes for each. This is what you size a quant against (compare with `gpu_status`) and where the exact filename comes from. A file whose `sha256` is `null` — a non-LFS file, with no published digest — cannot be installed at all. |
| `install_model` | **Write (parked)** | Download one gguf onto the model host and write a koboldcpp systemd unit for it. **The unit lands disabled and is not started**, and the bytes land straight in `/srv/models`, the dedicated models disk koboldcpp serves from (DP-416), so the model is servable — `set_active_model` swaps to it with no promotion — as soon as the job reports `done`. That disk is separate from the guests' storage, so an install can never consume the space the running guests need. Takes `repo`, `file`, `name`, a required `kv_precision`, and an optional `contextsize`. Returns a `job_id` immediately; the download continues on the node. **`kv_precision` (DP-364)** is `q8` (the usual choice), `f16` (full precision, about twice the cache) or `q4` (half again, at a cost in output quality). There is no default: the persona proposes one and says why, the approval card shows it, and the node writes it into the unit as `--quantkv`. **The cache mode is not a choice** — the node reads it off the downloaded file. A **hybrid** model (one with recurrent/SSM layers, e.g. Qwen3.6/3.8) gets the checkpoint grid (`--smartcachegrid`), because its recurrent state can't be rewound and only a checkpoint lets an edit deep in a conversation skip reprocessing. A **dense** model gets conversation swap slots (`--smartcache`), because its cache already survives edits. Everything else in the unit is a box-wide constant (`--multiuser 1`, `--jinja --jinja_tools`, threads, batch size), and nothing rewrites the unit's flags afterwards. If the node can't read the file's architecture it writes no unit and fails the job with `cache_mode_unknown` — the verified file is kept, so a retry does not download it twice. |
| `install_status` | Read | Poll one node job — an install, or an activation or promotion started by `set_active_model`: `state` (running / done / failed), current step, bytes downloaded, and on failure a short fixed-vocabulary reason. Also reports what the node read out of the downloaded gguf: `n_layer` / `n_kv_head` / `head_dim`, and `ssm_layers` — the count of blocks holding a recurrent state instead of a KV cache, so a non-zero value means the model is a hybrid and gets the checkpoint grid — plus the `kv_precision` and `cache_mode` the unit was written with. On a finished job it adds a `note` telling you to **measure** the VRAM cost rather than calculate it: read `gpu_status` before the unit is first enabled and again after, and trust the difference. **It no longer computes a KV budget (DP-360)** — a total assembled from header terms has matched a real measurement on this box only by two errors cancelling (DP-344), so the measurement is the answer. A finished **activation** reports the VRAM and GTT it measured; `reason: spilled_to_gtt` means part of the model did not fit and runs at about half speed. The note is for installs only: a finished **promotion** copies weights to the SSD without creating a unit or choosing a contextsize, so it gets no sizing advice. Where the node determines the cache is not linear in context at all (windowed attention, per-layer KV heads) it says which, and that reason is relayed. |

#### What the approval card shows

`install_model` parks like every other write, and the card carries **the repo,
the file, the byte size, and the sha256 that derpr read from HuggingFace
itself** — not values the model typed. You are approving specific bytes. Those
same two numbers are what the node then enforces: it refuses if the Hub's digest
does not match, and it deletes the partial file and fails the job if the
downloaded bytes do not hash to it.

The card also shows the **KV precision** the persona chose (DP-364). That is
the one thing on the card that *is* the model's proposal rather than a fact read
from the Hub, so it is the part to check against the persona's reasoning. A
value the node would refuse is flagged `⚠️ INVALID` on the card, so you don't
approve an install that is certain to fail.

The Hub is re-read at execution time (after you approve), so if a repo replaces
the file between park and approval the digest actually enforced can differ from
the one on the card. The result reports the digest it enforced, so that shows up
in the tool result rather than silently.

#### Two approvals, not one

Installing a model **does not** put it on `:5001` and does not disturb whatever
is running. The unit is written `disabled`, `daemon-reload`ed, and left alone.
Making it active is a separate `set_active_model` call with its own approval —
and worth doing only after checking the `contextsize`, because `install_model`
writes a deliberately small default (8192) on the assumption a human will tune it
against `gpu_status` first.

#### Where a model lives — hot and cold storage (DP-340)

A gguf on the model host lives in one of two tiers, and the difference is
visible in `list_models` as a `tier` field.

| tier | where | size | what it means |
|---|---|---|---|
| **hot** | `/srv/models`, on a dedicated 2 TB NVMe | ~1.8 TiB | koboldcpp can serve it right now |
| **cold** | `/srv/archive/models`, on the archive HDD | ~840 GiB | installed and kept, but must be promoted before it can serve |

> **New installs land on the hot tier.** They have no archive copy, so eviction
> skips them. Activating an older model stored on the cold tier promotes it to
> hot storage as described below.

**For models with an archive copy, the cold copy is authoritative** —
the hot tier is a cache of the handful currently worth keeping on fast storage.
That is what makes eviction safe: dropping such a model from the hot tier
deletes a copy, never the model, and the worst case is the minutes it takes to
copy it back. A model installed since has no cold copy and is never evicted.

**Installing does not activate.** `install_model` writes the unit disabled;
nothing on `:5001` changes until `set_active_model` is called. (Before DP-416 it
also wrote the bytes to the cold tier, to keep downloads off the guests' thin
pool; the models disk is no longer part of that pool.)

**Promotion happens when you activate.** Calling `set_active_model` on a cold
model promotes it first: it makes room in the hot tier, copies the gguf across
and re-verifies its sha256 at the destination. It does **not** then switch —
`:5001` is untouched for the whole copy, and a second `set_active_model` call
does the swap once the job reports `done`.

⚠️ **A promotion takes minutes, and the tool tells you so rather than blocking.**
A 24 GB gguf off a spinning archive disk is roughly three minutes. `set_active_model`
therefore returns immediately with `state: "promoting"` and a `job_id` — the same
shape `install_model` already uses — and you poll it with `install_status`. It
does **not** hold the call open for the copy: a tool call that appears hung is one
an agent will retry, and a retried model swap is how you get two promotions
racing for the same hot-tier space.

⚠️ **A hot swap does not block either, and it is not done when it returns.**
`set_active_model` on a hot model answers in seconds with `state: "activating"` and a
`job_id`. The node then stops the old model, switches containers if it has to, and loads the
new one, which takes one to five minutes. Poll it with `install_status`: `done` means
`:5001` answered and said its model is loaded, so that is the moment to call it live.

**What gets evicted.** The hot tier makes room by removing the
**least recently served** model first, and it only ever removes enough to fit
what is coming in — it is a capacity rule, not a fixed count, so the number that
stays hot depends on their sizes.

- "Least recently served" is tracked in a state file on the node, updated every
  time a model is made active. It is **not** file access time: `/srv/models` is
  mounted `noatime` and read-only-bound into the GPU container, so there is no
  atime to read.
- A model that has **never** been served sorts as oldest, so a model installed
  and never used is the first thing evicted.
- **Pinned models are never evicted.** Pin the ones that must always be ready;
  the remaining slots rotate. If pins alone do not leave room for an incoming
  model, the promotion **fails and says which pins to release** rather than
  quietly evicting one — a pin the system may overrule is not a pin.
- The **currently active** model is implicitly pinned and cannot be evicted.

**What is never at risk.** Nothing is removed from the hot tier unless a
verified cold copy exists — the eviction path checks for the archive file and
its digest before it deletes anything, so a missing or corrupt archive copy makes
eviction refuse rather than proceed.

#### What the node refuses

The whole feature runs **one** node-side script
(`/usr/local/sbin/derpr-model-install`, versioned in `services/pve/`), reachable
through exactly one entry in the SSH key's forced-command allowlist. derpr never
gets `curl`, `systemctl`, or file writes as separate verbs. Before any bytes
move, the node refuses:

- a `name` whose `koboldcpp-<name>.service` already exists on the container —
  overwriting one silently repoints a name `list_models` already publishes;
- a destination file that already exists with a **different** sha256 (an
  identical one is reused, so a retry costs nothing);
- insufficient free space on the **models** disk — the larger of 2 GiB or 5% of
  the download is kept free.

  The installer checks free space with `df`. On thin-provisioned storage, also
  verify that the underlying pool can accommodate the download. Promotion
  from cold storage uses the smaller of the volume and pool free-space figures.

And after downloading, a sha256 mismatch deletes the partial file and fails the
job. Size matching is not proof.

#### Long downloads

A multi-GB download vastly outlives any tool timeout, so the node runs it
detached under `systemd-run` and derpr polls. `install_model` returns as soon as
the job starts; ask for progress with `install_status` rather than waiting.
There is no background loop inside derpr — the node supervises its own job.

#### The node tells you when it finished (DP-343)

Because the job is detached, nothing inside derpr is awake when it ends — so
until DP-343 a finished install sat on the node until someone thought to ask
again. The node now **pings derpr** when a job reaches `done` or `failed`, and
the conversation you started the job in picks up where it left off, with what
the ping caused derpr to read.

What you see, in the channel you talk to that persona in:

- **An install finished** → the persona posts what landed (repo, file, unit, the
  header shape and whether the model is hybrid), and reminds you that the
  unit is disabled and nothing is serving it. If you had already told it in that
  conversation to activate the model when it arrived, it calls
  `set_active_model` for you — which parks for your approval like always, so the
  swap still needs your ✅.
- **A promotion finished** → the copy to the SSD is done and `:5001` is
  unchanged; if you were working towards making that model active, the persona
  calls `set_active_model` again to finish the swap.
- **An activation finished** → `:5001` is serving the new model, and the persona says
  so with the VRAM it took. If the model it replaced was the one running your
  conversation, the reply comes from the new one.
- **One of them failed** → you get the step and the fixed-vocabulary reason
  (`sha256_mismatch`, `hot_tier_full_all_pinned`, …) instead of silence, and the
  persona is told not to retry it on its own.

Two things worth knowing:

- **The ping carries a job id and nothing else.** Everything the persona is told
  comes from derpr re-reading the job over its own SSH connection, so the node
  cannot assert an outcome — a forged ping costs one status read.
- **It comes back under your identifier, in your channel — and nothing is
  configured to make that happen.** When you asked for the install, derpr
  recorded the pending call under the job id, along with the persona, the
  channel and you. The ping names that same id, so the answer can only land in
  the conversation that asked for it. That is what lets the persona see the
  instruction you gave it earlier, and what makes any approval card it raises
  appear where you can answer it. The card is posted the next time you speak in
  that channel.

Off by default, and independent of `HF_TOOLS_ENABLED`. It needs **one setting**
on derpr — `MODEL_JOB_ALERT_CHANNEL_ID`, the channel id to post the report into.
It does not name a conversation, and there is no setting that does — see the
bullet above. On the node: `DERPR_CALLBACK_URL`, in
`/etc/default/derpr-model-install` and `/etc/default/derpr-model-tier` — see
`services/pve/README.md` (the URL is the container's published HTTP port, not
the Caddy TLS front). With no URL set on the node the jobs run exactly as they
did before and nothing is announced; with no alert channel set on derpr the
conversation still resumes and can still raise an approval card, but nothing is
posted to announce it.

**The route is unauthenticated, deliberately.** The ping is a doorbell carrying
a job id and nothing else, and derpr re-reads the job over SSH before it tells
you anything — so a forged or replayed ping cannot claim an install succeeded,
and a credential on that route would defend nothing the re-read does not already
defend. It is a plain-HTTP hop between two guests of the same node: a LAN-only
accepted risk, like the rest of the control plane.

Disabled by default. Enable with `HF_TOOLS_ENABLED=true` **and** deploy the
node-side artifacts (`services/pve/README.md` has the steps, including the
forced-command allowlist entry). Config knobs: `HF_API_BASE`,
`HF_HTTP_TIMEOUT`, `HF_SEARCH_LIMIT_MAX`, `HF_FILES_LIMIT_MAX`. Hub reads are
anonymous — derpr holds no HuggingFace credential, so gated and private repos
are not supported; the public gguf repos this exists for need no auth. The
transport settings are the proxmox ones (`PVE_SSH_*`). When disabled, every tool
returns a clear "disabled" error instead of reaching the Hub or the node.

Both read tools are page-capped, because every row they return is text an
uploader chose and the model then reads: `HF_SEARCH_LIMIT_MAX` (default 20)
bounds `hf_search`, and `HF_FILES_LIMIT_MAX` (default 60) bounds how many gguf
rows `hf_files` republishes — higher, because a real quant repo carries dozens
of files and the model has to pick between them.

**A short listing always says it is short.** If `hf_files` had to stop early —
either at that cap or because the repo's file tree ran past the pages the
listing walks — the result carries `truncated: true` and a note saying the list
is incomplete. Nothing is elided quietly: a partial listing that reads as a
complete one makes a file that exists look like a typo, and the model then
spends its turn re-spelling a name that was right the first time. For the same
reason, `install_model` **refuses** rather than reporting "no such file" when
the file it was asked for is missing from a listing that was cut short.

⚠️ **The persona holding this binding reads attacker-authored text and can write
to the node.** That composition is checked, not assumed: the Hub reads and
`install_model` share one egress domain (`huggingface`), which makes it a
same-origin closed loop under the insecure-composition rules — so the protection
stays *armed* for anything added later, rather than being switched off with an
explicit override. Adding a tool with a different egress domain to that persona
will quarantine it, which is the intended behaviour.

### MCP Servers (requires `service_bindings: ["mcp"]` to manage; `["mcp:<server>"]` to use)

Plug external tool servers into the bot via the
[Model Context Protocol](https://modelcontextprotocol.io) (streamable-HTTP
transport). Discovered tools register into the normal tool system — they park,
taint, and composition-validate exactly like native tools — under the name
`mcp__<server>__<tool>`.

**Setup is agent-driven — no config-file wiring before launch.** Ask a persona
that has the management tools to add a server; the add parks for your approval,
then connects, discovers, and registers the server's tools live (no restart).
The config file (`data/mcp_servers.json`) persists what the tool writes.

| Tool | Type | Description |
|------|------|-------------|
| `add_mcp_server` | **Write (parked)** | Connect a new MCP server by `name` + `url`, discover its tools, register them live, persist the config. The approval banner is your chance to reject an unexpected capability install. |
| `remove_mcp_server` | **Write (parked)** | Disconnect a server, unregister all of its tools, delete it from the config. |
| `list_mcp_servers` | Read | Configured servers with connection status and their registered tools. |

Security model for discovered tools:

- **Restrictive defaults.** Every discovered tool starts as `is_write: True`
  (parks for approval) with `produces_untrusted/irreversible` set and
  `sensitivity: "pii"`. On an ordinary server the server's own
  `readOnlyHint`/`destructiveHint` annotations are logged but **never** drive
  policy — an untrusted party doesn't get to classify its own tools. To relax a
  tool (e.g. a genuinely read-only sensor query), edit its `tool_overrides`
  entry in `data/mcp_servers.json` and re-add/restart.
- **Trusted servers (`"trusted": true`).** For a first-party server you run
  yourself (Hindsight), the annotations *are* the classification: a tool marked
  `readOnlyHint: true` is a read (runs without approval, not irreversible);
  every other tool is a write and parks, and is irreversible unless it says
  `destructiveHint: false`. A tool with no annotations stays at the defaults.
  Per-tool `tool_overrides` still win over the annotations.
- **Server-wide capabilities (`"capabilities": {...}`).** Merged into every
  tool of that server before its per-tool `tool_overrides`, e.g.
  `{"sensitivity": "internal"}` for a server whose data is your own.
- **Bound arguments (`"bind_args": {"<arg>": "{PERSONA}"}`).** derpr fills the
  argument itself from the calling persona, so the model can't choose it: the
  argument is removed from every tool's schema, the tool's description says it
  is fixed, and a tool that doesn't take the argument is not registered from
  that entry at all (it could not be scoped). A call that sends a *different*
  value anyway (e.g. another bank) is refused with an error and never reaches
  the approval prompt; sending the persona's own value is harmless. `{PERSONA}`
  — the calling persona's name — is the only value accepted; any other value is
  logged once as a config error and the server is skipped (no connection
  attempts) until the entry is fixed. A call with no persona behind it (outside
  a chat turn) is refused, so bound tools are never exposed over the MCP bridge.
  An approved write runs with the persona — and memory mode — of the turn that
  parked it.
- `trusted`, `capabilities` and `bind_args` are only set by editing
  `data/mcp_servers.json`; `add_mcp_server` always creates a plain, untrusted
  entry, so a model-proposed install can't classify itself.
- **Listed by name only.** `set tools all` and the load-time expansion of a
  legacy `"*"` policy do NOT include MCP tools. A persona must list each
  `mcp__<server>__<tool>` explicitly in `allow`/`ask` **and** bind
  `mcp:<server>` in `service_bindings`. This means installing a server can
  never silently widen (or quarantine) an unrelated persona. Enabled with
  **on**, a discovered write starts at ask and a read at allow; an
  irreversible one warns before you set it to allow.
- **Per-server egress domain.** Each server is its own domain under the
  composition rules: reading and writing the same server is a closed loop;
  combining a server's tools with foreign-domain tools (web search, zammad, a
  second MCP server) re-arms the exfiltration rules.
- Tool descriptions are server-authored text that enters the system prompt
  (a prompt-injection surface); they are length-capped at discovery.

Disabled by default. Enable with `MCP_ENABLED=true`. Config knobs:
`MCP_SERVERS_FILE`, `MCP_CONNECT_TIMEOUT`, `MCP_CALL_TIMEOUT`,
`MCP_RECONNECT_INTERVAL`. When disabled, the management tools return a clear
"disabled" error and no configured server is contacted.

**Hot reload.** A background maintenance pass runs every
`MCP_RECONNECT_INTERVAL` seconds (default 60; `<= 0` disables it):

- A server that is down — at startup or after dying at runtime — is retried
  automatically. While it is down its tools stay registered and return
  per-call errors, so persona configurations don't churn during an outage;
  the tools go live again on reconnect. A dead server never blocks startup
  or other servers.
- When a server announces `tools/list_changed`, its toolset is re-discovered
  immediately (the notification wakes the pass; the interval is only the
  fallback for servers that never signal). New tools appear with the usual
  restrictive defaults, removed tools are unregistered, and every persona is
  re-validated against the new toolset.

#### Hindsight as an MCP server (DP-403, DP-475)

Hindsight serves its full API (reflect, bank config, mental models, directives,
knowledge base, memory edit) as an MCP server, so a persona gets it through the
entries above, with no Hindsight-specific tools. There is one Hindsight with a bank
per persona, and it is configured as **two global tool sets**. Any persona can be
given either one. Each is its own service binding, so it is granted, hidden in the
Inspector, or removed as a unit:

| Entry | Tool names | Reach |
|---|---|---|
| `hindsight` | `mcp__hindsight__<tool>` | **The calling persona's own bank.** `bank_id` is bound to `{PERSONA}`: it is not in any schema, and derpr sets it to the calling persona's name on every call, so a persona can only reach its own bank. `list_banks` and `list_knowledge_banks` take no bank and are not registered here. |
| `hindsight-admin` | `mcp__hindsight-admin__<tool>` | **Any bank.** `bank_id` is an ordinary argument the model fills, plus `list_banks`. Operator personas only. |

Both point at Hindsight's root `/mcp` endpoint and are marked `trusted`, so each tool's
read/write classification comes from Hindsight's own annotations. That makes `recall`,
`reflect`, `get_*`, `list_*` and `search_*` reads, which run without approval. Every other
tool is a write and parks. `delete_*`, `clear_*` and
`invalidate_memory` are also irreversible.

> ⚠️ **Tool names changed between Hindsight 0.10 and 1.3.2.** The names below are the 1.3.2
> ones. `get_knowledge_base_tree` is now `get_page_tree`, `get_knowledge_page` is `get_page`,
> `search_knowledge_base` is `search_pages`, `create_knowledge_folder` is
> `create_page_folder`, `create_knowledge_page` is `create_page` and `update_knowledge_node`
> is `update_page_node`. A persona whose saved tool list still has an old name is not offered
> that tool.

```json
{
  "servers": {
    "hindsight": {
      "url": "{HINDSIGHT_URL}/mcp",
      "trusted": true,
      "capabilities": {"sensitivity": "internal"},
      "bind_args": {"bank_id": "{PERSONA}"}
    },
    "hindsight-admin": {
      "url": "{HINDSIGHT_URL}/mcp",
      "trusted": true,
      "capabilities": {"sensitivity": "internal"}
    }
  }
}
```

`sensitivity: internal` matches `recall_memory` over the same data. Without it every
tool keeps the default `pii`, and a persona that also has a foreign-domain network
tool (e.g. `web_search`) fails composition rule 3 and is quarantined as soon as the
server connects. `produces_untrusted` stays on: bank content came from chat.

> ⚠️ **Self-scoped means bank-scoped, not user- or channel-scoped.** A bank holds
> every user, channel and server the persona has talked to. The `hindsight` reads
> see all of it and ignore the persona's `memory_mode`; native `recall_memory`,
> `get_memory` and `get_document` are the memory-mode-scoped path. Because the reads
> no longer park, a `CHANNEL_ISOLATED` persona that has them lets anyone in any of its
> channels read its other channels' memories. Mental models and knowledge pages are
> synthesized from the same cross-user memories. This is accepted for now (a single
> human user, 2026-10-27). **Known limitation:** once there are other users, the set
> needs at least per-user separation, and maybe per-channel — either by binding
> Hindsight's tag filter to the turn scope the way `bank_id` is bound, or by making
> bank-wide reads park for non-`GLOBAL` personas. Watch how models handle memories
> from outside the current chat before choosing.

What to put on an allowlist:

- **Reads:** `recall`, `reflect`, `get_bank`, `list_documents`, `get_document`,
  `list_memories`, `get_memory`, `list_mental_models`, `get_mental_model`,
  `list_directives`, `list_tags`, `list_operations`, `get_operation`,
  `get_page_tree`, `get_page`, `search_pages`, `search_mental_models`.
- **Writes (park for approval):** `update_bank` (the live way to change a bank's
  missions, recall budgets, etc. — but **not disposition** when the persona sets
  one: derpr re-applies the persona's `disposition` to the bank at every startup, so
  change it in the persona), `create_mental_model`, `update_mental_model`,
  `refresh_mental_model`, `create_directive`, `create_page_folder`,
  `create_page`, `update_page_node`, `update_memory`,
  `invalidate_memory`, `cancel_operation`. None of these carry derpr's untrusted
  tagging: approving model-authored text here stores it as trusted, and a directive
  applies to every later `reflect`. Deny any proposal from a turn that read web
  pages, tickets or email.
- **Not on any allowlist:** `delete_bank` (on the `hindsight` set this deletes the
  persona's own memory), `clear_memories`, `clear_mental_model`, `delete_*`,
  `create_bank`, and `retain` / `sync_retain`. Chat memory keeps going through
  `recall_memory` and the automatic turn retains, which add turn scoping, document
  grouping, date anchors and untrusted tagging that the MCP `retain`/`recall` do not.

**Every offered tool costs prompt on every turn.** The schemas ride along with each
request whether or not the model calls them. Measured on Hindsight 0.10 (DP-426):
the 16 reads cost ≈2.9k tokens, and the full read + write set above costs ≈12.7k.
Four authoring tools account for ≈8.3k of that, at roughly 2k each:
`create_mental_model`, `update_mental_model`, `create_page` and
`update_page_node` (named `create_knowledge_page` and `update_knowledge_node` then). The prod default is reads plus the seven light writes
(≈4.4k). Add a heavy tool to a persona's allowlist when it actually needs one. They
are all registered already, so this is an allowlist edit, not a config change.

**Check composition before enabling an entry.** A persona that reads PII (joy, via
Zammad) trips rule 3 with any Hindsight entry.

`{HINDSIGHT_URL}` is filled in from derpr's `HINDSIGHT_URL` setting when the
server connects, so the Hindsight address is configured in one place and a
moved Hindsight needs no edit here. It is the only placeholder accepted, and it
may only be followed by a path (`/…`): a url like `{HINDSIGHT_URL}@host` or
`{HINDSIGHT_URL}.host` that would change the host is rejected, as is an empty or
non-http(s) `HINDSIGHT_URL`. Any other server url is written out in full.

The bank is the persona's name (derpr's bank id), the same bank `recall_memory`
reads. Then give the persona `service_bindings: ["mcp:hindsight"]` and list the
tools it should have in `allow` by their **namespaced** names
(`mcp__hindsight__recall`, not `recall`). MCP tools are never in `*`, so a
raw name matches nothing and the persona is silently offered no Hindsight tools.
Execution is limited to the offered set (DP-404), so a persona can't call a
Hindsight tool it wasn't given.

### MCP Bridge — derpr tools for dispatched subagents (DP-240)

The mirror image of the section above: instead of derpr *consuming* someone
else's MCP server, derpr *hosts* one, so a dispatched fixr subagent can call
derpr's own tools. This exists so a subagent can investigate problems that code
alone can't explain (its first real use is live-container investigation, landing
in DP-241).

**Off by default.** A normal `dispatch_fix` is completely unchanged — it never
sees the bridge and its `claude` arguments are identical to before this feature
existed. The capable tier is opt-in per dispatch and expected to be rare.

Setup:

| Setting | Meaning |
|---|---|
| `MCP_BRIDGE_ENABLED` | Master switch. Off by default. |
| `MCP_BRIDGE_TOOLS` | Comma-separated tools exposed over the bridge. **Default-deny** — an empty list exposes nothing, so turning the bridge on without choosing tools does nothing. |
| `MCP_BRIDGE_PUBLIC_URL` | The address the *subagent* uses to reach the bridge. Its host is added to the subagent's sandbox allow-list automatically. |
| `MCP_BRIDGE_PATH` | Path the bridge mounts at on the portal app (default `/mcp`). |

How a subagent's tool call is handled:

The bridge has no per-tool allow/ask setting: `MCP_BRIDGE_TOOLS` only says
which tools are exposed, so every bridge tool sits at the default a persona's
tool gets when enabled without a state (DP-497) — reads allow, writes and
irreversible tools ask. There is no way to let a subagent run a write
unprompted.

- **Read-only tool** → runs immediately and returns its result, like any tool call.
- **Write or irreversible tool** → **does not run.** It is queued as a proposal
  for your review and the subagent is told to stop and wait. You approve or deny
  it exactly like any other proposal — `list_proposals`, `approve_proposal`,
  `deny_proposal` — from Discord, the portal, or anywhere else a persona with
  the `proposals` binding can talk to you. On approval the tool runs and the
  agent is resumed with the result.

Two things worth knowing about the approval:

- **Approval is re-checked at execution time, not at queueing time.** If you
  narrow `MCP_BRIDGE_TOOLS` (or the tool stops being registered) while a request
  is sitting in the queue, approving it will refuse rather than run. A queued
  request can never outlive the permission that allowed it.
- **The queue is the only thing standing between a subagent and the tool.**
  Capable dispatches run with Claude Code's own permission prompts disabled, by
  design — the subagent is headless and cannot answer them. Treat approving a
  subagent's request with the same care as running the tool yourself.

Each capable dispatch gets its own bearer token, revoked when the agent
finishes, is killed, or errors. A request with no valid token is rejected before
it reaches any tool.

> **Requires the proposal queue.** The review tools live behind the `proposals`
> binding. It registers whenever *either* backend is present — Zammad (for the
> ticket actions) or the MCP bridge (for subagent tool calls) — so a
> bridge-only deployment still gets `list_proposals` / `approve_proposal` /
> `deny_proposal`. Approving an action whose backend is missing fails with a
> readable reason rather than reporting success.

### Memory Tools (no service binding required)

Available to any persona with `enabled_tools: ["*"]` (e.g., `joy`, `it-help`). These tools interact with the long-term memory store built by SqliteConsolidator.

| Tool | Type | Description |
|------|------|-------------|
| `recall_memory` | Read | Search the persona's long-term memory bank for facts relevant to a natural-language query. Returns up to `limit` (default 10) hits — short summaries of past conversations or observations. On the Hindsight backend each hit also carries the `document_id` / `chunk_id` it was extracted from, the handles `get_memory` and `get_document` drill into. Scope is inherited from the active turn and follows the persona's **memory mode**, exactly like automatic memory injection (channel-isolated → this channel/user/server; server-wide → this server; personal → this user; global → the whole bank); the LLM cannot redirect recall to another persona. Marked `produces_untrusted=True` so retrieved hits taint the turn under the tool-security framework. |
| `get_memory` | Read | *Hindsight backend only.* Fetch one memory by the `id` a `recall_memory` hit returned. Answers "where did this come from": it returns the fact's `document_id` and `chunk_id`, and for a consolidated observation the facts it was built from (`source_memories`), each with its own `document_id`. |
| `get_document` | Read | *Hindsight backend only.* Read the original text a memory was extracted from — usually the whole conversation it came out of. Pass `chunk_id` (from a recall hit or `get_memory`) to get just the passage that produced the fact; either way the text comes back a page at a time (`offset` / `max_chars`, default 6000 characters, with `next_offset` to continue). Use when a recalled fact is missing the detail you need — the exact wording, a link, the surrounding discussion. |
| `drill_down_memory` | Read | *SQLite backend only.* Fetch raw episodic memories under a specific Core Profile. Use to recover specific details (dates, links, verbatim quotes) that were abstracted away during consolidation. Requires `parent_summary_id`. |
| `update_core_memory` | Write | Modify an existing Core Profile when new information contradicts or extends it. Requires `summary_id` and the revised content. |

**Drill-down obeys the same scope as recall.** `get_memory` and `get_document` read only
the persona's own bank, and only what `recall_memory` could have returned in this turn:
an id that shares none of the turn's memory-mode scope tags is answered "not found",
exactly as if it did not exist. The match is recall's — *any* shared tag, untagged items
included — so in channel-isolated mode an item from another channel is still in scope
when it carries this user's or this server's tag. Source facts outside the scope are dropped
from `source_memories`. Both tools are `produces_untrusted`, like recall. This is what
separates them from `mcp__hindsight__get_memory` / `__get_document` (Hindsight's own
MCP tools), which see the whole bank regardless of memory mode.

**Internal tools** (used by agents/system personas, not by user personas):

| Tool | Used by | Description |
|------|---------|-------------|
| `submit_memory_summary` | memory_summarizer (SqliteConsolidator) | Records extracted observations and keywords from a conversation segment; identifies thematic outliers for re-queueing |
| `submit_core_profile` | Consolidator | Merges clustered episodic summaries into a structured core profile with nested concepts |

## Skills

A **skill** is a folder of instructions for one kind of task: a `SKILL.md` file (a `name`, a
one-line `description`, then the instructions) plus any files those instructions refer to.
It is the same format Claude Code and other agents use, so published skill repositories
work as they are. derpr keeps a **skill library** shared by all personas, and each persona
switches on the skills it should have (DP-567).

### Using a skill

A persona with skills sees a short list of them, each with its id and description, at the
end of its system prompt. When a request matches one, it reads that skill's instructions
with the `load_skill` tool, and can open the skill's other files the same way. The full text
is only read when it is needed, so ten enabled skills cost ten short lines per turn.

`load_skill` is **automatic**: a persona has it when it has at least one installed skill
switched on, and not otherwise. There is nothing to switch on in the Tools tab, and the tool
is not listed there, in `what tools`, or in `set tools all`. It reads only the skills
enabled for the persona that calls it.

How the skill reaches the model depends on what runs the persona:

| Model | How it gets skills |
|---|---|
| Any model that uses derpr's tools (including `agy`) | `load_skill` |
| `cc-*` (Claude Code) | The list gives the path of each `SKILL.md`, and Claude Code opens it with its own Read tool |
| `opencode*` | **Not supported.** It runs on another machine that does not have the library, so the persona gets no list. The Skills tab and `what skills` say so |

### Adding skills

Open the portal Inspector, **Skills** tab, and press **Add skill**. There are two sources:

- **A git repository.** Paste its `https://` address. `owner/repo` is short for GitHub. A
  GitHub or GitLab link to a folder or to a `SKILL.md` file adds only what is under that
  folder, from the branch, tag or commit in the link. Private GitHub repositories work if
  derpr's own `GH_TOKEN` can read them; no credential is sent to any other host.
- **A `SKILL.md` file** uploaded from your computer, for a skill that is a single file.
  Uploading one with the same name replaces it.

Every `SKILL.md` in a repository becomes one skill in the list, so one address can add
several. Adding never switches a skill on. A skill's id is `<source>/<skill>`, for example
`anthropics-skills/pdf`.

A `SKILL.md` that cannot be used is listed under its source with the reason: no `name` or
`description`, a name that is not a single word, a name another skill in the same repository
already has, or a folder whose name is not UTF-8 text. A repository with no usable skill is
not added. A `SKILL.md` inside another skill's folder belongs to that skill and is not listed
separately.

**Updating.** A repository stays at the commit that was installed, which the tab shows.
**update** fetches the newest commit of the same branch. derpr never updates on its own,
because new skill text is new instructions for your personas.

**Removing.** Removing a repository removes all its skills; uploaded skills are removed one
at a time. Personas keep the ids they had, listed under **not in the library**, and get the
skills back if you add the same source again. A different repository never gets the ids of a
removed one, so it cannot end up switched on that way.

### Choosing a persona's skills

In the **Skills** tab, switch skills on or off (or a whole source at once) and press **save**.
By command: `what skills` lists the library and what is on, and
`set skills <id> [<id> ...]` replaces the persona's list (`none` clears it). An id that is not
in the library is refused, unless the persona already has it.

### What a skill can and cannot do

**Installing a skill is a trust decision, like editing a persona's prompt.** Its text is
followed as instructions and is not marked as untrusted content. Read a skill before you
switch it on, and again after an update.

- A skill gives a persona **no new tools**. It can only tell the persona how to use tools it
  already has, with the same approvals. An `allowed-tools` line in a `SKILL.md` is ignored.
- derpr **never runs** anything from a skill. A skill that comes with scripts works only if the
  persona has a tool that can run them; a `cc-*` persona does, inside its sandbox.
- Models cannot install, update or remove skills. That takes the operator token.
- `load_skill` cannot read outside the skill's own folder.
- The list of installed skills, like every read, needs no token (see
  [Portal Control Plane](#portal-control-plane-dp-277)).

The library is in `data/skills/` (`SKILLS_DIR`). Limits: 50 MB for the skill folders of one
source, 1 MB for a `SKILL.md`, and two minutes per git step.

## Agents

Agents are autonomous background workers that run on a schedule without user interaction. Each instance reads its own `agents.json` in the data directory (`data/agents.json` on a dev box, `/data/agents.json` in the container). On first start it is copied from the shipped `config/agents.json`; after that it belongs to that instance, so turning an agent off or moving its schedule on a dev box never touches prod, and vice versa. The flip side: a change to `config/agents.json` (a new agent, a new schedule) reaches an existing instance only if you edit that instance's copy, or delete it to re-seed.

A schedule is either `{"interval": <seconds>}` or `{"daily_at": "HH:MM"}`. `daily_at` is a wall-clock time in `LOCAL_TZ` (default `America/New_York`), not the host's clock, so `"17:00"` means 5 PM Eastern year-round.

### Current Agents

**SqliteConsolidator (memory)** (`auto_start: true`) — Runs every 15 minutes (only when `SEMANTIC_BACKEND=sqlite`). Segments recent conversations by topic, extracts observations via LLM, and stores embedded summaries for long-term recall. See [Long-term Memory](#long-term-memory) below for the full pipeline description. Config in `agents.json` under `"sqlite_consolidator"`.

**ZammadBot (triage)** — Polls for new, untagged Zammad tickets and runs a multi-stage AI triage pipeline:
1. Extracts search keywords from the ticket
2. Searches for related historical tickets (global + per-user)
3. Scores historical tickets for relevance
4. Compresses context if needed
5. Generates an analysis and posts it as an internal note
6. Tags the ticket as triaged

**DispatchAgent** — Polls for triaged tickets and routes notifications:
1. Fetches the ticket and triage note
2. LLM assesses priority and generates a summary
3. Sends notification via configured channel (Discord DM, Zammad note, etc.)
4. Tags the ticket as dispatched

**ReminderAgent** (`auto_start: true`) — Runs daily at a configured time (`daily_at`). Polls Zammad for open tickets that haven't been updated and posts a summary nudge to the configured Discord channel.

### Managr (DP-280 Phase 0 + DP-282 Phase 1 shipped; Phases 2-3 planned)

Managr is a top-level planning agent for the whole ticket board. Where triage and dispatch each react to a single new ticket, managr periodically reviews *everything* — open tickets, their ages and priorities, what the other agents have done, and what happened to its own past suggestions — and produces a manager's plan. It is deliberately neutered: **managr can never write to Zammad or any other external system.** It only observes, reports, and proposes; a human approves every action before anything executes.

**Managr is not a chattable persona.** "Managr" is the scheduled agent; the `managr_planner` / `managr_*_analyst` entries in `system_personas.json` are internal, tool-less system personas the agent invokes once per cycle — they hold no conversation state, and talking to them would not affect the next cycle. All operator interaction (reviewing proposals, adding/retiring standing orders) happens through a *conversational* persona that has `service_bindings: ["proposals"]` with the proposal tools enabled — intended to be joy, but any persona granted the binding works, including a dedicated user persona named e.g. `managr` if you prefer a "speak to the manager" front desk. Feedback loops back to the agent through data: standing orders and proposal-denial reasons are injected into its next planning cycle.

**Cycle** (`auto_start: true` — one cycle at startup, then daily at `daily_at`, 17:00 `LOCAL_TZ`):

1. **Observe** — snapshot the board: open tickets with age/state/priority/tags, staleness, recent triage/dispatch/reminder activity, and the outcomes of managr's previous proposals (approved / denied / expired). Quarantined tickets (see below) are flagged in code and their titles withheld. *Article content lands with DP-288 Phase 2.*
2. **Orient** — fan out read-only analysis briefs to specialized system personas (e.g. a stale-ticket investigator, a per-client summarizer, a cross-ticket pattern detector). Each returns a short structured brief.
3. **Decide** — a single planning call over the briefs produces the plan: an assessment of board health, priorities for the day, and a list of proposed actions.
4. **Report & propose** — the plan is posted as a readable digest (Discord channel and/or Zammad internal note). Each proposed action is written to a durable **proposal queue** for human review; nothing executes on its own.

**Where the report goes (DP-412).** The daily cycle sends the digest to `notification_targets` — the operator's Discord DM. The startup cycle (the one that runs when the container boots) sends it to `startup_notification_targets` instead — the Discord debug channel — so a restart or deploy does not DM the operator an extra report. With `startup_notification_targets` absent or empty, the startup cycle falls back to `notification_targets`. Only the destination differs: the startup cycle is still a full cycle and queues/dispositions proposals exactly as the daily one does.

**Proposals.** A proposal is a schema-validated action drawn from a fixed whitelist. The Phase 1 whitelist is internal-only and low-blast: `add_note` (always an internal article, never customer-visible), `set_priority`, and `remind` (park as pending-reminder until a date); richer actions (`draft_reply`, `merge_tickets`, `escalate_to_human`) come with later phases. Free-text intent never becomes a proposal — the planner emits candidates through a structured `submit_proposals` schema, and each one is validated in code against the whitelist before a row is written (invalid actions are dropped and logged, never stored). Each proposal records the proposing agent, the action and its arguments, the rationale, and taint provenance (which ticket content motivated it), and expires unreviewed after 7 days (`MANAGR_PROPOSAL_TTL_DAYS`). At most 10 proposals are queued per cycle (`MANAGR_MAX_PROPOSALS_PER_CYCLE`). Proposal emission is gated by `proposals_enabled` in managr's `agents.json` entry (absent = off, Phase 0 behavior).

**Self-managing queue (DP-290).** The proposal queue maintains itself across cycles instead of accumulating duplicates when a cycle re-runs (e.g. after a container restart):

- *Deduplication is guaranteed in storage, not by model behavior.* The queue holds at most one pending proposal per (agent, action type, ticket). Submitting a proposal whose key matches an existing pending row **supersedes** it: the row keeps its id and creation time but takes the new arguments, rationale, and a fresh expiry. A restart that replays the planning cycle therefore refreshes the queue instead of doubling it.
- *Reflective dispositions.* Each planning cycle, managr is shown its own still-pending proposals (up to `MANAGR_PENDING_PROPOSAL_LIMIT`, injected into the proposal-extraction call — no extra LLM call) and must disposition each one: **reaffirm** (still stands — expiry resets), **revise** (update the arguments/rationale — revised arguments are re-validated against the action whitelist exactly like new proposals), or **withdraw** (no longer needed — the row moves to a terminal `withdrawn` status, distinct from operator denial so denial-learning stays clean). Proposals the model fails to mention are left untouched — a flaky extraction call can never destroy a pending proposal.
- *TTL is garbage collection, not a decision deadline.* A reaffirmed proposal's 7-day clock (`MANAGR_PROPOSAL_TTL_DAYS`) resets every cycle; expiry only collects abandoned rows managr has stopped reaffirming (typically because the ticket resolved and left the board).

The digest's proposals section reports queue maintenance alongside new proposals (reaffirmed / revised / withdrawn counts and ids), so the operator sees the queue state, not just this cycle's additions.

**Approval.** Proposals are reviewed through any persona with `service_bindings: ["proposals"]` (intended: joy): "list proposals", "approve proposal 12", "deny proposal 13 because …" (`list_proposals` / `approve_proposal` / `deny_proposal`). `approve_proposal` is itself a write tool, so it flows through the existing universal write-audit gate — all execution funnels through the one existing approval surface. Approving executes the action immediately via the proposal executor (never managr) and records the result on the proposal; denying requires a reason, which is stored as structured feedback. Every approve/deny/execute lands in the `Audit_Log`.

**Standing orders (DP-281).** Behavioral tuning of managr happens through data, not prompt surgery: the planner persona's prompt stays fixed (format and rules only), and operator guidance lives in a durable **standing-orders store** injected into every planning cycle. Tell joy things like "add a standing order: client Y tickets are always low priority" or "standing order: stop flagging ticket #123" — joy records them via `add_standing_order` (a write tool, so it parks for confirmation like any other write). `list_standing_orders` shows the active set; `retire_standing_order` (also a write) retires one with an optional note — orders are never deleted, only retired, so the history stays auditable. The tools ride the same `proposals` service binding as the review queue: granting joy that binding enables both surfaces.

Every planning cycle, the newest active orders (up to `MANAGR_STANDING_ORDERS_LIMIT`, newest first) are fetched once and injected as a `STANDING ORDERS` section into both the planning call and the proposal-extraction call — deterministic context, not recall-dependent, and both calls are always constrained by the same order set. When orders are present, the planner is instructed to note in the report which orders changed its plan since the last cycle, so you can verify a correction took. Adds/retires land in the `Audit_Log` (`standing_order_added` / `standing_order_retired`). If the store cannot be read, the cycle still runs, but the report opens with an explicit warning that it was produced without operator guidance — a degraded cycle is never silent.

**Trust boundary:** standing orders enter only through the operator's authenticated surfaces (joy's gated write tools) — never derived from ticket content, digest text, or any other model output; otherwise the store would be a prompt-injection lane straight into the planner. This is enforced in depth: the store itself rejects writes from any non-operator source, and the planner additionally refuses to inject any row whose recorded source is not on the operator allowlist. Denied-proposal reasons stay on the proposal rows (injected separately as proposal outcomes) — they inform the operator's standing orders but never become orders automatically.

**Graduated autonomy.** Per-action-type acceptance rates are tracked. When a low-blast action type (e.g. `add_note`) sustains near-100% unmodified approval, it can be explicitly promoted to auto-execute in config — autonomy is earned per action type, with data, never assumed. **Customer-facing actions (outbound replies, emails) are the last tier and remain human-approved indefinitely**; internal-only actions (notes, priorities, reminders) graduate first.

**Hard boundaries (all phases):**
- Managr has no write access to Zammad, agent configs, personas, or tool assignments — proposing is its only output channel.
- Proposal arguments are re-validated against the action schema at execution time, not just when the LLM emits them.
- Ticket content is treated as adversarial input; plans and proposals derived from it carry taint provenance into the audit record.

**Phases:** (0, shipped) read-only manager's report only — no proposal infrastructure; (1, shipped) proposal queue + approval via joy/Discord for internal low-blast actions; (2) acceptance tracking + config-gated auto-execution of proven internal action types; (3) managr can commission deep-dive focus subagents (fixr-pattern) for investigations — research an error across ticket history, draft a KB article, prepare a client-facing summary (which still lands as a proposal).

### Phishing & adversarial content

Tickets often *contain* hostile text — most often a user forwarding a phishing mail they received, with their "this is phishing" note on top and the forwarded lure below. That lure is written to read like a legitimate request, so an automated agent that reads the raw body could be steered by it.

derpr detects reported and suspected phishing automatically and **quarantines** it. Once a ticket is quarantined:

- managr and the other agents are shown a flagged placeholder (`[CONTENT QUARANTINED]`) instead of the content — they know the ticket exists and needs security handling, but never see the bait, so a forwarded lure can't influence the plan.
- The ticket carries a `security-report` (reported phishing) or `phishing-suspect` (suspected) tag plus an internal note. You can rely on those tags in standing orders.
- A human still approves every action, so a misclassification at worst *mislabels* a ticket — it never acts on its own.

Detection runs during triage, before any agent reads the body. With quarantine in place, managr now plans from richer ticket content: alongside the title-lines, the stalest open tickets get a detail tier — their first and last two articles, each clipped — so the planner reasons over the actual request and its current state. Quarantined tickets are excluded from the detail tier entirely, so enriching the snapshot never reopens the bait-exposure path. Design and configuration detail live in the DP-288 task notes.

### Managing Agents

Personas with `service_bindings: ["agents"]` and the relevant tools enabled can:
- Check status: Ask the persona to check agent status (invokes `get_agent_status`)
- View history: Ask about recent agent actions (invokes `get_agent_history`)
- Control lifecycle: Ask to start/stop/restart/pause/resume an agent (invokes `manage_agent`, defaults to `ask` for confirmation; `stagr` is scoped to `codr` only and `resume` is refused on automated wake/continuation turns)

There is no user-level permission system. Access to tools is controlled entirely by persona configuration (enabled tools and service bindings). Any user who can message a persona inherits that persona's tool access.

Agent configuration (schedule intervals, notification channels, recipients) is driven by the instance's `agents.json` (seeded from `config/agents.json`), not by LLM decisions. The shipped file has no Discord ids: fill in `recipients` and codr's `notification_target` in the instance's copy, or those messages are not sent.

## Long-term Memory

The bot automatically builds a long-term memory store from conversations in the background. This is separate from the sliding-window conversation history controlled by `context` and `memory_mode`.

### How it works

1. **Embedding** — Each message logged to the database is embedded using the Gemini Embedding API (`gemini-embedding-001`). Embeddings are stored in the `Message_Embeddings` table.

2. **Segmentation** (SqliteConsolidator, every 15 min) — Unprocessed embedded messages are grouped into topically coherent segments using centroid-based cosine similarity. Q/A pairs (a user message immediately followed by an assistant reply) are never split across segments. Minimum segment size is configurable (default: 2 messages).

3. **Summarization** — Each segment is sent to the `memory_summarizer` system persona, which extracts discrete observations (facts, preferences, decisions, solutions) and thematic keywords via the `submit_memory_summary` tool. Messages that don't fit the segment's theme are flagged as outliers and re-queued for the next batch.

4. **Consolidation** — Periodically, similar episodic summaries (level 1) are clustered by similarity and merged into core profiles (level 2) via `submit_core_profile`. This creates a two-tier hierarchy: detailed episodic records and compressed concept profiles.

5. **Retrieval** — On each LLM request, the most relevant summaries (5 by default; per persona with `set ltm_max_items`, DP-491) are retrieved via KNN vector search and injected as a `<memory>` block at the **start of your newest message** (DP-431) — not ahead of the history, where a block that changes every turn made a local model server reprocess the whole conversation each time. The block opens with a note telling the model it was added by the system, is not your words, and is background to draw on rather than something to reply to. Each fact is labelled with its channel, id and an absolute time in the same format as the message stamps (`[#web_ui, ID:7, Wed 2026-10-14 14:05]`), not "2 days ago". It is part of the prompt only — your stored message never contains it. This gives the LLM access to facts from older conversations that would otherwise have fallen out of the context limit.

### Scope

Long-term memory retrieval is filtered by channel, persona, and embedding model. Memory built in one channel is not surfaced in another (same scoping rules as `CHANNEL_ISOLATED` history). Currently only channels listed under `allowed_channels` in `agents.json` are processed by SqliteConsolidator.

### User-visible effects

- Personas may reference past conversations that occurred outside the current context window
- The `drill_down_memory` tool lets a persona with `*` tools fetch raw episodic details behind a core profile
- The `update_core_memory` tool lets a persona correct or extend a core profile when new information supersedes it

## Hindsight Backend (alpha)

The semantic memory tier can be backed by [vectorize-io/hindsight](https://github.com/vectorize-io/hindsight) instead of the default SQLite store. Hindsight runs in Docker with an embedded Postgres + pgvector and handles retain/recall/reflect via a REST API. This is alpha — the SQLite backend remains the default.

### Deployment

Set `HINDSIGHT_URL` to the API endpoint reachable from the engine (default
`http://localhost:8888`). The Hindsight stack is managed separately. For
local development, bind the API to `127.0.0.1:8888` and configure the proxy
with a model server reachable from its container.

The stack runs two containers:

- `hindsight-memory` — the API server (`ghcr.io/vectorize-io/hindsight`), bound to `0.0.0.0:8888` on `CT100_IP`. Its compose sets `HINDSIGHT_API_WORKER_MAX_RETRIES=1344` and `HINDSIGHT_API_WORKER_TASK_RETRY_BACKOFF_SECONDS=900` (DP-443): Hindsight retries a job whose model call failed every 15 minutes for 14 days, instead of its default three tries a minute apart. **Required** — without them a model-server outage longer than about four minutes loses every memory sent during it (see failure modes).
- `hindsight-kobold-proxy` — nginx LB sidecar that load-balances `:5001` across LAN koboldcpp instances (`kobold-lb.conf`), and (DP-405B) across the R9700 via the inference router's background port. That member answers 503 whenever chat is using the R9700, and the pool sends the job to the next worker. Jobs that arrive while another job is running queue in the router (DP-524) (see "More than one server behind `:5001`"). The hindsight container itself has **no** internet egress (paranoid mode; the decision record is `project/decisions/security/2026-05-05-hindsight-paranoid-mode.md` in the private notes repo).

### Required host services

- **kobold.cpp** with an OpenAI-compatible `/v1` endpoint and a model loaded. The production proxy on `CT100_IP` routes to the LAN kobold instances configured in `kobold-lb.conf` (live: `DT21_IP:5001`; `OMEN_IP:5001` is the laptop, intermittent).
- Docker Desktop / Docker Engine.

If kobold is offline, chat blocks wait in `Retain_Block` and are retried until Hindsight accepts them, and stay in the prompt until it finishes extracting them (DP-495, below); other retains are dropped (see failure modes below). Recall returns the existing corpus.

### Enable in the bot

Set in `.env` (or `config/global_config.py`):

```
SEMANTIC_BACKEND=hindsight
HINDSIGHT_URL=http://localhost:8888
```

Restart the bot. `MemoryManager.__init__` will instantiate `HindsightBackend` instead of `SqliteSemanticBackend`. Legacy SQLite-shape methods (`store_segment`, `retrieve_relevant_summaries`, …) will raise `NotImplementedError` if called — every caller must migrate to `retain_turn` / `recall` first.

### First-time bank bootstrap

Each persona uses its own bank. Before retaining or recalling for a persona, call:

```python
await backend.ensure_bank(
    bank_id="alice",
    retain_mission="extract decisions, preferences, and durable facts; ignore chitchat",
    reflect_mission="ground answers in stored decisions and rationale; be precise",
    # Optional:
    # enable_observations=True,
    # observations_mission="stable facts about people and projects",
)
```

`ensure_bank` is idempotent — a 409 from upstream is treated as success.

### Backup and restore

Hindsight stores its embedded Postgres at `/home/hindsight/.pg0` inside the container, mapped to the named volume `hindsight-data`.

**Backup** (host shell):

```bash
docker exec hindsight-memory pg_dump -U hindsight hindsight > hindsight.sql
```

**Restore** (into a fresh stack):

```bash
# bring up the Hindsight stack on the host (see Deployment above), then:
docker exec -i hindsight-memory psql -U hindsight hindsight < hindsight.sql
```

Restore-test at least once before relying on backups — bank IDs and tag schemas must round-trip cleanly.

### Failure modes

| Symptom | Cause | Effect |
|---------|-------|--------|
| Non-chat retains drop, log `Hindsight retain batch dropped (kobold offline)` | Hindsight itself unreachable | Chat is unaffected — its blocks stay queued (and in the prompt) and are retried (DP-495). Other retains are lost; existing recall still works |
| Hindsight's operations list shows retains `pending` with a `next_retry_at`, error `502 Bad Gateway` | Hindsight accepted the retain but its model server is down (e.g. the worker box powered off, a nightly model swap) | Nothing is lost: Hindsight retries every 15 minutes for 14 days and extracts once the model is back (DP-443). Every writer is covered — chat, experiences, uploads. A job only ends `failed` after 14 days down, or on a deterministic error; re-run it with Hindsight's `POST …/operations/{id}/retry` |
| Container restart | `docker compose restart hindsight` or crash | Recall + retain both unavailable until container is up; chat turns stay queued durably and are sent later, other in-flight retains are lost |
| 409 on `ensure_bank` | Bank already exists | Treated as success — safe to call on every startup |

Non-chat retains (`retain_turn` / `retain_experience`) are fire-and-forget through a per-bank async queue that drains in FIFO order, with no DLQ — a dropped one is lost. Chat turns no longer take that path; they are queued durably and confirmed, as described next.

**History is trimmed in large blocks, and each block is retained whole (DP-495).** While a message is in the prompt the model reads it verbatim, so it is not retained yet: retaining it too would make recall hand the same conversation back a second time. Messages leave the prompt in **blocks**, never one at a time, and each block is sent to Hindsight in one piece. That way the extractor sees a whole stretch of conversation, not one turn with no context. It also keeps the start of the prompt fixed between trims, so a local model server (KoboldCpp) reuses its cache instead of reprocessing the entire prompt every turn.

- **The prompt grows until it reaches 90%.** The oldest message stays put while new turns are added. When a new user message takes the prompt past **90%** of the persona's prompt budget (`max_context_tokens` minus `tokens`), the oldest messages are cut as one block. The block is big enough to bring the prompt down to about **50%**. The cut always ends on a user-turn boundary, and a tool call is never separated from its results. Blocks already cut and still waiting for Hindsight do not count toward the 90%: they are on their way out, and counting them would cut a new, small block on every turn while Hindsight is slow. The scope follows the memory mode exactly: the channel (`channel`), every channel of the persona (`global`), the server (`server`), or the speaking user's messages (`personal`). Where the prompt starts is stored per scope, so every request in that scope builds the same prompt until the next cut.
- **A cut block stays in the prompt until Hindsight has finished with it.** The block is sent at once, but the model keeps reading it verbatim until Hindsight reports that extraction of the block is **complete**. Only then does it drop out of the prompt, on the next request (completion is checked after every turn and once a minute). Nothing is ever missing from both the prompt and recall at the same time. If the prompt hits the full budget before Hindsight finishes (for example, because Hindsight or its model server is down), the oldest messages are dropped to fit, as they were before. They stay queued and are retained once Hindsight is back.
  - *Known gap:* if Hindsight gives up on a block (its own retries run out) or an operator cancels it, the block leaves the prompt without having been retained. It is logged as a warning and not sent again.
- **A conversation that goes quiet for 48 hours is trimmed in the background.** This runs on its own, without waiting for anyone to speak. It uses the same trim and cuts the conversation down as close to 50% as it can. It may only cut messages from before the silence. A conversation already under 50% is left as it is. This is checked every 15 minutes and once at startup. The cut block follows the same rule as above: it stays in the prompt until Hindsight is done with it.
- **A conversation quiet for 72 hours is retained in full.** Whatever the 48-hour trim left behind, including a short conversation that never reached 50%, is sent as one final block. Otherwise a short conversation would never be remembered. Those messages **stay in the prompt**, so picking the conversation up again keeps its context. They are marked as sent, and when a later trim cuts them they are not sent again. *Known overlap:* until that later trim, those messages are both in the prompt and recallable.
- **`context` still caps the history by message count**, but its default is now high enough that it normally never applies, so the token budget decides. The same goes for the cap Discord and Gmail apply on top (`GLOBAL_HISTORY_MESSAGES`). Set it low for one-shot personas: with `context 0` (or `ticket` mode) every turn is its own block and is sent on the next one. A cap that does bind trims in blocks too: once it would hide a message that has not been sent yet, the history is cut to half the cap in one block, so the prompt start still stays fixed between cuts. `hello` / `goodbye` are deprecated and not supported with block trimming.
- **One block is one Hindsight document.** Its turns are sent in order in a single request, each labelled as described below. The document's name says where the block came from and where it falls in order: persona, scope, a block number counting up within that scope, and the time of the block's first message. The scope names its memory mode first, so two modes never share one: `channel-<channel>` (with `@<server>` on a server), `ticket-<ticket>`, `server-<server>`, `user-<user>` or `global`. For example, `stagr:channel-web_ui_pandora:b0007:2026-11-02T00:34Z` is the seventh block of `stagr`'s conversation in `web_ui_pandora`, and it starts at that time. Blocks are not appended to a running session document, so a later block never re-extracts or re-stamps an earlier one. A block larger than the bank's chunk size (`HINDSIGHT_RETAIN_CHUNK_SIZE`, below) is split into consecutive parts, named `…:b0007p1:…`, `…:b0007p2:…`. Each part, like each block, carries the last turn or two before it (at most 500 characters, newest first; a longer last turn keeps its end) as labelled background, which the extractor reads for context but takes no facts from. It is kept short because Hindsight attaches it to every fact from the block and reads it again on every search. The document tags hold every channel, server and user the block's turns came from, so recall scoped to any of them finds it.
- **Nothing is lost when Hindsight is down.** A block leaves the waiting list only once Hindsight has accepted it, and it is never given up on. Sending happens in the background, so a slow or unreachable Hindsight never delays a reply.
  - *Hindsight unreachable* (no connection, a timeout, a 5xx, or 429): sending pauses. Turns stop triggering sends, and once a minute one block is tried as a probe; when it goes through, sending resumes for everything waiting. While paused, completion checks pause too.
  - *Hindsight refuses one block* (any other 4xx — a bad item, a conflict): Hindsight is up, so only that block backs off: retried after 1 minute, then 2, 4, … up to once an hour, forever, with a warning each time. Other blocks keep going. Once a block has been refused for an hour, it leaves the prompt (it is still waiting and still retried), so a refused block cannot hold the prompt open until it overflows. A retry or edit that changes the block's turns resets its backoff.
  - At most one send runs at a time and at most one more waits behind it, however many turns arrive meanwhile.
- **Nor when its model server is down (DP-443).** Hindsight accepts a message first and extracts its facts later. If the model server is down then, Hindsight keeps the job and retries it every 15 minutes for up to 14 days (its default was three tries within four minutes, which lost every message sent during a longer outage). This is Hindsight's own retry, configured on its server, so it covers every kind of memory, not just chat turns.
  - *Known gap:* while a document has several jobs retrying, Hindsight does not hold the later ones behind the earliest, so after an outage one block can land ahead of the ones before it. Each chat block is its own document, so nothing is erased. A whole-document rewrite caught in the same outage — a retried reply's block rebuild, a re-uploaded file, an agent's action record — can still land after newer content on that document and erase it. That takes an outage, a rewrite and newer content on the same document at once; the fix belongs in Hindsight's queue.
- **Edits and deletes inside the prompt are honoured.** What is sent is the message as it stands when its block is sent, normally right after the cut: an edited message is sent with its new text, a deleted one is not sent at all, and a retried reply is sent only in its final version — Hindsight never sees the discarded attempts. If the final version is one that would never be remembered on a first try (the reply errored or was stopped part-way, or it is only the tool-call list), nothing from that turn is sent.
- Each turn keeps its original time, speaker label and untrusted flag; deferring it changes when it is sent, not what is sent.
- Waiting messages are stored durably, so a restart loses nothing. Messages DP-423 had already retained are not sent again; messages still waiting from before this change go out with the first block cut in their conversation. A conversation seen for the first time after the upgrade keeps showing what DP-423 showed: its persona's old `context` length (at most 15, the old default), or more if an older message is still waiting, so already-retained history is not pulled back into the prompt.

**What each retained turn looks like (DP-402).** A block holds many turns in one Hindsight document, so each turn is labelled with who said it — otherwise the extractor reads an unattributed run of messages and has to guess the speaker:

```
[2026-09-26 14:05] Adam: can you remind me what we decided about the fan curve?

derpr: We settled on the 45% floor with a 30s spin-down delay.
```

- **User turns** carry the time in `LOCAL_TZ` (default `America/New_York`) and the author's display name.
- **Assistant turns** carry the persona name only — **no timestamp**. Timestamps next to the model's own words trip it up (the same reason Lite's "inject timestamps" is used sparingly), and the reply is minutes after its user turn, whose stamp already dates the exchange.
- The label is added only to what is sent to Hindsight. Chat history, the prompt and the database store the bare message.
- The request `timestamp` Hindsight anchors facts to is always UTC, whatever timezone the engine host runs in.
- A memory rebuild from the Imports panel (DP-506) sends history through the same blocks and format, so rebuilt and live turns read alike.
- **Reasoning is never retained (DP-409, DP-434).** A thinking model's reasoning is stored apart from its reply, so only the reply is sent — extraction otherwise files the model's self-talk as facts about the user.

**Retries keep only the canonical conversation (DP-409).** Hindsight remembers the conversation you *kept*, not every attempt. A retried reply is normally still in the prompt and not yet sent, so retrying it simply replaces what will be sent. Only when the retried reply was already in a sent block is that block's Hindsight document rebuilt from the stored conversation, which holds only the latest version of each turn, and replaced whole (DP-495: per block, no longer per session). Facts extracted from the discarded attempt, and observations built only on them, are deleted; the new text is re-extracted.
- *Known gap:* switching the kept version with the `<` / `>` chevrons, editing or deleting a message **after its block was sent** does not rebuild the document — Hindsight keeps whatever it was sent.
- *Known gap:* a reply retained before DP-495 (into a DP-423 session document) has no block. Retrying it queues the new version for the next block; the old session document keeps the discarded attempt.

### Operator trust overrides

`mark_trusted` / `mark_untrusted` flip the `untrusted` bit on a specific recall hit (per the tool security framework — `project/plans/tool_security_framework.md` in the private notes repo). Overrides live in a parallel SQLite file (`data/hindsight_overrides.db`, `HINDSIGHT_OVERRIDE_DB`) — recall post-filters and rewrites the bit. Every flip is audit-logged with operator_id, reason, prior, and new values.

## System Defaults

| Setting | Value | Constant |
|---------|-------|----------|
| Default model | `gemini-3.1-flash-lite` | `DEFAULT_MODEL_NAME` |
| Default agent model | `agy-flash` | `DEFAULT_AGENT_MODEL` |
| New-persona model | `local` — what `add <name>` and the portal's **New persona** dialog (model left at "default") assign, and what a persona hand-added to `personas.json` without a `model_name` loads with. Existing personas, the `"default"` sentinel and `set model default` still use `DEFAULT_MODEL_NAME` | `DEFAULT_NEW_PERSONA_MODEL` |
| Time zone | US Eastern (`America/New_York`) | `LOCAL_TZ` — every time shown to a person or a model is in this zone: the per-user-turn stamps in the prompt (`inject_timestamp`), timestamps in agent and consolidator prompts, retained-turn stamps, report dates, `daily_at` schedules. Stored timestamps are UTC and are converted on display. The container clock is set to the same zone (`TZ` in the `dockerfile`), so log timestamps agree; change the two together (DP-413) |
| Default context limit | 1000 messages — a ceiling that normally never applies; the token budget trims first (DP-495) | `DEFAULT_HISTORY_MESSAGES` |
| Context hard cap | 1000 messages — the cap Discord and Gmail apply on top of the persona's; normally never applies (DP-495) | `GLOBAL_HISTORY_MESSAGES` |
| Block trim watermarks | Cut at 90% of the prompt budget, down to 50% | `RETAIN_TRIM_HIGH`, `RETAIN_TRIM_LOW` (DP-495) |
| Idle trim / final retain | 48 h / 72 h without activity in the scope | `RETAIN_IDLE_TRIM_SECONDS`, `RETAIN_IDLE_FINAL_SECONDS` (DP-495) |
| Hindsight chunk size | 40,000 characters, set on every persona bank and used to split oversized blocks. Hindsight refuses a value not below its server's `HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS` (it compares tokens to characters); the bank then keeps its old size | `HINDSIGHT_RETAIN_CHUNK_SIZE` (env) |
| Max tool calls per request | 15 | `MAX_TOOL_CALLS` — tool calls **executed**, not LLM round trips. DP-297 raised it 5 → 10 (a parked write costs a step instead of ending the turn); DP-335 moved the counter off iterations, so the number now means the same thing whichever model answers, and sized it for the longest routine any persona runs. A persona can override it with `set max_tool_calls` (DP-428) |
| Max LLM round trips per request | 25 | `MAX_TOOL_ITERATIONS` — runaway guard only. A persona with its own `max_tool_calls` gets a guard the same distance above its budget (`max_tool_calls + MAX_TOOL_ITERATIONS - MAX_TOOL_CALLS`). A turn normally ends by spending `MAX_TOOL_CALLS`; this catches a loop that talks to the provider without spending the call budget — since DP-404, a model that keeps naming tools it was not offered (refused calls are not charged) |
| Max response tokens | 4096 | `DEFAULT_TOKEN_LIMIT` |
| Default total context budget | 256000 tokens | `DEFAULT_MAX_CONTEXT_TOKENS` |
| Tool approval window | 24 hours | `PENDING_ACTION_TTL` applies across restarts. |
| Decided-proposal retention | 7 days | `PARK_ROW_RETENTION` — how long a resolved park's row is kept so a re-proposal can be recognized |
| Re-execution guard window | 15 minutes | `PARK_REEXECUTION_GUARD_WINDOW` |
