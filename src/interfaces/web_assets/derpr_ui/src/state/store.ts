/* ============================================================
   Portal store — single source of UI state, hydrated from the engine.
   Chunks keyed by interaction_id / ephemeral_chunk_id (never index).
   The engine is authoritative: after any terminal turn or mutation we
   re-fetch GET /transcript rather than trusting local edits.
   ============================================================ */
import { useCallback, useEffect, useRef, useState } from 'react'
import * as api from '../api/client'
import { attachTurn, streamChat, streamConfirm } from '../api/stream'
import { readPref, writePref } from './persist'
import { rawThinkState, reuseChunks } from './util'
import type {
  Persona,
  ToolDef,
  ChannelGroup,
  Chunk,
  ToolContext,
  DerprIdFrame,
  ToolStartFrame,
  ToolResultFrame,
  PatchPersonaResult,
  DevCommandResponse,
  AssembledRequest,
  TurnRunInfo,
  ConfirmFrame,
} from '../types/contracts'

export type ViewMode = 'rendered' | 'context'

// DP-487: the client names each turn's run so stop can cancel it before the
// run's first frame arrives. randomUUID needs a secure context — the portal is
// served over TLS, the fallback covers plain-http dev.
const newRunId = (): string =>
  typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`

// How a re-attach was triggered (DP-487): the turn's own connection dropped,
// a send was refused because a turn is running, or a routine check on load /
// focus / channel switch.
type ResumeMode = 'drop' | 'busy' | 'check'

// A codr ticket's channel (DP-484) and how often an open one is re-read. The
// agent mirrors the ticket's session once per tick, so faster buys nothing.
const TICKET_CHANNEL_PREFIX = 'task:'
const TICKET_POLL_MS = 5000

// localStorage key for the last-selected persona. Client-side only — the
// engine's PUT /api/v1/model active persona is runtime routing state, not a
// persisted setting, and resets on restart (intentionally not duplicated
// server-side).
const PERSONA_LS_KEY = 'derpr_ui_active_persona'

// Per-persona last-used channel pref (DP-273). Keyed by persona so each keeps
// its own last channel; validated against the live channel list on load and
// reset to 'web_ui' if the saved channel no longer exists.
const channelPrefKey = (persona: string) => `channel:${persona}`
const readSavedChannel = (persona: string) =>
  readPref(channelPrefKey(persona), 'web_ui', (r) =>
    typeof r === 'string' && r ? r : 'web_ui',
  )

// DP-523: every portal channel shows one merged conversation for this persona
// (the engine's `channels_merge`, from its memory mode). Picking a channel
// there changes nothing visible, and a retry from a channel other than the
// newest row's would be refused.
export const channelsMerge = (p: { channels_merge?: boolean } | null | undefined) =>
  !!p?.channels_merge

// A transient row representing the in-flight assistant turn (not yet persisted).
export interface StreamState {
  active: boolean
  text: string
  reasoning: string | null
  tools: ToolContext[]
  aborted: boolean
  errored: boolean
  errorMsg: string | null
  responseType: string | null
  // Optimistic echo of the just-sent user turn. Rendered as a transient row
  // until an authoritative /transcript re-sync surfaces the persisted one —
  // must be null whenever a re-sync has run (else the row duplicates) and on
  // retry/regen (no new user turn exists).
  userText: string | null
  // DP-447: the row a continue is extending. The stream is seeded with that
  // row's text and the row itself is hidden, so the reply grows in place
  // instead of a second assistant row appearing under it.
  continuingId: number | null
  // DP-528: writes this stream proposed, in arrival order — their approve/deny
  // bars render on the live row before the turn ends.
  confirms: LiveConfirm[]
}

// DP-528: a proposed write on the live row, with where it falls among the
// tool cards (`at` = cards streamed before it) and the step's own thinking and
// prose — a parked call never gets a card of its own to carry them.
export interface LiveConfirm extends ConfirmFrame {
  at: number
  reasoning: string | null
  prose: string | null
}

// DP-528: an operator answer to a proposed write that has not been sent yet
// (`resolving: false` — clicked while a reply streams), or one in flight.
export interface QueuedConfirm {
  approved: boolean
  resolving: boolean
  persona: string
  // The park's own channel: the batch is sent, and its run filed, there.
  channel: string
}
export type ConfirmStatus = 'approve' | 'deny' | 'resolving'
export function confirmStatus(e: QueuedConfirm | undefined): ConfirmStatus | undefined {
  if (!e) return undefined
  return e.resolving ? 'resolving' : e.approved ? 'approve' : 'deny'
}
// The queue after a /confirm stream ended, however it ended: what it carried
// is settled (or the re-sync will say otherwise); what was clicked since stays.
function dropResolving(q: Record<string, QueuedConfirm>): Record<string, QueuedConfirm> {
  if (!Object.values(q).some((e) => e.resolving)) return q
  return Object.fromEntries(Object.entries(q).filter(([, e]) => !e.resolving))
}
// A batch the engine refused before touching (409 busy, stale): nothing was
// sent, so its answers go back to queued and are sent again when the
// conversation is free — not dropped as if they had been settled.
function rearm(tokens: string[]) {
  return (q: Record<string, QueuedConfirm>): Record<string, QueuedConfirm> => {
    if (!tokens.some((t) => q[t]?.resolving)) return q
    const next = { ...q }
    for (const t of tokens) if (next[t]) next[t] = { ...next[t], resolving: false }
    return next
  }
}

const EMPTY_STREAM: StreamState = {
  active: false,
  text: '',
  reasoning: null,
  tools: [],
  aborted: false,
  errored: false,
  errorMsg: null,
  responseType: null,
  userText: null,
  continuingId: null,
  confirms: [],
}

// The interaction_id the screen ends on — what the stale-view guard compares
// against the engine's view (DP-447). null for an empty conversation.
function lastPersistedId(chunks: Chunk[]): number | null {
  for (let i = chunks.length - 1; i >= 0; i--) {
    const id = chunks[i].interaction_id
    if (!chunks[i].ephemeral && id != null) return id
  }
  return null
}

// DP-523: the row a retry replaces or answers — the last one with text or
// thinking, matching the engine's retry lookup (`_latest_visible_row`). A
// reply that shows only tool cards is skipped: retrying it answers the user
// turn before it with a fresh reply. null for a conversation with none.
function retryTargetId(chunks: Chunk[]): number | null {
  for (let i = chunks.length - 1; i >= 0; i--) {
    const c = chunks[i]
    if (c.ephemeral || c.interaction_id == null) continue
    if (c.content.trim() || (c.reasoning ?? '').trim()) return c.interaction_id
  }
  return null
}

const REPLAY_GONE = 'This reply is too long to pick up mid-way — it will appear when it finishes.'
const STALE_BANNER = 'The conversation changed on another device — reloaded it. Nothing was sent.'

// DP-541: the last message went into a turn already running on the server
// (response_type REACTION, codr's tasks). It gets no reply row, so without
// this the page just went idle. Shown only in the view it was sent from.
export interface QueuedNotice {
  persona: string
  channel: string
}

export interface DevRow {
  command: string
  response: string
  mutated: boolean
}

// A fired-timer alarm pushed from the engine over GET /voice/alarms (SSE).
// Rendered as a read-only assistant-style line beneath the transcript (it is
// NOT a persisted interaction, so it carries no interaction_id and offers no row
// actions) and accompanied by a short beep.
export interface AlarmLine {
  id: string
  text: string
  channel: string
}

// A short two-tone beep via the Web Audio API — no asset to bundle. Best-effort:
// a browser that blocks autoplay before any user gesture just stays silent.
function playBeep(): void {
  try {
    const Ctx = window.AudioContext || (window as unknown as {
      webkitAudioContext: typeof AudioContext
    }).webkitAudioContext
    const ctx = new Ctx()
    const now = ctx.currentTime
    for (const [i, freq] of [880, 660].entries()) {
      const osc = ctx.createOscillator()
      const gain = ctx.createGain()
      osc.type = 'sine'
      osc.frequency.value = freq
      const t0 = now + i * 0.22
      gain.gain.setValueAtTime(0.0001, t0)
      gain.gain.exponentialRampToValueAtTime(0.25, t0 + 0.02)
      gain.gain.exponentialRampToValueAtTime(0.0001, t0 + 0.2)
      osc.connect(gain).connect(ctx.destination)
      osc.start(t0)
      osc.stop(t0 + 0.2)
    }
    setTimeout(() => void ctx.close(), 800)
  } catch {
    /* no audio context — surface the line silently */
  }
}

export function usePortalStore() {
  const [activePersona, setActivePersona] = useState<string>('assistant')
  const [personaList, setPersonaList] = useState<string[]>([])
  // The LLM model catalog (same source as the `what models` dev command);
  // drives the inspector's model_name dropdown. Persona-independent, loaded once.
  const [modelList, setModelList] = useState<string[]>([])
  // Instruct presets a persona may name (engine CHAT_TEMPLATE_THINKING keys);
  // drives the inspector's chat_template dropdown. Fetched, not hardcoded, so
  // it never drifts from the engine (DP-140). Loaded once.
  const [chatTemplates, setChatTemplates] = useState<string[]>([])
  const [thinkingLevels, setThinkingLevels] = useState<string[]>([])
  const [persona, setPersona] = useState<Persona | null>(null)
  const [tools, setTools] = useState<ToolDef[]>([])
  const [channels, setChannels] = useState<ChannelGroup[]>([])
  // The channel string the transcript + next submit are scoped to (DP-136 6b).
  // 'web_ui' is the default; switching channels re-fetches the transcript with
  // ?channel=, "+ new channel" sets a fresh tag that persists on first submit.
  const [activeChannel, setActiveChannel] = useState<string>('web_ui')
  const [chunks, setChunks] = useState<Chunk[]>([])
  const [ltmBlock, setLtmBlock] = useState<string | null>(null)
  const [ltmOn, setLtmOn] = useState<boolean>(true)
  const [viewMode, setViewMode] = useState<ViewMode>('rendered')
  const [offline, setOffline] = useState<boolean>(false)
  const [loading, setLoading] = useState<boolean>(true)
  const [stream, setStream] = useState<StreamState>(EMPTY_STREAM)
  const [devRow, setDevRow] = useState<DevRow | null>(null)
  const [queuedNotice, setQueuedNotice] = useState<QueuedNotice | null>(null)
  const [banner, setBanner] = useState<string | null>(null)
  // A send the engine refused as stale (DP-447) hands its text back to the
  // composer. `seq` makes a repeat of the same text still register.
  const [restoredDraft, setRestoredDraft] = useState<{ text: string; seq: number } | null>(null)
  const [alarms, setAlarms] = useState<AlarmLine[]>([])
  // The /assemble dry-run payload for the Raw-req inspector (S5). Lazily
  // fetched by the Raw tab, keyed on the active persona + an optional preview
  // message; null until first fetched.
  const [assembled, setAssembled] = useState<AssembledRequest | null>(null)

  const abortRef = useRef<{ abort: () => void } | null>(null)
  // DP-487: the run of the turn on screen — what stop cancels. Set when the
  // turn is sent (the client names it) and by its `derpr-run` frame.
  const runIdRef = useRef<string | null>(null)
  // A drop whose re-attach could not reach the engine (the phone is still
  // waking): retried on the next focus / visibility / online event.
  const pendingResumeRef = useRef<{ p: string; ch: string } | null>(null)
  // resumeTurn is defined after the handlers and effects that call it.
  const resumeRef = useRef<(p: string, ch: string, mode: ResumeMode) => Promise<void>>(
    async () => {},
  )
  // Bumped by every resume and by stop: a resume whose await lands after a
  // newer resume or a stop gives way instead of re-attaching (focus and
  // visibilitychange fire together; stop can land mid-resume).
  const resumeSeqRef = useRef(0)
  const idFrameRef = useRef<DerprIdFrame | null>(null)
  // True while an SSE stream is in flight. State (`stream.active`) is stale
  // inside the action callbacks' closures, so concurrency guards read this ref
  // instead — without it a regen/confirm racing an active stream interleaves
  // tokens into the shared stream state and leaks the prior abort handle.
  const streamingRef = useRef(false)
  // DP-528: approve/deny answers by park token — queued while a reply streams
  // (only one stream runs per conversation, and a park is not answerable until
  // the turn that proposed it is saved), then sent together as one batch.
  const [confirmQueue, setConfirmQueue] = useState<Record<string, QueuedConfirm>>({})
  const confirmQueueRef = useRef(confirmQueue)
  // True from a Stop until its cancel and re-syncs finish: a flush in that
  // window would race the dying run (409, then its [DONE] settling nothing)
  // and cut short the stop's own duplicate-row check and draft restore.
  const [cancelling, setCancelling] = useState(false)
  const cancellingRef = useRef(false)
  useEffect(() => {
    confirmQueueRef.current = confirmQueue
  }, [confirmQueue])
  // Mirror of `chunks` for the action callbacks: the stale-view guard must
  // send the id the screen ends on *now*, not when the callback was built.
  // `refreshTranscript` also writes it directly, so an action awaiting a
  // re-sync (save & continue) reads the fresh rows before React re-renders.
  // abortTurn (DP-444) reads it for which rows were on screen before a stop,
  // so the re-sync can recognise the stopped turn's saved row.
  const chunksRef = useRef(chunks)
  useEffect(() => {
    chunksRef.current = chunks
  }, [chunks])
  // Set when a turn ended without its [DONE] re-sync (errored or stopped):
  // rows it persisted (the user turn, a partial reply) are in the DB but not
  // on screen, so the next turn re-syncs first or the stale-view guard
  // refuses it as if another device had moved the conversation on.
  const resyncBeforeSendRef = useRef(false)
  // The typed text of the turn in flight (null for retry/continue/confirm).
  // A stop that beats the engine's save of the user row leaves it nowhere but
  // here — abortTurn hands it back to the composer (DP-476).
  const inflightTextRef = useRef<string | null>(null)
  // Rows whose thinking a raw edit closed with no reply yet (DP-447). The
  // stored columns can't tell that from an open block, so continue says it —
  // for as long as this page is open.
  const thinkClosedRef = useRef<Set<number>>(new Set())

  // ---- token delta batching ------------------------------------------
  // SSE deltas arrive faster than paint; a setStream per token re-renders the
  // whole app tree (usePortalStore lives in App) per token — visible stutter on
  // long transcripts. Buffer deltas and flush at most once per animation frame.
  const tokenBufRef = useRef('')
  const reasoningBufRef = useRef('')
  const tokenRafRef = useRef<number | null>(null)
  const flushTokens = useCallback(() => {
    if (tokenRafRef.current != null) {
      cancelAnimationFrame(tokenRafRef.current)
      tokenRafRef.current = null
    }
    const delta = tokenBufRef.current
    const rDelta = reasoningBufRef.current
    if (!delta && !rDelta) return
    tokenBufRef.current = ''
    reasoningBufRef.current = ''
    setStream((s) => ({
      ...s,
      text: s.text + delta,
      reasoning: rDelta ? (s.reasoning ?? '') + rDelta : s.reasoning,
    }))
  }, [])
  const scheduleFlush = useCallback(() => {
    if (tokenRafRef.current == null)
      tokenRafRef.current = requestAnimationFrame(() => {
        tokenRafRef.current = null
        flushTokens()
      })
  }, [flushTokens])
  // Drop any pending deltas from a previous stream (new stream start / dismiss).
  const resetTokenBuf = useCallback(() => {
    if (tokenRafRef.current != null) {
      cancelAnimationFrame(tokenRafRef.current)
      tokenRafRef.current = null
    }
    tokenBufRef.current = ''
    reasoningBufRef.current = ''
  }, [])

  // ---- loaders -------------------------------------------------------
  // Transcript is scoped to the active channel (DP-136 6b). The engine honors
  // the persona's memory_mode: a CHANNEL-mode persona isolates per channel; a
  // GLOBAL-mode persona merges all channels regardless of this tag.
  const activeChannelRef = useRef(activeChannel)
  useEffect(() => {
    activeChannelRef.current = activeChannel
  }, [activeChannel])
  // Mirror of activePersona for stream callbacks: lets onDone detect that the
  // user switched persona mid-stream and drop the stale re-sync instead of
  // overwriting the new persona's transcript.
  const activePersonaRef = useRef(activePersona)
  useEffect(() => {
    activePersonaRef.current = activePersona
  }, [activePersona])
  // Mirrors for the debounced LTM-preview callback (DP-257): the async fetch
  // fired off a keystroke must read the current persona/toggle, not the values
  // closed over when the debounce was armed.
  const personaRef = useRef(persona)
  const ltmOnRef = useRef(ltmOn)
  useEffect(() => {
    personaRef.current = persona
    ltmOnRef.current = ltmOn
  })
  // Mirror of the channel rail for onDone's "does this channel already exist"
  // check — the handler closure would otherwise see a stale list.
  const channelsRef = useRef(channels)
  useEffect(() => {
    channelsRef.current = channels
  }, [channels])

  // ---- fired-timer alarms (SSE back-channel) ------------------------
  // A timer set from the portal fires back here: the engine pushes the alarm
  // over GET /voice/alarms and we surface it as a chat line + beep. One stream
  // for the session (not per-channel); the alarm carries the channel it was set
  // in. No-op if the voice web routes aren't mounted (EventSource just retries).
  useEffect(() => {
    let es: EventSource | null = null
    try {
      es = new EventSource('/voice/alarms')
    } catch {
      return
    }
    es.onmessage = (ev: MessageEvent) => {
      try {
        const data = JSON.parse(ev.data) as { text?: string; channel?: string }
        if (!data.text) return
        setAlarms((prev) => [
          ...prev,
          {
            id: `alarm-${Date.now()}-${prev.length}`,
            text: data.text as string,
            channel: data.channel || '',
          },
        ])
        playBeep()
      } catch {
        /* malformed event — ignore */
      }
    }
    // The engine endpoint may not be mounted (VOICE_WEB_ENABLED off); let the
    // browser's own EventSource backoff handle reconnects silently.
    es.onerror = () => {}
    return () => es?.close()
  }, [])

  const dismissAlarm = useCallback((id: string) => {
    setAlarms((prev) => prev.filter((a) => a.id !== id))
  }, [])

  // Mid-session fetch failures rethrow from the API client (mock fallback is
  // pre-first-live-success only) — keep the last real state and banner it.
  const UNREACHABLE = 'Engine unreachable — showing last loaded state'

  // Returns the chunks it applied, or null when the fetch failed or `wanted`
  // (checked once the fetch lands) says the caller's view has moved on.
  const refreshTranscript = useCallback(
    async (p: string, channel?: string, wanted?: () => boolean): Promise<Chunk[] | null> => {
      try {
        const cs = await api.getTranscript(p, undefined, channel ?? activeChannelRef.current)
        if (wanted && !wanted()) return null
        const kept = reuseChunks(chunksRef.current, cs)
        chunksRef.current = kept
        setChunks(kept)
        setOffline(api.usingMock())
        return kept
      } catch {
        setBanner(UNREACHABLE)
        return null
      }
    },
    [],
  )

  // DP-447: another device may have moved the conversation on while this tab
  // sat in the background; re-sync on return. Skipped mid-stream — the turn's
  // own [DONE] re-sync owns the transcript then.
  useEffect(() => {
    const onFocus = () => {
      if (document.visibilityState !== 'visible') return
      // DP-487: a dropped turn that could not re-attach while offline.
      const pending = pendingResumeRef.current
      if (pending) {
        void resumeRef.current(pending.p, pending.ch, 'drop')
        return
      }
      if (streamingRef.current) return
      const p = activePersonaRef.current
      const ch = activeChannelRef.current
      // DP-487: a turn may be running here — started on another device, or
      // by this page before a reload.
      void resumeRef.current(p, ch, 'check')
      api.getTranscript(p, undefined, ch).then(
        (cs) => {
          // A persona/channel switch or a new turn while this was in flight
          // owns the view now — writing this would show the wrong rows.
          if (p !== activePersonaRef.current || ch !== activeChannelRef.current
            || streamingRef.current) return
          const kept = reuseChunks(chunksRef.current, cs)
          chunksRef.current = kept
          setChunks(kept)
          // An errored turn keeps its "sending…" echo until dismissed; the
          // row it persisted is in `cs` now, so drop the echo or it shows twice.
          setStream((s) => (!s.active && s.userText != null ? { ...s, userText: null } : s))
        },
        () => {}, // a background refresh failing changes nothing on screen
      )
    }
    window.addEventListener('focus', onFocus)
    window.addEventListener('online', onFocus)
    document.addEventListener('visibilitychange', onFocus)
    return () => {
      window.removeEventListener('focus', onFocus)
      window.removeEventListener('online', onFocus)
      document.removeEventListener('visibilitychange', onFocus)
    }
  }, [])

  // DP-484: a codr ticket's channel (`task:<ticket>`) is written by the codr
  // agent as the ticket runs, not by a turn this page streams, so while one
  // is open and visible its transcript is re-read every few seconds.
  useEffect(() => {
    if (!activeChannel.startsWith(TICKET_CHANNEL_PREFIX)) return
    const t = setInterval(() => {
      if (document.visibilityState !== 'visible' || streamingRef.current) return
      const p = activePersonaRef.current
      const ch = activeChannelRef.current
      api.getTranscript(p, undefined, ch).then(
        (cs) => {
          if (p !== activePersonaRef.current || ch !== activeChannelRef.current
            || streamingRef.current) return
          const kept = reuseChunks(chunksRef.current, cs)
          chunksRef.current = kept
          setChunks(kept)
        },
        () => {}, // the next tick tries again
      )
    }, TICKET_POLL_MS)
    return () => clearInterval(t)
  }, [activeChannel])

  // DP-523: switchChannel is built below; refreshPersona needs it to pin a
  // persona whose memory mode was just changed to a merged one.
  const switchChannelRef = useRef<((channel: string) => Promise<void>) | null>(null)
  // DP-523: a merged-memory persona stays on web_ui — the other channels show
  // the same conversation. Never mid-stream: switching blanks the view under
  // the reply being written, so a stream's end re-checks instead.
  const pinMergedChannel = useCallback((p: Persona | null) => {
    if (streamingRef.current || !p || p.name !== activePersonaRef.current) return
    if (channelsMerge(p) && activeChannelRef.current !== 'web_ui') {
      void switchChannelRef.current?.('web_ui')
    }
  }, [])
  const refreshPersona = useCallback(async (p: string) => {
    try {
      const persObj = await api.getPersona(p)
      setPersona(persObj)
      setOffline(api.usingMock())
      pinMergedChannel(persObj)
    } catch {
      setBanner(UNREACHABLE)
    }
  }, [pinMergedChannel])

  const refreshChannels = useCallback(async (p: string) => {
    try {
      setChannels(await api.getChannels(p))
    } catch {
      setBanner(UNREACHABLE)
    }
  }, [])

  // DP-498: the navigation-time (empty-query) LTM block, fetched in the
  // background after loadAll has rendered. A newer load, a draft preview
  // (previewLtm) or a persona switch (cancelLtmPreview) aborts it, so a slow
  // recall can never overwrite a fresher block or land on the wrong view.
  const ltmLoadAbort = useRef<AbortController | null>(null)
  const loadLtmBlock = useCallback((p: string, chan: string) => {
    ltmLoadAbort.current?.abort()
    const ctl = new AbortController()
    ltmLoadAbort.current = ctl
    api.getLtmBlock(p, '', chan, ctl.signal).then(
      (blk) => {
        if (
          ctl.signal.aborted ||
          !ltmOnRef.current ||
          activePersonaRef.current !== p ||
          activeChannelRef.current !== chan
        )
          return
        setLtmBlock(blk)
      },
      () => {}, // preview-only — an empty LTM row is the failure mode
    ).finally(() => {
      if (ltmLoadAbort.current === ctl) ltmLoadAbort.current = null
    })
  }, [])

  const loadAll = useCallback(
    async (p: string) => {
      setLoading(true)
      // Restore this persona's last-used channel (client pref, DP-273); the
      // transcript fetch below is scoped to it, and it's validated against the
      // fetched channel list right after.
      const wantChan = readSavedChannel(p)
      setActiveChannel(wantChan)
      activeChannelRef.current = wantChan
      try {
        // One parallel batch (transcript included — it doesn't depend on the
        // persona fetch); only the LTM block waits, since whether to fetch it
        // at all comes from persona.long_term_memory. Tools are persona-
        // independent and loaded once at boot, not here.
        const [persObj, chanList, cs] = await Promise.all([
          api.getPersona(p),
          api.getChannels(p),
          api.getTranscript(p, undefined, wantChan),
        ])
        // A restored non-default channel that no longer appears in the persona's
        // channel list has been deleted (or a "+ new channel" that was never
        // sent to, so it never materialized in the DB) — fall back to web_ui and
        // re-fetch rather than stranding the user on an empty phantom channel.
        // DP-523: so does any saved channel of a merged-memory persona.
        let resolvedChan = wantChan
        let resolvedChunks = cs
        // DP-509: a channel clicked while this batch was in flight owns the
        // view, so `cs` is the wrong channel's rows. Re-fetch for the clicked
        // one: its own switchChannel may have run against the previous (or no)
        // persona and fetched nothing usable.
        const moved = activeChannelRef.current !== wantChan
        if (moved) {
          resolvedChan = activeChannelRef.current
          resolvedChunks = await api.getTranscript(p, undefined, resolvedChan)
        }
        if (
          !moved &&
          wantChan !== 'web_ui' &&
          (channelsMerge(persObj) ||
            !chanList.some((g) => g.items.some((it) => it.channel === wantChan)))
        ) {
          resolvedChan = 'web_ui'
          setActiveChannel('web_ui')
          activeChannelRef.current = 'web_ui'
          writePref(channelPrefKey(p), 'web_ui')
          resolvedChunks = await api.getTranscript(p, undefined, 'web_ui')
        }
        const isLtmOn = persObj.long_term_memory ?? true
        setPersona(persObj)
        setChannels(chanList)
        // A click during the re-fetch above owns the view; its own fetch wins.
        if (resolvedChan === activeChannelRef.current) {
          chunksRef.current = resolvedChunks
          setChunks(resolvedChunks)
        }
        setLtmOn(isLtmOn)
        // DP-498: the LTM block is a full Hindsight recall (2-7 s on a big
        // bank) and only feeds the preview row / budget bar, so it must not
        // gate the transcript. Clear the previous persona's block now and
        // fill it in when the recall lands.
        setLtmBlock(null)
        setOffline(api.usingMock())
        if (isLtmOn) loadLtmBlock(p, resolvedChan)
        // DP-487: pick up a reply still being written (reload mid-turn).
        if (!api.usingMock()) void resumeRef.current(p, resolvedChan, 'check')
      } catch {
        setBanner(UNREACHABLE)
      } finally {
        setLoading(false)
      }
    },
    [loadLtmBlock],
  )

  // initial boot
  useEffect(() => {
    ;(async () => {
      try {
      const [serverActive, list, models, templates, levels, toolList] = await Promise.all([
        api.getActivePersona(),
        api.listPersonas(),
        api.getModelList(),
        api.getChatTemplates(),
        api.getThinkingLevels(),
        api.getTools(), // persona-independent catalog, fetched once
      ])
      // Persona selection is a client preference: the engine's in-memory
      // active persona resets on restart, so localStorage is the boot
      // authority. Fall back to the server's pick when nothing is saved or
      // the saved persona no longer exists; push the saved pick back to the
      // engine so the kobold-native passthrough routes agree with the UI.
      const saved = localStorage.getItem(PERSONA_LS_KEY)
      let active = saved && list.includes(saved) ? saved : serverActive
      if (active !== serverActive) {
        try {
          await api.setActivePersona(active)
        } catch (e) {
          // Engine refused the saved pick (deleted persona, guard) — fall back
          // to its own active persona rather than desyncing UI from engine.
          console.error(e)
          active = serverActive
        }
      }
      setActivePersona(active)
      setPersonaList(list.length ? list : [active])
      setModelList(models)
      setChatTemplates(templates)
      setThinkingLevels(levels)
      setTools(toolList)
      await loadAll(active)
      } catch {
        // A mixed-success boot (one call lands, a later one fails) rethrows
        // past the mock fallback — surface it rather than white-screening.
        setBanner(UNREACHABLE)
        setLoading(false)
      }
    })()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // ---- LTM toggle re-fetch ------------------------------------------
  const toggleLtm = useCallback(async () => {
    if (!persona) return
    const next = !ltmOn
    const prevBlock = ltmBlock
    setLtmOn(next)
    try {
      if (next) {
        setLtmBlock(await api.getLtmBlock(persona.name, ''))
      } else {
        setLtmBlock(null)
      }
      await api.patchPersona(persona.name, { long_term_memory: next })
    } catch (e) {
      // roll back the optimistic flip so the UI matches the server
      console.error(e)
      setLtmOn(!next)
      setLtmBlock(prevBlock)
      setBanner('Failed to update LTM setting — reverted')
    }
  }, [ltmOn, ltmBlock, persona])

  // ---- LTM preview keyed on the composer draft (DP-257) -------------
  // The panel/token-count otherwise show an empty-query block, which the
  // backend resolves to "most recent history turn" — for a GLOBAL persona that
  // drifts across channels and rarely matches what the user is about to send.
  // As the user types we debounce-fetch the block for the real draft so the
  // preview mirrors the per-message recall the engine recomputes at submit.
  // Preview-only: the submit path still sends derpr_user_text untouched.
  const ltmPreviewTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  // DP-492: at most ONE preview recall in flight. Each is a full Hindsight
  // recall (~4.5 s on a big bank) and the debounce is 400 ms, so firing per
  // pause stacked dozens of recalls and starved the server. A draft that
  // settles while one is in flight is parked in `pending` (latest wins) and
  // sent when the current one returns. The backend also cancels a superseded
  // preview for the same persona+channel, covering other tabs/clients.
  const ltmPreviewPending = useRef<string | null>(null)
  const ltmPreviewBusy = useRef(false)
  const ltmPreviewAbort = useRef<AbortController | null>(null)
  const cancelLtmPreview = useCallback(() => {
    if (ltmPreviewTimer.current) clearTimeout(ltmPreviewTimer.current)
    ltmPreviewPending.current = null
    ltmPreviewAbort.current?.abort()
    ltmLoadAbort.current?.abort()
  }, [])
  const previewLtm = useCallback((draft: string) => {
    if (ltmPreviewTimer.current) clearTimeout(ltmPreviewTimer.current)
    const trimmed = draft.trim()
    // Blank draft → leave the existing empty-query preview in place; don't fire.
    if (!trimmed) return
    ltmPreviewTimer.current = setTimeout(() => {
      ltmLoadAbort.current?.abort() // the draft's block supersedes the load's
      ltmPreviewPending.current = trimmed
      if (ltmPreviewBusy.current) return // the running loop picks it up
      ltmPreviewBusy.current = true
      void (async () => {
        try {
          while (ltmPreviewPending.current !== null) {
            const q = ltmPreviewPending.current
            ltmPreviewPending.current = null
            const p = personaRef.current
            if (!p || !ltmOnRef.current) break
            const pName = p.name
            const chan = activeChannelRef.current
            const ctl = new AbortController()
            ltmPreviewAbort.current = ctl
            try {
              const blk = await api.getLtmBlock(pName, q, chan, ctl.signal)
              // Drop a response made stale by a cancel, an LTM-off toggle, or
              // a persona/channel switch that landed while it was in flight.
              if (
                ctl.signal.aborted ||
                !ltmOnRef.current ||
                personaRef.current?.name !== pName ||
                activeChannelRef.current !== chan
              )
                continue
              setLtmBlock(blk)
            } catch {
              /* preview-only — keep the last block on abort/supersede/failure */
            }
          }
        } finally {
          ltmPreviewBusy.current = false
          ltmPreviewAbort.current = null
        }
      })()
    }, 400)
  }, [])

  // ---- persona switch -----------------------------------------------
  const switchPersona = useCallback(
    async (name: string) => {
      const prev = activePersonaRef.current
      cancelLtmPreview()
      setActivePersona(name)
      localStorage.setItem(PERSONA_LS_KEY, name)
      try {
        await api.setActivePersona(name)
      } catch (e) {
        // Engine refused the switch (unknown persona / outage). Revert — the
        // engine still generates under the OLD persona, so advancing the UI
        // would silently log every turn to the wrong persona.
        console.error(e)
        setActivePersona(prev)
        localStorage.setItem(PERSONA_LS_KEY, prev)
        setBanner(`Persona switch failed: ${e instanceof Error ? e.message : String(e)}`)
        return
      }
      // loadAll restores the new persona's last-used channel (DP-273) and
      // reloads its channel list — no forced web_ui reset here.
      await loadAll(name)
    },
    [loadAll, cancelLtmPreview],
  )

  // ---- create a new persona (DP-231) --------------------------------
  // POST the create body, refresh the picker list, then switch to the new
  // persona so its (real) Inspector is immediately available for the rest of
  // the config (tools, samplers). Returns {ok} so the modal can keep itself
  // open and surface the engine's error (duplicate / invalid name) on failure.
  const createPersona = useCallback(
    async (
      body: Record<string, unknown>,
    ): Promise<{ ok: boolean; name?: string; error?: string }> => {
      try {
        const res = await api.createPersona(body)
        const name = res.persona.name
        const list = await api.listPersonas()
        setPersonaList(list.length ? list : [name])
        await switchPersona(name)
        return { ok: true, name }
      } catch (e) {
        return { ok: false, error: e instanceof Error ? e.message : String(e) }
      }
    },
    [switchPersona],
  )

  // ---- channel switch / create (6b) ---------------------------------
  // Switch the active channel and re-fetch the transcript scoped to it. The
  // engine honors the persona's memory_mode for isolation.
  const switchChannel = useCallback(
    async (channel: string) => {
      cancelLtmPreview()
      setActiveChannel(channel)
      activeChannelRef.current = channel
      // DP-509: blank the old channel's rows now. A long channel's fetch takes
      // seconds, and until it lands the rail showed the new channel over the
      // old channel's messages, which looked like the switch had failed.
      chunksRef.current = []
      setChunks([])
      if (persona) {
        const p = persona.name
        // Remember this persona's channel choice for next reload (DP-273).
        writePref(channelPrefKey(p), channel)
        // DP-509: drop the fetch if the user moved on before it landed, so a
        // slow (long-context) channel's transcript cannot overwrite the
        // channel clicked after it.
        await refreshTranscript(p, channel, () =>
          p === activePersonaRef.current && channel === activeChannelRef.current)
        if (channel !== activeChannelRef.current) return
        void resumeRef.current(p, channel, 'check')
        if (ltmOn) loadLtmBlock(p, channel)
      }
    },
    [persona, ltmOn, refreshTranscript, cancelLtmPreview, loadLtmBlock],
  )

  useEffect(() => {
    switchChannelRef.current = switchChannel
  }, [switchChannel])
  const channelsMerged = channelsMerge(persona)

  // "+ new channel" — just point the active channel at a fresh tag. No row
  // exists yet, so the transcript comes back empty; the channel materializes
  // in the DB (and the channel list) on the first submit.
  const newChannel = useCallback(
    async (rawName?: string) => {
      const base = (rawName || '').trim() || `web_ui_${Date.now().toString(36)}`
      const tag = base.startsWith('web_ui') ? base : `web_ui_${base}`
      await switchChannel(tag)
    },
    [switchChannel],
  )

  // Shared SSE handler set for any turn-producing stream (`/v1/chat/completions`
  // and the `/confirm` resume — same wire protocol). A `derpr-confirm` frame
  // puts the proposed write's approve/deny bar on the live row at once
  // (DP-528); after [DONE] the `/transcript` re-sync owns it as a trailing
  // ephemeral chunk, and the live bar is hidden once that chunk is on screen.
  // A CHAINED confirm (approve → another parked write) arrives the same way
  // with a fresh token. `confirmBatch` is the tokens a `/confirm` stream sent.
  const buildHandlers = useCallback(
    (personaName: string, channel: string, sentText?: string, confirmBatch?: string[]) => ({
      onToken: (delta: string) => {
        tokenBufRef.current += delta
        scheduleFlush()
      },
      onReasoning: (delta: string) => {
        reasoningBufRef.current += delta
        scheduleFlush()
      },
      onToolStart: (f: ToolStartFrame) => {
        // The thinking streamed since the last call belongs to this one
        // (DP-437): move it onto the card so it renders above it, and let
        // `reasoning` collect the next step's. The text streamed beside the
        // call is that step's prose (DP-440), not the start of the reply.
        flushTokens()
        setStream((s) => ({
          ...s,
          reasoning: null,
          text: '',
          tools: [
            ...s.tools,
            {
              call_id: f.call_id,
              group_id: f.group_id,
              tool_name: f.tool_name,
              arguments: f.arguments,
              result: null,
              error: null,
              reasoning: s.reasoning,
              prose: s.text.trim() || null,
            },
          ],
        }))
      },
      onConfirm: (f: ConfirmFrame) => {
        // The step's thinking and prose belong to this proposal, as they do to
        // a tool card (onToolStart) — left in place, the next card claims them.
        flushTokens()
        setStream((s) =>
          s.confirms.some((c) => c.token === f.token)
            ? s // a re-attach replays from frame 0
            : {
                ...s,
                reasoning: null,
                text: '',
                confirms: [
                  ...s.confirms,
                  { ...f, at: s.tools.length, reasoning: s.reasoning, prose: s.text.trim() || null },
                ],
              },
        )
      },
      onToolResult: (f: ToolResultFrame) =>
        setStream((s) => ({
          ...s,
          tools: s.tools.map((t) =>
            t.call_id === f.call_id
              ? { ...t, result: f.result, error: f.error }
              : t,
          ),
        })),
      onRun: (r: TurnRunInfo) => {
        runIdRef.current = r.run_id
      },
      // DP-487: the connection died, the turn did not — pick it back up.
      onDrop: () => {
        void resumeRef.current(personaName, channel, 'drop')
      },
      // DP-487: this conversation already has a turn running (another device,
      // or this page lost track of it). Nothing was written: hand the typed
      // text back and show the running turn instead.
      onBusy: () => {
        if (sentText) setRestoredDraft((d) => ({ text: sentText, seq: (d?.seq ?? 0) + 1 }))
        if (confirmBatch) setConfirmQueue(rearm(confirmBatch))
        void resumeRef.current(personaName, channel, 'busy')
      },
      onReplayGone: () => {
        streamingRef.current = false
        runIdRef.current = null
        abortRef.current = null
        resetTokenBuf()
        setStream({ ...EMPTY_STREAM })
        setConfirmQueue(dropResolving)
        setBanner(REPLAY_GONE)
        void refreshTranscript(personaName, channel)
      },
      onIdFrame: (f: DerprIdFrame) => {
        idFrameRef.current = f
        setStream((s) => ({ ...s, responseType: f.response_type }))
      },
      onError: (msg: string) => {
        flushTokens() // surface any tail tokens before the error treatment
        streamingRef.current = false
        runIdRef.current = null
        abortRef.current = null
        // A failed CONFIRM resume must re-arm the approve/deny bar — onDone
        // never fires on this path, and leaving its decisions marked resolving
        // keeps the bars permanently disabled ("resolving…") until a reload.
        setConfirmQueue(dropResolving)
        setStream((s) => ({ ...s, active: false, errored: true, errorMsg: msg }))
        resyncBeforeSendRef.current = true
      },
      onDone: async () => {
        flushTokens()
        streamingRef.current = false
        runIdRef.current = null
        // Authoritative re-sync: the id-frame is an optimization only. The
        // re-fetch surfaces a newly-persisted row, or the trailing ephemeral
        // chunk when the turn (or a chained confirm) parked again — but ONLY
        // if the view still matches what the turn was SENT under (captured at
        // stream start). If the user switched persona or channel mid-stream,
        // the result is stale: writing it would overwrite the transcript and
        // channel rail the new view just loaded, so drop it.
        const stale =
          personaName !== activePersonaRef.current ||
          channel !== activeChannelRef.current
        if (stale) {
          // DP-528: a batch answered from this view for another channel's
          // parks — re-sync what is on screen so its answered bars go away.
          if (confirmBatch && personaName === activePersonaRef.current)
            void refreshTranscript(personaName, activeChannelRef.current, () =>
              personaName === activePersonaRef.current)
        } else {
          // A first turn on a brand-new channel materializes it in the DB;
          // reload the channel list so it appears in the rail. Skipped when the
          // channel is already in the rail — the list only changes when a new
          // channel materializes, and the fetch is a full-history DISTINCT scan.
          const known = channelsRef.current.some((g) =>
            g.items.some((it) => it.channel === channel),
          )
          await Promise.all([
            // DP-509: the switch can also land during this await.
            refreshTranscript(personaName, channel, () =>
              personaName === activePersonaRef.current
              && channel === activeChannelRef.current),
            known ? Promise.resolve() : refreshChannels(personaName),
          ])
        }
        setStream((s) => {
          // A stale turn's row belongs to the old view — clear everything.
          if (stale) return { ...EMPTY_STREAM }
          // The re-fetch above already surfaced the persisted user row, so the
          // optimistic echo must clear even on the kept-visible error/abort
          // treatments — otherwise the turn renders twice.
          if (s.errored) return { ...s, active: false, userText: null }
          if (s.aborted) return { ...s, active: false, userText: null }
          return { ...EMPTY_STREAM }
        })
        if (!stale && idFrameRef.current?.response_type === 'REACTION')
          setQueuedNotice({ persona: personaName, channel })
        setConfirmQueue(dropResolving)
        abortRef.current = null
        // DP-523: a memory-mode change made while this turn streamed.
        pinMergedChannel(personaRef.current)
      },
      // DP-447: refused before anything was written — show the conversation
      // as it really is and hand a typed message back to the composer.
      onStale: () => {
        streamingRef.current = false
        runIdRef.current = null
        abortRef.current = null
        resetTokenBuf()
        setStream({ ...EMPTY_STREAM })
        setConfirmQueue(confirmBatch ? rearm(confirmBatch) : dropResolving)
        setBanner(STALE_BANNER)
        if (sentText) setRestoredDraft((d) => ({ text: sentText, seq: (d?.seq ?? 0) + 1 }))
        void refreshTranscript(personaName, channel, () =>
          personaName === activePersonaRef.current && channel === activeChannelRef.current)
      },
    }),
    [refreshTranscript, refreshChannels, flushTokens, scheduleFlush, resetTokenBuf,
      pinMergedChannel],
  )

  // ---- re-attach to a running turn (DP-487) --------------------------
  // A turn runs on the server whether or not anyone is connected. This finds
  // the one running in a view and follows it: the transcript re-sync shows
  // what it already saved (its user row), and the replay from frame 0 rebuilds
  // the live row — tool cards, thinking, text — then keeps streaming.
  const resumeTurn = useCallback(
    async (p: string, ch: string, mode: ResumeMode) => {
      // A routine check never disturbs a turn this page is already showing.
      if (mode === 'check' && streamingRef.current) return
      const seq = ++resumeSeqRef.current
      const current = () => p === activePersonaRef.current && ch === activeChannelRef.current
      let run: TurnRunInfo | null
      try {
        run = await api.getActiveTurn(p, ch)
      } catch {
        // Still offline (the phone is waking up): try again on the next
        // focus / online event. The live row stays as it was.
        if (mode !== 'check' && seq === resumeSeqRef.current) pendingResumeRef.current = { p, ch }
        return
      }
      // A newer resume or a stop owns the state now.
      if (seq !== resumeSeqRef.current) return
      if (mode !== 'check') pendingResumeRef.current = null
      // A send or another resume started while this one was asking.
      if (mode === 'check' && streamingRef.current) return
      if (!current()) {
        // The view moved on; the turn is the old view's business now.
        if (mode !== 'check') {
          streamingRef.current = false
          runIdRef.current = null
          resetTokenBuf()
          setStream({ ...EMPTY_STREAM })
          setConfirmQueue(dropResolving)
        }
        return
      }
      if (!run) {
        if (mode === 'check') return
        // It finished while this page was away — it is in the transcript.
        abortRef.current?.abort()
        abortRef.current = null
        streamingRef.current = false
        runIdRef.current = null
        resetTokenBuf()
        await refreshTranscript(p, ch)
        setStream({ ...EMPTY_STREAM })
        setConfirmQueue(dropResolving)
        return
      }
      abortRef.current?.abort() // the dead connection, if any
      streamingRef.current = true
      // Another page's turn, or one this page no longer tracks: the text sent
      // last is not its text, so a stop must not hand it back (DP-476).
      if (run.run_id !== runIdRef.current) inflightTextRef.current = null
      runIdRef.current = run.run_id
      idFrameRef.current = null
      resetTokenBuf()
      setBanner(null)
      const cs = (await refreshTranscript(p, ch, current)) ?? chunksRef.current
      // Stopped, or superseded by a newer resume, while the transcript loaded.
      if (seq !== resumeSeqRef.current || runIdRef.current !== run.run_id) return
      if (!current()) {
        streamingRef.current = false
        runIdRef.current = null
        resetTokenBuf()
        setStream({ ...EMPTY_STREAM })
        setConfirmQueue(dropResolving)
        return
      }
      // A continue grows its row in place: seed with what the row holds, as
      // sendTurn does — the replay carries only what the continue added.
      const row =
        run.continue_id != null ? cs.find((c) => c.interaction_id === run.continue_id) : undefined
      setStream({
        ...EMPTY_STREAM,
        active: true,
        text: row?.content ?? '',
        reasoning: row?.reasoning ?? null,
        continuingId: row ? run.continue_id : null,
      })
      abortRef.current = attachTurn(run.run_id, 0, buildHandlers(p, ch))
    },
    [buildHandlers, refreshTranscript, resetTokenBuf],
  )
  useEffect(() => {
    resumeRef.current = resumeTurn
  }, [resumeTurn])

  // ---- send a chat turn ---------------------------------------------
  const sendTurn = useCallback(
    async (text: string, retry = false, cont?: { thinkOpen?: boolean }) => {
      if (!persona) return
      // One stream at a time: a second send/regen while one is in flight would
      // interleave both streams' frames into the shared stream state and leak
      // the first abort handle.
      if (streamingRef.current) return
      const trimmed = text.trim()
      if (!trimmed && !retry && !cont) return

      // dev command path
      if (!cont && trimmed.startsWith('/')) {
        try {
          const resp = await api.devCommand(persona.name, trimmed)
          setDevRow({
            command: trimmed,
            response: resp.response,
            mutated: Boolean(resp.mutated),
          })
          if (resp.mutated) await refreshPersona(persona.name)
          await refreshTranscript(persona.name, activeChannel)
        } catch (e) {
          // Engine down: without this the command silently does nothing
          // (unhandled rejection, no UI feedback).
          console.error(e)
          setBanner('Dev command failed — engine unreachable')
        }
        return
      }

      setBanner(null)
      setQueuedNotice(null)
      idFrameRef.current = null
      streamingRef.current = true
      resetTokenBuf()
      if (resyncBeforeSendRef.current) {
        resyncBeforeSendRef.current = false
        await refreshTranscript(persona.name, activeChannel)
      }
      const shown = chunksRef.current
      const continued = cont ? shown[shown.length - 1] : null
      if (cont && (continued?.role !== 'assistant' || continued.interaction_id == null)) {
        // The re-sync showed the conversation no longer ends on a reply.
        streamingRef.current = false
        return
      }
      if (continued) {
        // DP-447: the row grows in place — seed the stream with what it holds.
        setStream({
          ...EMPTY_STREAM,
          active: true,
          text: continued.content,
          reasoning: continued.reasoning ?? null,
          continuingId: continued.interaction_id,
        })
      } else {
        // Echo the user turn immediately; a retry replays the last persisted
        // user turn, so it gets no new echo.
        setStream({ ...EMPTY_STREAM, active: true, userText: retry ? null : trimmed })
      }

      const runId = newRunId()
      runIdRef.current = runId
      const handle = streamChat(
        {
          derpr_run_id: runId,
          derpr_user_text: retry && !trimmed ? text : trimmed,
          derpr_retry: retry,
          derpr_continue: cont ? true : undefined,
          derpr_think_open: cont?.thinkOpen,
          derpr_continue_id: continued?.interaction_id ?? undefined,
          derpr_retry_id: retry ? retryTargetId(shown) ?? undefined : undefined,
          derpr_expected_last_id: lastPersistedId(shown),
          model: persona.name,
          channel: activeChannel,
          // null = persona leaves it unset; omit so the engine uses its own
          // default rather than forwarding a literal null.
          temperature: persona.temperature ?? undefined,
          top_p: persona.top_p ?? undefined,
          top_k: persona.top_k ?? undefined,
          max_tokens: persona.max_tokens,
          rep_pen: persona.kobold_extras.rep_pen,
          min_p: persona.kobold_extras.min_p,
          tfs: persona.kobold_extras.tfs,
        },
        buildHandlers(persona.name, activeChannel, retry || cont ? undefined : trimmed),
      )
      inflightTextRef.current = retry || cont ? null : trimmed
      abortRef.current = handle
    },
    [persona, activeChannel, refreshTranscript, refreshPersona, buildHandlers, resetTokenBuf],
  )

  // ---- continue (DP-447) ---------------------------------------------
  // Extend the trailing assistant reply in place. `thinkOpen` comes from a raw
  // edit that just ran; otherwise a row this page saw closed is said closed.
  const continueTurn = useCallback(
    async (thinkOpen?: boolean) => {
      const shown = chunksRef.current
      const id = shown[shown.length - 1]?.interaction_id
      const closed = id != null && thinkClosedRef.current.has(id)
      await sendTurn('', false, { thinkOpen: thinkOpen ?? (closed ? false : undefined) })
    },
    [sendTurn],
  )

  // ---- resolve parked CONFIRM writes (6a, DP-528) ---------------------
  // A click records the answer by token; clicking the same answer again takes
  // it back. Nothing is sent while a stream runs: the conversation has one
  // turn at a time, and the park a live bar shows is not answerable until the
  // turn that proposed it is saved. `flushConfirms` sends every queued answer
  // as ONE POST /confirm the moment no stream is running, which the engine
  // settles as one batch with one continuation. On [DONE] the /transcript
  // re-sync turns answered ephemeral chunks into persisted rows (or drops
  // them); a chained write re-parks as a fresh ephemeral chunk.
  const resolveConfirm = useCallback(
    (token: string, approved: boolean) => {
      if (!persona) return
      const name = persona.name
      // A transcript bar may be another channel's park; a live bar is always
      // the viewed channel's (one stream, in this view).
      const channel =
        chunksRef.current.find((c) => c.ephemeral_chunk_id === token)?.channel ||
        activeChannelRef.current
      setConfirmQueue((q) => {
        const cur = q[token]
        if (cur?.resolving) return q
        const next = { ...q }
        if (cur && cur.approved === approved) delete next[token]
        else next[token] = { approved, resolving: false, persona: name, channel }
        return next
      })
    },
    [persona],
  )

  const flushConfirms = useCallback(() => {
    if (!persona || streamingRef.current || cancellingRef.current) return
    // Another persona's answers wait, kept, until that persona is viewed again
    // — its tokens are another conversation's and cannot be sent from here.
    const queued = Object.entries(confirmQueueRef.current).filter(
      ([, e]) => !e.resolving && e.persona === persona.name,
    )
    if (!queued.length) return
    // One batch per channel: the continuation answers in the parks' channel,
    // so that is where the run is filed and re-synced. The viewed one first.
    const viewed = activeChannelRef.current
    const channel = queued.some(([, e]) => e.channel === viewed) ? viewed : queued[0][1].channel
    const mine = queued.filter(([, e]) => e.channel === channel)
    const tokens = mine.map(([t]) => t)
    setConfirmQueue((q) => {
      const next = { ...q }
      for (const t of tokens) if (next[t]) next[t] = { ...next[t], resolving: true }
      return next
    })
    setBanner(null)
    idFrameRef.current = null
    streamingRef.current = true
    resetTokenBuf()
    setStream({ ...EMPTY_STREAM, active: true })
    inflightTextRef.current = null
    const runId = newRunId()
    runIdRef.current = runId
    abortRef.current = streamConfirm(
      persona.name,
      mine.map(([token, e]) => ({ token, approved: e.approved })),
      buildHandlers(persona.name, channel, undefined, tokens),
      channel,
      runId,
    )
  }, [persona, buildHandlers, resetTokenBuf])

  // Send queued answers whenever the conversation is free: straight away for
  // a click on an idle page, else as soon as the running reply ends. Not over
  // a failed or stopped reply — the flush would replace that row before the
  // operator read it; they go once it is dismissed or the next reply ends.
  const held = stream.errored || stream.aborted
  useEffect(() => {
    if (!stream.active && !held && !cancelling) flushConfirms()
  }, [confirmQueue, stream.active, held, cancelling, flushConfirms])

  const stopTurn = useCallback(async () => {
    // DP-487: a turn outlives its connection, so dropping the SSE no longer
    // stops it — POST /v1/chat/cancel does, below. The SSE is still closed
    // here so no more frames land on the stopped row.
    abortRef.current?.abort()
    abortRef.current = null
    const runId = runIdRef.current
    runIdRef.current = null
    pendingResumeRef.current = null
    resumeSeqRef.current += 1 // a resume in flight must not re-attach the stopped turn
    streamingRef.current = false
    const sentText = inflightTextRef.current
    inflightTextRef.current = null
    flushTokens() // keep the partial text visible on the aborted row
    // The re-fetch below surfaces the persisted user row — drop the echo.
    // active:false is essential — Conversation passes stream.active as the
    // Composer `streaming` prop, so omitting it leaves the composer stuck on
    // the "■ stop" button and the StreamRow cursor blinking forever.
    setStream((s) => ({ ...s, active: false, aborted: true, userText: null }))
    // An aborted CONFIRM resume never reaches onDone — re-arm the bar.
    setConfirmQueue(dropResolving)
    // The stopped turn's rows are in the DB but not on screen until a
    // re-sync — make sure the next send does one first.
    resyncBeforeSendRef.current = true
    // The view and the rows on screen at the stop — captured before the
    // cancel's await, which a focus re-sync or a channel switch could land in.
    const channel = activeChannelRef.current
    const newest = chunksRef.current.reduce((m, c) => Math.max(m, c.interaction_id ?? -1), -1)
    // DP-487: returns once the engine has saved the stopped turn, so the
    // first re-sync below normally finds it. A stop that beat the turn to the
    // server is remembered there and the turn never starts (nothing written).
    if (runId) {
      try {
        await api.cancelTurn(runId)
      } catch {
        // Engine unreachable: the re-syncs below show whatever was saved.
      }
    }
    if (!persona) return
    // DP-444: when a re-sync shows an assistant row newer than anything on
    // screen before the stop, that row IS the stopped turn: drop the live row, or the turn
    // renders twice. Checked twice, briefly apart; a slower commit leaves the
    // live row up until dismissed or the next send, which both re-sync. A
    // retry overwrites its row in place (no newer id), so it keeps the live row.
    const name = persona.name
    // A new turn or a view switch since the stop owns the state now — checked
    // again once each fetch lands, so a stale transcript is never applied.
    const current = () =>
      !streamingRef.current &&
      name === activePersonaRef.current &&
      channel === activeChannelRef.current
    for (const delayMs of [0, 800]) {
      if (delayMs) await new Promise((r) => setTimeout(r, delayMs))
      if (!current()) return
      const cs = await refreshTranscript(name, channel, current)
      // Unreachable: whether the user row saved is unknown — keep the text.
      if (!cs) {
        if (!current()) return
        break
      }
      // The stopped turn's row also follows its own user row (persisted before
      // generation), so an older stopped turn whose row landed late is not
      // taken for this one.
      const floor = cs.reduce(
        (m, c) => (c.role === 'user' ? Math.max(m, c.interaction_id ?? -1) : m),
        newest,
      )
      if (cs.some((c) => c.role === 'assistant' && (c.interaction_id ?? -1) > floor)) {
        resetTokenBuf()
        setStream(EMPTY_STREAM)
        return
      }
      if (floor > newest) return // the user row landed; the transcript shows it
    }
    // DP-476: no re-sync shows the user row — the stop beat the engine's save
    // (or the engine is unreachable). Hand the text back rather than lose it.
    if (sentText) setRestoredDraft((d) => ({ text: sentText, seq: (d?.seq ?? 0) + 1 }))
  }, [persona, flushTokens, resetTokenBuf, refreshTranscript])
  const abortTurn = useCallback(async () => {
    cancellingRef.current = true
    setCancelling(true)
    try {
      await stopTurn()
    } finally {
      cancellingRef.current = false
      setCancelling(false)
    }
  }, [stopTurn])

  // Dismiss re-syncs: an errored turn skips the onDone re-fetch, so the user
  // turn (persisted before generation) is only in the DB — surface it.
  const dismissStream = useCallback(() => {
    streamingRef.current = false
    setConfirmQueue(dropResolving)
    resetTokenBuf()
    setStream(EMPTY_STREAM)
    if (persona) void refreshTranscript(persona.name, activeChannelRef.current)
  }, [persona, refreshTranscript, resetTokenBuf])
  const dismissDevRow = useCallback(() => setDevRow(null), [])
  const dismissQueuedNotice = useCallback(() => setQueuedNotice(null), [])

  // ---- regenerate ----------------------------------------------------
  const regen = useCallback(async () => {
    // Retry archives the prior assistant row + makes a new version.
    await sendTurn(' ', true) // non-empty placeholder; engine uses last user turn
  }, [sendTurn])

  // ---- row mutations -------------------------------------------------
  const editRow = useCallback(
    async (id: number, content: string, rawThink = false): Promise<boolean> => {
      // Callers are fire-and-forget (the row editor has already closed), so a
      // rejection here would otherwise vanish — the user believes the edit
      // persisted while the DB still holds the old content.
      try {
        await api.patchInteraction(id, content, rawThink)
      } catch (e) {
        console.error(e)
        setBanner('Edit failed — row unchanged')
        return false
      }
      if (rawThink) {
        if (rawThinkState(content) === 'closed-empty') thinkClosedRef.current.add(id)
        else thinkClosedRef.current.delete(id)
      }
      if (persona) await refreshTranscript(persona.name, activeChannelRef.current)
      return true
    },
    [persona, refreshTranscript],
  )

  const deleteRow = useCallback(
    async (id: number) => {
      try {
        await api.deleteInteraction(id)
      } catch (e) {
        console.error(e)
        setBanner('Delete failed — row unchanged')
        return
      }
      if (persona) await refreshTranscript(persona.name, activeChannelRef.current)
    },
    [persona, refreshTranscript],
  )

  // ---- persona inspector edits (S4) ---------------------------------
  // Two mutation channels: PATCH /persona for the fields the adapter accepts
  // (prompt, model_name, samplers, memory_mode, …) and dev_command for the ones
  // it doesn't (thinking_level, tools, tool_policy). savePersona runs the PATCH,
  // then any dev_commands, then a single authoritative refetch. Rejections from
  // the PATCH are returned so the inspector can surface them.
  const savePersona = useCallback(
    async (
      patchBody: Record<string, unknown>,
      devCommands: string[] = [],
    ): Promise<PatchPersonaResult> => {
      let result: PatchPersonaResult = {
        result: 'success',
        rejected_fields: [],
        unknown_fields: [],
      }
      if (!persona) return result
      if (Object.keys(patchBody).length) {
        try {
          result = await api.patchPersona(persona.name, patchBody)
        } catch (e) {
          console.error(e)
          setBanner('Persona save failed')
          return { result: 'error', rejected_fields: [], unknown_fields: [] }
        }
      }
      for (const cmd of devCommands) {
        await api.devCommand(persona.name, cmd)
      }
      await refreshPersona(persona.name)
      return result
    },
    [persona, refreshPersona],
  )

  // Tools tab toggles route through `set tools …` (the DP-120 dev_command path),
  // since enabled_tools is not a PATCH key. Returns the response so the pane can
  // surface an insecure-composition warning. Refreshes persona on mutation.
  const runToolsCommand = useCallback(
    async (command: string): Promise<DevCommandResponse> => {
      if (!persona) return { response: 'no persona', mutated: false }
      const resp = await api.devCommand(persona.name, command)
      if (resp.mutated) await refreshPersona(persona.name)
      return resp
    },
    [persona, refreshPersona],
  )

  // ---- assemble dry-run (S5 Raw-req parity inspector) ---------------
  // Fetch the exact request the engine would send for the active persona,
  // optionally previewing a hypothetical new user turn (`message`). Keyed on
  // the active persona so switching personas re-derives it.
  const fetchAssembled = useCallback(
    async (message = '') => {
      if (!persona) return
      try {
        const a = await api.getAssembled(persona.name, message)
        setAssembled(a)
        setOffline(api.usingMock())
      } catch {
        setBanner(UNREACHABLE)
      }
    },
    [persona],
  )

  return {
    // state
    activePersona,
    personaList,
    modelList,
    chatTemplates,
    thinkingLevels,
    persona,
    tools,
    channels,
    activeChannel,
    channelsMerged,
    chunks,
    ltmBlock,
    ltmOn,
    viewMode,
    offline,
    loading,
    stream,
    confirmQueue,
    devRow,
    queuedNotice:
      queuedNotice?.persona === activePersona && queuedNotice.channel === activeChannel
        ? queuedNotice
        : null,
    banner,
    alarms,
    assembled,
    // actions
    dismissAlarm,
    fetchAssembled,
    setViewMode,
    toggleLtm,
    previewLtm,
    switchPersona,
    createPersona,
    switchChannel,
    newChannel,
    resolveConfirm,
    sendTurn,
    abortTurn,
    dismissStream,
    dismissDevRow,
    dismissQueuedNotice,
    regen,
    continueTurn,
    restoredDraft,
    editRow,
    deleteRow,
    savePersona,
    runToolsCommand,
    refreshTranscript,
  }
}

export type PortalStore = ReturnType<typeof usePortalStore>
