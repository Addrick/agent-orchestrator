/* ============================================================
   API client — the ONLY module that talks to the engine adapter.
   Live-first: every call hits the real endpoint; if the engine is
   unreachable (no backend during build/dev), it falls back to the
   mock fixtures so the UI renders. `usingMock()` reflects the last
   outcome so the chrome can surface an "offline / mock" indicator.

   Single-user, single-channel: user_identifier="portal", channel="web_ui".
   Chunks are addressed by id, never by array index.
   ============================================================ */
import {
  MOCK_PERSONA,
  MOCK_TOOLS,
  MOCK_SKILLS,
  MOCK_CHANNELS,
  MOCK_LTM_BLOCK,
  MOCK_TRANSCRIPT,
  MOCK_VERSIONS_1042,
  MOCK_ASSEMBLED,
} from './mock'
import { withAuth } from './control_token'
import type {
  Persona,
  ToolDef,
  ChannelGroup,
  ChannelItem,
  ChannelRow,
  ChannelSource,
  Chunk,
  TranscriptResponse,
  ToolsCatalog,
  Skill,
  SkillSource,
  LtmBlockResponse,
  PatchPersonaResult,
  CreatePersonaResult,
  VersionsResponse,
  DevCommandResponse,
  AssembledRequest,
  MemoryBank,
  MemoryDocumentList,
  MemoryOperationList,
  MemoryRebuildState,
  UploadResult,
  InferenceServers,
  KoboldPerf,
  KoboldPrefill,
  LocalBackendState,
  InfraStatus,
  InfraAction,
  InfraActionResult,
  InfraLookup,
  TurnRunInfo,
} from '../types/contracts'

// Same-origin in production (served under /derpr by the adapter); the dev
// server proxies /api and /v1 to :5003 (see vite.config.ts).
const BASE = ''

let _usingMock = false
// Whether ANY live call has succeeded this session. Mock fixtures are a
// build/dev affordance for when no engine exists at all; once the engine has
// answered, a failure is a real outage and must NOT be papered over with fake
// data — liveOr rethrows so callers keep the last real state.
let _liveSeen = false
export const usingMock = () => _usingMock

async function getJSON<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(BASE + path, { headers: { Accept: 'application/json' }, signal })
  // Any HTTP response proves an engine is answering: from here on a failure is
  // a real outage/error, never a "no backend" dev session — so liveOr must
  // rethrow rather than silently mixing mock fixtures into a live session
  // (e.g. a transient 500 on one boot call racing the other boot fetches).
  _liveSeen = true
  if (!r.ok) throw new Error(`${path} → ${r.status}`)
  return (await r.json()) as T
}

// A read whose input is too big for a URL (DP-500): same semantics as getJSON,
// carried in a JSON body. The server allowlists these POSTs as data plane.
async function postReadJSON<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const r = await fetch(BASE + path, {
    method: 'POST',
    headers: { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  _liveSeen = true
  if (!r.ok) throw new Error(`${path} → ${r.status}`)
  return (await r.json()) as T
}

async function liveOr<T>(live: () => Promise<T>, mock: () => T): Promise<T> {
  try {
    const v = await live()
    _usingMock = false
    _liveSeen = true
    return v
  } catch (e) {
    if (_liveSeen) throw e
    _usingMock = true
    return mock()
  }
}

// ---- persona / model -------------------------------------------------
export function getPersona(name: string): Promise<Persona> {
  return liveOr(
    () => getJSON<Persona>(`/api/v1/persona/${encodeURIComponent(name)}`),
    () => MOCK_PERSONA,
  )
}

// Persona list for the picker. Personas come from /v1/models (OpenAI-style
// data[].id), NOT /api/v1/models/list — the latter returns the LLM model
// catalog (gpt-4o, claude-*, …), which would wrongly fill the picker with
// ~150 model ids. The mock fallback returns persona-ish names.
export function listPersonas(): Promise<string[]> {
  return liveOr(
    async () =>
      (await getJSON<{ data: { id: string }[] }>(`/v1/models`)).data.map((m) => m.id),
    () => [MOCK_PERSONA.name, 'gemini', 'claude'],
  )
}

// The LLM model catalog (for a future model dropdown, S4). Distinct from the
// persona list above.
export function getModelList(): Promise<string[]> {
  return liveOr(
    async () => (await getJSON<{ models: string[] }>(`/api/v1/models/list`)).models,
    () => ['gpt-4o-mini', 'gemini-2.5-flash', 'claude-sonnet-4-5-20250929'],
  )
}

// The instruct presets a persona may name (the engine's
// CHAT_TEMPLATE_THINKING keys; since DP-417 only their thinking switch is
// used), for the persona inspector's chat_template dropdown. Fetched rather
// than hardcoded so the UI never drifts from the engine (DP-140). Mock mirrors
// the engine's current set.
export function getChatTemplates(): Promise<string[]> {
  return liveOr(
    async () => (await getJSON<{ templates: string[] }>(`/api/v1/chat_templates`)).templates,
    () => [
      'alpaca', 'chatml', 'chatml-nothink', 'gemma', 'gemma4-e-nothink',
      'gemma4-nothink', 'gemma4-think', 'llama2', 'llama3', 'llama4',
    ],
  )
}

// The values a persona's thinking_level may hold (the engine's
// generation_params.THINKING_LEVELS, off → most), for the inspector's
// dropdown (DP-552). Fetched for the same reason as the templates above.
export function getThinkingLevels(): Promise<string[]> {
  return liveOr(
    async () => (await getJSON<{ levels: string[] }>(`/api/v1/thinking_levels`)).levels,
    () => ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'],
  )
}

export function getActivePersona(): Promise<string> {
  return liveOr(
    async () => (await getJSON<{ result: string }>(`/api/v1/model`)).result,
    () => MOCK_PERSONA.name,
  )
}

export async function setActivePersona(name: string): Promise<void> {
  let r: Response
  try {
    r = await fetch(`${BASE}/api/v1/model`, {
      method: 'PUT',
      headers: withAuth({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ model: name }),
    })
  } catch (e) {
    // No engine at all is tolerable only in a pure-mock (build/dev) session.
    if (!_liveSeen) {
      _usingMock = true
      return
    }
    throw e
  }
  _usingMock = false
  _liveSeen = true
  // The adapter answers an unknown persona with HTTP 200 + {error}: without
  // this check a failed switch is invisible and every subsequent turn is
  // generated and logged under the OLD persona while the UI shows the new one.
  const j = (await r.json().catch(() => ({}))) as { error?: string }
  if (!r.ok || j.error) throw new Error(j.error || `set persona → ${r.status}`)
}

// Create a new user persona (POST /api/v1/personas). Body carries `name` plus
// any PATCH-able field (prompt, model_name, memory_mode, samplers…). NOT routed
// through liveOr: creation must hit the real engine — a mock "success" would
// lie. The engine echoes the created persona (same shape as GET) so the caller
// can switch straight to it. On a 4xx the engine's {error} message is rethrown.
export async function createPersona(
  body: Record<string, unknown>,
): Promise<CreatePersonaResult> {
  const r = await fetch(`${BASE}/api/v1/personas`, {
    method: 'POST',
    headers: withAuth({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
  })
  if (!r.ok) {
    let msg = `create persona → ${r.status}`
    try {
      const j = (await r.json()) as { error?: string }
      if (j?.error) msg = j.error
    } catch {
      /* non-JSON body — keep the status message */
    }
    throw new Error(msg)
  }
  return (await r.json()) as CreatePersonaResult
}

export async function patchPersona(
  name: string,
  body: Record<string, unknown>,
): Promise<PatchPersonaResult> {
  const r = await fetch(`${BASE}/api/v1/persona/${encodeURIComponent(name)}`, {
    method: 'PATCH',
    headers: withAuth({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(body),
  })
  if (!r.ok) throw new Error(`patch persona → ${r.status}`)
  return (await r.json()) as PatchPersonaResult
}

// ---- tools -----------------------------------------------------------
export function getTools(): Promise<ToolDef[]> {
  return liveOr(
    async () => (await getJSON<ToolsCatalog>(`/api/v1/tools/catalog`)).tools,
    () => MOCK_TOOLS,
  )
}

// ---- channels --------------------------------------------------------
// GET /api/v1/channels (DP-136 6b) returns the distinct channels seen in
// history for the active persona, each with a derived source tag. We group
// them by source for the channel rail. The engine always includes a synthetic
// `web_ui` row so a fresh persona still offers a default channel.
const SOURCE_LABEL: Record<ChannelSource, string> = {
  web: 'Web UI',
  dsc: 'Discord',
  zmd: 'Zammad',
  gml: 'Gmail',
  tsk: 'codr tickets',
}

export function getChannels(activePersona: string): Promise<ChannelGroup[]> {
  return liveOr(
    async () => {
      const { channels } = await getJSON<{ channels: ChannelRow[] }>(
        `/api/v1/channels?persona=${encodeURIComponent(activePersona)}`,
      )
      const bySource = new Map<ChannelSource, ChannelItem[]>()
      for (const c of channels) {
        const src = (c.source || 'web') as ChannelSource
        const item: ChannelItem = {
          id: `${c.channel}:${c.server_id ?? ''}`,
          channel: c.channel,
          label: c.label || c.channel,
          source: src,
          preview: c.count ? `${c.count} msgs` : 'no history yet',
          lastTs: c.last_ts,
        }
        const list = bySource.get(src) ?? []
        list.push(item)
        bySource.set(src, list)
      }
      const order: ChannelSource[] = ['web', 'tsk', 'dsc', 'zmd', 'gml']
      return order
        .filter((s) => bySource.has(s))
        .map((s) => ({ group: SOURCE_LABEL[s], items: bySource.get(s)! }))
    },
    () => MOCK_CHANNELS,
  )
}

// ---- transcript ------------------------------------------------------
// `channel` (DP-136 6b) scopes the transcript; the engine honors the persona's
// memory_mode (CHANNEL isolates, GLOBAL merges). Omitting it keeps the legacy
// global-history view.
export function getTranscript(
  persona: string,
  maxTurns?: number,
  channel?: string,
): Promise<Chunk[]> {
  const qs = new URLSearchParams()
  if (maxTurns) qs.set('max_turns', String(maxTurns))
  if (channel) qs.set('channel', channel)
  const q = qs.toString() ? `?${qs}` : ''
  return liveOr(
    async () =>
      (await getJSON<TranscriptResponse>(
        `/api/v1/session/${encodeURIComponent(persona)}/transcript${q}`,
      )).chunks,
    () => MOCK_TRANSCRIPT.map((c) => ({ ...c })),
  )
}

// ---- running turns (DP-487) ------------------------------------------
// A turn outlives its connection; these find the one running in a view (to
// re-attach after sleep or reload) and stop it (the stop button).
export async function getActiveTurn(persona: string, channel: string): Promise<TurnRunInfo | null> {
  const qs = new URLSearchParams({ channel })
  const r = await fetch(`${BASE}/api/v1/session/${encodeURIComponent(persona)}/active_turn?${qs}`, {
    headers: { Accept: 'application/json' },
  })
  if (!r.ok) throw new Error(`active_turn → ${r.status}`)
  return ((await r.json()) as { run: TurnRunInfo | null }).run
}

export async function cancelTurn(runId: string): Promise<boolean> {
  const r = await fetch(`${BASE}/v1/chat/cancel`, {
    method: 'POST',
    headers: withAuth({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ run_id: runId }),
  })
  if (!r.ok) throw new Error(`cancel → ${r.status}`)
  return ((await r.json()) as { stopped: boolean }).stopped
}

// ---- ltm -------------------------------------------------------------
// Throws on a superseded preview (DP-492) so no caller ever mistakes the
// placeholder null for "no memories".
export function getLtmBlock(
  persona: string,
  query: string,
  channel?: string,
  signal?: AbortSignal,
): Promise<string | null> {
  // DP-500: POST, because the query is the whole draft — in a URL, a draft
  // past ~16 KB overran the server's request-head buffer and 400'd.
  return liveOr(
    async () => {
      const r = await postReadJSON<LtmBlockResponse>(
        `/api/v1/session/${encodeURIComponent(persona)}/ltm_block`,
        channel ? { query, channel } : { query },
        signal,
      )
      if (r.superseded) throw new Error('ltm_block preview superseded')
      return r.block
    },
    () => MOCK_LTM_BLOCK,
  )
}

// ---- versions --------------------------------------------------------
export function getVersions(id: number): Promise<VersionsResponse> {
  return liveOr(
    () => getJSON<VersionsResponse>(`/api/v1/interaction/${id}/versions`),
    () => MOCK_VERSIONS_1042,
  )
}

export async function selectVersion(id: number, k: number): Promise<VersionsResponse> {
  const r = await fetch(`${BASE}/api/v1/interaction/${id}/select_version/${k}`, {
    method: 'POST',
    headers: withAuth(),
  })
  if (!r.ok) throw new Error(`select_version → ${r.status}`)
  return (await r.json()) as VersionsResponse
}

// ---- row mutations ---------------------------------------------------
// `rawThink` (DP-447): `content` is the whole turn — `<think>` + reasoning +
// `</think>` + reply — and the engine splits it back into the two fields.
export async function patchInteraction(id: number, content: string, rawThink = false): Promise<void> {
  const r = await fetch(`${BASE}/api/v1/interaction/${id}`, {
    method: 'PATCH',
    headers: withAuth({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(rawThink ? { content, raw_think: true } : { content }),
  })
  if (!r.ok) throw new Error(`patch interaction → ${r.status}`)
}

export async function deleteInteraction(
  id: number,
): Promise<{ result: string; already_suppressed: boolean }> {
  const r = await fetch(`${BASE}/api/v1/interaction/${id}`, { method: 'DELETE', headers: withAuth() })
  if (!r.ok) throw new Error(`delete interaction → ${r.status}`)
  return (await r.json()) as { result: string; already_suppressed: boolean }
}

// ---- dev command -----------------------------------------------------
export async function devCommand(
  persona: string,
  command: string,
): Promise<DevCommandResponse> {
  const r = await fetch(`${BASE}/api/v1/persona/${encodeURIComponent(persona)}/dev_command`, {
    method: 'POST',
    headers: withAuth({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ command }),
  })
  // 400 returns { response: "Not a dev command" } — still JSON.
  return (await r.json()) as DevCommandResponse
}

// ---- assemble (S5 parity inspector) ----------------------------------
// Dry-run of the exact request the engine would send, from the shared live
// builder. On the live path source='engine.dry_run' (parity verified); the
// mock fallback returns source='client_fallback' so the banner flags drift.
export function getAssembled(
  persona: string,
  message = '',
  retry = false,
): Promise<AssembledRequest> {
  return liveOr(
    () =>
      postReadJSON<AssembledRequest>(
        `/api/v1/session/${encodeURIComponent(persona)}/assemble`,
        { message, retry },
      ),
    () => MOCK_ASSEMBLED,
  )
}

// ---- capabilities ------------------------------------------------------
// Whether the engine mounted the /voice/* routes (VOICE_WEB_ENABLED). The mic
// buttons hide when the backend can't serve them — otherwise every press ends
// in a generic 404 "transcribe failed" that reads as a broken feature rather
// than a disabled one. Fails open (true) against an older adapter without the
// route, preserving the previous always-shown behavior.
export async function getVoiceWebEnabled(): Promise<boolean> {
  try {
    const j = await getJSON<{ voice_web?: boolean }>(`/api/v1/capabilities`)
    return j.voice_web !== false
  } catch {
    return true
  }
}

// ---- voice dictation (DP-238) ----------------------------------------
// POST a raw 16-bit PCM utterance to the STT-only transcribe route and get the
// text back. Mic capture lives in the composer; the LLM owns any intent (timers
// etc.), so this path does NOT run the keyword router. No mock fallback — voice
// is opt-in (VOICE_WEB_ENABLED) and a failure surfaces to the caller.
export async function transcribeVoice(
  pcm: ArrayBuffer,
  sampleRate: number,
): Promise<string> {
  const r = await fetch(`${BASE}/voice/transcribe`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/octet-stream',
      'X-Sample-Rate': String(sampleRate),
    },
    body: pcm,
  })
  const j = await r.json()
  if (!r.ok || j.error) throw new Error(j.error || `transcribe → ${r.status}`)
  return (j.text as string) || ''
}

// ---- DP-292 memory import panel ---------------------------------------
// Live-only operator features (no mock fallback): these back the MEMORY dock,
// which only makes sense against a real Hindsight backend. Errors surface the
// server's JSON `error` (501 = SQLite backend, 4xx/5xx = upstream Hindsight).

async function memErr(r: Response, label: string): Promise<never> {
  let msg = `${label} → ${r.status}`
  try {
    const j = (await r.json()) as { error?: string }
    if (j?.error) msg = j.error
  } catch {
    /* non-JSON body — keep the status message */
  }
  throw new Error(msg)
}

export async function listMemoryBanks(): Promise<MemoryBank[]> {
  const r = await fetch(`${BASE}/api/v1/memory/banks`, {
    headers: { Accept: 'application/json' },
  })
  if (!r.ok) return memErr(r, 'list banks')
  return (await r.json()) as MemoryBank[]
}

export async function listMemoryDocuments(
  bankId: string,
  opts: { q?: string; tags?: string; limit?: number; offset?: number } = {},
): Promise<MemoryDocumentList> {
  const p = new URLSearchParams()
  if (opts.q) p.set('q', opts.q)
  if (opts.tags) p.set('tags', opts.tags)
  if (opts.limit != null) p.set('limit', String(opts.limit))
  if (opts.offset != null) p.set('offset', String(opts.offset))
  const qs = p.toString()
  const r = await fetch(
    `${BASE}/api/v1/memory/banks/${encodeURIComponent(bankId)}/documents${qs ? '?' + qs : ''}`,
    { headers: { Accept: 'application/json' } },
  )
  if (!r.ok) return memErr(r, 'list documents')
  return (await r.json()) as MemoryDocumentList
}

export async function listMemoryOperations(
  bankId: string,
  opts: { status?: string; type?: string } = {},
): Promise<MemoryOperationList> {
  const p = new URLSearchParams()
  if (opts.status) p.set('status', opts.status)
  if (opts.type) p.set('type', opts.type)
  const qs = p.toString()
  const r = await fetch(
    `${BASE}/api/v1/memory/banks/${encodeURIComponent(bankId)}/operations${qs ? '?' + qs : ''}`,
    { headers: { Accept: 'application/json' } },
  )
  if (!r.ok) return memErr(r, 'list operations')
  return (await r.json()) as MemoryOperationList
}

export async function getMemoryRebuild(): Promise<MemoryRebuildState> {
  const r = await fetch(`${BASE}/api/v1/memory/rebuild`, {
    headers: { Accept: 'application/json' },
  })
  if (!r.ok) return memErr(r, 'rebuild status')
  return (await r.json()) as MemoryRebuildState
}

// DP-506: wipes every memory persona's bank. `confirm` must be the phrase the
// operator typed ("PURGE"); the server refuses anything else.
export async function startMemoryRebuild(confirm: string): Promise<MemoryRebuildState> {
  const r = await fetch(`${BASE}/api/v1/memory/rebuild`, {
    method: 'POST',
    headers: withAuth({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ confirm }),
  })
  if (!r.ok) return memErr(r, 'start rebuild')
  return (await r.json()) as MemoryRebuildState
}

export async function deleteMemoryDocument(
  bankId: string,
  documentId: string,
): Promise<void> {
  // documentId may contain slashes (relpath keys) — the route uses a :path
  // converter, so encode each segment but keep the separators.
  const encoded = documentId.split('/').map(encodeURIComponent).join('/')
  const r = await fetch(
    `${BASE}/api/v1/memory/banks/${encodeURIComponent(bankId)}/documents/${encoded}`,
    { method: 'DELETE', headers: withAuth() },
  )
  if (!r.ok) return memErr(r, 'delete document')
}

export async function uploadMemoryFiles(
  bankId: string,
  files: File[],
  tags?: string,
): Promise<UploadResult> {
  const fd = new FormData()
  for (const f of files) fd.append('files', f, f.name)
  if (tags) fd.append('tags', tags)
  const r = await fetch(
    `${BASE}/api/v1/memory/banks/${encodeURIComponent(bankId)}/upload`,
    { method: 'POST', headers: withAuth(), body: fd },
  )
  if (!r.ok) return memErr(r, 'upload')
  return (await r.json()) as UploadResult
}

export async function ingestMemoryUrl(
  bankId: string,
  url: string,
): Promise<{ status: string; document_id: string; bytes: number }> {
  const r = await fetch(
    `${BASE}/api/v1/memory/banks/${encodeURIComponent(bankId)}/ingest_url`,
    {
      method: 'POST',
      headers: withAuth({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ url }),
    },
  )
  if (!r.ok) return memErr(r, 'ingest url')
  return (await r.json()) as { status: string; document_id: string; bytes: number }
}

export async function ingestMemoryPath(
  bankId: string,
  path: string,
  glob?: string,
  force?: boolean,
): Promise<Record<string, unknown>> {
  const r = await fetch(
    `${BASE}/api/v1/memory/banks/${encodeURIComponent(bankId)}/ingest_path`,
    {
      method: 'POST',
      headers: withAuth({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ path, glob, force }),
    },
  )
  if (!r.ok) return memErr(r, 'ingest path')
  return (await r.json()) as Record<string, unknown>
}

// ---- INFRA panel (DP-439) -------------------------------------------
// Not routed through `liveOr`: a mocked node inventory would be a lie about
// real machines. Errors propagate; the panel keeps its last good read.

export async function getInfraStatus(): Promise<InfraStatus> {
  return getJSON<InfraStatus>('/api/v1/infra/status')
}

export async function runInfraAction(action: InfraAction): Promise<InfraActionResult> {
  const r = await fetch(`${BASE}/api/v1/infra/action`, {
    method: 'POST',
    headers: withAuth({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(action),
  })
  let body: unknown = null
  try {
    body = await r.json()
  } catch {
    /* non-JSON error body */
  }
  if (!r.ok) {
    const msg = (body as { error?: string } | null)?.error ?? `HTTP ${r.status}`
    throw new Error(`infra action failed: ${msg}`)
  }
  return body as InfraActionResult
}

/** DP-536: a read with an argument (hf_search, container_logs, …).
 *  A POST because it reaches HuggingFace or the node, so it needs the token.
 *  A caller that polls passes `timeoutMs` (see POLL_TIMEOUT_MS for why). */
export async function runInfraLookup<T>(lookup: InfraLookup, timeoutMs?: number): Promise<T> {
  const d = timeoutMs ? withDeadline(undefined, timeoutMs) : null
  try {
    const r = await fetch(`${BASE}/api/v1/infra/lookup`, {
      method: 'POST',
      headers: withAuth({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(lookup),
      signal: d?.signal,
    })
    let body: unknown = null
    try {
      body = await r.json()
    } catch (e) {
      if (d?.signal.aborted) throw e
      /* non-JSON error body */
    }
    if (!r.ok) {
      const msg = (body as { error?: string } | null)?.error ?? `HTTP ${r.status}`
      throw new Error(`${lookup.lookup} failed: ${msg}`)
    }
    return body as T
  } finally {
    d?.done()
  }
}

// ---- backend perf (statusline) ---------------------------------------
// DP-311. Deliberately NOT routed through `liveOr`: this is a 1-5s poll, so a
// transient failure must not flip the session's mock/offline verdict (and a
// mocked perf blob would be an outright lie about the backend's state). The
// caller keeps the last good sample and marks it stale instead.
// Every poll gets a deadline. Without one, a backend that accepts the TCP
// connection and then never answers — a hung or OOMing GPU host, which is a
// real failure mode on this stack — leaves the fetch pending forever. The poll
// loop schedules its next tick AFTER the await, so a single such request stops
// polling permanently: no `stale` flag, no recovery, the line just freezes at
// its last sample until the page is reloaded. 4s is well over the p99 for a
// LAN telemetry call and well under the 5s idle cadence.
const POLL_TIMEOUT_MS = 4000

/** `signal` combined with a timeout, plus the cleanup that cancels the timer.
 *  Hand-rolled rather than `AbortSignal.any` + `AbortSignal.timeout`, which
 *  Safari only picked up in 17.4 — this is polled on every open tab. */
function withDeadline(
  signal: AbortSignal | undefined,
  ms: number,
): { signal: AbortSignal; done: () => void } {
  const ctl = new AbortController()
  const timer = setTimeout(() => ctl.abort(new Error('timeout')), ms)
  const onAbort = () => ctl.abort(signal?.reason)
  if (signal?.aborted) onAbort()
  else signal?.addEventListener('abort', onAbort, { once: true })
  return {
    signal: ctl.signal,
    done: () => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
    },
  }
}

export async function getKoboldPerf(signal?: AbortSignal): Promise<KoboldPerf> {
  const d = withDeadline(signal, POLL_TIMEOUT_MS)
  try {
    const r = await fetch(`${BASE}/api/extra/perf`, {
      headers: { Accept: 'application/json' },
      signal: d.signal,
    })
    // 503 is the adapter saying the backend itself is unreachable — distinct
    // from the adapter being down, and deliberately not a 200 with an empty
    // body, which would render as a healthy idle backend.
    if (!r.ok) throw new Error(`/api/extra/perf → ${r.status}`)
    return (await r.json()) as KoboldPerf
  } finally {
    d.done()
  }
}

// Live prompt-ingestion progress from the kcpp-progress sidecar, if deployed.
// Never throws on "not deployed" — that is a normal answer, distinct from a
// failed request, and the caller stops polling on it.
export async function getKoboldPrefill(signal?: AbortSignal): Promise<KoboldPrefill> {
  const d = withDeadline(signal, POLL_TIMEOUT_MS)
  try {
    const r = await fetch(`${BASE}/api/extra/prefill`, {
      headers: { Accept: 'application/json' },
      signal: d.signal,
    })
    if (!r.ok) throw new Error(`/api/extra/prefill → ${r.status}`)
    return (await r.json()) as KoboldPrefill
  } finally {
    d.done()
  }
}

// DP-499 — the inference router's boxes, one statusline row each. Never throws
// on "no router" (`available: false`, a normal answer); only a failed request does.
export async function getInferenceServers(signal?: AbortSignal): Promise<InferenceServers> {
  const d = withDeadline(signal, POLL_TIMEOUT_MS)
  try {
    const r = await fetch(`${BASE}/api/v1/inference/servers`, {
      headers: { Accept: 'application/json' },
      signal: d.signal,
    })
    if (!r.ok) throw new Error(`/api/v1/inference/servers → ${r.status}`)
    return (await r.json()) as InferenceServers
  } finally {
    d.done()
  }
}

// Probe through the same Caddy route as the iframe. An engine-only URL or
// an HTML fallback must not count as a running board.
export async function taskboardReady(signal: AbortSignal): Promise<boolean> {
  const d = withDeadline(signal, 5000)
  try {
    const r = await fetch('/tickets/api/health', { cache: 'no-store', signal: d.signal })
    if (r.status === 502 || r.status === 503 || r.status === 504) return false
    const body = await r.json().catch(() => null)
    if (!r.ok || body?.status !== 'ok' || typeof body.auth_required_for_writes !== 'boolean') {
      throw new Error('Check the /tickets/ route on the HTTPS portal.')
    }
    return true
  } finally {
    d.done()
  }
}

export async function startTaskboard(): Promise<void> {
  const d = withDeadline(undefined, 30000)
  try {
    const r = await fetch('/api/v1/taskboard/start', {
      method: 'POST', headers: withAuth(), signal: d.signal,
    })
    if (r.status === 401) throw new Error('Set your derpr operator token to start Taskboard.')
    const body = await r.json().catch(() => null)
    if (!r.ok || body?.status !== 'starting') {
      throw new Error(body?.error || 'The portal could not start Taskboard.')
    }
  } finally {
    d.done()
  }
}

// DP-567 — the skill library. The read is open; changes are control plane
// (operator token) and fail with the server's own explanation.
export function getSkills(): Promise<SkillSource[]> {
  return liveOr(
    async () => (await getJSON<{ sources: SkillSource[] }>('/api/v1/skills')).sources,
    () => MOCK_SKILLS,
  )
}

async function skillWrite<T>(method: string, path: string, body?: FormData | { url: string }): Promise<T> {
  const json = body !== undefined && !(body instanceof FormData)
  const r = await fetch(`${BASE}/api/v1/skills/${path}`, {
    method,
    headers: withAuth(json ? { 'Content-Type': 'application/json' } : {}),
    body: json ? JSON.stringify(body) : (body as FormData | undefined),
  })
  const j = (await r.json().catch(() => ({}))) as T & { error?: string }
  if (r.status === 401) throw new Error('Set your derpr operator token to change the skill library.')
  if (!r.ok) throw new Error(j.error || `skills → ${r.status}`)
  return j
}

const skillSourcePath = (id: string) => `sources/${encodeURIComponent(id)}`

export async function addSkillSource(url: string): Promise<SkillSource> {
  return (await skillWrite<{ source: SkillSource }>('POST', 'sources', { url })).source
}

export function updateSkillSource(id: string): Promise<{ source: SkillSource; changed: boolean }> {
  return skillWrite('POST', `${skillSourcePath(id)}/update`)
}

export async function removeSkillSource(id: string): Promise<void> {
  await skillWrite('DELETE', skillSourcePath(id))
}

export async function uploadSkill(file: File): Promise<Skill> {
  const fd = new FormData()
  fd.append('file', file, file.name)
  return (await skillWrite<{ skill: Skill }>('POST', 'upload', fd)).skill
}

export async function removeUploadedSkill(name: string): Promise<void> {
  await skillWrite('DELETE', `uploads/${encodeURIComponent(name)}`)
}

// DP-438 — the local model server switch. Reads are open; the three writes are
// control plane (operator token). Not routed through liveOr: a mock "switched"
// would lie about which box answers.
export function getLocalBackend(): Promise<LocalBackendState> {
  return getJSON<LocalBackendState>('/api/v1/local_backend')
}

async function localBackendWrite(method: string, path: string, body?: unknown): Promise<LocalBackendState> {
  const r = await fetch(`${BASE}${path}`, {
    method,
    headers: withAuth(body === undefined ? {} : { 'Content-Type': 'application/json' }),
    body: body === undefined ? undefined : JSON.stringify(body),
  })
  const j = (await r.json().catch(() => ({}))) as LocalBackendState & { error?: string }
  if (!r.ok || j.error) throw new Error(j.error || `local backend → ${r.status}`)
  return j
}

/** Switch until restart (or Save). */
export const applyLocalBackend = (url: string) => localBackendWrite('PUT', '/api/v1/local_backend', { url })
/** Persist the temporary choice so it survives a restart. */
export const saveLocalBackend = () => localBackendWrite('POST', '/api/v1/local_backend/save')
/** Drop temporary + saved; LOCAL_LLM_URL applies again. */
export const resetLocalBackend = () => localBackendWrite('DELETE', '/api/v1/local_backend')
