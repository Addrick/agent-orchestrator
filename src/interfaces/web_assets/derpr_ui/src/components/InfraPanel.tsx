import { useEffect, useRef, useState } from 'react'
import { getInfraStatus, runInfraAction, runInfraLookup } from '../api/client'
import { hasControlToken } from '../api/control_token'
import type {
  InfraAction,
  InfraGuest,
  InfraModel,
  InfraModelHost,
  InfraStatus,
  InstallJob,
  InstallStatusResult,
  SandboxBox,
} from '../types/contracts'
import { InfraInstall } from './InfraInstall'

// DP-439 INFRA panel. Spans the chan+convo+insp grid columns like MemoryPanel.
// Every read/action is the existing proxmox tool, called through
// /api/v1/infra/* — this component holds no knowledge of the node beyond what
// those tools return.

const POLL_MS = 15_000

// DP-536: node jobs this browser started (installs, cold-tier promotions).
// The node keeps no list of them, so the panel does, in localStorage.
const JOBS_KEY = 'derpr.infra.jobs'

interface TrackedJob {
  job_id: string
  label: string
  job?: InstallJob
  error?: string
}

function loadJobs(): TrackedJob[] {
  try {
    const raw = JSON.parse(localStorage.getItem(JOBS_KEY) || '[]') as unknown
    return Array.isArray(raw) ? (raw as TrackedJob[]).filter((j) => typeof j?.job_id === 'string') : []
  } catch {
    return []
  }
}

function jobFinished(t: TrackedJob): boolean {
  return t.job?.state === 'done' || t.job?.state === 'failed'
}

const KV_NAMES = ['f16', 'q8', 'q4']

function gib(bytes: number): string {
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`
}

function jobLine(j: InstallJob): string {
  const parts: string[] = [j.state || '?']
  if (j.step) parts.push(j.step)
  if (j.size_bytes && j.downloaded_bytes !== undefined) {
    const pct = Math.min(100, Math.round((100 * j.downloaded_bytes) / j.size_bytes))
    parts.push(`${gib(j.downloaded_bytes)} / ${gib(j.size_bytes)} (${pct}%)`)
  }
  if (j.reason) parts.push(`reason: ${j.reason}`)
  if (j.vram_used_mib) parts.push(`${(j.vram_used_mib / 1024).toFixed(1)} GiB VRAM`)
  if (j.previous === 'restored') parts.push('previous model is back')
  if (j.previous === 'not_restored') parts.push('⚠️ previous model did NOT come back: :5001 is down')
  if (j.cache_mode) parts.push(`cache ${j.cache_mode}`)
  return parts.join(' · ')
}

interface Pending {
  action: InfraAction
  text: string
}

function guestLabel(g: InfraGuest): string {
  return `${g.kind.toUpperCase()} ${g.vmid}${g.name ? ` (${g.name})` : ''}`
}

function guestConfirm(verb: 'start' | 'stop' | 'reboot', g: InfraGuest): string {
  const label = guestLabel(g)
  if (verb === 'start') return `Start ${label}?`
  const hostNote = ' If this guest hosts derpr, this portal goes down with it.'
  if (verb === 'stop') {
    return `Hard power-off ${label}? Anything unsaved in the guest is lost.${hostNote}`
  }
  return `Reboot ${label}?${hostNote}`
}

function doneHint(kind?: string): string {
  if (kind === 'promote') return 'promoted: activate it again to switch :5001'
  if (kind === 'activate') return 'serving on :5001'
  return 'installed, disabled: activate it under Models'
}

/** `hosts` decides whether the swap also changes which container runs. */
function modelConfirm(m: InfraModel, hosts: InfraModelHost[]): string {
  const others = hosts.filter((h) => h.running && h.vmid !== m.host_vmid).map((h) => `CT${h.vmid}`)
  const move =
    m.tier === 'cold' || hosts.some((h) => h.running && h.vmid === m.host_vmid)
      ? ''
      : ` ${others.length ? `${others.join(', ')} is shut down and ` : ''}CT${m.host_vmid} is started.`
  const cold =
    m.tier === 'cold'
      ? ' It is on the cold tier: it promotes first, which takes minutes.'
      : ''
  return `Switch :5001 to ${m.unit}? :5001 serves nothing while the new model loads; if it fails, the current one is put back.${move}${cold}`
}

const NODE_CONFIRM =
  'Reboot the whole Proxmox node? Every guest goes down — including the one hosting derpr, so this portal is unreachable until the node is back.'

const COPY_CONFIRM =
  "Copy the project of codr's most recently finished ticket into the dt21 folder (C:\\stagr-share) as <project>-<ticket>? The setup box's LAN goes on for the copy and off again if it was off; refused while its WAN is on."

type NetAction = Extract<InfraAction, { action: 'set_sandbox_net' }>

const ZONE_HELP = {
  lan: 'LAN: the dt21 folder (10.0.0.69, SMB) and nothing else at home',
  wan: 'WAN: the internet through the proxy allowlist, web only',
}

function switchLabel(on: boolean | null): string {
  return on === null ? '?' : on ? 'on' : 'off'
}

function SectionError({ message }: { message?: string }) {
  return (
    <div className="errrow" style={{ padding: '8px 12px', borderRadius: 6, fontSize: 12 }}>
      {message || 'read failed'}
    </div>
  )
}

export function InfraPanel() {
  const [status, setStatus] = useState<InfraStatus | null>(null)
  const [readAt, setReadAt] = useState<Date | null>(null)
  const [err, setErr] = useState('')
  const [loading, setLoading] = useState(false)
  const [busy, setBusy] = useState(false)
  const [pending, setPending] = useState<Pending | null>(null)
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null)
  const [jobs, setJobs] = useState<TrackedJob[]>(loadJobs)
  const jobsRef = useRef(jobs)

  useEffect(() => {
    jobsRef.current = jobs
    localStorage.setItem(JOBS_KEY, JSON.stringify(jobs))
  }, [jobs])

  const checkJob = async (jobId: string) => {
    let patch: Partial<TrackedJob>
    try {
      const res = await runInfraLookup<InstallStatusResult>({ lookup: 'install_status', job_id: jobId })
      patch = res.status === 'ok' ? { job: res.job, error: undefined } : { error: res.message || 'unreadable' }
    } catch (e) {
      patch = { error: e instanceof Error ? e.message : String(e) }
    }
    setJobs((js) => js.map((j) => (j.job_id === jobId ? { ...j, ...patch } : j)))
  }

  const operator = hasControlToken()

  // The poll loop lives inside the effect; `reload` is a handle to it for the
  // Refresh button and post-action reads. Each read schedules the next only
  // after it settles, so a slow node (list_models is many SSH round trips)
  // never stacks overlapping polls, and unmount stops it.
  const reload = useRef<() => void>(() => {})

  useEffect(() => {
    let alive = true
    let timer: number | undefined
    const load = async () => {
      window.clearTimeout(timer)
      setLoading(true)
      try {
        const s = await getInfraStatus()
        if (!alive) return
        setStatus(s)
        setReadAt(new Date())
        setErr('')
      } catch (e) {
        if (alive) setErr(e instanceof Error ? e.message : String(e))
      } finally {
        if (alive) {
          setLoading(false)
          timer = window.setTimeout(() => void load(), POLL_MS)
        }
      }
    }
    reload.current = () => void load()
    void load()
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [])

  const ask = (action: InfraAction, text: string) => {
    setResult(null)
    setPending({ action, text })
  }

  const confirm = async () => {
    if (!pending) return
    const { action } = pending
    setPending(null)
    await run(action)
  }

  const run = async (action: InfraAction) => {
    setResult(null)
    setBusy(true)
    try {
      const res = await runInfraAction(action)
      const ok = res.status === 'ok' || res.status === 'promoting'
      const detail =
        res.message ||
        (res.state ? `state: ${res.state}` : '') ||
        (typeof res.note === 'string' ? res.note : '') ||
        res.status
      // install_model echoes the digest it enforced; show it beside the one approved.
      const digest =
        action.action === 'install_model' && ok && typeof res.sha256 === 'string'
          ? ` · sha256 ${res.sha256}${res.sha256.toLowerCase() === action.sha256.toLowerCase() ? ' (as approved)' : ' ⚠️ DIFFERS FROM APPROVED'}`
          : ''
      setResult({ ok, text: `${action.action}: ${detail}${digest}` })
      // An install, or an activate of a cold model, starts a node job.
      if (ok && typeof res.job_id === 'string') {
        const jobId = res.job_id
        const label =
          action.action === 'install_model'
            ? `install ${action.name}`
            : action.action === 'set_active_model'
              ? `${res.state === 'promoting' ? 'promote' : 'activate'} ${action.name}`
              : action.action
        setJobs((js) => [{ job_id: jobId, label }, ...js.filter((j) => j.job_id !== jobId)])
        void checkJob(jobId)
      }
    } catch (e) {
      setResult({ ok: false, text: e instanceof Error ? e.message : String(e) })
    } finally {
      setBusy(false)
      reload.current()
    }
  }

  // DP-465: a switch flips straight away. When the node answers "confirm"
  // (open connections would be cut, or LAN and WAN would both be on), the
  // reason goes into the usual confirm bar and Confirm re-sends with confirm.
  const flipNet = async (action: NetAction) => {
    setResult(null)
    setBusy(true)
    try {
      const res = await runInfraAction(action)
      if (res.status === 'confirm') {
        const conns = Array.isArray(res.connections) ? (res.connections as string[]) : []
        const listed = conns.map((c) => `\n  ${c}`).join('')
        setPending({ action: { ...action, confirm: true }, text: `${res.message || 'Are you sure?'}${listed}` })
      } else {
        const ok = res.status === 'ok'
        const closed = Array.isArray(res.closed) ? ` (closed ${(res.closed as string[]).length})` : ''
        setResult({
          ok,
          text: `${action.box} ${action.zone}: ${ok ? action.state + closed : res.message || res.status}`,
        })
      }
    } catch (e) {
      setResult({ ok: false, text: e instanceof Error ? e.message : String(e) })
    } finally {
      setBusy(false)
      reload.current()
    }
  }

  // Running jobs re-read alongside every status read (operator only: the
  // lookup route is gated).
  useEffect(() => {
    if (!readAt || !operator) return
    for (const j of jobsRef.current) if (!jobFinished(j)) void checkJob(j.job_id)
  }, [readAt, operator])

  const pve = status?.pve
  const gpu = status?.gpu
  const models = status?.models
  const net = status?.net
  const canAct = operator && !busy && !pending
  const hosts = models?.status === 'ok' ? (models.hosts ?? []) : []

  // DP-535: the confirm only exists to warn that stagr's LAN gets switched on.
  // When it is already on (and WAN off, which the handler requires anyway),
  // there is nothing to warn about, so the copy runs on the click.
  const stagr =
    net?.status === 'ok' ? net.boxes.find((b): b is SandboxBox => b.status === 'ok' && b.box === 'stagr') : undefined
  const lanAlreadyOn = stagr?.lan === true && stagr.wan === false
  const copyCodr = () =>
    lanAlreadyOn ? void run({ action: 'copy_codr_to_dt21' }) : ask({ action: 'copy_codr_to_dt21' }, COPY_CONFIRM)

  const netSwitch = (b: SandboxBox, zone: 'lan' | 'wan') => {
    const on = b[zone]
    return (
      <td title={ZONE_HELP[zone]} style={{ whiteSpace: 'nowrap' }}>
        <span className="infra-k">{zone.toUpperCase()}</span>
        <span className={'pill' + (on ? ' infra-on' : '')}>{switchLabel(on)}</span>{' '}
        {on !== null && (
          <button
            className={on ? 'btn deny' : 'btn approve'}
            disabled={!canAct}
            onClick={() =>
              void flipNet({ action: 'set_sandbox_net', box: b.box, zone, state: on ? 'off' : 'on' })
            }
          >
            {on ? 'turn off' : 'turn on'}
          </button>
        )}
      </td>
    )
  }

  return (
    <div
      className="col convo infra"
      style={{ gridColumn: '2 / 5', overflow: 'auto', padding: '16px 20px' }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 14 }}>
        <h2 style={{ margin: 0, fontSize: 15, letterSpacing: 0.5 }}>⌬ INFRA — Proxmox node</h2>
        <div className="grow" />
        <span style={{ fontSize: 11, opacity: 0.6 }}>
          {loading ? 'reading…' : readAt ? `read ${readAt.toLocaleTimeString()}` : ''}
        </span>
        <button className="btn" disabled={loading} onClick={() => reload.current()}>
          Refresh
        </button>
      </div>

      {err && (
        <div className="errrow" style={{ padding: '8px 12px', marginBottom: 12, borderRadius: 6 }}>
          {err}
        </div>
      )}

      {status && !status.enabled && (
        <div className="errrow" style={{ padding: '8px 12px', marginBottom: 12, borderRadius: 6 }}>
          Proxmox access is disabled on this instance (PVE_TOOLS_ENABLED is off, or no host key is
          mounted).
        </div>
      )}

      {!operator && (
        <div className="dimrow" style={{ marginBottom: 12, fontSize: 12 }}>
          Read-only: set the operator control token (top bar) to enable actions.
        </div>
      )}

      {pending && (
        <div className="infra-confirm">
          <div style={{ flex: 1, whiteSpace: 'pre-line' }}>{pending.text}</div>
          <button className="btn deny" onClick={() => void confirm()}>
            Confirm
          </button>
          <button className="btn" onClick={() => setPending(null)}>
            Cancel
          </button>
        </div>
      )}

      {result && (
        <div
          className={result.ok ? 'infra-result ok' : 'errrow'}
          style={{ padding: '8px 12px', marginBottom: 12, borderRadius: 6, fontSize: 12 }}
        >
          {result.text}
        </div>
      )}

      {/* ---- host strip ---- */}
      <section className="infra-strip">
        <div>
          <span className="infra-k">node</span>
          {pve?.status === 'ok' ? pve.uptime || '—' : '—'}
        </div>
        {gpu?.status === 'ok' &&
          gpu.gpus.map((g) => (
            <div key={g.card}>
              <span className="infra-k">{g.card} vram</span>
              {(g.vram_used_mib / 1024).toFixed(1)} / {(g.vram_total_mib / 1024).toFixed(1)} GiB
              <span style={{ opacity: 0.6 }}> · {(g.vram_free_mib / 1024).toFixed(1)} free</span>
            </div>
          ))}
        {gpu?.status === 'error' && (
          <div>
            <span className="infra-k">gpu</span>
            <span style={{ color: 'var(--danger)' }}>{gpu.message || 'unreadable'}</span>
          </div>
        )}
      </section>

      <div className="infra-grid">
        {/* ---- guests ---- */}
        <section>
          <div className="infra-h">GUESTS</div>
          {pve?.status === 'error' && <SectionError message={pve.message} />}
          {pve?.status === 'ok' && (
            <>
              <table className="infra-table">
                <tbody>
                  {pve.guests.map((g) => {
                    const running = g.status === 'running'
                    const act = (verb: 'start' | 'stop' | 'reboot') =>
                      ask(
                        { action: `${verb}_guest`, vmid: g.vmid, kind: g.kind },
                        guestConfirm(verb, g),
                      )
                    return (
                      <tr key={`${g.kind}${g.vmid}`}>
                        <td style={{ opacity: 0.7 }}>{g.kind}</td>
                        <td>{g.vmid}</td>
                        <td>{g.name || '—'}</td>
                        <td>
                          <span className={'pill' + (running ? ' infra-on' : '')}>{g.status}</span>
                          {g.lock && <span className="pill bindwarn">lock: {g.lock}</span>}
                        </td>
                        <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                          {running ? (
                            <>
                              <button className="btn" disabled={!canAct} onClick={() => act('reboot')}>
                                reboot
                              </button>{' '}
                              <button className="btn deny" disabled={!canAct} onClick={() => act('stop')}>
                                stop
                              </button>
                            </>
                          ) : (
                            <button className="btn approve" disabled={!canAct} onClick={() => act('start')}>
                              start
                            </button>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              {pve.inventory_errors?.map((e) => (
                <div key={e} className="dimrow" style={{ color: 'var(--danger)' }}>
                  {e}
                </div>
              ))}
              <div style={{ marginTop: 14 }}>
                <button
                  className="btn deny"
                  disabled={!canAct}
                  onClick={() => ask({ action: 'reboot_node' }, NODE_CONFIRM)}
                >
                  reboot node…
                </button>
              </div>
            </>
          )}
        </section>

        {/* ---- models ---- */}
        <section>
          <div className="infra-h">MODELS on :5001</div>
          {models?.status === 'error' && <SectionError message={models.message} />}
          {models?.status === 'ok' && (
            <>
              {hosts.map((h) =>
                h.running && !h.error ? null : (
                  <div key={h.vmid} className="dimrow" style={{ fontSize: 11 }}>
                    CT{h.vmid}: {h.error || `stopped; models as of ${new Date(h.as_of ?? '').toLocaleString()}`}
                  </div>
                ),
              )}
              {models.models.length === 0 && (
                <div className="dimrow">No switchable models reported.</div>
              )}
              <table className="infra-table">
                <thead>
                  <tr style={{ textAlign: 'left', opacity: 0.6, fontSize: 11 }}>
                    <th>model</th>
                    <th>engine</th>
                    <th>file</th>
                    <th>tier</th>
                    <th>ctx · kv</th>
                    <th>state</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {models.models.map((m) => {
                    const active = m.state === 'active'
                    return (
                      <tr key={m.unit}>
                        <td title={m.unit}>
                          <span className={'infra-dot' + (active ? ' on' : '')} />
                          {m.name}
                        </td>
                        <td style={{ opacity: 0.7, whiteSpace: 'nowrap' }}>
                          {m.engine || ''}
                          {m.host_vmid ? ` · CT${m.host_vmid}` : ''}
                        </td>
                        <td style={{ opacity: 0.7, fontSize: 11, overflowWrap: 'anywhere' }}>
                          {m.file || ''}
                          {m.size_bytes ? ` (${gib(m.size_bytes)})` : ''}
                        </td>
                        <td>
                          <span
                            className="pill"
                            title={
                              m.tier === 'cold'
                                ? 'cold archive tier: activating promotes it to the hot tier first, which takes minutes'
                                : 'hot tier: switches straight away'
                            }
                          >
                            {m.tier}
                          </span>
                          {m.pinned && <span className="pill">pinned</span>}
                        </td>
                        <td style={{ opacity: 0.7 }}>
                          {m.contextsize ? `${Math.round(m.contextsize / 1024)}k ctx` : ''}
                          {m.quantkv !== undefined ? ` · kv ${KV_NAMES[m.quantkv] ?? m.quantkv}` : ''}
                        </td>
                        <td style={{ opacity: 0.7 }}>{m.state}</td>
                        <td style={{ textAlign: 'right' }}>
                          {active ? (
                            <span style={{ color: 'var(--ok)', fontSize: 11 }}>active</span>
                          ) : (
                            <button
                              className="btn"
                              disabled={!canAct}
                              onClick={() =>
                                ask({ action: 'set_active_model', name: m.unit }, modelConfirm(m, hosts))
                              }
                            >
                              activate
                            </button>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              {models.skipped?.map((m) => (
                <div key={m.unit} className="dimrow" style={{ fontSize: 11 }}>
                  {m.unit} (CT{m.host_vmid}): {m.problem}
                </div>
              ))}
            </>
          )}
        </section>
      </div>

      {/* ---- install a model (DP-536) ---- */}
      {status?.enabled && (
        <InfraInstall gpu={gpu} enabled={!!status.hf_enabled} canAct={canAct} ask={ask} />
      )}

      {/* ---- node jobs (DP-536) ---- */}
      {jobs.length > 0 && (
        <section style={{ marginTop: 18 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <div className="infra-h">MODEL JOBS</div>
            <div className="grow" />
            {jobs.some(jobFinished) && (
              <button className="btn" onClick={() => setJobs((js) => js.filter((j) => !jobFinished(j)))}>
                forget finished
              </button>
            )}
          </div>
          <table className="infra-table">
            <tbody>
              {jobs.map((t) => {
                const state = t.job?.state
                return (
                  <tr key={t.job_id}>
                    <td>
                      <span className={'infra-dot' + (state === 'done' ? ' on' : '')} />
                      {t.label}
                      <div style={{ fontSize: 11, opacity: 0.5 }}>{t.job_id}</div>
                    </td>
                    <td style={{ fontSize: 12, color: state === 'failed' || t.error ? 'var(--danger)' : undefined }}>
                      {t.error ? t.error : t.job ? jobLine(t.job) : 'not read yet'}
                      {state === 'done' && (
                        <div style={{ fontSize: 11, opacity: 0.7 }}>
                          {doneHint(t.job?.kind)}
                        </div>
                      )}
                    </td>
                    <td style={{ textAlign: 'right', whiteSpace: 'nowrap' }}>
                      <button className="btn" disabled={!operator} onClick={() => void checkJob(t.job_id)}>
                        check
                      </button>{' '}
                      <button className="btn" onClick={() => setJobs((js) => js.filter((j) => j.job_id !== t.job_id))}>
                        forget
                      </button>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </section>
      )}

      {/* ---- sandbox network (DP-465) ---- */}
      {net && (
        <section style={{ marginTop: 18 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
            <div className="infra-h">SANDBOX NETWORK</div>
            <div className="grow" />
            {/* DP-532: latest codr ticket's project → dt21 folder, no stagr turn needed. */}
            <button className="btn" disabled={!canAct} onClick={copyCodr}>
              copy codr&apos;s latest work to dt21
            </button>
          </div>
          {net.status === 'error' && <SectionError message={net.message} />}
          {net.status === 'ok' &&
            net.boxes.map((b, i) =>
              b.status === 'error' ? (
                <SectionError key={i} message={b.message} />
              ) : (
                <div key={b.box} style={{ marginBottom: 12 }}>
                  <table className="infra-table">
                    <tbody>
                      <tr>
                        <td style={{ width: 80 }}>{b.box}-vm</td>
                        {netSwitch(b, 'lan')}
                        {netSwitch(b, 'wan')}
                      </tr>
                    </tbody>
                  </table>
                  {[...b.lan_connections.map((c) => `LAN ${c}`), ...b.wan_connections.map((c) => `WAN ${c}`)].map(
                    (c, i) => (
                      // Index key: two tunnels to one host print the same line.
                      <div key={i} className="dimrow" style={{ fontSize: 11 }}>
                        open: {c}
                      </div>
                    ),
                  )}
                  {b.errors &&
                    Object.entries(b.errors).map(([k, v]) => (
                      <div key={k} className="dimrow" style={{ color: 'var(--danger)', fontSize: 11 }}>
                        {k}: {v}
                      </div>
                    ))}
                  {b.allowlist && (
                    <details style={{ fontSize: 11 }}>
                      <summary>WAN allowlist</summary>
                      <pre style={{ margin: 0 }}>{b.allowlist}</pre>
                    </details>
                  )}
                  {b.log.length > 0 && (
                    <details style={{ fontSize: 11 }}>
                      <summary>proxy log ({b.log.length})</summary>
                      <pre style={{ margin: 0, whiteSpace: 'pre-wrap' }}>{b.log.join('\n')}</pre>
                    </details>
                  )}
                </div>
              ),
            )}
        </section>
      )}
    </div>
  )
}
