import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { runInfraLookup } from '../api/client'
import { hasControlToken } from '../api/control_token'
import { readPref, writePref } from '../state/persist'
import { fmtWhenFull } from '../state/util'
import type { ContainerInfo, ContainerList, ContainerLogs, LogLine } from '../types/contracts'

// DP-540 LOGS panel: the production docker host's containers and their logs.
// Both reads are operator-gated lookups (logs hold customer mail and prompts),
// so nothing is fetched without the control token. Spans the same grid columns
// as InfraPanel.

const FOLLOW_MS = 5_000
// Above the server's own 20 s SSH timeout, so its error arrives first.
const READ_TIMEOUT_MS = 30_000
const LINE_CHOICES = [200, 500, 1000, 2000, 5000]

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** `12-12 04:18:21` in the browser's time zone; docker stamps are UTC. */
function stamp(ts: string | null): string {
  if (!ts) return ''
  const d = new Date(ts)
  if (isNaN(d.getTime())) return ts
  const p = (n: number) => String(n).padStart(2, '0')
  return `${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
}

/** `text` keeps matching lines, `!text` drops them. Case-insensitive. */
function applyFilter(lines: LogLine[], filter: string): LogLine[] {
  const drop = filter.startsWith('!')
  const needle = (drop ? filter.slice(1) : filter).trim().toLowerCase()
  return needle ? lines.filter((l) => l.text.toLowerCase().includes(needle) !== drop) : lines
}

/** The first row showing in the pane, and how far below the pane's top it is.
 *  Row offsets are relative to the pane, which is positioned. */
function topRow(pane: HTMLElement): { row: HTMLElement; top: number } | null {
  const rows = pane.children
  let lo = 0
  let hi = rows.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    const r = rows[mid] as HTMLElement
    if (r.offsetTop + r.offsetHeight > pane.scrollTop) hi = mid
    else lo = mid + 1
  }
  const row = rows[lo] as HTMLElement | undefined
  return row ? { row, top: row.offsetTop - pane.scrollTop } : null
}

export function LogsPanel() {
  const operator = hasControlToken()
  const [containers, setContainers] = useState<ContainerInfo[] | null>(null)
  const [listErr, setListErr] = useState('')
  const [listNonce, setListNonce] = useState(0)
  const [selected, setSelected] = useState<string>(() =>
    readPref('logs_container', '', (raw) => (typeof raw === 'string' ? raw : '')),
  )
  const [count, setCount] = useState(500)
  const [follow, setFollow] = useState(true)
  const [filter, setFilter] = useState('')
  const [log, setLog] = useState<{ container: string; lines: LogLine[]; readAt: Date } | null>(null)
  const [logErr, setLogErr] = useState<{ container: string; text: string } | null>(null)
  const [loading, setLoading] = useState(false)
  const [logNonce, setLogNonce] = useState(0)

  useEffect(() => {
    if (!operator) return
    let alive = true
    const load = async () => {
      try {
        const res = await runInfraLookup<ContainerList>({ lookup: 'list_containers' }, READ_TIMEOUT_MS)
        if (!alive) return
        if (res.status === 'ok') setContainers(res.containers)
        setListErr(res.status === 'ok' ? '' : res.message || 'list failed')
      } catch (e) {
        if (alive) setListErr(errText(e))
      }
    }
    void load()
    return () => {
      alive = false
    }
  }, [operator, listNonce])

  // One read, then (following) the next only after it settles. A hidden tab
  // keeps its timer but reads nothing: every read is an SSH call to the host.
  useEffect(() => {
    if (!operator || !selected) return
    let alive = true
    let timer: number | undefined
    const load = async () => {
      setLoading(true)
      try {
        const res = await runInfraLookup<ContainerLogs>(
          { lookup: 'container_logs', container: selected, lines: count },
          READ_TIMEOUT_MS,
        )
        if (!alive) return
        if (res.status === 'ok') {
          setLog({ container: selected, lines: res.lines, readAt: new Date() })
          setLogErr(null)
        } else {
          setLogErr({ container: selected, text: res.message || 'read failed' })
        }
      } catch (e) {
        if (alive) setLogErr({ container: selected, text: errText(e) })
      } finally {
        if (alive) {
          setLoading(false)
          schedule()
        }
      }
    }
    const schedule = () => {
      if (follow) timer = window.setTimeout(() => (document.hidden ? schedule() : void load()), FOLLOW_MS)
    }
    void load()
    return () => {
      alive = false
      window.clearTimeout(timer)
    }
  }, [operator, selected, count, follow, logNonce])

  const current = log && log.container === selected ? log : null
  const shown = useMemo(() => applyFilter(current?.lines ?? [], filter), [current, filter])

  // Stay pinned to the newest line unless the reader scrolled up. Then hold the
  // row they are on: each read drops as many old lines off the top as it adds.
  const pane = useRef<HTMLDivElement>(null)
  const pinned = useRef(true)
  const held = useRef<ReturnType<typeof topRow>>(null)
  useLayoutEffect(() => {
    const el = pane.current
    if (!el) return
    if (pinned.current) el.scrollTop = el.scrollHeight
    else if (held.current?.row.isConnected) el.scrollTop = held.current.row.offsetTop - held.current.top
    held.current = topRow(el)
  }, [shown])

  const pick = (name: string) => {
    pinned.current = true
    setSelected(name)
    writePref('logs_container', name)
  }

  // Keyed by docker's stamp, not by index, so a line keeps its row across reads.
  const rows = useMemo(() => {
    const seen = new Map<string, number>()
    return shown.map((l) => {
      const ts = l.ts ?? ''
      const n = seen.get(ts) ?? 0
      seen.set(ts, n + 1)
      return (
        <div key={`${ts}#${n}`} className="logs-line">
          <span className="logs-ts" title={fmtWhenFull(l.ts)}>
            {stamp(l.ts)}
          </span>
          <span>{l.text}</span>
        </div>
      )
    })
  }, [shown])

  return (
    <div className="col convo infra logs" style={{ gridColumn: '2 / 5', padding: '16px 20px' }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 14 }}>
        <h2 style={{ margin: 0, fontSize: 15, letterSpacing: 0.5 }}>≣ LOGS — docker containers</h2>
        <div className="grow" />
        <button className="btn" disabled={!operator} onClick={() => setListNonce((n) => n + 1)}>
          Refresh list
        </button>
      </div>

      {!operator && (
        <div className="dimrow" style={{ fontSize: 12 }}>
          Set the operator control token (top bar) to read container logs, then reopen this panel.
        </div>
      )}
      {listErr && (
        <div className="errrow" style={{ padding: '8px 12px', marginBottom: 12, borderRadius: 6 }}>
          {listErr}
        </div>
      )}

      {operator && (
        <div className="logs-grid">
          <div className="logs-list">
            {containers === null && !listErr && <div className="dimrow">reading…</div>}
            {containers?.map((c) => (
              <button
                key={c.name}
                className={'logs-item' + (c.name === selected ? ' active' : '')}
                title={`${c.image}\n${c.status}`}
                onClick={() => pick(c.name)}
              >
                <span className={'infra-dot' + (c.state === 'running' ? ' on' : '')} />
                {c.name}
                <div className="logs-status">{c.status}</div>
              </button>
            ))}
          </div>

          <div className="logs-main">
            <div className="logs-bar">
              <label className="ctrl" style={{ flex: 1 }}>
                <input
                  value={filter}
                  placeholder="filter lines: text to keep, !text to hide"
                  onChange={(e) => setFilter(e.target.value)}
                />
              </label>
              <label className="ctrl" title="how many of the newest lines to read">
                <select value={count} onChange={(e) => setCount(Number(e.target.value))}>
                  {LINE_CHOICES.map((n) => (
                    <option key={n} value={n}>
                      last {n}
                    </option>
                  ))}
                </select>
              </label>
              <button
                className={follow ? 'btn approve' : 'btn'}
                aria-pressed={follow}
                title="re-read every 5 s"
                onClick={() => setFollow((f) => !f)}
              >
                follow {follow ? 'on' : 'off'}
              </button>
              <button className="btn" disabled={!selected || loading} onClick={() => setLogNonce((n) => n + 1)}>
                Refresh
              </button>
            </div>

            {logErr && logErr.container === selected && (
              <div className="errrow" style={{ padding: '8px 12px', borderRadius: 6, fontSize: 12 }}>
                {logErr.text}
              </div>
            )}

            <div
              ref={pane}
              className="logs-pane"
              onScroll={(e) => {
                const el = e.currentTarget
                pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24
                held.current = topRow(el)
              }}
            >
              {!selected && <div className="dimrow">Pick a container.</div>}
              {selected && !current && loading && <div className="dimrow">reading…</div>}
              {current && shown.length === 0 && (
                <div className="dimrow">{current.lines.length ? 'No line matches the filter.' : 'No log output.'}</div>
              )}
              {rows}
            </div>
            <div className="logs-status">
              {current
                ? `${shown.length} of ${current.lines.length} lines · read ${current.readAt.toLocaleTimeString()}`
                : ' '}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
