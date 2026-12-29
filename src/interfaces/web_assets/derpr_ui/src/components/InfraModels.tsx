import { Fragment, useState } from 'react'
import { readPref, writePref } from '../state/persist'
import type { InfraModel, InfraModels as ModelsStatus, ModelBench } from '../types/contracts'
import { gib } from './infraFormat'

// DP-556: every model that can serve :5001 as one comparison table. Speeds and
// battery scores are measured numbers from config/model_benchmarks.json, joined
// server-side; a blank cell means nobody has measured it.
// DP-563: rows are grouped by base model family with collapsible headers.

const KV_NAMES = ['f16', 'q8', 'q4']
const COLLAPSED_KEY = 'infra_collapsed_groups'

type Range = [number, number]

function rangeText([low, high]: Range): string {
  const [a, b] = [Math.round(low).toLocaleString(), Math.round(high).toLocaleString()]
  return a === b ? a : `${a}–${b}`
}

/** Base model family for grouping, derived from filename + unit name.
 *  Specific families come before broader ones (Flash-Next before Qwen 3.8). */
function modelBase(m: InfraModel): string {
  const s = `${m.file ?? ''} ${m.name}`
  if (/flash[-_ ]?next/i.test(s)) return 'Flash-Next'
  if (/qwen[-_ ]?4/i.test(s)) return 'Qwen 4'
  if (/qwen[-_ ]?3\.?8/i.test(s)) return 'Qwen 3.8'
  if (/qwen[-_ ]?3\.?6/i.test(s)) return 'Qwen 3.6'
  if (/qwen[-_ ]?3\.?5/i.test(s)) return 'Qwen 3.5'
  if (/glimmer/i.test(s)) return 'Glimmer'
  if (/nemochonk/i.test(s)) return 'NemoChonk'
  if (/inkling/i.test(s)) return 'Inkling'
  if (/fable|gemma[-_ ]?4/i.test(s)) return 'Gemma 4'
  return 'Other'
}

/** `max` is the fastest row, so bars compare down the column. */
function SpeedCell({ range, max, speed }: { range?: Range; max: number; speed?: ModelBench['speed'] }) {
  if (!range) return <td className="none">—</td>
  const [low, high] = range
  return (
    <td title={speed && `${speed.conditions} · measured ${speed.date}`}>
      {rangeText(range)}
      <div className="infra-range">
        <i style={{ left: `${(97 * low) / max}%`, width: `${(97 * (high - low)) / max}%` }} />
      </div>
    </td>
  )
}

function BatteryCell({ battery }: { battery?: ModelBench['battery'] }) {
  if (!battery) return <td className="none">—</td>
  const sets = Object.entries(battery.sets)
  const right = sets.reduce((n, [, [r]]) => n + r, 0)
  const asked = sets.reduce((n, [, [, a]]) => n + a, 0)
  const detail = [
    ...sets.map(([name, [r, a]]) => `${name} ${r}/${a}`),
    `loops ${battery.loops}`,
    `leaked tool calls ${battery.tool_leaks}`,
    `run ${battery.date}`,
  ].join('\n')
  return (
    <td title={detail}>
      {Math.round((100 * right) / asked)}%{' '}
      <span className="none">
        {right}/{asked}
      </span>
      {battery.loops > 0 && <span className="pill bindwarn">loops</span>}
    </td>
  )
}

/** The serving model first, then fastest decode; unmeasured last. */
function byUse(a: InfraModel, b: InfraModel): number {
  const rank = (m: InfraModel) => (m.state === 'active' ? Infinity : (m.bench?.speed?.decode?.[1] ?? 0))
  const [ra, rb] = [rank(a), rank(b)]
  return ra === rb ? a.name.localeCompare(b.name) : rb - ra
}

interface ModelGroup {
  base: string
  rows: InfraModel[]
  hasActive: boolean
  bestDecode: number
}

function groupModels(rows: InfraModel[]): ModelGroup[] {
  const byBase = new Map<string, InfraModel[]>()
  for (const m of rows) {
    const base = modelBase(m)
    const list = byBase.get(base)
    if (list) list.push(m)
    else byBase.set(base, [m])
  }
  const groups: ModelGroup[] = []
  for (const [base, list] of byBase) {
    list.sort(byUse)
    const hasActive = list.some((m) => m.state === 'active')
    const bestDecode = Math.max(0, ...list.map((m) => m.bench?.speed?.decode?.[1] ?? 0))
    groups.push({ base, rows: list, hasActive, bestDecode })
  }
  groups.sort((a, b) => {
    if (a.hasActive !== b.hasActive) return a.hasActive ? -1 : 1
    return a.bestDecode === b.bestDecode ? a.base.localeCompare(b.base) : b.bestDecode - a.bestDecode
  })
  return groups
}

function loadCollapsed(): string[] {
  return readPref<string[]>(COLLAPSED_KEY, [], (raw) =>
    Array.isArray(raw) ? raw.filter((x): x is string => typeof x === 'string') : [],
  )
}

export function InfraModels({
  models,
  canAct,
  onActivate,
}: {
  models: Extract<ModelsStatus, { status: 'ok' }>
  canAct: boolean
  onActivate: (m: InfraModel) => void
}) {
  const [collapsed, setCollapsed] = useState<string[]>(loadCollapsed)
  const toggleGroup = (base: string) => {
    setCollapsed((prev) => {
      const next = prev.includes(base) ? prev.filter((b) => b !== base) : [...prev, base]
      writePref(COLLAPSED_KEY, next)
      return next
    })
  }

  const rows = models.models
  const groups = groupModels(rows)
  const fastest = (key: 'decode' | 'prefill') =>
    Math.max(1, ...rows.map((m) => m.bench?.speed?.[key]?.[1] ?? 0))
  const maxDecode = fastest('decode')
  const maxPrefill = fastest('prefill')

  return (
    <>
      {rows.length === 0 && <div className="dimrow">No switchable models reported.</div>}
      {rows.length > 0 && (
        <div className="infra-scroll">
          <table className="infra-table infra-models">
            <thead>
              <tr>
                <th>model</th>
                <th>engine</th>
                <th>size</th>
                <th>ctx · kv</th>
                <th title="Generation speed, lowest to highest measured. Hover a value for the conditions.">
                  decode tok/s
                </th>
                <th title="Prompt reading speed, lowest to highest measured. Hover a value for the conditions.">
                  prefill tok/s
                </th>
                <th title="Right answers in the short model battery. Few questions per set, so gaps of several points mean little. Hover for the sets.">
                  battery
                </th>
                <th />
              </tr>
            </thead>
            <tbody>
              {groups.map((g) => {
                const isCollapsed = collapsed.includes(g.base)
                return (
                  <Fragment key={g.base}>
                    <tr className="infra-group">
                      <td colSpan={8}>
                        <button
                          type="button"
                          className="infra-group-btn"
                          aria-expanded={!isCollapsed}
                          onClick={() => toggleGroup(g.base)}
                        >
                          <span className="infra-group-caret" aria-hidden="true">
                            {isCollapsed ? '▸' : '▾'}
                          </span>
                          <span>{g.base}</span>
                          <span className="infra-group-count">{g.rows.length}</span>
                          {g.hasActive && (
                            <span className="infra-group-active">
                              <span className="infra-dot on" />
                              active
                            </span>
                          )}
                          <span className="infra-group-meta">
                            {isCollapsed && g.bestDecode > 0
                              ? `up to ${Math.round(g.bestDecode).toLocaleString()} tok/s`
                              : ''}
                          </span>
                        </button>
                      </td>
                    </tr>
                    {!isCollapsed &&
                      g.rows.map((m) => {
                        const active = m.state === 'active'
                        const speed = m.bench?.speed
                        const ctxKv = [
                          m.contextsize ? `${Math.round(m.contextsize / 1024)}k` : '',
                          m.quantkv !== undefined ? (KV_NAMES[m.quantkv] ?? `kv ${m.quantkv}`) : '',
                        ].filter(Boolean)
                        return (
                          <tr key={m.unit} className={active ? 'on' : undefined}>
                            <td className="model" title={`${m.unit}${m.file ? `\n${m.file}` : ''}`}>
                              <div>
                                <span className={'infra-dot' + (active ? ' on' : '')} />
                                {m.name}
                                {m.tier === 'cold' && (
                                  <span
                                    className="pill"
                                    title="cold archive tier: activating promotes it to the hot tier first, which takes minutes"
                                  >
                                    cold
                                  </span>
                                )}
                                {m.pinned && <span className="pill">pinned</span>}
                              </div>
                              {m.file && <div className="file">{m.file}</div>}
                            </td>
                            <td>
                              {m.engine || '—'}
                              {m.host_vmid && <span className="none"> CT{m.host_vmid}</span>}
                            </td>
                            <td>{m.size_bytes ? gib(m.size_bytes) : '—'}</td>
                            <td>{ctxKv.join(' · ') || '—'}</td>
                            <SpeedCell range={speed?.decode} max={maxDecode} speed={speed} />
                            <SpeedCell range={speed?.prefill} max={maxPrefill} speed={speed} />
                            <BatteryCell battery={m.bench?.battery} />
                            <td style={{ textAlign: 'right' }}>
                              {active ? (
                                <span style={{ color: 'var(--ok)' }}>active</span>
                              ) : (
                                <>
                                  {m.state !== 'inactive' && <span className="pill bindwarn">{m.state}</span>}{' '}
                                  <button className="btn" disabled={!canAct} onClick={() => onActivate(m)}>
                                    activate
                                  </button>
                                </>
                              )}
                            </td>
                          </tr>
                        )
                      })}
                  </Fragment>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
      {(models.hosts ?? []).map((h) =>
        h.running && !h.error ? null : (
          <div key={h.vmid} className="dimrow">
            CT{h.vmid}: {h.error || `stopped; models as of ${new Date(h.as_of ?? '').toLocaleString()}`}
          </div>
        ),
      )}
      {!!models.skipped?.length && (
        <details className="dimrow">
          <summary>{models.skipped.length} cannot start</summary>
          {models.skipped.map((m) => (
            <div key={m.unit}>
              {m.unit} (CT{m.host_vmid}): {m.problem}
            </div>
          ))}
        </details>
      )}
    </>
  )
}
