import type { InfraModel, InfraModels as ModelsStatus, ModelBench } from '../types/contracts'
import { gib } from './infraFormat'

// DP-556: every model that can serve :5001 as one comparison table. Speeds and
// battery scores are measured numbers from config/model_benchmarks.json, joined
// server-side; a blank cell means nobody has measured it.

const KV_NAMES = ['f16', 'q8', 'q4']

type Range = [number, number]

function rangeText([low, high]: Range): string {
  const [a, b] = [Math.round(low).toLocaleString(), Math.round(high).toLocaleString()]
  return a === b ? a : `${a}–${b}`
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

export function InfraModels({
  models,
  canAct,
  onActivate,
}: {
  models: Extract<ModelsStatus, { status: 'ok' }>
  canAct: boolean
  onActivate: (m: InfraModel) => void
}) {
  const rows = [...models.models].sort(byUse)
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
              {rows.map((m) => {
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
