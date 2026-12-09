import { useRef, useState } from 'react'
import { runInfraLookup } from '../api/client'
import type {
  HfFile,
  HfFilesResult,
  HfRepo,
  HfSearchResult,
  InfraAction,
  InfraGpuStatus,
} from '../types/contracts'

// DP-536: hypr's HuggingFace provisioning as a form. hf_search → hf_files →
// install_model, the same tools hypr calls; the confirm bar and the job list
// live in InfraPanel, which owns every action.

type Kv = 'f16' | 'q8' | 'q4'

const NAME_RE = /^[a-z0-9][a-z0-9-]*$/

/** One part of a split gguf. The installer fetches a single file, so a part
 *  would land a unit koboldcpp cannot load; install_model refuses it too. */
const SPLIT_RE = /-\d{5}-of-\d{5}\.gguf$/i

const KV_HELP: Record<Kv, string> = {
  q8: 'q8 — the usual choice',
  f16: 'f16 — full precision, about twice the cache; only with room to spare',
  q4: 'q4 — half of q8 and costs quality; only when nothing else fits',
}

/** A unit-stem guess from a gguf filename: `Qwen3-8B-Q4_K_M.gguf` → `qwen3-8b-q4-k-m`. */
function suggestName(path: string): string {
  const base = path.split('/').pop() || path
  return base
    .replace(/\.gguf$/i, '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 48)
}

function gib(bytes: number): string {
  return `${(bytes / 1024 ** 3).toFixed(2)} GiB`
}

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

export function InfraInstall({
  gpu,
  enabled,
  canAct,
  ask,
}: {
  gpu?: InfraGpuStatus
  enabled: boolean
  canAct: boolean
  ask: (action: InfraAction, text: string) => void
}) {
  const [query, setQuery] = useState('')
  const [searching, setSearching] = useState(false)
  const [repos, setRepos] = useState<HfRepo[] | null>(null)
  const [repo, setRepo] = useState<string | null>(null)
  const [files, setFiles] = useState<HfFile[] | null>(null)
  const [truncated, setTruncated] = useState(false)
  // The file is stored with the repo it was listed under, so the install
  // action can never pair one repo with another repo's file.
  const [picked, setPicked] = useState<{ repo: string; file: HfFile } | null>(null)
  const file = picked?.file ?? null
  // The repo whose listing is wanted; a slower response for any other is dropped.
  const wantRepo = useRef<string | null>(null)
  const [name, setName] = useState('')
  const [ctx, setCtx] = useState('8192')
  const [kv, setKv] = useState<Kv>('q8')
  const [err, setErr] = useState('')

  const search = async () => {
    if (!query.trim()) return
    setSearching(true)
    setErr('')
    setRepos(null)
    wantRepo.current = null
    setRepo(null)
    setFiles(null)
    setPicked(null)
    try {
      const res = await runInfraLookup<HfSearchResult>({ lookup: 'hf_search', query: query.trim(), limit: 20 })
      if (res.status === 'ok') setRepos(res.models)
      else setErr(res.message || 'search failed')
    } catch (e) {
      setErr(errText(e))
    } finally {
      setSearching(false)
    }
  }

  const openRepo = async (id: string) => {
    wantRepo.current = id
    setRepo(id)
    setFiles(null)
    setPicked(null)
    setErr('')
    try {
      const res = await runInfraLookup<HfFilesResult>({ lookup: 'hf_files', repo: id })
      if (wantRepo.current !== id) return
      if (res.status === 'ok') {
        setFiles(res.files)
        setTruncated(res.truncated)
      } else setErr(res.message || 'file listing failed')
    } catch (e) {
      if (wantRepo.current === id) setErr(errText(e))
    }
  }

  const pickFile = (f: HfFile) => {
    if (!repo) return
    setPicked({ repo, file: f })
    setName(suggestName(f.path))
  }

  const ctxNum = Number(ctx)
  const nameOk = NAME_RE.test(name)
  const ctxOk = ctx === '' || (Number.isInteger(ctxNum) && ctxNum > 0)
  const ready = canAct && !!picked && !!picked.file.sha256 && nameOk && ctxOk

  const install = () => {
    if (!picked) return
    const { repo, file } = picked
    const sha256 = file.sha256
    if (!sha256) return
    const action: InfraAction = {
      action: 'install_model',
      repo,
      file: file.path,
      // The digest approved here; install_model refuses if the Hub's has moved.
      sha256,
      name,
      kv_precision: kv,
      ...(ctx === '' ? {} : { contextsize: ctxNum }),
    }
    ask(
      action,
      `Install ${repo}/${file.path} as koboldcpp-${name}.service?\n` +
        `  ${file.size_bytes} bytes (${gib(file.size_bytes)}) · sha256 ${file.sha256}\n` +
        `  contextsize ${ctx || '8192 (default)'} · kv ${kv}\n` +
        'The download runs on the node after this returns (it is listed under install jobs). ' +
        'The unit lands DISABLED: switching :5001 to it is a separate activate.',
    )
  }

  const vram =
    gpu?.status === 'ok'
      ? gpu.gpus
          .map((g) => `${g.card}: ${(g.vram_free_mib / 1024).toFixed(1)} free / ${(g.vram_total_mib / 1024).toFixed(1)} GiB`)
          .join(' · ')
      : 'VRAM unreadable'

  return (
    <section style={{ marginTop: 18 }}>
      <div className="infra-h">INSTALL A MODEL from HuggingFace</div>
      {!enabled ? (
        <div className="dimrow" style={{ fontSize: 12 }}>
          HuggingFace model tools are off on this instance (HF_TOOLS_ENABLED unset).
        </div>
      ) : (
        <>
          <form
            style={{ display: 'flex', gap: 8, alignItems: 'center', marginBottom: 8 }}
            onSubmit={(e) => {
              e.preventDefault()
              void search()
            }}
          >
            <label className="ctrl" style={{ flex: 1 }}>
              <input
                value={query}
                placeholder="search gguf repos, e.g. qwen3 8b"
                onChange={(e) => setQuery(e.target.value)}
              />
            </label>
            <button className="btn" type="submit" disabled={!canAct || searching || !query.trim()}>
              {searching ? 'searching…' : 'search'}
            </button>
          </form>
          <div className="dimrow" style={{ fontSize: 11, marginBottom: 8 }}>
            Only gguf-tagged repos are searchable; an official upstream repo never appears. Pick the community quant
            whose base_model: tag matches.
          </div>

          {err && (
            <div className="errrow" style={{ padding: '8px 12px', borderRadius: 6, fontSize: 12, marginBottom: 8 }}>
              {err}
            </div>
          )}

          <div className="infra-grid">
            {repos && (
              <div>
                <div className="infra-k" style={{ marginBottom: 4 }}>repos ({repos.length})</div>
                {repos.length === 0 && <div className="dimrow">No gguf repos match; broaden the query.</div>}
                <table className="infra-table">
                  <tbody>
                    {repos.map((r) => {
                      const base = r.tags?.find((t) => t.startsWith('base_model:'))
                      return (
                        <tr key={r.repo} style={r.repo === repo ? { background: 'var(--panel-2)' } : undefined}>
                          <td>
                            <div>{r.repo}</div>
                            {base && <div style={{ fontSize: 11, opacity: 0.6 }}>{base}</div>}
                          </td>
                          <td style={{ opacity: 0.7, whiteSpace: 'nowrap', fontSize: 11 }}>
                            {r.downloads ?? 0} dl{r.gated ? ' · gated' : ''}
                          </td>
                          <td style={{ textAlign: 'right' }}>
                            <button className="btn" disabled={!canAct} onClick={() => void openRepo(r.repo)}>
                              files
                            </button>
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            )}

            {repo && (
              <div>
                <div className="infra-k" style={{ marginBottom: 4 }}>{repo}</div>
                {!files && !err && <div className="dimrow">reading files…</div>}
                {files && files.length === 0 && <div className="dimrow">This repo has no gguf files.</div>}
                {truncated && (
                  <div className="dimrow" style={{ fontSize: 11 }}>
                    Listing is incomplete: a file not shown may still exist.
                  </div>
                )}
                {files && (
                  <table className="infra-table">
                    <tbody>
                      {files.map((f) => (
                        <tr key={f.path} style={file?.path === f.path ? { background: 'var(--panel-2)' } : undefined}>
                          <td style={{ wordBreak: 'break-all' }}>{f.path}</td>
                          <td style={{ opacity: 0.7, whiteSpace: 'nowrap' }}>{f.size_gib.toFixed(2)} GiB</td>
                          <td style={{ textAlign: 'right' }}>
                            {SPLIT_RE.test(f.path) ? (
                              <span
                                style={{ fontSize: 11, opacity: 0.6 }}
                                title="one part of a split gguf: the installer fetches a single file"
                              >
                                split
                              </span>
                            ) : f.sha256 ? (
                              <button className="btn" disabled={!canAct} onClick={() => pickFile(f)}>
                                pick
                              </button>
                            ) : (
                              <span style={{ fontSize: 11, opacity: 0.6 }} title="no sha256 published: cannot be verified">
                                no sha256
                              </span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
            )}
          </div>

          {file && (
            <div style={{ marginTop: 12, border: '1px solid var(--line)', borderRadius: 6, padding: '10px 12px' }}>
              <div style={{ fontSize: 12, marginBottom: 8 }}>
                {picked?.repo}/{file.path} · {gib(file.size_bytes)}
                <span style={{ opacity: 0.6 }}> · {vram}</span>
              </div>
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center' }}>
                <span className="infra-k">name</span>
                <label className="ctrl" style={{ width: 240 }}>
                  <input value={name} onChange={(e) => setName(e.target.value.toLowerCase())} />
                </label>
                <span className="infra-k">context</span>
                <label className="ctrl" style={{ width: 100 }}>
                  <input value={ctx} inputMode="numeric" onChange={(e) => setCtx(e.target.value.replace(/\D/g, ''))} />
                </label>
                <span className="infra-k">kv</span>
                <label className="ctrl" title={KV_HELP[kv]}>
                  <select value={kv} onChange={(e) => setKv(e.target.value as Kv)}>
                    <option value="q8">q8</option>
                    <option value="f16">f16</option>
                    <option value="q4">q4</option>
                  </select>
                </label>
                <button className="btn approve" disabled={!ready} onClick={install}>
                  install…
                </button>
              </div>
              <div className="dimrow" style={{ fontSize: 11, marginTop: 6 }}>
                {!nameOk && 'name: lowercase letters, digits and dashes. '}
                {KV_HELP[kv]}. Size the context against a model already listed of similar weight, then read VRAM before
                and after its first activate — don&apos;t trust arithmetic.
              </div>
            </div>
          )}
        </>
      )}
    </section>
  )
}
