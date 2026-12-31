import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { Persona, Skill, SkillSource } from '../types/contracts'
import type { PortalStore } from '../state/store'
import * as api from '../api/client'

// Inspector · Skills (DP-567). The library is shared by every persona, so
// adding, updating and removing apply at once; which skills THIS persona has
// is a draft with its own save, like the Tools tab.

type Note = { kind: 'ok' | 'warn' | 'err'; text: string }

const UNAVAILABLE = '__unavailable__'
const short = (commit: string | null) => (commit ? commit.slice(0, 7) : '')
const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`

// Where the installed text can be read. Only GitHub's address form is known.
function sourceLink(s: SkillSource): string {
  if (!s.url?.startsWith('https://github.com/') || !s.commit) return s.url ?? ''
  return `${s.url}/tree/${s.commit}${s.subdir ? `/${encodeURI(s.subdir)}` : ''}`
}

export function SkillsPane({ persona, store }: { persona: Persona | null; store: PortalStore }) {
  const [sources, setSources] = useState<SkillSource[] | null>(null)
  const [busy, setBusy] = useState('') // what is running, '' = nothing
  const [note, setNote] = useState<Note | null>(null)
  const [adding, setAdding] = useState(false)
  const [url, setUrl] = useState('')
  const [expanded, setExpanded] = useState<Set<string>>(new Set())
  const fileRef = useRef<HTMLInputElement>(null)

  const saved = useMemo(() => persona?.skills ?? [], [persona])
  const [draft, setDraft] = useState<Set<string>>(() => new Set(saved))
  // Follow the saved list when it changes elsewhere (`/set skills`, a save).
  const savedKey = saved.join(' ')
  const [seededFrom, setSeededFrom] = useState(savedKey)
  if (seededFrom !== savedKey) {
    setSeededFrom(savedKey)
    setDraft(new Set(saved))
  }
  const dirty = draft.size !== saved.length || saved.some((id) => !draft.has(id))

  const load = useCallback(async () => {
    try {
      setSources(await api.getSkills())
    } catch (e) {
      setNote({ kind: 'err', text: `could not load the skill library: ${(e as Error).message}` })
    }
  }, [])
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect -- load on mount
    load()
  }, [load])

  // Run one change, then show the library as it is now, whatever happened.
  const run = async (what: string, change: () => Promise<Note>) => {
    setBusy(what)
    setNote(null)
    try {
      const done = await change()
      setNote(done)
    } catch (e) {
      setNote({ kind: 'err', text: (e as Error).message })
    }
    await load()
    setBusy('')
  }

  const open = (id: string) => setExpanded((x) => new Set(x).add(id))
  const added = (source: SkillSource): Note => {
    open(source.id)
    setUrl('')
    setAdding(false)
    return {
      kind: source.problems.length ? 'warn' : 'ok',
      text:
        `Added ${plural(source.skills.length, 'skill')} from ${source.id}. ` +
        'Switch on the ones this persona should have, then save.' +
        (source.problems.length ? ` ${source.problems.length} could not be used, see below.` : ''),
    }
  }
  const addUrl = () => run('add', async () => added(await api.addSkillSource(url.trim())))
  const upload = (file: File) =>
    run('add', async () => {
      const skill = await api.uploadSkill(file)
      open('uploads')
      setAdding(false)
      return { kind: 'ok', text: `Uploaded ${skill.name}. Switch it on to use it, then save.` }
    })
  const update = (s: SkillSource) =>
    run(`update ${s.id}`, async () => {
      const { source, changed } = await api.updateSkillSource(s.id)
      if (!changed) return { kind: 'ok', text: `${s.id} is already at the newest commit.` }
      return {
        kind: source.problems.length ? 'warn' : 'ok',
        text: `${s.id} updated: ${short(s.commit)} → ${short(source.commit)}.`,
      }
    })
  const usersOf = (skills: Skill[]) => [...new Set(skills.flatMap((k) => k.used_by))].sort()
  const remove = (label: string, skills: Skill[], change: () => Promise<void>) => {
    const users = usersOf(skills)
    const used = users.length ? `\n\nIn use by: ${users.join(', ')}. They lose it until it is added again.` : ''
    if (!window.confirm(`Remove ${label} from the library?${used}`)) return
    run(`remove ${label}`, async () => {
      await change()
      return { kind: 'ok', text: `Removed ${label}.` }
    })
  }

  const setSkills = (ids: string[], on: boolean) =>
    setDraft((d) => {
      const next = new Set(d)
      for (const id of ids) {
        if (on) next.add(id)
        else next.delete(id)
      }
      return next
    })

  const save = () =>
    run('save', async () => {
      const r = await store.savePersona({ skills: [...draft] })
      if (r.result === 'success' && !r.rejected_fields.length) return { kind: 'ok', text: 'saved' }
      const why = r.rejected_reasons?.skills
      return { kind: 'err', text: why ? `not saved — skills must be ${why}` : 'save failed — unchanged' }
    })

  if (!persona) return <div className="dimrow">no persona loaded</div>

  const skillRow = (k: Skill, uploaded: boolean) => {
    const on = draft.has(k.id)
    const others = k.used_by.filter((n) => n !== persona.name)
    return (
      <div className="toolrow" key={k.id}>
        <div className="tt">
          <span className="nm" title={k.id}>
            {k.name}
          </span>
          {uploaded && (
            <button
              className="mini"
              disabled={!!busy}
              onClick={() => remove(k.name, [k], () => api.removeUploadedSkill(k.name))}
            >
              remove
            </button>
          )}
          <button
            className={'en' + (on ? ' on' : '')}
            role="switch"
            aria-checked={on}
            aria-label={`${k.name} skill`}
            disabled={!!busy}
            onClick={() => setSkills([k.id], !on)}
          >
            <span className="sw" />
          </button>
        </div>
        <div className="ds skilldesc" title={k.description}>
          {k.description}
        </div>
        {others.length > 0 && <div className="ds skillusers">also on for {others.join(', ')}</div>}
      </div>
    )
  }

  // where a repository came from, and what can be done with it
  const sourceInfo = (s: SkillSource) => (
    <div className="skillsrc">
      {s.kind === 'git' && (
        <div className="line">
          <a href={sourceLink(s)} target="_blank" rel="noreferrer">
            {(s.url ?? '').replace(/^https:\/\//, '')}
            {s.subdir ? `/${s.subdir}` : ''}
          </a>
          <span title={`${s.commit}${s.updated_at ? ` · installed ${s.updated_at}` : ''}`}>
            {s.ref && s.ref !== s.commit ? `${s.ref} @ ` : ''}
            {short(s.commit)}
          </span>
          <span className="grow" />
          <button
            className="mini"
            disabled={!!busy}
            title="fetch the newest commit"
            onClick={() => update(s)}
          >
            {busy === `update ${s.id}` ? 'updating…' : 'update'}
          </button>
          <button
            className="mini"
            disabled={!!busy}
            onClick={() => remove(s.id, s.skills, () => api.removeSkillSource(s.id))}
          >
            remove
          </button>
        </div>
      )}
      {s.problems.map((p) => (
        <div className="problem" key={p}>
          ⚠ {p}
        </div>
      ))}
    </div>
  )

  const installed = new Set((sources ?? []).flatMap((s) => s.skills.map((k) => k.id)))
  // Saved ids the library does not have. Shown until saved, so that switching
  // one off can be undone.
  const unavailable = sources
    ? [...new Set([...saved, ...draft])].filter((id) => !installed.has(id)).sort()
    : []
  const groups = [
    ...(sources ?? []).map((s) => ({
      key: s.id,
      label: s.id,
      ids: s.skills.map((k) => k.id),
      warn: s.problems.length ? plural(s.problems.length, 'problem') : '',
      body: () => (
        <>
          {sourceInfo(s)}
          {s.skills.map((k) => skillRow(k, s.kind === 'upload'))}
        </>
      ),
    })),
    ...(unavailable.length
      ? [
          {
            key: UNAVAILABLE,
            label: 'not in the library',
            ids: unavailable,
            warn: '',
            body: () => (
              <>
                {unavailable.map((id) => (
                  <div className="toolrow" key={id}>
                    <div className="tt">
                      <span className="nm">{id}</span>
                      <button
                        className={'en' + (draft.has(id) ? ' on' : '')}
                        role="switch"
                        aria-checked={draft.has(id)}
                        aria-label={`${id} skill`}
                        disabled={!!busy}
                        onClick={() => setSkills([id], !draft.has(id))}
                      >
                        <span className="sw" />
                      </button>
                    </div>
                    <div className="ds">
                      its source was removed, or an update dropped it — kept for when it is back; off
                      drops it
                    </div>
                  </div>
                ))}
              </>
            ),
          },
        ]
      : []),
  ]
  const formOpen = adding || sources?.length === 0

  return (
    <div className="insp-pane active">
      {persona.skill_delivery === 'none' && (
        <div className="toolnote warn">
          {persona.effective_model_name ?? persona.model_name} cannot use skills: opencode runs on a
          machine that does not have the library. They take effect if you change the model.
        </div>
      )}
      {note && <div className={'toolnote ' + note.kind}>{note.text}</div>}

      <div className="bulkrow">
        <span className="lbl">skill library</span>
        {sources?.length !== 0 && (
          <button
            className="mini addskill"
            disabled={!!busy}
            aria-expanded={formOpen}
            onClick={() => setAdding((a) => !a)}
          >
            {adding ? 'cancel' : '+ Add skill'}
          </button>
        )}
      </div>
      {formOpen && (
        <form
          className="skilladd"
          onSubmit={(e) => {
            e.preventDefault()
            if (url.trim()) addUrl()
          }}
        >
          <label htmlFor="skill-url">
            Git repository with one or more SKILL.md files, or a GitHub / GitLab link to one folder
          </label>
          <div className="line">
            <div className="ctrl">
              <input
                id="skill-url"
                value={url}
                disabled={!!busy}
                placeholder="https://github.com/owner/repo"
                autoComplete="off"
                spellCheck={false}
                onChange={(e) => setUrl(e.target.value)}
              />
            </div>
            <button className="savebtn" type="submit" disabled={!url.trim() || !!busy}>
              {busy === 'add' ? 'adding…' : 'Add skill'}
            </button>
          </div>
          <div className="line">
            <button
              className="mini"
              type="button"
              disabled={!!busy}
              onClick={() => fileRef.current?.click()}
            >
              or upload a SKILL.md
            </button>
            <input
              ref={fileRef}
              type="file"
              accept=".md"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0]
                e.target.value = '' // so the same file can be picked again
                if (file) upload(file)
              }}
            />
          </div>
          <div className="hint">
            A skill is instructions the persona will follow. Read it before you switch it on.
          </div>
        </form>
      )}
      {sources === null && !note && <div className="dimrow">loading…</div>}

      {groups.map((g) => {
        const isOpen = expanded.has(g.key)
        const on = g.ids.filter((id) => draft.has(id)).length
        return (
          <div key={g.key}>
            <div
              className={'section toolgrp' + (isOpen ? '' : ' collapsed')}
              onClick={() =>
                setExpanded((x) => {
                  const next = new Set(x)
                  if (!next.delete(g.key)) next.add(g.key)
                  return next
                })
              }
            >
              <span className="skillgrp">{g.label}</span>
              <span className="pill">{g.ids.length}</span>
              {g.warn && <span className="pill bindwarn">{g.warn}</span>}
              <span className="desc">{on ? `${on} on` : 'none on'}</span>
              <span
                className="grpbulk tristate"
                role="group"
                aria-label={`set all ${g.label} skills`}
                onClick={(e) => e.stopPropagation()}
              >
                {(['off', 'on'] as const).map((s) => (
                  <button
                    key={s}
                    className="tri"
                    disabled={!!busy}
                    title={`switch all ${g.label} skills ${s}`}
                    onClick={() => setSkills(g.ids, s === 'on')}
                  >
                    {s}
                  </button>
                ))}
              </span>
              <span className="car">▾</span>
            </div>
            {isOpen && g.body()}
          </div>
        )
      })}

      <div className="savebar">
        {dirty && <span className="savestatus">unsaved changes</span>}
        <span className="grow" />
        <button className="mini" onClick={() => setDraft(new Set(saved))} disabled={!dirty || !!busy}>
          reset
        </button>
        <button className="savebtn" onClick={save} disabled={!dirty || !!busy}>
          {busy === 'save' ? 'saving…' : 'save'}
        </button>
      </div>
    </div>
  )
}
