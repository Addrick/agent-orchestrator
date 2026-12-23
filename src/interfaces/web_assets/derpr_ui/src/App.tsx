import { useEffect, useMemo, useState } from 'react'
import { usePortalStore } from './state/store'
import { useKeyboardViewport, useMobile } from './state/useMobile'
import { readPref, writePref } from './state/persist'
import { TopBar } from './components/TopBar'
import { NavRail } from './components/NavRail'
import { Channels } from './components/Channels'
import { Conversation } from './components/Conversation'
import { Inspector } from './components/Inspector'
import { NewPersonaModal } from './components/NewPersonaModal'
import { MemoryPanel } from './components/MemoryPanel'
import { InfraPanel } from './components/InfraPanel'
import { LogsPanel } from './components/LogsPanel'
import { TaskboardPanel } from './components/TaskboardPanel'
import { StatusLine } from './components/StatusLine'

export type PortalView = 'chat' | 'memory' | 'infra' | 'logs' | 'taskboard'

interface Collapsed {
  rail: boolean
  chan: boolean
  insp: boolean
}

const COLLAPSED_DEFAULT: Collapsed = { rail: false, chan: false, insp: false }

// Coerce a persisted collapse blob to Collapsed — any missing/garbage field
// falls back to expanded (DP-273).
function validateCollapsed(raw: unknown): Collapsed {
  const o = raw && typeof raw === 'object' ? (raw as Record<string, unknown>) : {}
  return { rail: Boolean(o.rail), chan: Boolean(o.chan), insp: Boolean(o.insp) }
}

export default function App() {
  const store = usePortalStore()
  const [collapsed, setCollapsed] = useState<Collapsed>(() =>
    readPref('collapsed', COLLAPSED_DEFAULT, validateCollapsed),
  )
  const [newPersonaOpen, setNewPersonaOpen] = useState(false)
  const [view, setView] = useState<PortalView>('chat')
  // On a phone the side panels are drawers (DP-557): one at a time, closed on
  // load, and kept apart from the saved desktop folds.
  const mobile = useMobile()
  const [drawer, setDrawer] = useState<'chan' | 'insp' | null>(null)
  useKeyboardViewport(mobile)
  const folds = useMemo<Collapsed>(
    () =>
      mobile ? { rail: false, chan: drawer !== 'chan', insp: drawer !== 'insp' } : collapsed,
    [mobile, drawer, collapsed],
  )

  // The collapse rules in theme.css and mobile.css key off classes on <body>.
  useEffect(() => {
    const b = document.body
    b.classList.toggle('no-rail', folds.rail)
    b.classList.toggle('no-chan', folds.chan)
    b.classList.toggle('no-insp', folds.insp)
  }, [folds])

  // Persist the panel folds so the layout survives a reload (DP-273).
  useEffect(() => writePref('collapsed', collapsed), [collapsed])

  const toggle = (k: keyof Collapsed) => {
    if (!mobile) setCollapsed((c) => ({ ...c, [k]: !c[k] }))
    else if (k !== 'rail') setDrawer((d) => (d === k ? null : k))
  }
  const navigate = (v: PortalView) => {
    setDrawer(null)
    setView(v)
  }

  return (
    <div className={'app view-' + view}>
      <TopBar
        store={store}
        collapsed={folds}
        toggle={toggle}
        onNewPersona={() => setNewPersonaOpen(true)}
      />
      <StatusLine />
      <div className="body">
        <NavRail view={view} onNavigate={navigate} />
        {view === 'chat' ? (
          <>
            <Channels store={store} onPicked={() => setDrawer(null)} />
            <Conversation store={store} />
            <Inspector store={store} />
            {mobile && drawer && (
              <button
                className="drawer-scrim"
                aria-label="close panel"
                onClick={() => setDrawer(null)}
              />
            )}
          </>
        ) : view === 'memory' ? (
          <MemoryPanel />
        ) : view === 'logs' ? (
          <LogsPanel />
        ) : view === 'taskboard' ? (
          <TaskboardPanel onBack={() => setView('chat')} />
        ) : (
          <InfraPanel />
        )}
      </div>
      {newPersonaOpen && (
        <NewPersonaModal store={store} onClose={() => setNewPersonaOpen(false)} />
      )}
    </div>
  )
}
