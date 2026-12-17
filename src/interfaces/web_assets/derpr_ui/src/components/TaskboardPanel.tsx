import { useEffect, useState } from 'react'
import { startTaskboard, taskboardReady } from '../api/client'

type Phase = 'checking' | 'offline' | 'starting' | 'waiting' | 'ready' | 'error'

export function TaskboardPanel({ onBack }: { onBack: () => void }) {
  const [phase, setPhase] = useState<Phase>('checking')
  const [error, setError] = useState('')

  useEffect(() => {
    if (phase === 'starting' || phase === 'error') return
    const ctl = new AbortController()
    const deadline = Date.now() + 60000
    let timer: number
    async function check() {
      try {
        const ready = await taskboardReady(ctl.signal)
        if (ctl.signal.aborted) return
        if (ready) setPhase('ready')
        else if (phase !== 'waiting') setPhase('offline')
        else if (Date.now() >= deadline) {
          throw new Error('Taskboard has not answered after a minute. Check the container logs.')
        }
      } catch (e) {
        if (ctl.signal.aborted) return
        // Keep an open board (including unsaved edits) through a network hiccup.
        if (phase !== 'ready') {
          setError(e instanceof Error ? e.message : 'Could not check Taskboard.')
          setPhase('error')
          return
        }
      }
      timer = window.setTimeout(check, phase === 'waiting' ? 1000 : 10000)
    }
    if (phase === 'checking' || phase === 'waiting') void check()
    else timer = window.setTimeout(check, 10000)
    return () => {
      ctl.abort()
      window.clearTimeout(timer)
    }
  }, [phase])

  async function start() {
    setPhase('starting')
    try {
      await startTaskboard()
      setPhase('waiting')
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not start Taskboard.')
      setPhase('error')
    }
  }

  if (phase === 'ready') {
    return (
      <iframe
        className="taskboard"
        title="Taskboard"
        src="/tickets/"
        onLoad={(event) => {
          // Taskboard's own DERPR link would otherwise nest the portal inside itself.
          if (event.currentTarget.contentDocument?.location.pathname.startsWith('/derpr')) onBack()
        }}
      />
    )
  }

  return (
    <section className="taskboard taskboard-status" aria-live="polite">
      <h2>Taskboard</h2>
      {phase === 'checking' ? <p>Checking Taskboard…</p>
        : phase === 'offline' ? (
          <>
            <p>Taskboard is offline.</p>
            <button className="btn" onClick={start}>Start Taskboard</button>
          </>
        ) : phase === 'error' ? (
          <>
            <p role="alert">{error}</p>
            <button className="btn" onClick={() => setPhase('checking')}>Check again</button>
          </>
        ) : <p>Starting Taskboard…</p>}
    </section>
  )
}
