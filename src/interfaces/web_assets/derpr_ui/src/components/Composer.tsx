import { useState, useRef, useEffect } from 'react'
import { useMicCapture } from './useMicCapture'
import { useMicStream } from './useMicStream'
import { transcribeVoice, getVoiceWebEnabled } from '../api/client'
import { fmtTok } from '../state/util'

interface Props {
  ltmOn: boolean
  onToggleLtm: () => void
  // DP-511: size of the LTM preview (null = LTM off or no recall yet) and the
  // fold button that opens/closes its dock above the composer.
  ltmTokens: number | null
  ltmOpen: boolean
  onToggleLtmOpen: () => void
  onSend: (text: string) => void
  // DP-447: set when the conversation ends on a continuable assistant reply —
  // an empty composer then offers CONTINUE instead of SEND.
  onContinue?: () => void
  // A send the engine refused as stale comes back here to be sent again.
  restoredDraft?: { text: string; seq: number } | null
  onAbort: () => void
  streaming: boolean
  // Fired as the draft changes so the store can debounce-fetch the LTM preview
  // for the real message text (DP-257). Preview-only — not the submit path.
  onDraftChange: (text: string) => void
}

// Auto-send preference persists across reloads: off by default (dictation goes
// into the draft so STT errors can be fixed), flip on once dictation is trusted.
const AUTOSEND_KEY = 'derpr.voice.autoSend'

// Grow the textarea to fit its content, capped so long drafts scroll.
const MAX_DRAFT_HEIGHT = 200

// A touch keyboard has no Shift+Enter, so there Enter is a newline and SEND is
// the button — an accidental Enter mid-thought must not fire the turn.
const TOUCH = window.matchMedia('(pointer: coarse)').matches
function autosize(el: HTMLTextAreaElement) {
  el.style.height = 'auto'
  el.style.height = Math.min(el.scrollHeight, MAX_DRAFT_HEIGHT) + 'px'
}

export function Composer({
  ltmOn, onToggleLtm, ltmTokens, ltmOpen, onToggleLtmOpen, onSend, onContinue, restoredDraft, onAbort, streaming, onDraftChange,
}: Props) {
  const [text, setText] = useState('')
  // Adjusted during render (not an effect) so the restored text lands in the
  // same paint; `seq` tells a new restore from one already applied. Seeded
  // from the current one: a remount (back from the Memory/Infra view) must
  // not re-apply a draft that was restored, and sent, before it.
  const [restoredSeq, setRestoredSeq] = useState(() => restoredDraft?.seq ?? 0)
  if (restoredDraft && restoredDraft.seq !== restoredSeq) {
    setRestoredSeq(restoredDraft.seq)
    setText(restoredDraft.text)
  }
  const continuing = !!onContinue && !text.trim()
  const [autoSend, setAutoSend] = useState(
    () => localStorage.getItem(AUTOSEND_KEY) === '1',
  )
  const [micStatus, setMicStatus] = useState<string | null>(null)
  // Whether the engine mounted the /voice/* routes (VOICE_WEB_ENABLED). Browser
  // capability alone isn't enough: with voice disabled server-side the mic
  // buttons would render fully functional and every press would end in a
  // generic 404 "transcribe failed".
  const [voiceWeb, setVoiceWeb] = useState(false)
  useEffect(() => {
    let live = true
    void getVoiceWebEnabled().then((v) => {
      if (live) setVoiceWeb(v)
    })
    return () => {
      live = false
    }
  }, [])
  const ref = useRef<HTMLTextAreaElement>(null)
  const mic = useMicCapture()

  const send = () => {
    const t = text.trim()
    if (streaming) return
    if (!t) {
      onContinue?.()
      return
    }
    onSend(t)
    setText('')
    const el = ref.current
    if (el) requestAnimationFrame(() => autosize(el)) // after the cleared value renders
  }

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey && !TOUCH) {
      // While streaming, let Enter insert a newline into the draft instead of
      // silently swallowing the keypress (send is gated anyway).
      if (streaming) return
      e.preventDefault()
      // Enter sends typed text only; CONTINUE is a deliberate click (DP-447).
      if (text.trim()) send()
    }
  }

  const grow = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setText(e.target.value)
    onDraftChange(e.target.value)
    autosize(e.target)
  }

  // Append dictated text to the draft and resize the textarea to fit.
  const appendDraft = (t: string) => {
    setText((prev) => {
      const next = (prev ? prev.replace(/\s+$/, '') + ' ' : '') + t
      // Fired from the updater so the preview sees the appended result without a
      // second text mirror; the store debounces, so a StrictMode double-call is
      // harmless.
      onDraftChange(next)
      return next
    })
    const el = ref.current
    if (el) requestAnimationFrame(() => autosize(el))
  }

  // One rule for both mic modes: auto-send (when toggled on and the engine isn't
  // mid-stream) or drop into the draft to edit. Plain closure — useMicStream
  // ref-wraps its onText argument, so staleness in the WS callback is handled
  // there; no local ref mirror needed.
  const routeDictation = (t: string) => {
    if (autoSend && !streaming) onSend(t)
    else appendDraft(t)
  }

  const stream = useMicStream(routeDictation)

  const setAutoSendPref = (on: boolean) => {
    setAutoSend(on)
    localStorage.setItem(AUTOSEND_KEY, on ? '1' : '0')
  }

  // Quick-tap race: mouseup can fire while mic.start() is still awaiting
  // getUserMedia — at that point mic.recording is still false, so a naive stop
  // bails and the deferred start then flips the mic hot with the pointer
  // already released (recording forever). Track the pending start and honor a
  // stop that arrived during it once the start resolves.
  const micStartPending = useRef(false)
  const micStopRequested = useRef(false)

  const micStart = async () => {
    if (mic.recording || micStartPending.current) return
    setMicStatus(null)
    micStopRequested.current = false
    micStartPending.current = true
    let ok: boolean
    try {
      ok = await mic.start()
    } finally {
      micStartPending.current = false
    }
    if (!ok) {
      setMicStatus('mic access denied')
      return
    }
    if (micStopRequested.current) {
      // The tap ended before the mic opened — nothing worth transcribing;
      // just release the audio graph.
      micStopRequested.current = false
      void mic.stop()
    }
  }

  const micStop = async () => {
    if (micStartPending.current) {
      micStopRequested.current = true
      return
    }
    if (!mic.recording) return
    const chunk = await mic.stop()
    if (!chunk) {
      if (mic.error) setMicStatus(mic.error)
      return
    }
    setMicStatus('transcribing…')
    try {
      const t = (await transcribeVoice(chunk.pcm, chunk.sampleRate)).trim()
      if (!t) {
        setMicStatus("didn't catch that")
        return
      }
      setMicStatus(null)
      routeDictation(t)
    } catch {
      setMicStatus('transcribe failed')
    }
  }

  const isDev = text.trim().startsWith('/')

  return (
    <div className="composer">
      <div className="cbar">
        <button
          className={'toggle-chip' + (ltmOn ? ' on' : '')}
          onClick={onToggleLtm}
          title="fetch + inject ltm_block"
        >
          <span className="sw" />
          LTM recall
        </button>
        {ltmOn && (
          <button
            className="mini ltmfold"
            onClick={onToggleLtmOpen}
            disabled={ltmTokens == null}
            title={ltmOpen ? 'hide the recalled LTM block' : 'show the recalled LTM block'}
          >
            {ltmTokens == null ? 'no recall' : `${ltmOpen ? '▾' : '▸'} ${fmtTok(ltmTokens)} tok`}
          </button>
        )}
        {voiceWeb && mic.supported && (
          <button
            className={'toggle-chip' + (autoSend ? ' on' : '')}
            onClick={() => setAutoSendPref(!autoSend)}
            title="auto-send dictation as a turn (off = drop into the draft to edit first)"
          >
            <span className="sw" />
            voice auto-send
          </button>
        )}
        {voiceWeb && stream.supported && (
          <button
            className={'toggle-chip' + (stream.active ? ' on' : '')}
            onClick={stream.toggle}
            title="always-listening dictation — continuously streams the mic and drops what you say into the composer"
          >
            <span className="sw" />
            {stream.active ? 'listening…' : 'listen'}
          </button>
        )}
        <span className="grow" />
        {stream.error && (
          <span style={{ fontSize: 10, color: 'var(--danger)' }}>{stream.error}</span>
        )}
        {micStatus && (
          <span style={{ fontSize: 10, color: 'var(--ink-faint)' }}>{micStatus}</span>
        )}
        <span
          className={isDev ? undefined : 'wide-only'}
          style={{ fontSize: 10, color: 'var(--ink-faint)' }}
        >
          {isDev ? 'dev-command → /dev_command' : 'leading / = dev-command'}
        </span>
        {!TOUCH && (
          <>
            <span className="kbd">Enter</span>
            <span style={{ fontSize: 10, color: 'var(--ink-faint)' }}>send</span>
            <span className="kbd">⇧Enter</span>
            <span style={{ fontSize: 10, color: 'var(--ink-faint)' }}>newline</span>
          </>
        )}
      </div>
      <div className="cbox">
        {/* Stays editable while streaming — drafting the next message during a
            response is fine; send() guards against submitting mid-stream. */}
        <textarea
          ref={ref}
          value={text}
          onChange={grow}
          onKeyDown={onKeyDown}
          placeholder={streaming ? 'streaming… (draft your next message)' : 'message the engine, or / for a dev command'}
        />
        {voiceWeb && mic.supported && (
          <button
            className={'send mic' + (mic.recording ? ' rec' : '')}
            title='hold to talk — e.g. "set a timer for 10 minutes"'
            onMouseDown={micStart}
            onMouseUp={micStop}
            onMouseLeave={() => (mic.recording || micStartPending.current) && micStop()}
            onTouchStart={(e) => {
              e.preventDefault()
              micStart()
            }}
            onTouchEnd={(e) => {
              e.preventDefault()
              micStop()
            }}
          >
            {mic.recording ? '● rec' : '🎙'}
          </button>
        )}
        {streaming ? (
          <button className="send" style={{ borderColor: 'rgba(229,114,114,.4)', color: 'var(--danger)', background: 'var(--danger-bg)' }} onClick={onAbort}>
            ■ stop
          </button>
        ) : (
          <button
            className="send"
            onClick={send}
            disabled={!text.trim() && !continuing}
            title={continuing ? 'let the model carry on from where its last reply stops' : undefined}
          >
            {continuing ? '▶ CONTINUE' : 'SEND'}
          </button>
        )}
      </div>
    </div>
  )
}
