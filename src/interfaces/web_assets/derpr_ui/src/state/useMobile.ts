import { useEffect, useState } from 'react'

// Must match the main query in styles/mobile.css. Covers phones both ways up and
// portrait tablets: below it the four desktop columns leave no room to read.
// Large phones on their side are 901-956px wide, hence the second clause; it
// stops short of 960px tablets, which get this short when their keyboard opens.
const MOBILE_QUERY = '(max-width: 900px), (max-width: 959px) and (max-height: 480px)'

export function useMobile(): boolean {
  const [mobile, setMobile] = useState(() => window.matchMedia(MOBILE_QUERY).matches)
  useEffect(() => {
    const mq = window.matchMedia(MOBILE_QUERY)
    const onChange = () => setMobile(mq.matches)
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])
  return mobile
}

// Less than this is browser chrome sliding in or out, not a keyboard.
const KEYBOARD_MIN_PX = 150

/** Size the app to the part of the screen the on-screen keyboard leaves free
 *  (`--app-h`), and mark <body> `kb-open` meanwhile. iOS lays the keyboard over
 *  the page without shrinking any CSS viewport unit, so CSS alone would leave
 *  the composer underneath it. */
export function useKeyboardViewport(mobile: boolean): void {
  useEffect(() => {
    const vv = window.visualViewport
    // No touch, no on-screen keyboard: making a desktop window shorter while
    // typing must not count as one, since nothing would then clear `kb-open`.
    if (!mobile || !vv || !window.matchMedia('(pointer: coarse)').matches) return
    const root = document.documentElement
    // Tallest viewport seen per width, i.e. per orientation: Android shrinks
    // the window itself, so there is no other keyboard-free height to compare.
    const tallest = new Map<number, number>()
    const update = () => {
      // Pinch-zoom also shrinks the visual viewport; it must not relayout.
      if (vv.scale > 1.01) return
      const width = Math.round(window.innerWidth)
      const full = Math.max(tallest.get(width) ?? 0, vv.height)
      tallest.set(width, full)
      const open =
        full - vv.height > KEYBOARD_MIN_PX &&
        !!document.activeElement?.matches('input, textarea, select')
      document.body.classList.toggle('kb-open', open)
      root.style.setProperty('--app-h', `${Math.round(vv.height)}px`)
      // iOS scrolls the page to reveal the focused field; the app has already
      // been resized to do that, so undo it.
      if (open) window.scrollTo(0, 0)
    }
    update()
    vv.addEventListener('resize', update)
    vv.addEventListener('scroll', update)
    return () => {
      vv.removeEventListener('resize', update)
      vv.removeEventListener('scroll', update)
      document.body.classList.remove('kb-open')
      root.style.removeProperty('--app-h')
    }
  }, [mobile])
}
