import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import { normalizeMath } from '../state/mathDelimiters'

interface Props {
  content: string
}

type MdNode = {
  type: string
  value?: string
  children?: MdNode[]
  position?: { start: { offset?: number } }
  data?: { hProperties?: { className?: string[] } }
}

function splitSoftBreaks(node: MdNode): void {
  if (!node.children) return
  const out: MdNode[] = []
  for (const child of node.children) {
    if (child.type === 'text' && child.value && child.value.includes('\n')) {
      child.value.split('\n').forEach((part, i) => {
        if (i > 0) out.push({ type: 'break' })
        if (part) out.push({ type: 'text', value: part })
      })
    } else {
      splitSoftBreaks(child)
      out.push(child)
    }
  }
  node.children = out
}

// CommonMark collapses a lone "\n" inside a paragraph to a space; chat transcripts mean
// it as a real line break. Inheriting `white-space: pre-wrap` from `.msg .text` used to
// cover that, but it also rendered the "\n" separator mdast-util-to-hast puts between
// block siblings, which double-spaced the pane — so the `.md` wrapper opts out of
// pre-wrap and the breaks are promoted to nodes here instead. Same job as remark-breaks,
// without the dependency. Literal nodes (code, inlineCode, html, math) carry no text
// children, so recursion never reaches inside them.
function remarkSoftBreaks() {
  return (tree: unknown) => {
    splitSoftBreaks(tree as MdNode)
  }
}

// remark-math typesets `$$…$$` inside a line as inline math; everyone writing it means
// display. rehype-katex picks the mode from this class.
function markDisplayMath(node: MdNode, source: string): void {
  const start = node.position?.start.offset
  if (node.type === 'inlineMath' && start !== undefined && /^\$\$(?!\$)/.test(source.slice(start, start + 3))) {
    node.data = { ...node.data, hProperties: { className: ['language-math', 'math-display'] } }
  }
  node.children?.forEach((child) => markDisplayMath(child, source))
}

function remarkDisplayMath() {
  return (tree: unknown, file: { toString(): string }) => {
    markDisplayMath(tree as MdNode, file.toString())
  }
}

// Streaming-safe: an unterminated $...$/$$...$$ mid-token just renders as
// literal text until the closing delimiter arrives, no crash.
export function MessageBody({ content }: Props) {
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath, remarkDisplayMath, remarkSoftBreaks]}
        rehypePlugins={[rehypeKatex]}
      >
        {normalizeMath(content)}
      </ReactMarkdown>
    </div>
  )
}
