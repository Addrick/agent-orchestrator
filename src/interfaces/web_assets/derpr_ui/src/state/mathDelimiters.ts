// remark-math only knows `$…$` and `$$…$$` fences on their own lines. Models also write
// `\(…\)`, `\[…\]`, bare `\begin{equation}` and `$$` sharing a line with the formula.
// This rewrites all of them to the forms remark-math parses. It has to run on the source:
// CommonMark reads `\[` as an escaped bracket, so the backslash is gone once it is a tree.

// Alternatives are tried left to right at each position, so code and `\\` (a LaTeX row
// break, as in `\\[4pt]`) are consumed before anything inside them can look like math.
const TOKEN = new RegExp(
  [
    // Fenced code; an unclosed fence runs to the end, as in CommonMark.
    String.raw`^[ \t>]*(?:(?:[-*+]|\d+[.)])[ \t]+)*(?<fence>\`{3,}|~{3,})[^\n]*(?:\n[\s\S]*?(?:^[ \t>]*\k<fence>[\`~]*[ \t]*$|$(?![\s\S]))|$(?![\s\S]))`,
    // Inline code.
    String.raw`(?<!\`)(?<tick>\`+)(?!\`)[\s\S]*?(?<!\`)\k<tick>(?!\`)`,
    String.raw`\\\\`,
    String.raw`\\\[(?<bracket>(?:\\[^\]]|[^\\])+?)\\\]`,
    String.raw`\\\((?<paren>(?:\\[^)]|[^\\\n]|\n(?![ \t]*\n))+?)\\\)`,
    String.raw`(?<!\$)\$\$(?!\$)(?<dollars>(?:\\[\s\S]|[^\\$]|\$(?!\$))+?)\$\$(?!\$)`,
    String.raw`(?<env>\\begin\{(?<name>(?:equation|align|alignat|gather)\*?)\}[\s\S]*?\\end\{\k<name>\})`,
    // Any other escape, so `\$` never opens math.
    String.raw`\\[$\`]`,
  ].join('|'),
  'gm',
)

// What may precede a formula that still starts its own block: quote and list markers.
const BLOCK_PREFIX = /^[ \t]*(?:(?:>|[-*+]|\d+[.)])[ \t]+|>)*$/

function display(body: string, source: string, start: number, end: number): string {
  const prefix = source.slice(source.lastIndexOf('\n', start - 1) + 1, start)
  const eol = source.indexOf('\n', end)
  const suffix = source.slice(end, eol === -1 ? undefined : eol)
  const quoted = prefix.includes('>')
  const lines = body
    .split('\n')
    .map((l) => (quoted ? l.replace(/^[ \t]*(?:>[ \t]?)+/, '') : l).trim())
    .filter(Boolean)
  if (!lines.length) return source.slice(start, end)
  if (!BLOCK_PREFIX.test(prefix) || suffix.trim()) return `$$${lines.join(' ')}$$`
  // Later lines stay in the same quote or list item: markers become indentation.
  const indent = prefix.replace(/[^\s>]/g, ' ')
  return ['$$', ...lines, '$$'].join('\n' + indent)
}

export function normalizeMath(source: string): string {
  if (!/\\[[(]|\\begin\{|\$\$/.test(source)) return source
  return source.replace(TOKEN, (match: string, ...args: unknown[]) => {
    const g = args[args.length - 1] as Record<string, string | undefined>
    const start = args[args.length - 3] as number
    if (g.paren !== undefined) {
      const body = g.paren.trim()
      if (!body) return match
      // A longer fence lets the body hold a `$`; `$$` is reserved for display math.
      return body.includes('$') ? `$$$ ${body} $$$` : `$${body}$`
    }
    const body = g.bracket ?? g.dollars ?? g.env
    return body === undefined ? match : display(body, source, start, start + match.length)
  })
}
