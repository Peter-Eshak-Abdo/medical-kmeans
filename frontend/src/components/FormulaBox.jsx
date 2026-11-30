/**
 * FormulaBox.jsx — Renders a LaTeX formula with KaTeX inside a highlighted card.
 * `active` adds a glowing border (used to show WHICH equation is running right now).
 */
import { useMemo } from 'react'
import katex from 'katex'

export default function FormulaBox({ title, tex, caption, active = false, color = '#06B6D4' }) {
  const html = useMemo(() => katex.renderToString(tex, { throwOnError: false, displayMode: true }), [tex])
  return (
    <div
      className={`rounded-xl border px-4 py-3 transition-all duration-300 ${active ? 'bg-slate-900/80' : 'border-slate-700/60 bg-slate-900/40 opacity-60'}`}
      style={active ? { borderColor: color, boxShadow: `0 0 22px ${color}55` } : undefined}
    >
      {title && <div className="text-sm font-bold uppercase tracking-wider" style={{ color: active ? color : '#94A3B8' }}>{title}</div>}
      <div className="formula overflow-x-auto py-1 text-slate-100" dangerouslySetInnerHTML={{ __html: html }} />
      {caption && <div className="text-sm text-slate-400">{caption}</div>}
    </div>
  )
}
