/**
 * MetricCard.jsx — Glassmorphic KPI card (icon, label, big value, optional hint/delta).
 * Also exports the generic <Card> container and a <Toggle> switch used across tabs.
 */
import { motion } from 'framer-motion'

export function Card({ title, icon: Icon, right, children, className = '' }) {
  return (
    <section className={`glass rounded-2xl p-5 ${className}`}>
      {(title || right) && (
        <header className="mb-4 flex items-center justify-between gap-3">
          <h3 className="flex items-center gap-2 text-lg font-semibold text-slate-100">
            {Icon && <Icon className="h-5 w-5 text-med-cyan" />}
            {title}
          </h3>
          {right}
        </header>
      )}
      {children}
    </section>
  )
}

export default function MetricCard({ icon: Icon, label, value, hint, accent = '#06B6D4', delta }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}
      className="glass rounded-2xl p-4"
      style={{ borderTop: `3px solid ${accent}` }}
    >
      <div className="flex items-center gap-2 text-sm font-medium uppercase tracking-wide text-slate-400">
        {Icon && <Icon className="h-4 w-4" style={{ color: accent }} />}
        {label}
      </div>
      <div className="mt-1 flex items-baseline gap-2">
        <span className="font-mono text-3xl font-bold text-slate-50">{value}</span>
        {delta && <span className={`text-sm font-semibold ${delta.startsWith('-') ? 'text-med-coral' : 'text-med-teal'}`}>{delta}</span>}
      </div>
      {hint && <div className="mt-1 text-sm text-slate-400">{hint}</div>}
    </motion.div>
  )
}

/** Accessible ON/OFF switch with a label. */
export function Toggle({ checked, onChange, label, sub }) {
  return (
    <button
      type="button" role="switch" aria-checked={checked} onClick={() => onChange(!checked)}
      className={`flex w-full items-center justify-between gap-4 rounded-xl border px-4 py-3 text-left transition ${checked ? 'border-med-teal/60 bg-med-teal/10' : 'border-slate-600/60 bg-slate-800/40'}`}
    >
      <span>
        <span className="block text-base font-semibold text-slate-100">{label}</span>
        {sub && <span className="block text-sm text-slate-400">{sub}</span>}
      </span>
      <span className="flex items-center gap-2">
        <span className={`text-sm font-bold ${checked ? 'text-med-teal' : 'text-slate-400'}`}>{checked ? 'ON' : 'OFF'}</span>
        <span className={`relative h-7 w-12 rounded-full transition ${checked ? 'bg-med-teal' : 'bg-slate-600'}`}>
          <span className={`absolute top-1 h-5 w-5 rounded-full bg-white shadow transition-all ${checked ? 'left-6' : 'left-1'}`} />
        </span>
      </span>
    </button>
  )
}

/** Small segmented control: options = [{value, label}] */
export function Segmented({ value, onChange, options }) {
  return (
    <div className="inline-flex rounded-xl border border-slate-600/60 bg-slate-900/60 p-1">
      {options.map((o) => (
        <button
          key={o.value} type="button" onClick={() => onChange(o.value)}
          className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${value === o.value ? 'bg-med-cyan text-slate-900 shadow-glow' : 'text-slate-300 hover:text-white'}`}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function ErrorBanner({ message }) {
  if (!message) return null
  return <div className="rounded-xl border border-med-coral/60 bg-med-coral/10 px-4 py-3 text-base text-rose-200">{message}</div>
}

export function Spinner({ label = 'Computing…' }) {
  return (
    <div className="flex items-center gap-3 text-slate-300">
      <span className="h-5 w-5 animate-spin rounded-full border-2 border-med-cyan border-t-transparent" />
      {label}
    </div>
  )
}
