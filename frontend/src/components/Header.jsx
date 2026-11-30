/**
 * Header.jsx — Persistent top bar: logo + title, active dataset badge, current K,
 * backend status and the 5 numbered navigation tabs.
 */
import { Activity, Database, HeartPulse, Layers } from 'lucide-react'
import { useApp } from '../context/AppContext'

export const TABS = [
  '1. How K-Means Works (Simulator)',
  '2. Medical Data & Scaling',
  '3. Optimal K & Metrics',
  '4. Clinical Clusters (2D/3D)',
  '5. Live Patient Predictor',
]

export default function Header() {
  const { summary, activeK, activeTab, setActiveTab, backendError } = useApp()
  return (
    <header className="sticky top-0 z-40 border-b border-slate-700/60 bg-base/90 backdrop-blur-xl">
      <div className="mx-auto flex max-w-[1680px] flex-wrap items-center justify-between gap-4 px-6 pt-4">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-gradient-to-br from-med-cyan to-med-teal shadow-glow">
            <HeartPulse className="h-6 w-6 text-slate-900" />
          </div>
          <div>
            <h1 className="text-2xl font-extrabold tracking-tight text-slate-50">
              MedCluster AI <span className="text-med-cyan">—</span> <span className="font-semibold text-slate-300">K-Means Clinical Analytics</span>
            </h1>
            <p className="text-sm text-slate-400">Unsupervised heart-failure patient stratification · from-scratch NumPy K-Means</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <span className="flex items-center gap-2 rounded-full border border-med-cyan/40 bg-med-cyan/10 px-4 py-1.5 text-sm font-semibold text-cyan-200">
            <Database className="h-4 w-4" />
            {summary ? `${summary.name} — ${summary.rows} Patients` : 'Loading dataset…'}
          </span>
          <span className="flex items-center gap-2 rounded-full border border-med-amber/40 bg-med-amber/10 px-4 py-1.5 text-sm font-semibold text-amber-200">
            <Layers className="h-4 w-4" /> K = {activeK}
          </span>
          <span className={`flex items-center gap-2 rounded-full px-3 py-1.5 text-sm font-semibold ${backendError ? 'bg-med-coral/15 text-rose-300' : 'bg-med-teal/15 text-teal-200'}`}>
            <Activity className="h-4 w-4" /> {backendError ? 'API offline' : 'API online'}
          </span>
        </div>
      </div>
      <nav className="mx-auto flex max-w-[1680px] gap-1 overflow-x-auto px-6 pt-3">
        {TABS.map((t, i) => (
          <button
            key={t} type="button" onClick={() => setActiveTab(i)}
            className={`whitespace-nowrap rounded-t-xl border-b-2 px-5 py-3 text-base font-semibold transition ${activeTab === i ? 'border-med-cyan bg-slate-800/70 text-white' : 'border-transparent text-slate-400 hover:bg-slate-800/40 hover:text-slate-200'}`}
          >
            {t}
          </button>
        ))}
      </nav>
    </header>
  )
}
