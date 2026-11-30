/**
 * App.jsx — Main shell: sticky header + tab routing.
 *
 * Tabs are mounted LAZILY (on first visit) and then kept alive (hidden with CSS),
 * so the simulator keeps its state while you look at another tab, and no tab calls
 * the API before the user opens it.
 */
import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { RefreshCw, ServerCrash } from 'lucide-react'
import Header from './components/Header'
import { useApp } from './context/AppContext'
import SimulatorTab from './pages/SimulatorTab'
import DatasetLabTab from './pages/DatasetLabTab'
import EvaluationTab from './pages/EvaluationTab'
import ClusterVizTab from './pages/ClusterVizTab'
import PredictorTab from './pages/PredictorTab'

const PAGES = [SimulatorTab, DatasetLabTab, EvaluationTab, ClusterVizTab, PredictorTab]

export default function App() {
  const { activeTab, summary, backendError, waking, loadSummary } = useApp()
  const [visited, setVisited] = useState(() => new Set([0]))

  useEffect(() => { setVisited((v) => (v.has(activeTab) ? v : new Set([...v, activeTab]))) }, [activeTab])

  return (
    <div className="min-h-screen">
      <Header />
      <main className="mx-auto max-w-[1680px] px-6 py-6">
        {waking && !summary && (
          <div className="glass mb-6 flex items-center gap-4 rounded-2xl border-med-cyan/50 p-5 text-cyan-100">
            <span className="h-6 w-6 shrink-0 animate-spin rounded-full border-2 border-med-cyan border-t-transparent" />
            <div>
              <div className="text-lg font-semibold">Waking up the analysis server…</div>
              <div className="text-sm text-slate-300">The free hosting tier sleeps when idle; the first load can take up to a minute. The page connects automatically.</div>
            </div>
          </div>
        )}
        {backendError && (
          <div className="glass mb-6 flex flex-wrap items-center justify-between gap-4 rounded-2xl border-med-coral/50 p-5">
            <div className="flex items-center gap-3 text-rose-200">
              <ServerCrash className="h-6 w-6 text-med-coral" />
              <div>
                <div className="text-lg font-semibold">Backend not reachable</div>
                <div className="text-sm text-slate-300">{backendError} Start it with <code className="font-mono text-cyan-300">uvicorn main:app --reload --port 8000</code> inside <code className="font-mono">backend/</code>.</div>
              </div>
            </div>
            <button type="button" className="btn-ghost" onClick={loadSummary}><RefreshCw className="h-4 w-4" /> Retry</button>
          </div>
        )}
        {PAGES.map((Page, i) => {
          if (!visited.has(i)) return null
          const needsData = i !== 0 // the simulator's synthetic mode works without the backend
          return (
            <div key={i} className={activeTab === i ? 'block' : 'hidden'}>
              {needsData && !summary ? null : (
                <motion.div initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.3 }}>
                  <Page visible={activeTab === i} />
                </motion.div>
              )}
            </div>
          )
        })}
      </main>
    </div>
  )
}
