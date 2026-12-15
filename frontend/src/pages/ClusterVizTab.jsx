/**
 * ClusterVizTab.jsx — Tab 4: 2D/3D Clinical Cluster Visualizer.
 *
 *  • Fits the global clinical model (POST /api/kmeans/run, set_active=true) for the
 *    current K / init / Tab-2 pipeline. This is the model Tab 5 predicts with.
 *  • Plotly 2D or rotatable 3D PCA scatter with rich medical hover cards + centroids.
 *  • One clinical profile card per cluster (ORIGINAL units, ↑/↓ vs cohort, post-hoc
 *    mortality bar with "label NOT used during training" disclaimer).
 *  • Multi-cluster radar chart of normalised biomarker means.
 */
import { useEffect, useMemo, useState } from 'react'
import { motion } from 'framer-motion'
import { Activity, ArrowDown, ArrowUp, Boxes, Radar, ShieldAlert, Users } from 'lucide-react'
import { useApp } from '../context/AppContext'
import Plot from '../components/Plot'
import MetricCard, { Card, ErrorBanner, Segmented, Spinner } from '../components/MetricCard'
import { darkLayout, fmt } from '../lib/theme'

function ProfileCard({ p, features, info, outcome }) {
  return (
    <motion.div initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} className="glass rounded-2xl p-5" style={{ borderTop: `4px solid ${p.color}` }}>
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="text-sm font-semibold uppercase tracking-wider text-slate-400">Cluster {p.cluster_id}</div>
          <h4 className="text-xl font-bold" style={{ color: p.color }}>{p.label}</h4>
          <div className="text-sm text-slate-400">{p.subtitle}</div>
        </div>
        <div className="text-right">
          <div className="font-mono text-3xl font-bold text-slate-50">{p.count}</div>
          <div className="text-sm text-slate-400">{fmt(p.percentage, 1)}% of patients</div>
        </div>
      </div>

      <div className="mt-4 space-y-1.5">
        {features.map((f) => {
          const z = p.deviation_z[f]
          const strong = Math.abs(z) >= 0.35
          return (
            <div key={f} className="flex items-center justify-between rounded-lg bg-slate-900/50 px-3 py-1.5 text-base">
              <span className="text-slate-300">{info[f]?.label || f}</span>
              <span className="flex items-center gap-2 font-mono">
                <span className="text-slate-50">{fmt(p.mean[f], f === 'serum_creatinine' ? 2 : 1)}</span>
                <span className="text-xs text-slate-500">{info[f]?.unit}</span>
                {strong ? (z > 0 ? <ArrowUp className="h-4 w-4 text-med-coral" /> : <ArrowDown className="h-4 w-4 text-med-cyan" />) : <span className="w-4" />}
              </span>
            </div>
          )
        })}
      </div>
      <div className="mt-1 text-xs text-slate-500">Cluster mean in clinical units · arrows = ≥ 0.35 SD from cohort mean</div>

      {p.outcome_rate != null ? (
        <div className="mt-4">
          <div className="flex justify-between text-sm"><span className="font-semibold text-slate-300">Observed {outcome} rate</span><span className="font-mono font-bold" style={{ color: p.color }}>{fmt(100 * p.outcome_rate, 1)}% ({p.outcome_events}/{p.count})</span></div>
          <div className="mt-1 h-3 overflow-hidden rounded-full bg-slate-800">
            <motion.div className="h-full rounded-full" style={{ background: p.color }} initial={{ width: 0 }} animate={{ width: `${100 * p.outcome_rate}%` }} transition={{ duration: 0.8 }} />
          </div>
          <div className="mt-2 inline-flex items-center gap-1.5 rounded-full border border-med-amber/50 bg-med-amber/10 px-2.5 py-1 text-xs font-semibold text-amber-200">
            <ShieldAlert className="h-3.5 w-3.5" /> Label NOT used during training — post-hoc validation only
          </div>
        </div>
      ) : (
        <div className="mt-4 rounded-lg bg-slate-900/60 p-2 text-sm text-slate-400">No outcome column. Clusters are ranked by average deviation from the cohort mean.</div>
      )}
    </motion.div>
  )
}

export default function ClusterVizTab({ visible }) {
  const { activeK, setActiveK, initMethod, setInitMethod, clinicalRun: run, clinicalLoading, clinicalError, ensureClinicalRun, summary } = useApp()
  const [view, setView] = useState('2d')

  useEffect(() => { if (visible) ensureClinicalRun() }, [visible, ensureClinicalRun])

  const info = run?.feature_info || {}
  const features = run?.features || []

  const scatter = useMemo(() => {
    if (!run) return null
    const is3d = view === '3d'
    const pts = is3d ? run.pca_points_3d : run.pca_points_2d
    const cents = is3d ? run.pca_centroids_3d : run.pca_centroids_2d
    const v = run.pca_variance_ratio
    const hoverFeats = features.slice(0, 6)
    const traces = run.cluster_profiles.map((p) => {
      const idx = run.labels.map((l, i) => (l === p.cluster_id ? i : -1)).filter((i) => i >= 0)
      const custom = idx.map((i) => {
        const pt = run.patients[i]
        return [pt.id, ...hoverFeats.map((f) => fmt(pt[f], 2)), run.outcome_column ? (pt[run.outcome_column] ? 'Yes' : 'No') : '—']
      })
      const hover = `<b>Patient #%{customdata[0]}</b> — ${p.label}<br>` + hoverFeats.map((f, j) => `${info[f]?.label || f}: %{customdata[${j + 1}]} ${info[f]?.unit || ''}`).join('<br>') +
        (run.outcome_column ? `<br>${run.outcome_column} (post-hoc): %{customdata[${hoverFeats.length + 1}]}` : '') + '<extra></extra>'
      const base = { name: `C${p.cluster_id} · ${p.label}`, customdata: custom, hovertemplate: hover, mode: 'markers' }
      return is3d
        ? { ...base, type: 'scatter3d', x: idx.map((i) => pts[i][0]), y: idx.map((i) => pts[i][1]), z: idx.map((i) => pts[i][2]), marker: { size: 4.5, color: p.color, opacity: 0.88, line: { width: 0.5, color: '#0F172A' } } }
        : { ...base, type: 'scatter', x: idx.map((i) => pts[i][0]), y: idx.map((i) => pts[i][1]), marker: { size: 10, color: p.color, opacity: 0.88, line: { width: 1, color: '#0F172A' } } }
    })
    const centTrace = {
      name: 'Centroids', mode: 'markers+text', text: cents.map((_, j) => `μ${j}`), textposition: 'top center', textfont: { size: 15, color: '#F8FAFC' },
      hovertemplate: 'Centroid of cluster %{text}<extra></extra>',
      marker: { size: is3d ? 13 : 26, symbol: is3d ? 'diamond' : 'x', color: run.cluster_profiles.map((p) => p.color), line: { width: 2.5, color: '#FFFFFF' } },
    }
    traces.push(is3d ? { ...centTrace, type: 'scatter3d', x: cents.map((c) => c[0]), y: cents.map((c) => c[1]), z: cents.map((c) => c[2]) } : { ...centTrace, type: 'scatter', x: cents.map((c) => c[0]), y: cents.map((c) => c[1]) })
    const ax = (t) => ({ title: { text: t }, gridcolor: 'rgba(148,163,184,0.18)', zerolinecolor: 'rgba(148,163,184,0.35)', backgroundcolor: 'rgba(0,0,0,0)', color: '#CBD5E1' })
    const layout = darkLayout({
      height: 640, margin: { l: 60, r: 20, t: 20, b: 55 }, legend: { orientation: 'h', y: -0.12, font: { size: 14 } },
      ...(is3d
        ? { scene: { xaxis: ax(`PC1 (${fmt(100 * v[0], 1)}%)`), yaxis: ax(`PC2 (${fmt(100 * v[1], 1)}%)`), zaxis: ax(`PC3 (${fmt(100 * v[2], 1)}%)`), camera: { eye: { x: 1.5, y: 1.4, z: 0.9 } } } }
        : { xaxis: { title: { text: `PC1 (${fmt(100 * v[0], 1)}%)` } }, yaxis: { title: { text: `PC2 (${fmt(100 * v[1], 1)}%)` } } }),
    })
    return { traces, layout }
  }, [run, view, features, info])

  const radar = useMemo(() => {
    if (!run) return null
    const labels = features.map((f) => info[f]?.label || f)
    const data = run.cluster_profiles.map((p) => ({
      type: 'scatterpolar', fill: 'toself', name: `C${p.cluster_id} · ${p.label}`,
      r: [...features.map((f) => p.normalized_mean[f]), p.normalized_mean[features[0]]], theta: [...labels, labels[0]],
      line: { color: p.color, width: 3 }, fillcolor: `${p.color}33`,
      hovertemplate: '%{theta}: %{r:.2f}<extra>%{fullData.name}</extra>',
    }))
    const layout = darkLayout({
      height: 520, margin: { l: 70, r: 70, t: 30, b: 30 }, legend: { orientation: 'h', y: -0.08 },
      polar: { bgcolor: 'rgba(0,0,0,0)', radialaxis: { range: [0, 1], gridcolor: 'rgba(148,163,184,0.2)', tickfont: { size: 11, color: '#94A3B8' } }, angularaxis: { gridcolor: 'rgba(148,163,184,0.2)', tickfont: { size: 14, color: '#E2E8F0' } } },
    })
    return { data, layout }
  }, [run, features, info])

  const v = run?.pca_variance_ratio
  return (
    <div className="space-y-5">
      <div className="glass flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div className="flex flex-wrap items-center gap-5">
          <label className="flex items-center gap-3 text-base text-slate-300">
            <span className="label">K</span>
            <select className="input" value={activeK} onChange={(e) => setActiveK(+e.target.value)}>
              {[2, 3, 4, 5, 6, 7, 8, 9, 10].map((k) => <option key={k} value={k}>{k}</option>)}
            </select>
          </label>
          <div className="flex items-center gap-3"><span className="label">Init</span>
            <Segmented value={initMethod} onChange={setInitMethod} options={[{ value: 'kmeans++', label: 'K-Means++' }, { value: 'random', label: 'Random' }]} />
          </div>
          <div className="flex items-center gap-3"><span className="label">View</span>
            <Segmented value={view} onChange={setView} options={[{ value: '2d', label: '2D PCA' }, { value: '3d', label: '3D PCA' }]} />
          </div>
        </div>
        {clinicalLoading ? <Spinner label="Fitting clinical model…" /> : v && (
          <div className="rounded-xl bg-slate-900/70 px-4 py-2 font-mono text-base text-cyan-200">
            PC1: {fmt(100 * v[0], 1)}% | PC2: {fmt(100 * v[1], 1)}%{view === '3d' ? ` | PC3: ${fmt(100 * v[2], 1)}%` : ''}
          </div>
        )}
      </div>
      <ErrorBanner message={clinicalError} />

      {run && (
        <>
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
            <MetricCard icon={Users} label="Patients" value={run.patients.length} hint={summary.name} />
            <MetricCard icon={Boxes} label="Silhouette" value={fmt(run.silhouette, 3)} accent="#14B8A6" hint="higher is better" />
            <MetricCard icon={Activity} label="Davies-Bouldin" value={fmt(run.davies_bouldin, 3)} accent="#F59E0B" hint="lower is better" />
            <MetricCard icon={Activity} label="Calinski-Harabasz" value={fmt(run.calinski_harabasz, 1)} accent="#A78BFA" hint="higher is better" />
            <MetricCard icon={Activity} label="Iterations" value={run.iterations_count} accent="#06B6D4" hint={`${run.converged ? 'converged' : 'max_iter reached'} · WCSS ${fmt(run.final_wcss, 1)}`} />
          </div>

          <Card title={`Patients in ${view === '3d' ? '3D' : '2D'} PCA space — colour = discovered cluster`} icon={Boxes} right={<span className="text-sm text-slate-400">{view === '3d' ? 'drag to rotate · scroll to zoom' : 'hover a patient for details'}</span>}>
            <Plot data={scatter.traces} layout={scatter.layout} />
          </Card>

          <div>
            <h3 className="mb-3 text-2xl font-bold text-slate-50">Clinical profiles</h3>
            <div className={`grid gap-5 ${run.k <= 3 ? 'lg:grid-cols-3' : 'md:grid-cols-2 2xl:grid-cols-4'}`}>
              {[...run.cluster_profiles].sort((a, b) => (a.outcome_rate ?? 0) - (b.outcome_rate ?? 0) || a.label.localeCompare(b.label)).map((p) => (
                <ProfileCard key={p.cluster_id} p={p} features={features} info={info} outcome={run.outcome_column} />
              ))}
            </div>
          </div>

          <Card title="Multi-cluster radar — what makes each group medically unique" icon={Radar} right={<span className="text-sm text-slate-400">0 = cohort 5th percentile · 1 = 95th percentile</span>}>
            <Plot data={radar.data} layout={radar.layout} />
          </Card>
        </>
      )}
    </div>
  )
}

