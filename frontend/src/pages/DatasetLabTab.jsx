/**
 * DatasetLabTab.jsx — Tab 2: Medical Data & Scaling Proof.
 *
 *  • Dataset banner + "Upload Custom CSV" (POST /api/dataset/upload) / reset to default.
 *  • Feature selector (leakage columns `time` / `DEATH_EVENT` are locked out).
 *  • StandardScaler and IQR-capping toggles. These choices are GLOBAL: Tabs 3–5 use them.
 *  • Live side-by-side proof: K-Means is run twice by the backend (scale OFF vs ON) and
 *    both results are plotted on the same two raw axes (the largest-variance feature vs
 *    the smallest-variance one). Unscaled clusters form stripes along the dominant
 *    feature. The "fair" silhouette (in z-space) shows which partition is better.
 *  • Data explorer: first 15 patients + correlation heatmap.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertTriangle, ArrowRightLeft, CheckSquare, Database, FlaskConical, Lock, RotateCcw, Table2, Upload } from 'lucide-react'
import { api, errorMessage } from '../api/client'
import { useApp } from '../context/AppContext'
import Plot from '../components/Plot'
import MetricCard, { Card, ErrorBanner, Spinner, Toggle } from '../components/MetricCard'
import { CLUSTER_COLORS, darkLayout, fmt } from '../lib/theme'

function ComparisonScatter({ run, xf, yf, title, accent }) {
  const data = useMemo(() => {
    if (!run) return []
    const k = run.k
    return Array.from({ length: k }, (_, j) => {
      const pts = run.patients.filter((p) => p.cluster === j)
      return {
        type: 'scattergl', mode: 'markers', name: `Cluster ${j}`,
        x: pts.map((p) => p[xf]), y: pts.map((p) => p[yf]),
        marker: { size: 8, color: CLUSTER_COLORS[j], line: { width: 0.5, color: '#0F172A' } },
        hovertemplate: `Patient %{customdata}<br>${xf}: %{x:,}<br>${yf}: %{y}<extra>Cluster ${j}</extra>`,
        customdata: pts.map((p) => p.id),
      }
    })
  }, [run, xf, yf])
  const layout = useMemo(() => darkLayout({
    height: 380, showlegend: false, margin: { l: 60, r: 10, t: 10, b: 55 },
    xaxis: { title: { text: xf } }, yaxis: { title: { text: yf } },
  }), [xf, yf])
  return (
    <div className="rounded-xl border bg-slate-900/50 p-3" style={{ borderColor: `${accent}66` }}>
      <div className="mb-1 text-lg font-bold" style={{ color: accent }}>{title}</div>
      {run ? <Plot data={data} layout={layout} /> : <div className="flex h-[380px] items-center justify-center"><Spinner /></div>}
    </div>
  )
}

export default function DatasetLabTab() {
  const { summary, applySummary, config, setConfig, activeK } = useApp()
  const [runs, setRuns] = useState({ off: null, on: null })
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [uploading, setUploading] = useState(false)
  const fileRef = useRef(null)

  const selectable = summary.numeric_features.filter((f) => !summary.forbidden_features.includes(f))
  const stats = summary.summary_stats

  // Run the two comparison models whenever the features / capping / K change.
  useEffect(() => {
    if (config.features.length < 2) return
    let alive = true
    setBusy(true)
    setError(null)
    const base = { features: config.features, k: activeK, clip_outliers: config.clip_outliers, seed: 42, n_init: 10, set_active: false }
    Promise.all([api.run({ ...base, scale: false }), api.run({ ...base, scale: true })])
      .then(([off, on]) => { if (alive) setRuns({ off, on }) })
      .catch((e) => alive && setError(errorMessage(e)))
      .finally(() => alive && setBusy(false))
    return () => { alive = false }
  }, [config.features, config.clip_outliers, activeK])

  // Axes for the comparison: the feature with the LARGEST raw spread vs the SMALLEST.
  const [xf, yf] = useMemo(() => {
    const sorted = [...config.features].sort((a, b) => (stats[b]?.std || 0) - (stats[a]?.std || 0))
    return [sorted[0], sorted[sorted.length - 1]]
  }, [config.features, stats])

  const toggleFeature = (f) => setConfig((c) => ({
    ...c, features: c.features.includes(f) ? c.features.filter((x) => x !== f) : [...c.features, f],
  }))

  const onUpload = async (e) => {
    const file = e.target.files?.[0]
    if (!file) return
    setUploading(true)
    setError(null)
    try { applySummary(await api.upload(file)) } catch (err) { setError(errorMessage(err)) } finally { setUploading(false); e.target.value = '' }
  }
  const onReset = async () => {
    setUploading(true)
    try { applySummary(await api.reset()) } catch (err) { setError(errorMessage(err)) } finally { setUploading(false) }
  }

  const fairOff = runs.off?.silhouette_standardized
  const fairOn = runs.on?.silhouette_standardized
  const delta = fairOn != null && fairOff != null ? fairOn - fairOff : null

  // correlation heatmap
  const heat = useMemo(() => {
    const { features, matrix } = summary.correlation_matrix
    return {
      data: [{
        type: 'heatmap', z: matrix, x: features, y: features, zmin: -1, zmax: 1,
        colorscale: [[0, '#F43F5E'], [0.5, '#0F172A'], [1, '#06B6D4']],
        text: matrix.map((r) => r.map((v) => (v == null ? '' : v.toFixed(2)))), texttemplate: '%{text}',
        textfont: { size: 11 }, hovertemplate: '%{y} × %{x}: %{z:.3f}<extra></extra>', colorbar: { thickness: 14 },
      }],
      layout: darkLayout({ height: 560, margin: { l: 190, r: 20, t: 10, b: 150 }, xaxis: { tickangle: -40 }, yaxis: { autorange: 'reversed' } }),
    }
  }, [summary])

  const columns = summary.features

  return (
    <div className="space-y-5">
      {/* --------------------------- banner --------------------------- */}
      <div className="glass flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div className="flex items-center gap-4">
          <Database className="h-10 w-10 text-med-cyan" />
          <div>
            <h2 className="text-2xl font-bold text-slate-50">{summary.name} — {summary.rows} Patients</h2>
            <p className="text-base text-slate-400">
              {summary.features.length} columns · {summary.numeric_features.length} numeric ·
              {summary.outcome_column ? <> outcome <code className="text-amber-300">{summary.outcome_column}</code> kept for post-hoc validation only</> : ' no outcome column (phenotype labels will be used)'}
            </p>
          </div>
        </div>
        <div className="flex gap-2">
          {summary.source === 'upload' && <button type="button" className="btn-ghost" onClick={onReset} disabled={uploading}><RotateCcw className="h-4 w-4" /> Heart Failure dataset</button>}
          <input ref={fileRef} type="file" accept=".csv,text/csv" className="hidden" onChange={onUpload} />
          <button type="button" className="btn-primary" onClick={() => fileRef.current?.click()} disabled={uploading}><Upload className="h-5 w-5" /> {uploading ? 'Uploading…' : 'Upload Custom CSV'}</button>
        </div>
      </div>
      <ErrorBanner message={error} />

      <div className="grid gap-5 xl:grid-cols-[380px_minmax(0,1fr)]">
        {/* --------------------------- controls --------------------------- */}
        <div className="space-y-5">
          <Card title="Clustering features" icon={CheckSquare}>
            <div className="space-y-1.5">
              {selectable.map((f) => {
                const info = summary.feature_info[f]
                const on = config.features.includes(f)
                return (
                  <label key={f} className={`flex cursor-pointer items-center justify-between rounded-lg px-3 py-2 transition ${on ? 'bg-med-cyan/10' : 'hover:bg-slate-800/60'}`}>
                    <span className="flex items-center gap-3">
                      <input type="checkbox" checked={on} onChange={() => toggleFeature(f)} className="h-4 w-4 accent-cyan-500" />
                      <span className="text-base text-slate-100">{info?.label || f}</span>
                    </span>
                    <span className="text-xs text-slate-500">{summary.binary_features.includes(f) ? 'binary' : info?.unit}</span>
                  </label>
                )
              })}
              {summary.forbidden_features.map((f) => (
                <div key={f} className="flex items-center justify-between rounded-lg px-3 py-2 text-slate-500">
                  <span className="flex items-center gap-3"><Lock className="h-4 w-4" /> {f}</span>
                  <span className="text-xs text-rose-300">excluded · data leakage</span>
                </div>
              ))}
            </div>
            {config.features.length < 2 && <p className="mt-2 text-sm text-rose-300">Select at least 2 features.</p>}
            <button type="button" className="btn-ghost mt-3 w-full" onClick={() => setConfig((c) => ({ ...c, features: summary.default_features }))}>Restore default features</button>
          </Card>

          <Card title="Preprocessing pipeline" icon={FlaskConical}>
            <div className="space-y-3">
              <Toggle checked={config.scale} onChange={(v) => setConfig((c) => ({ ...c, scale: v }))} label="StandardScaler (Z-Score)" sub="z = (x − mean) / std" />
              <Toggle checked={config.clip_outliers} onChange={(v) => setConfig((c) => ({ ...c, clip_outliers: v }))} label="IQR Outlier Capping" sub="clip to [Q1 − 1.5·IQR, Q3 + 1.5·IQR]" />
            </div>
            <p className="mt-3 text-sm text-slate-400">These settings are used by Tabs 1, 3, 4 and 5.</p>
            {!config.scale && (
              <div className="mt-3 flex gap-2 rounded-lg border border-med-amber/50 bg-med-amber/10 p-3 text-sm text-amber-200">
                <AlertTriangle className="h-5 w-5 shrink-0" /> Scaling is OFF: the largest-unit feature ({xf}) will dominate every distance.
              </div>
            )}
          </Card>
        </div>

        {/* --------------------------- scaling proof --------------------------- */}
        <div className="space-y-5">
          <Card title={`Scaling proof — K-Means (K = ${activeK}) without vs. with StandardScaler`} icon={ArrowRightLeft} right={busy && <Spinner label="Re-clustering…" />}>
            <div className="grid gap-4 md:grid-cols-3">
              <MetricCard label="Silhouette · Unscaled" value={fmt(fairOff, 3)} accent="#F43F5E" hint={`fair z-space score · raw-space ${fmt(runs.off?.silhouette, 3)}`} />
              <MetricCard label="Silhouette · Scaled" value={fmt(fairOn, 3)} accent="#14B8A6" hint={`fair z-space score · raw-space ${fmt(runs.on?.silhouette, 3)}`} />
              <MetricCard label="Improvement" value={delta == null ? '—' : `${delta >= 0 ? '+' : ''}${fmt(delta, 3)}`} accent="#06B6D4" hint={fairOff ? `${fmt((100 * delta) / Math.abs(fairOff), 0)}% relative change` : ''} />
            </div>
            <div className="mt-4 grid gap-4 lg:grid-cols-2">
              <ComparisonScatter run={runs.off} xf={xf} yf={yf} title="Unscaled → distorted stripes" accent="#F43F5E" />
              <ComparisonScatter run={runs.on} xf={xf} yf={yf} title="Scaled → balanced clinical clusters" accent="#14B8A6" />
            </div>
            <p className="mt-3 text-sm text-slate-400">
              Both panels show the same patients on the same raw axes. Without scaling, <b className="text-slate-200">{xf}</b> decides everything and the clusters are just vertical bands.
              The raw-space silhouette of the unscaled model looks high only because the problem has collapsed to one dimension. The <i>fair</i> score evaluates both partitions in the
              same standardised space, where every biomarker counts equally.
            </p>
          </Card>

          <Card title="Feature ranges — why distances need scaling" icon={Table2}>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-base">
                <thead className="text-sm uppercase text-slate-400">
                  <tr><th className="py-2">Feature</th><th>Raw range</th><th>Std (σ)</th><th>Z-score range</th><th>Normal range</th></tr>
                </thead>
                <tbody>
                  {config.features.map((f) => {
                    const s = stats[f]
                    const info = summary.feature_info[f]
                    return (
                      <tr key={f} className="border-t border-slate-700/60">
                        <td className="py-2 font-semibold text-slate-100">{info?.label || f}</td>
                        <td className="font-mono text-amber-200">{fmt(s.min)} – {fmt(s.max)} <span className="text-slate-500">{info?.unit}</span></td>
                        <td className="font-mono">{fmt(s.std)}</td>
                        <td className="font-mono text-teal-200">{fmt((s.min - s.mean) / s.std)} – {fmt((s.max - s.mean) / s.std)}</td>
                        <td className="text-sm text-slate-400">{info?.normal_text || '—'}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          </Card>
        </div>
      </div>

      {/* --------------------------- explorer --------------------------- */}
      <div className="grid gap-5 2xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <Card title="Patient explorer — first 15 records" icon={Table2}>
          <div className="max-h-[560px] overflow-auto rounded-lg border border-slate-700/60">
            <table className="w-full whitespace-nowrap text-left text-sm">
              <thead className="sticky top-0 bg-slate-900 text-xs uppercase text-slate-400">
                <tr><th className="px-3 py-2">#</th>{columns.map((c) => <th key={c} className={`px-3 py-2 ${summary.forbidden_features.includes(c) ? 'text-rose-300' : config.features.includes(c) ? 'text-cyan-300' : ''}`}>{c}</th>)}</tr>
              </thead>
              <tbody>
                {summary.preview_rows.map((r, i) => (
                  <tr key={i} className="border-t border-slate-800 odd:bg-slate-900/40 hover:bg-med-cyan/10">
                    <td className="px-3 py-2 text-slate-500">{i + 1}</td>
                    {columns.map((c) => <td key={c} className="px-3 py-2 font-mono text-slate-200">{typeof r[c] === 'number' ? fmt(r[c]) : String(r[c] ?? '—')}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-sm text-slate-500"><span className="text-cyan-300">Cyan</span> = clustering features · <span className="text-rose-300">red</span> = excluded (leakage / outcome)</p>
        </Card>
        <Card title="Feature correlation heatmap" icon={FlaskConical}>
          <Plot data={heat.data} layout={heat.layout} />
        </Card>
      </div>
    </div>
  )
}
