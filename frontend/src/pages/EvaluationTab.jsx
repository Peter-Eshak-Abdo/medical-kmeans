/**
 * EvaluationTab.jsx — Tab 3: Optimal K & Model Evaluation.
 *
 *  • "Run Evaluation Sweep (K = 2 to 10)" -> POST /api/kmeans/evaluate (current Tab-2 pipeline)
 *  • 2x2 grid: Elbow (auto-detected knee) · Silhouette · Davies-Bouldin · Calinski-Harabasz
 *  • Interactive silhouette "knife" plot for any K, dashed line = average score
 *  • "Use Optimal K in Clinical Dashboard" -> sets the global K (Tabs 4 & 5) and jumps to Tab 4
 */
import { useMemo, useState } from 'react'
import { BarChart3, CheckCircle2, Gauge, Play, Sigma, Target, TrendingDown, TrendingUp } from 'lucide-react'
import { api, errorMessage } from '../api/client'
import { useApp } from '../context/AppContext'
import Plot from '../components/Plot'
import MetricCard, { Card, ErrorBanner, Spinner } from '../components/MetricCard'
import FormulaBox from '../components/FormulaBox'
import { CLUSTER_COLORS, darkLayout, fmt } from '../lib/theme'

function metricChart({ x, y, bestK, color, yTitle, note, chord }) {
  const i = x.indexOf(bestK)
  const data = [
    { type: 'scatter', mode: 'lines+markers', x, y, line: { color, width: 3.5 }, marker: { size: 10, color }, hovertemplate: 'K = %{x}<br>%{y:.4f}<extra></extra>', name: yTitle },
    { type: 'scatter', mode: 'markers', x: [bestK], y: [y[i]], name: 'best', hovertemplate: `Optimal K = ${bestK}<extra></extra>`,
      marker: { symbol: 'star', size: 30, color: '#FDE047', line: { color: '#F59E0B', width: 2 } } },
  ]
  if (chord) data.splice(1, 0, { type: 'scatter', mode: 'lines', x: [x[0], x[x.length - 1]], y: [y[0], y[y.length - 1]], line: { color: '#64748B', dash: 'dash', width: 1.5 }, hoverinfo: 'skip', name: 'chord' })
  const layout = darkLayout({
    height: 330, showlegend: false, margin: { l: 70, r: 20, t: 20, b: 50 },
    xaxis: { title: { text: 'K (number of clusters)' }, dtick: 1 }, yaxis: { title: { text: yTitle } },
    annotations: [{ x: bestK, y: y[i], text: `<b>${note} K = ${bestK}</b>`, showarrow: true, arrowcolor: '#FDE047', ax: 50, ay: -45, font: { size: 14, color: '#FDE047' }, bgcolor: 'rgba(15,23,42,0.9)', bordercolor: '#F59E0B', borderpad: 4 }],
  })
  return { data, layout }
}

export default function EvaluationTab() {
  const { config, activeK, setActiveK, setActiveTab } = useApp()
  const [res, setRes] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const [knifeK, setKnifeK] = useState(3)
  const [choice, setChoice] = useState(null)

  const run = async () => {
    setBusy(true)
    setError(null)
    try {
      const r = await api.evaluate({ features: config.features, scale: config.scale, clip_outliers: config.clip_outliers, k_max: 10, n_init: 10, seed: 42 })
      setRes(r)
      setKnifeK(r.elbow_k)
      setChoice(r.elbow_k)
    } catch (e) { setError(errorMessage(e)) } finally { setBusy(false) }
  }

  const charts = useMemo(() => {
    if (!res) return null
    return [
      { title: 'Elbow Method — WCSS vs K', icon: TrendingDown, ...metricChart({ x: res.wcss_k_values, y: res.wcss, bestK: res.elbow_k, color: '#06B6D4', yTitle: 'WCSS (inertia)', note: 'Elbow', chord: true }), hint: 'Knee = max perpendicular distance to the dashed chord' },
      { title: 'Silhouette Score vs K', icon: Target, ...metricChart({ x: res.k_values, y: res.silhouette, bestK: res.best_silhouette_k, color: '#14B8A6', yTitle: 'Silhouette', note: 'Peak' }), hint: 'Higher is better · range [−1, 1]' },
      { title: 'Davies-Bouldin Index vs K', icon: Gauge, ...metricChart({ x: res.k_values, y: res.davies_bouldin, bestK: res.best_davies_bouldin_k, color: '#F59E0B', yTitle: 'Davies-Bouldin', note: 'Min' }), hint: 'Lower is better' },
      { title: 'Calinski-Harabasz Index vs K', icon: TrendingUp, ...metricChart({ x: res.k_values, y: res.calinski_harabasz, bestK: res.best_calinski_harabasz_k, color: '#A78BFA', yTitle: 'Calinski-Harabasz', note: 'Peak' }), hint: 'Higher is better' },
    ]
  }, [res])

  const knife = useMemo(() => {
    if (!res) return null
    const entry = res.silhouette_samples_by_k[String(knifeK)]
    const data = []
    let y = 0
    const ticks = []
    entry.clusters.forEach((c) => {
      const ys = c.values.map((_, i) => y + i)
      ticks.push({ pos: y + c.values.length / 2, label: `C${c.cluster} (n=${c.values.length})` })
      data.push({
        type: 'bar', orientation: 'h', x: c.values, y: ys, name: `Cluster ${c.cluster}`,
        marker: { color: CLUSTER_COLORS[c.cluster % CLUSTER_COLORS.length], line: { width: 0 } },
        hovertemplate: `Cluster ${c.cluster}<br>s(i) = %{x:.3f}<extra></extra>`, width: 1,
      })
      y += c.values.length + 8
    })
    const layout = darkLayout({
      height: 520, bargap: 0, showlegend: false, margin: { l: 120, r: 20, t: 20, b: 55 },
      xaxis: { title: { text: 'silhouette coefficient s(i)' }, range: [Math.min(-0.2, ...entry.clusters.flatMap((c) => c.values)) - 0.02, 1] },
      yaxis: { tickvals: ticks.map((t) => t.pos), ticktext: ticks.map((t) => t.label), showgrid: false },
      shapes: [{ type: 'line', x0: entry.average, x1: entry.average, yref: 'paper', y0: 0, y1: 1, line: { color: '#F8FAFC', dash: 'dash', width: 2.5 } }],
      annotations: [{ x: entry.average, yref: 'paper', y: 1.02, text: `<b>average = ${entry.average.toFixed(3)}</b>`, showarrow: false, font: { size: 14, color: '#F8FAFC' } }],
    })
    const negatives = entry.clusters.reduce((s, c) => s + c.values.filter((v) => v < 0).length, 0)
    return { data, layout, average: entry.average, negatives }
  }, [res, knifeK])

  const candidates = res ? [
    { k: res.elbow_k, label: 'Elbow' }, { k: res.best_silhouette_k, label: 'Silhouette' },
    { k: res.best_davies_bouldin_k, label: 'Davies-Bouldin' }, { k: res.best_calinski_harabasz_k, label: 'Calinski-Harabasz' },
  ] : []

  return (
    <div className="space-y-5">
      <div className="glass flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div>
          <h2 className="text-2xl font-bold text-slate-50">How many patient groups are really in the data?</h2>
          <p className="text-base text-slate-400">No ground truth in unsupervised learning, so we combine 4 internal criteria. Each K uses the best of 10 K-Means++ restarts on the current pipeline
            ({config.features.length} features · scaler {config.scale ? 'ON' : 'OFF'} · capping {config.clip_outliers ? 'ON' : 'OFF'}).</p>
        </div>
        <button type="button" className="btn-primary px-6 py-3 text-lg" onClick={run} disabled={busy || config.features.length < 2}>
          {busy ? <Spinner label="Sweeping K…" /> : <><Play className="h-5 w-5" /> Run Evaluation Sweep (K = 2 to 10)</>}
        </button>
      </div>
      <ErrorBanner message={error} />

      {!res && !busy && (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
          <FormulaBox active title="Elbow (WCSS)" tex={String.raw`J(K)=\sum_k\sum_{x_i\in C_k}\lVert x_i-\mu_k\rVert^2`} caption="Find the bend of the curve." />
          <FormulaBox active color="#14B8A6" title="Silhouette" tex={String.raw`s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}`} caption="a = cohesion, b = separation." />
          <FormulaBox active color="#F59E0B" title="Davies-Bouldin" tex={String.raw`DB=\frac1K\sum_k\max_{j\ne k}\frac{s_k+s_j}{d(\mu_k,\mu_j)}`} caption="Lower is better." />
          <FormulaBox active color="#A78BFA" title="Calinski-Harabasz" tex={String.raw`CH=\frac{B/(K-1)}{W/(N-K)}`} caption="Higher is better." />
        </div>
      )}

      {res && (
        <>
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            {candidates.map((c, i) => (
              <MetricCard key={c.label} label={`${c.label} suggests`} value={`K = ${c.k}`} accent={['#06B6D4', '#14B8A6', '#F59E0B', '#A78BFA'][i]} icon={Sigma} />
            ))}
          </div>

          <div className="grid gap-5 lg:grid-cols-2">
            {charts.map((c) => (
              <Card key={c.title} title={c.title} icon={c.icon} right={<span className="text-sm text-slate-400">{c.hint}</span>}>
                <Plot data={c.data} layout={c.layout} />
              </Card>
            ))}
          </div>

          <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_420px]">
            <Card title="Interactive silhouette knife plot" icon={BarChart3} right={
              <label className="flex items-center gap-2 text-base text-slate-300">K =
                <select className="input py-1" value={knifeK} onChange={(e) => setKnifeK(+e.target.value)}>
                  {res.k_values.map((k) => <option key={k} value={k}>{k}</option>)}
                </select>
              </label>
            }>
              <Plot data={knife.data} layout={knife.layout} />
              <p className="mt-2 text-sm text-slate-400">Each horizontal bar is one patient. Wide bars = well inside its cluster; bars below 0 ({knife.negatives} patients) sit closer to another cluster.</p>
            </Card>

            <Card title="Apply to clinical dashboard" icon={CheckCircle2}>
              <p className="mb-3 text-base text-slate-300">Pick the K to use in Tabs 4 & 5. The Elbow is pre-selected; on clinical data the criteria often disagree. Clinical interpretability matters too (e.g. low / moderate / high risk → K = 3).</p>
              <div className="space-y-2">
                {[...new Map(candidates.map((c) => [c.k, c])).values()].map((c) => (
                  <label key={c.k} className={`flex cursor-pointer items-center justify-between rounded-xl border px-4 py-3 ${choice === c.k ? 'border-med-cyan bg-med-cyan/10' : 'border-slate-700'}`}>
                    <span className="flex items-center gap-3"><input type="radio" checked={choice === c.k} onChange={() => setChoice(c.k)} className="accent-cyan-500" /> <b className="text-lg">K = {c.k}</b></span>
                    <span className="text-sm text-slate-400">{candidates.filter((x) => x.k === c.k).map((x) => x.label).join(' · ')}</span>
                  </label>
                ))}
                <label className={`flex items-center justify-between rounded-xl border px-4 py-3 ${!candidates.some((c) => c.k === choice) ? 'border-med-cyan bg-med-cyan/10' : 'border-slate-700'}`}>
                  <span className="text-base">Custom K</span>
                  <input type="number" min={2} max={10} className="input w-20 py-1" value={choice ?? ''} onChange={(e) => setChoice(Math.max(2, Math.min(10, +e.target.value || 2)))} />
                </label>
              </div>
              <div className="mt-4 rounded-xl bg-slate-900/70 p-3 font-mono text-sm text-slate-300">
                K = {choice}: silhouette {fmt(res.silhouette[res.k_values.indexOf(choice)], 3)} · DBI {fmt(res.davies_bouldin[res.k_values.indexOf(choice)], 3)} · CHI {fmt(res.calinski_harabasz[res.k_values.indexOf(choice)], 1)}
              </div>
              <button type="button" className="btn-primary mt-4 w-full py-3 text-lg" onClick={() => { setActiveK(choice); setActiveTab(3) }}>
                <CheckCircle2 className="h-5 w-5" /> Use Optimal K in Clinical Dashboard
              </button>
              <p className="mt-2 text-center text-sm text-slate-500">Current global K = {activeK}</p>
            </Card>
          </div>
        </>
      )}
    </div>
  )
}
