/**
 * PredictorTab.jsx — Tab 5: Live Patient Risk Stratifier.
 *
 * A doctor enters a NEW patient. The backend applies the same capping and scaling as in
 * training, computes the Euclidean distance to every centroid, and assigns the nearest
 * one (POST /api/kmeans/predict).
 *
 *  • 3 one-click presets (Healthy/Stable, Moderate-Risk, Critical Heart Failure)
 *  • slider + numeric input per feature, with the normal clinical range under each one
 *  • animated risk badge + plain-language interpretation
 *  • distance bar chart ("assigned because this distance is the smallest")
 *  • mini PCA map: existing patients dimmed, the new patient as a pulsing white star
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { HeartPulse, MapPin, Ruler, ShieldCheck, Stethoscope, UserRound } from 'lucide-react'
import { api, errorMessage } from '../api/client'
import { useApp } from '../context/AppContext'
import Plot from '../components/Plot'
import { Card, ErrorBanner, Spinner } from '../components/MetricCard'
import { darkLayout, fmt } from '../lib/theme'

// Presets (spec §7.2 Tab 5). CPK and platelets were chosen so that each preset lands in
// its matching cluster of the default model (K = 3, scaled, IQR-capped).
const PRESETS = [
  { id: 'healthy', label: 'Healthy / Stable', color: '#14B8A6', icon: ShieldCheck,
    values: { age: 48, ejection_fraction: 55, serum_creatinine: 0.9, serum_sodium: 139, creatinine_phosphokinase: 120, platelets: 265000 } },
  { id: 'moderate', label: 'Moderate-Risk', color: '#F59E0B', icon: Stethoscope,
    values: { age: 65, ejection_fraction: 35, serum_creatinine: 1.6, serum_sodium: 135, creatinine_phosphokinase: 1000, platelets: 250000 } },
  { id: 'critical', label: 'Critical Heart Failure', color: '#F43F5E', icon: HeartPulse,
    values: { age: 78, ejection_fraction: 20, serum_creatinine: 3.8, serum_sodium: 128, creatinine_phosphokinase: 250, platelets: 190000 } },
]

function stepFor(stats) {
  const span = stats.max - stats.min
  if (span > 100000) return 1000
  if (span > 1000) return 10
  if (span > 30) return 1
  if (span > 5) return 0.1
  return 0.01
}

function FeatureSlider({ f, info, stats, value, onChange }) {
  const step = stepFor(stats)
  const normal = info?.normal
  const pct = (v) => Math.max(0, Math.min(100, ((v - stats.min) / (stats.max - stats.min)) * 100))
  const inRange = !normal || (value >= normal[0] && value <= normal[1])
  return (
    <div className="rounded-xl bg-slate-900/50 p-3">
      <div className="flex items-center justify-between gap-2">
        <span className="text-base font-semibold text-slate-100">{info?.label || f} <span className="text-sm font-normal text-slate-500">{info?.unit}</span></span>
        <input
          type="number" step={step} min={stats.min} max={stats.max} value={value}
          onChange={(e) => onChange(e.target.value === '' ? stats.median : +e.target.value)}
          className={`input w-32 py-1 text-right font-mono ${inRange ? '' : 'border-med-coral text-rose-200'}`}
        />
      </div>
      <div className="relative mt-2">
        {normal && (
          <div className="pointer-events-none absolute top-1/2 h-2 -translate-y-1/2 rounded bg-med-teal/35" style={{ left: `${pct(normal[0])}%`, width: `${pct(normal[1]) - pct(normal[0])}%` }} />
        )}
        <input type="range" min={stats.min} max={stats.max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} className="relative w-full" />
      </div>
      <div className="flex justify-between text-xs text-slate-500">
        <span>{fmt(stats.min)}</span>
        <span className={inRange ? 'text-teal-300' : 'text-rose-300'}>{info?.normal_text || `cohort median ${fmt(stats.median)}`}</span>
        <span>{fmt(stats.max)}</span>
      </div>
    </div>
  )
}

function MiniPcaMap({ run, pred }) {
  const W = 560
  const H = 380
  const pts = run.pca_points_2d
  const all = pred ? [...pts, pred.pca_coords_2d] : pts
  const xs = all.map((p) => p[0])
  const ys = all.map((p) => p[1])
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
  const sx = (x) => 20 + ((x - x0) / (x1 - x0 || 1)) * (W - 40)
  const sy = (y) => H - 20 - ((y - y0) / (y1 - y0 || 1)) * (H - 40)
  const color = (k) => run.cluster_profiles[k]?.color || '#94A3B8'
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full rounded-xl bg-slate-950/60">
      {pts.map((p, i) => {
        const active = pred && run.labels[i] === pred.cluster_id
        return <circle key={i} cx={sx(p[0])} cy={sy(p[1])} r={active ? 5 : 4} fill={color(run.labels[i])} opacity={active ? 0.55 : 0.16} />
      })}
      {run.pca_centroids_2d.map((c, k) => (
        <g key={k}>
          <circle cx={sx(c[0])} cy={sy(c[1])} r={9} fill="none" stroke={color(k)} strokeWidth={3} />
          <text x={sx(c[0]) + 12} y={sy(c[1]) - 10} fill="#E2E8F0" fontSize="14" fontWeight="700">μ{k}</text>
        </g>
      ))}
      {pred && (() => {
        const x = sx(pred.pca_coords_2d[0])
        const y = sy(pred.pca_coords_2d[1])
        const star = Array.from({ length: 10 }, (_, i) => {
          const r = i % 2 === 0 ? 16 : 7
          const a = -Math.PI / 2 + (i * Math.PI) / 5
          return `${x + r * Math.cos(a)},${y + r * Math.sin(a)}`
        }).join(' ')
        return (
          <g>
            <circle cx={x} cy={y} r={24} fill="none" stroke="#FFFFFF" strokeOpacity={0.5} strokeWidth={2} className="animate-ping" style={{ transformBox: 'fill-box', transformOrigin: 'center' }} />
            <polygon points={star} fill="#FFFFFF" stroke={pred.color} strokeWidth={2.5} className="animate-pulseStar" style={{ transformBox: 'fill-box', transformOrigin: 'center', filter: 'drop-shadow(0 0 8px #ffffff)' }} />
          </g>
        )
      })()}
    </svg>
  )
}

export default function PredictorTab({ visible }) {
  const { summary, clinicalRun: run, clinicalLoading, clinicalError, ensureClinicalRun } = useApp()
  const [values, setValues] = useState({})
  const [pred, setPred] = useState(null)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const [preset, setPreset] = useState(null)
  const reqId = useRef(0)

  useEffect(() => { if (visible) ensureClinicalRun() }, [visible, ensureClinicalRun])

  // keyed by the feature NAMES so a re-fit of the same model does not reset the sliders
  const featureKey = run?.features?.join('|') || ''
  const features = useMemo(() => (featureKey ? featureKey.split('|') : []), [featureKey])
  const stats = summary.summary_stats

  // initialise inputs with the cohort median whenever the model's features change
  useEffect(() => {
    if (!features.length) return
    setValues(Object.fromEntries(features.map((f) => [f, stats[f].median])))
    setPreset(null)
  }, [features, stats])

  // live prediction (debounced) on every change of values or model
  const predict = useCallback(async (vals) => {
    const id = ++reqId.current
    setBusy(true)
    try {
      let r = await api.predict(vals)
      // A hosted server (Render free tier) forgets the in-memory model when it sleeps and
      // then predicts with its DEFAULT model. If the answer does not match the model shown
      // on screen (other K, features or cluster sizes), re-fit the on-screen model and retry.
      const shown = run?.cluster_profiles?.[r.cluster_id]
      const mismatch = !run || r.model_k !== run.k || r.features.join('|') !== run.features.join('|') ||
        !shown || shown.count !== r.profile.count
      if (mismatch && run) {
        await ensureClinicalRun(true)
        r = await api.predict(vals)
      }
      if (id === reqId.current) { setPred(r); setError(null) }
    } catch (e) {
      if (id === reqId.current) setError(errorMessage(e))
    } finally {
      if (id === reqId.current) setBusy(false)
    }
  }, [run, ensureClinicalRun])

  useEffect(() => {
    if (!run || !features.length || !features.every((f) => values[f] !== undefined)) return undefined
    const t = setTimeout(() => predict(Object.fromEntries(features.map((f) => [f, values[f]]))), 120)
    return () => clearTimeout(t)
  }, [values, run, features, predict])

  const presetsAvailable = PRESETS[0] && Object.keys(PRESETS[0].values).every((f) => features.includes(f))

  const distChart = useMemo(() => {
    if (!pred || !run) return null
    const labels = pred.distances.map((_, k) => `μ${k} · ${run.cluster_profiles[k].label.split(' /')[0].replace(' Phenotype', '')}`)
    const colors = pred.distances.map((_, k) => run.cluster_profiles[k].color)
    return {
      data: [{
        type: 'bar', orientation: 'h', x: pred.distances, y: labels,
        marker: { color: colors.map((c, k) => (k === pred.cluster_id ? c : `${c}66`)), line: { color: colors.map((c, k) => (k === pred.cluster_id ? '#FFFFFF' : c)), width: 2 } },
        text: pred.distances.map((d, k) => `${d.toFixed(3)}${k === pred.cluster_id ? '  ◀ smallest' : ''}`), textposition: 'outside', textfont: { size: 14, color: '#F8FAFC' },
        hovertemplate: 'Euclidean distance: %{x:.4f}<extra></extra>', cliponaxis: false,
      }],
      layout: darkLayout({ height: 70 + 55 * pred.distances.length, margin: { l: 190, r: 120, t: 10, b: 50 }, xaxis: { title: { text: 'Euclidean distance in standardised space' }, rangemode: 'tozero' }, yaxis: { autorange: 'reversed' } }),
    }
  }, [pred, run])

  const setValue = (f, v) => { setPreset(null); setValues((s) => ({ ...s, [f]: v })) }

  return (
    <div className="space-y-5">
      <div className="glass flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div>
          <h2 className="text-2xl font-bold text-slate-50">New incoming patient — which phenotype?</h2>
          <p className="text-base text-slate-400">Uses the clinical model from Tab 4 (K = {run?.k ?? '…'}, {run?.init_method}). Values are capped and scaled exactly like the training data.</p>
        </div>
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.id} type="button" disabled={!presetsAvailable}
              onClick={() => { setPreset(p.id); setValues((s) => ({ ...s, ...p.values })) }}
              className="btn border-2 px-5 py-3 text-base"
              style={{ borderColor: p.color, background: preset === p.id ? p.color : `${p.color}1A`, color: preset === p.id ? '#0F172A' : p.color }}
            >
              <p.icon className="h-5 w-5" /> Load {p.label}
            </button>
          ))}
        </div>
      </div>
      {!presetsAvailable && run && <p className="text-sm text-amber-300">Presets need the 6 Heart Failure biomarkers; use the sliders for this dataset.</p>}
      <ErrorBanner message={clinicalError || error} />
      {(!run || clinicalLoading) && <Spinner label="Preparing the clinical model…" />}

      {run && (
        <div className="grid gap-5 xl:grid-cols-[440px_minmax(0,1fr)]">
          <Card title="Clinical inputs" icon={UserRound}>
            <div className="space-y-3">
              {features.map((f) => (
                values[f] !== undefined && <FeatureSlider key={f} f={f} info={run.feature_info[f]} stats={stats[f]} value={values[f]} onChange={(v) => setValue(f, v)} />
              ))}
            </div>
            <p className="mt-3 text-xs text-slate-500">Teal band = normal clinical reference range. Out-of-range values are highlighted in red.</p>
          </Card>

          <div className="space-y-5">
            <AnimatePresence mode="wait">
              {pred && (
                <motion.div
                  key={`${pred.cluster_id}-${pred.cluster_label}`}
                  initial={{ opacity: 0, scale: 0.94, y: 10 }} animate={{ opacity: 1, scale: 1, y: 0 }} exit={{ opacity: 0, scale: 0.97 }} transition={{ type: 'spring', stiffness: 260, damping: 22 }}
                  className="glass rounded-2xl p-6" style={{ borderLeft: `6px solid ${pred.color}`, boxShadow: `0 0 40px ${pred.color}33` }}
                >
                  <div className="flex flex-wrap items-center justify-between gap-4">
                    <div>
                      <div className="label">Predicted cluster {busy && <span className="ml-2 normal-case text-slate-500">updating…</span>}</div>
                      <div className="text-3xl font-extrabold" style={{ color: pred.color }}>Cluster {pred.cluster_id} — {pred.cluster_label}</div>
                      <div className="mt-1 text-base text-slate-300">{pred.clinical_interpretation.summary}</div>
                    </div>
                    <div className="text-center">
                      <div className="label">Confidence</div>
                      <div className="font-mono text-4xl font-bold text-slate-50">{fmt(100 * pred.confidence, 0)}%</div>
                      <div className="text-xs text-slate-500">normalised inverse distance</div>
                    </div>
                  </div>
                  <div className="mt-4 rounded-xl bg-slate-900/60 p-3 text-base text-cyan-100">{pred.clinical_interpretation.reason}</div>
                  {pred.clinical_interpretation.findings.length > 0 && (
                    <ul className="mt-3 space-y-1 text-sm text-slate-300">
                      {pred.clinical_interpretation.findings.map((t) => <li key={t} className="flex gap-2"><span className="text-med-amber">●</span>{t}</li>)}
                    </ul>
                  )}
                </motion.div>
              )}
            </AnimatePresence>

            <div className="grid gap-5 2xl:grid-cols-2">
              <Card title="Distance to every centroid" icon={Ruler}>
                {distChart && <Plot data={distChart.data} layout={distChart.layout} />}
                <p className="mt-1 text-sm text-slate-400">d(x, μ<sub>k</sub>) = √Σ<sub>j</sub>(x<sub>j</sub> − μ<sub>kj</sub>)². The patient joins the cluster with the <b>smallest</b> distance.</p>
              </Card>
              <Card title="Patient location on the 2D PCA map" icon={MapPin}>
                <MiniPcaMap run={run} pred={pred} />
                <p className="mt-2 text-sm text-slate-400">White star = new patient · rings = centroids · highlighted dots = patients of the assigned cluster.</p>
              </Card>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
