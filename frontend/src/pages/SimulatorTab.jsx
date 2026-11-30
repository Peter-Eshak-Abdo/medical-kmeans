/**
 * SimulatorTab.jsx — Tab 1: "How K-Means Works", an interactive step-by-step simulator.
 *
 * Two data modes:
 *   • Synthetic 2D demo  — clean Gaussian blobs computed in the browser (lib/kmeans.js).
 *                          Click the canvas to add patients or extreme outliers.
 *   • Real medical PCA 2D — the 299 patients projected on PC1/PC2 by the backend. The
 *                          backend runs KMeansScratch IN that 2-D space (space="pca2d"),
 *                          so the Voronoi regions drawn here are mathematically exact.
 *
 * Each Lloyd iteration is split into two visible frames:
 *   Phase A (Assignment) — points take the colour of the nearest centroid (+ faint lines)
 *   Phase B (Update)     — centroids glide to the mean of their points (dotted trails)
 *
 * Rendering uses a single <canvas> and requestAnimationFrame: Voronoi background,
 * assignment lines, points, centroid trails and pulsing star-shaped centroids.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { Crosshair, MousePointerClick, Pause, Play, RotateCcw, Shuffle, SkipForward, Sparkles, Trash2, Zap } from 'lucide-react'
import { api, errorMessage } from '../api/client'
import { useApp } from '../context/AppContext'
import FormulaBox from '../components/FormulaBox'
import { Card, ErrorBanner, Segmented, Spinner } from '../components/MetricCard'
import { CLUSTER_COLORS, fmt } from '../lib/theme'
import { buildFrames, makeBlobs, runKMeans } from '../lib/kmeans'

const CANVAS_H = 580
const STATUS = {
  idle: { text: 'Ready', color: '#94A3B8' },
  init: { text: 'Initializing', color: '#06B6D4' },
  assign: { text: 'Phase A · Assigning', color: '#F59E0B' },
  update: { text: 'Phase B · Updating', color: '#14B8A6' },
  converged: { text: 'Converged!', color: '#22C55E' },
}

const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2)

function hexToRgba(hex, a) {
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`
}

function drawStar(ctx, x, y, r, color) {
  ctx.beginPath()
  for (let i = 0; i < 10; i++) {
    const rad = i % 2 === 0 ? r : r * 0.45
    const a = -Math.PI / 2 + (i * Math.PI) / 5
    ctx.lineTo(x + rad * Math.cos(a), y + rad * Math.sin(a))
  }
  ctx.closePath()
  ctx.fillStyle = color
  ctx.shadowColor = color
  ctx.shadowBlur = 18
  ctx.fill()
  ctx.shadowBlur = 0
  ctx.lineWidth = 2.5
  ctx.strokeStyle = '#FFFFFF'
  ctx.stroke()
}

/* ------------------------------------------------------------------------------------ */
/* Canvas renderer                                                                       */
/* ------------------------------------------------------------------------------------ */
function SimCanvas({ points, outliers, frames, index, domain, glideMs, onAdd, clickable }) {
  const wrapRef = useRef(null)
  const canvasRef = useRef(null)
  const [width, setWidth] = useState(900)
  const anim = useRef({ from: null, to: null, start: 0 })
  const prevIndex = useRef(index)

  // keep canvas width equal to its container
  useEffect(() => {
    const ro = new ResizeObserver(([e]) => setWidth(Math.max(320, Math.floor(e.contentRect.width))))
    ro.observe(wrapRef.current)
    return () => ro.disconnect()
  }, [])

  const frame = frames ? frames[index] : null

  // when moving to a new frame, start a glide from the previous centroids
  useEffect(() => {
    if (!frames) { anim.current = { from: null, to: null, start: 0 }; prevIndex.current = 0; return }
    const prev = frames[Math.min(prevIndex.current, frames.length - 1)]
    const cur = frames[index]
    const glide = index === prevIndex.current + 1 && cur.phase === 'update'
    anim.current = { from: glide ? prev.centroids : cur.centroids, to: cur.centroids, start: performance.now() }
    prevIndex.current = index
  }, [frames, index])

  // centroid trails: every distinct centroid position up to the current frame
  const trails = useMemo(() => {
    if (!frames) return []
    const k = frames[0].centroids.length
    const t = Array.from({ length: k }, () => [])
    for (let i = 0; i <= index; i++) {
      if (frames[i].phase === 'init' || frames[i].phase === 'update') frames[i].centroids.forEach((c, j) => t[j].push(c))
    }
    return t
  }, [frames, index])

  const toPx = useCallback((p) => {
    const [x0, x1, y0, y1] = domain
    return [((p[0] - x0) / (x1 - x0)) * width, CANVAS_H - ((p[1] - y0) / (y1 - y0)) * CANVAS_H]
  }, [domain, width])

  const toData = useCallback((px, py) => {
    const [x0, x1, y0, y1] = domain
    return [x0 + (px / width) * (x1 - x0), y0 + ((CANVAS_H - py) / CANVAS_H) * (y1 - y0)]
  }, [domain, width])

  // main render loop
  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    const dpr = window.devicePixelRatio || 1
    canvas.width = width * dpr
    canvas.height = CANVAS_H * dpr
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    let raf

    const render = (now) => {
      ctx.clearRect(0, 0, width, CANVAS_H)
      const { from, to, start } = anim.current
      let C = null
      if (to) {
        const t = Math.min(1, (now - start) / glideMs)
        C = to.map((c, j) => [from[j][0] + (c[0] - from[j][0]) * ease(t), from[j][1] + (c[1] - from[j][1]) * ease(t)])
      }

      // 1) Voronoi regions: colour every 6-px cell by its nearest centroid (in data space)
      if (C) {
        const cell = 6
        for (let px = 0; px < width; px += cell) {
          for (let py = 0; py < CANVAS_H; py += cell) {
            const [dx, dy] = toData(px + cell / 2, py + cell / 2)
            let best = 0
            let bestD = Infinity
            for (let j = 0; j < C.length; j++) {
              const d = (dx - C[j][0]) ** 2 + (dy - C[j][1]) ** 2
              if (d < bestD) { bestD = d; best = j }
            }
            ctx.fillStyle = hexToRgba(CLUSTER_COLORS[best], 0.11)
            ctx.fillRect(px, py, cell, cell)
          }
        }
      }

      // 2) Phase A: faint lines from each point to its assigned centroid
      if (frame && frame.phase === 'assign' && C) {
        ctx.lineWidth = 1
        points.forEach((p, i) => {
          const [x, y] = toPx(p)
          const [cx, cy] = toPx(C[frame.labels[i]])
          ctx.strokeStyle = hexToRgba(CLUSTER_COLORS[frame.labels[i]], 0.22)
          ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(cx, cy); ctx.stroke()
        })
      }

      // 3) data points
      points.forEach((p, i) => {
        const [x, y] = toPx(p)
        const lab = frame?.labels ? frame.labels[i] : null
        ctx.beginPath()
        ctx.arc(x, y, outliers[i] ? 7 : 5.5, 0, Math.PI * 2)
        ctx.fillStyle = lab === null ? '#64748B' : CLUSTER_COLORS[lab]
        ctx.fill()
        ctx.lineWidth = outliers[i] ? 2.5 : 1
        ctx.strokeStyle = outliers[i] ? '#FFFFFF' : 'rgba(15,23,42,0.85)'
        ctx.stroke()
      })

      // 4) dotted centroid trails
      trails.forEach((trail, j) => {
        if (trail.length < 1) return
        const pts = [...trail]
        if (C) pts.push(C[j])
        ctx.setLineDash([3, 6])
        ctx.lineWidth = 2
        ctx.strokeStyle = hexToRgba(CLUSTER_COLORS[j], 0.95)
        ctx.beginPath()
        pts.forEach((p, i) => { const [x, y] = toPx(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y) })
        ctx.stroke()
        ctx.setLineDash([])
        trail.forEach((p) => {
          const [x, y] = toPx(p)
          ctx.beginPath(); ctx.arc(x, y, 3, 0, Math.PI * 2); ctx.fillStyle = '#F8FAFC'; ctx.fill()
        })
      })

      // 5) pulsing star centroids with crosshair
      if (C) {
        const pulse = 1 + 0.12 * Math.sin(now / 220)
        C.forEach((c, j) => {
          const [x, y] = toPx(c)
          ctx.strokeStyle = hexToRgba(CLUSTER_COLORS[j], 0.5)
          ctx.lineWidth = 1
          ctx.beginPath(); ctx.moveTo(x - 26, y); ctx.lineTo(x + 26, y); ctx.moveTo(x, y - 26); ctx.lineTo(x, y + 26); ctx.stroke()
          drawStar(ctx, x, y, 15 * pulse, CLUSTER_COLORS[j])
          ctx.font = 'bold 13px Inter, sans-serif'
          ctx.fillStyle = '#F8FAFC'
          ctx.fillText(`μ${j + 1}`, x + 17, y - 14)
        })
      }
      raf = requestAnimationFrame(render)
    }
    raf = requestAnimationFrame(render)
    return () => cancelAnimationFrame(raf)
  }, [width, points, outliers, frame, trails, toPx, toData, glideMs])

  const handleClick = (e) => {
    if (!clickable) return
    const rect = canvasRef.current.getBoundingClientRect()
    onAdd(toData(e.clientX - rect.left, e.clientY - rect.top))
  }

  return (
    <div ref={wrapRef} className="relative w-full overflow-hidden rounded-xl border border-slate-700/60 bg-slate-950/60">
      <canvas
        ref={canvasRef} onClick={handleClick}
        style={{ width: `${width}px`, height: `${CANVAS_H}px`, cursor: clickable ? 'crosshair' : 'default' }}
      />
    </div>
  )
}

/* ------------------------------------------------------------------------------------ */
/* WCSS sparkline (SVG)                                                                  */
/* ------------------------------------------------------------------------------------ */
function WcssSpark({ values }) {
  const W = 320
  const H = 120
  if (values.length < 1) return <div className="flex h-[120px] items-center justify-center text-sm text-slate-500">WCSS curve appears after Initialize</div>
  const max = Math.max(...values)
  const min = Math.min(...values)
  const span = max - min || 1
  const pts = values.map((v, i) => [values.length === 1 ? W / 2 : (i / (values.length - 1)) * (W - 20) + 10, H - 12 - ((v - min) / span) * (H - 28)])
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
      <polyline points={pts.map((p) => p.join(',')).join(' ')} fill="none" stroke="#06B6D4" strokeWidth="3" />
      {pts.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={i === pts.length - 1 ? 6 : 3.5} fill={i === pts.length - 1 ? '#F59E0B' : '#06B6D4'} />)}
    </svg>
  )
}

/* ------------------------------------------------------------------------------------ */
/* The tab                                                                               */
/* ------------------------------------------------------------------------------------ */
export default function SimulatorTab({ visible }) {
  const { config } = useApp()
  const [mode, setMode] = useState('synthetic')
  const [k, setK] = useState(3)
  const [init, setInit] = useState('kmeans++')
  const [speed, setSpeed] = useState(1)
  const [seed, setSeed] = useState(1)
  const [clickMode, setClickMode] = useState('patient')
  const [synth, setSynth] = useState(() => ({ points: makeBlobs(3, 50, 7), outliers: Array(150).fill(false) }))
  const [real, setReal] = useState(null)
  const [frames, setFrames] = useState(null)
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const data = mode === 'synthetic' ? synth : real
  const points = useMemo(() => data?.points || [], [data])
  const outliers = useMemo(() => data?.outliers || [], [data])

  const domain = useMemo(() => {
    if (mode === 'synthetic' || !points.length) return [0, 1, 0, 1]
    const xs = points.map((p) => p[0])
    const ys = points.map((p) => p[1])
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const px = (x1 - x0) * 0.08
    const py = (y1 - y0) * 0.08
    return [x0 - px, x1 + px, y0 - py, y1 + py]
  }, [mode, points])

  const reset = useCallback(() => { setFrames(null); setIndex(0); setPlaying(false) }, [])

  // any change of K / init / mode / preprocessing invalidates the current run
  useEffect(() => { reset() }, [k, init, mode, reset, config])

  // Real mode: load the 2-D PCA projection so the grey points are visible before Initialize
  const loadReal = useCallback(async (withSeed, kk, ii) => {
    setLoading(true)
    setError(null)
    try {
      const res = await api.run({
        features: config.features, scale: config.scale, clip_outliers: config.clip_outliers,
        k: kk, init_method: ii, seed: withSeed, n_init: 1, space: 'pca2d', set_active: false,
      })
      const pts = res.pca_points_2d
      setReal({ points: pts, outliers: Array(pts.length).fill(false), history: res.history_2d, variance: res.pca_variance_ratio })
      return res
    } catch (e) {
      setError(errorMessage(e))
      return null
    } finally {
      setLoading(false)
    }
  }, [config])

  useEffect(() => { if (mode === 'real' && !real && config.features.length) loadReal(seed, k, init) }, [mode, real, config.features.length, loadReal, seed, k, init])
  useEffect(() => { setReal(null) }, [config])

  const initialize = async () => {
    const s = seed + 1
    setSeed(s)
    setPlaying(false)
    if (mode === 'synthetic') {
      if (synth.points.length < k) { setError(`Add at least ${k} points first.`); return }
      setError(null)
      setFrames(buildFrames(synth.points, runKMeans(synth.points, k, init, s)))
    } else {
      const res = await loadReal(s, k, init)
      if (!res) return
      setFrames(buildFrames(res.pca_points_2d, res.history_2d))
    }
    setIndex(0)
  }

  const last = frames ? frames.length - 1 : 0
  const next = useCallback(() => setIndex((i) => Math.min(i + 1, last)), [last])

  // auto-play loop
  useEffect(() => {
    if (!playing || !frames || !visible) return undefined
    if (index >= last) { setPlaying(false); return undefined }
    const id = setTimeout(next, 1100 / speed)
    return () => clearTimeout(id)
  }, [playing, frames, index, last, next, speed, visible])

  const addPoint = (p) => {
    const extra = clickMode === 'outlier'
    setSynth((s) => ({ points: [...s.points, p], outliers: [...s.outliers, extra] }))
    reset()
  }

  const frame = frames?.[index]
  const status = frame ? STATUS[frame.phase] : STATUS.idle
  // one WCSS value per phase: both Phase A and Phase B can only lower J -> monotone curve
  const wcssSeries = frames ? frames.slice(0, index + 1).filter((f) => f.phase === 'assign' || f.phase === 'update').map((f) => f.wcss) : []
  const counts = frame?.labels ? Array.from({ length: k }, (_, j) => frame.labels.filter((l) => l === j).length) : null

  return (
    <div className="grid gap-5 xl:grid-cols-[300px_minmax(0,1fr)_340px]">
      {/* ------------------------------ left: controls ------------------------------ */}
      <div className="space-y-4">
        <Card title="Controls" icon={Crosshair}>
          <div className="space-y-5">
            <div>
              <div className="label mb-2">Data mode</div>
              <Segmented value={mode} onChange={setMode} options={[{ value: 'synthetic', label: 'Synthetic 2D' }, { value: 'real', label: 'Medical PCA 2D' }]} />
            </div>
            <div>
              <div className="label mb-1 flex justify-between"><span>Clusters K</span><span className="font-mono text-lg text-med-cyan">{k}</span></div>
              <input type="range" min={2} max={6} value={k} onChange={(e) => setK(+e.target.value)} className="w-full" />
            </div>
            <div>
              <div className="label mb-2">Initialization</div>
              <Segmented value={init} onChange={setInit} options={[{ value: 'random', label: 'Random' }, { value: 'kmeans++', label: 'K-Means++' }]} />
            </div>
            <div>
              <div className="label mb-2">Animation speed</div>
              <Segmented value={speed} onChange={setSpeed} options={[{ value: 0.5, label: '0.5x' }, { value: 1, label: '1x' }, { value: 2, label: '2x' }]} />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <button type="button" className="btn-primary col-span-2" onClick={initialize} disabled={loading}><Sparkles className="h-5 w-5" /> Initialize</button>
              <button type="button" className="btn-ghost col-span-2" onClick={next} disabled={!frames || index >= last}><SkipForward className="h-5 w-5" /> Next Step ({frame?.phase === 'assign' ? 'Update' : 'Assign'})</button>
              <button type="button" className="btn-ghost" onClick={() => setPlaying((p) => !p)} disabled={!frames || index >= last}>
                {playing ? <><Pause className="h-5 w-5" /> Pause</> : <><Play className="h-5 w-5" /> Auto Play</>}
              </button>
              <button type="button" className="btn-ghost" onClick={reset}><RotateCcw className="h-5 w-5" /> Reset</button>
            </div>
          </div>
        </Card>

        {mode === 'synthetic' ? (
          <Card title="Canvas tools" icon={MousePointerClick}>
            <p className="mb-3 text-sm text-slate-400">Click on the canvas to add a point. Try adding an <b className="text-rose-300">outlier</b> far away and watch it pull a centroid.</p>
            <Segmented value={clickMode} onChange={setClickMode} options={[{ value: 'patient', label: '+ Patient' }, { value: 'outlier', label: '+ Outlier' }]} />
            <div className="mt-3 grid grid-cols-2 gap-2">
              <button type="button" className="btn-ghost" onClick={() => { const n = 2 + Math.floor(Math.random() * 3); const pts = makeBlobs(n, Math.round(150 / n), Date.now() % 10000); setSynth({ points: pts, outliers: Array(pts.length).fill(false) }); reset() }}><Shuffle className="h-4 w-4" /> New blobs</button>
              <button type="button" className="btn-ghost" onClick={() => { setSynth({ points: [], outliers: [] }); reset() }}><Trash2 className="h-4 w-4" /> Clear</button>
            </div>
            <div className="mt-3 text-sm text-slate-400">{synth.points.length} points · {synth.outliers.filter(Boolean).length} outliers</div>
          </Card>
        ) : (
          <Card title="Medical data" icon={Zap}>
            <p className="text-sm text-slate-300">{real ? `${real.points.length} real patients projected on PC1 / PC2` : 'Loading patients…'}</p>
            {real?.variance && <p className="mt-2 font-mono text-sm text-cyan-300">PC1 {fmt(100 * real.variance[0], 1)}% · PC2 {fmt(100 * real.variance[1], 1)}%</p>}
            <p className="mt-2 text-sm text-slate-400">The backend's <code>KMeansScratch</code> runs in this 2-D space, so the coloured regions are the exact decision boundaries.</p>
          </Card>
        )}
      </div>

      {/* ------------------------------ centre: canvas ------------------------------ */}
      <div className="space-y-3">
        <div className="glass rounded-2xl p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-2xl font-bold text-slate-50">Lloyd's Algorithm — step by step</h2>
            <div className="flex gap-2 text-sm font-semibold">
              <span className={`rounded-full px-3 py-1 ${frame?.phase === 'assign' ? 'bg-med-amber text-slate-900' : 'bg-slate-800 text-slate-400'}`}>Phase A · Assignment</span>
              <span className={`rounded-full px-3 py-1 ${frame?.phase === 'update' ? 'bg-med-teal text-slate-900' : 'bg-slate-800 text-slate-400'}`}>Phase B · Update</span>
            </div>
          </div>
          {loading && <div className="mb-2"><Spinner label="Running KMeansScratch on the backend…" /></div>}
          <ErrorBanner message={error} />
          <SimCanvas
            points={points} outliers={outliers} frames={frames} index={index} domain={domain}
            glideMs={650 / speed} onAdd={addPoint} clickable={mode === 'synthetic'}
          />
          <div className="mt-2 flex justify-between text-sm text-slate-500">
            <span>{mode === 'real' ? 'x = PC1, y = PC2 (standardised clinical features)' : 'Synthetic 2-D feature space'}</span>
            <span>★ centroids · dotted line = centroid path · shaded = Voronoi region</span>
          </div>
        </div>
      </div>

      {/* ------------------------------ right: telemetry ------------------------------ */}
      <div className="space-y-4">
        <Card title="Live telemetry">
          <div className="grid grid-cols-2 gap-3">
            <div className="rounded-xl bg-slate-900/70 p-3">
              <div className="label">Iteration</div>
              <div className="font-mono text-4xl font-bold text-slate-50">{frame ? frame.iteration : '—'}</div>
            </div>
            <div className="rounded-xl bg-slate-900/70 p-3">
              <div className="label">WCSS (J)</div>
              <div className="font-mono text-2xl font-bold text-med-cyan">{frame?.wcss != null ? fmt(frame.wcss, 3) : '—'}</div>
            </div>
          </div>
          <AnimatePresence mode="wait">
            <motion.div
              key={status.text} initial={{ opacity: 0, scale: 0.9 }} animate={{ opacity: 1, scale: 1 }} exit={{ opacity: 0 }}
              className="mt-3 rounded-xl py-2 text-center text-lg font-bold" style={{ background: `${status.color}22`, color: status.color, border: `1px solid ${status.color}88` }}
            >
              {status.text}
            </motion.div>
          </AnimatePresence>
          {frame?.shift != null && <div className="mt-2 text-center font-mono text-sm text-slate-400">max centroid shift = {frame.shift.toExponential(2)}</div>}
          <div className="mt-3">
            <div className="label mb-1">WCSS per iteration</div>
            <WcssSpark values={wcssSeries} />
          </div>
          {counts && (
            <div className="mt-2 flex flex-wrap gap-2">
              {counts.map((c, j) => (
                <span key={j} className="rounded-lg px-2.5 py-1 text-sm font-semibold" style={{ background: `${CLUSTER_COLORS[j]}26`, color: CLUSTER_COLORS[j] }}>C{j + 1}: {c}</span>
              ))}
            </div>
          )}
        </Card>
        <div className="space-y-3">
          <FormulaBox title="Phase A — Assignment" active={frame?.phase === 'assign'} color="#F59E0B" tex={String.raw`c_i^{(t)} = \arg\min_{k} \lVert x_i - \mu_k^{(t-1)} \rVert_2^2`} caption="Every point joins its nearest centroid." />
          <FormulaBox title="Phase B — Update" active={frame?.phase === 'update'} color="#14B8A6" tex={String.raw`\mu_k^{(t)} = \frac{1}{|C_k|} \sum_{x_i \in C_k} x_i`} caption="Each centroid moves to the mean of its points." />
          <FormulaBox title="Objective (WCSS)" active={frame?.phase === 'converged' || frame?.phase === 'init'} color="#06B6D4" tex={String.raw`J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \lVert x_i - \mu_k \rVert_2^2`} caption={frame?.phase === 'converged' ? 'Centroids stopped moving (shift < 10⁻⁴).' : 'Never increases from one step to the next.'} />
        </div>
      </div>
    </div>
  )
}
