/**
 * kmeans.js — Client-side K-Means for the SYNTHETIC 2-D mode of the simulator (Tab 1).
 *
 * It is a line-by-line JavaScript port of backend/core/kmeans_scratch.py, so the
 * history format is identical to the backend's `history_2d`:
 *   { iteration, centroids: [[x,y],...], labels: [...], wcss, centroid_shift }
 * (The REAL medical mode gets its history from the backend instead.)
 */

/** Small seeded PRNG (mulberry32) so "Initialize" is reproducible for a given seed. */
export function makeRng(seed = 42) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

/** Standard normal sample (Box-Muller). */
function gauss(rng) {
  const u = Math.max(rng(), 1e-12)
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng())
}

/** Generate clean Gaussian blobs in the unit square for the demo. */
export function makeBlobs(nBlobs = 4, perBlob = 45, seed = 7) {
  const rng = makeRng(seed)
  const centers = [[0.25, 0.3], [0.72, 0.25], [0.3, 0.75], [0.75, 0.72], [0.5, 0.5], [0.12, 0.52]].slice(0, nBlobs)
  const pts = []
  centers.forEach(([cx, cy]) => {
    for (let i = 0; i < perBlob; i++) {
      pts.push([Math.min(0.98, Math.max(0.02, cx + 0.065 * gauss(rng))), Math.min(0.98, Math.max(0.02, cy + 0.065 * gauss(rng)))])
    }
  })
  return pts
}

export const sqDist = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

/** Phase A: index of the nearest centroid for every point. */
export function assign(points, centroids) {
  return points.map((p) => {
    let best = 0
    let bestD = Infinity
    centroids.forEach((c, k) => {
      const d = sqDist(p, c)
      if (d < bestD) { bestD = d; best = k }
    })
    return best
  })
}

/** WCSS J = sum of squared distances of each point to its own centroid. */
export function wcss(points, centroids, labels) {
  return points.reduce((s, p, i) => s + sqDist(p, centroids[labels[i]]), 0)
}

function initCentroids(points, k, init, rng) {
  const n = points.length
  if (init === 'random') {                       // K distinct points, uniformly
    const idx = new Set()
    while (idx.size < k) idx.add(Math.floor(rng() * n))
    return [...idx].map((i) => [...points[i]])
  }
  // K-Means++: first uniform, then P(x) ∝ D(x)^2
  const C = [[...points[Math.floor(rng() * n)]]]
  let d2 = points.map((p) => sqDist(p, C[0]))
  while (C.length < k) {
    const total = d2.reduce((a, b) => a + b, 0)
    let r = rng() * total
    let pick = n - 1
    for (let i = 0; i < n; i++) { r -= d2[i]; if (r <= 0) { pick = i; break } }
    C.push([...points[pick]])
    d2 = d2.map((d, i) => Math.min(d, sqDist(points[i], C[C.length - 1])))
  }
  return C
}

/** Full Lloyd run with history (same semantics as the Python implementation). */
export function runKMeans(points, k, init = 'kmeans++', seed = 42, maxIter = 100, tol = 1e-4) {
  const rng = makeRng(seed)
  let C = initCentroids(points, k, init, rng)
  let labels = assign(points, C)
  const history = [{ iteration: 0, centroids: C.map((c) => [...c]), labels, wcss: wcss(points, C, labels), centroid_shift: 0 }]
  for (let t = 1; t <= maxIter; t++) {
    labels = assign(points, C)                       // Phase A
    const newC = C.map((c, j) => {                   // Phase B
      const members = points.filter((_, i) => labels[i] === j)
      if (!members.length) return null
      return [members.reduce((s, p) => s + p[0], 0) / members.length, members.reduce((s, p) => s + p[1], 0) / members.length]
    })
    newC.forEach((c, j) => {                         // empty cluster -> furthest point
      if (c) return
      let far = 0
      let farD = -1
      points.forEach((p, i) => { const d = sqDist(p, C[labels[i]]); if (d > farD) { farD = d; far = i } })
      newC[j] = [...points[far]]
      labels[far] = j
    })
    const shift = Math.max(...newC.map((c, j) => Math.sqrt(sqDist(c, C[j]))))
    C = newC
    history.push({ iteration: t, centroids: C.map((c) => [...c]), labels: [...labels], wcss: wcss(points, C, labels), centroid_shift: shift })
    if (shift < tol) break
  }
  return history
}

/**
 * Convert a history into animation FRAMES that separate the two phases:
 *   frame 0             : "init"   — initial centroids, points still grey
 *   then per iteration t: "assign" — points recoloured using centroids(t-1)   (Phase A)
 *                         "update" — centroids glide to the new means          (Phase B)
 *   last frame          : "converged"
 */
export function buildFrames(points, history) {
  const frames = [{ phase: 'init', iteration: 0, centroids: history[0].centroids, labels: null, wcss: null }]
  for (let t = 1; t < history.length; t++) {
    const prevC = history[t - 1].centroids
    const labels = history[t].labels
    frames.push({ phase: 'assign', iteration: t, centroids: prevC, labels, wcss: wcss(points, prevC, labels), shift: null })
    frames.push({ phase: 'update', iteration: t, centroids: history[t].centroids, labels, wcss: history[t].wcss, shift: history[t].centroid_shift })
  }
  const last = frames[frames.length - 1]
  frames.push({ ...last, phase: 'converged' })
  return frames
}
