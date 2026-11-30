/**
 * client.js — Thin Axios wrapper around the FastAPI backend.
 * Every function returns the parsed JSON body (response.data).
 * The base URL comes from VITE_API_URL, which Vite bakes in at BUILD time:
 *   - `npm run dev`   -> .env.development -> http://localhost:8000
 *   - `npm run build` -> .env.production  -> https://medical-kmeans.onrender.com (Render)
 * A VITE_API_URL environment variable set in the Vercel dashboard overrides the file.
 */
import axios from 'axios'

export const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000').replace(/\/+$/, '')

// 120 s: on Render's free tier the first request after a sleep can take ~50 s (cold start),
// and the K-sweep is slower on a shared CPU than on a laptop.
const http = axios.create({ baseURL: API_URL, timeout: 120000 })

/** True for errors worth retrying while the server wakes up (network error / 502-504 / timeout). */
export function isWakingError(err) {
  const s = err?.response?.status
  return err?.code === 'ERR_NETWORK' || err?.code === 'ECONNABORTED' || s === 502 || s === 503 || s === 504
}

/** Turn an Axios error into a readable message (FastAPI puts details in `detail`). */
export function errorMessage(err) {
  const d = err?.response?.data?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d)) return d.map((x) => x.msg).join('; ')
  if (err?.code === 'ERR_NETWORK') return `Cannot reach the backend at ${API_URL}. The server may be starting up or offline.`
  return err?.message || 'Unknown error'
}

export const api = {
  /** GET /api/health -> { status, active_dataset, rows, model_fitted } */
  health: () => http.get('/api/health').then((r) => r.data),

  /** GET /api/dataset/summary -> EDA stats, correlations, preview rows */
  summary: () => http.get('/api/dataset/summary').then((r) => r.data),

  /** POST /api/dataset/upload (multipart "file") -> summary of the new dataset */
  upload: (file) => {
    const form = new FormData()
    form.append('file', file)
    return http.post('/api/dataset/upload', form).then((r) => r.data)
  },

  /** POST /api/dataset/reset -> back to the Heart Failure dataset */
  reset: () => http.post('/api/dataset/reset').then((r) => r.data),

  /** POST /api/kmeans/run -> history, metrics, PCA, clinical profiles */
  run: (body) => http.post('/api/kmeans/run', body).then((r) => r.data),

  /** POST /api/kmeans/evaluate -> K sweep (elbow, silhouette, DBI, CHI) */
  evaluate: (body) => http.post('/api/kmeans/evaluate', body).then((r) => r.data),

  /** POST /api/kmeans/predict -> cluster of a new patient */
  predict: (patient_values) => http.post('/api/kmeans/predict', { patient_values }).then((r) => r.data),
}
