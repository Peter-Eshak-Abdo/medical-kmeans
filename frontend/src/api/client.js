/**
 * client.js — Thin Axios wrapper around the FastAPI backend.
 * Every function returns the parsed JSON body (response.data).
 * The base URL can be overridden with VITE_API_URL (e.g. in a .env file).
 */
import axios from 'axios'

export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

const http = axios.create({ baseURL: API_URL, timeout: 60000 })

/** Turn an Axios error into a readable message (FastAPI puts details in `detail`). */
export function errorMessage(err) {
  const d = err?.response?.data?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d)) return d.map((x) => x.msg).join('; ')
  if (err?.code === 'ERR_NETWORK') return `Cannot reach the backend at ${API_URL} — is uvicorn running?`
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
