/**
 * AppContext.jsx — Global state shared by all 5 tabs.
 *
 *  summary        dataset summary from GET /api/dataset/summary
 *  config         preprocessing choices made in Tab 2 (features, scale, clip)
 *  activeK        K used by Tab 4 & Tab 5 (Tab 3 can set it to the optimal K)
 *  initMethod     "kmeans++" | "random" for the clinical model
 *  clinicalRun    the last /api/kmeans/run result in the full feature space. This is the
 *                 model the backend uses for /api/kmeans/predict (Tab 5).
 *  ensureClinicalRun()  (re)fits that model when the configuration changed.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { api, errorMessage } from '../api/client'

const AppContext = createContext(null)

export function AppProvider({ children }) {
  const [summary, setSummary] = useState(null)
  const [backendError, setBackendError] = useState(null)
  const [config, setConfig] = useState({ features: [], scale: true, clip_outliers: true })
  const [activeK, setActiveK] = useState(3)
  const [initMethod, setInitMethod] = useState('kmeans++')
  const [activeTab, setActiveTab] = useState(0)
  const [clinicalRun, setClinicalRun] = useState(null)
  const [clinicalLoading, setClinicalLoading] = useState(false)
  const [clinicalError, setClinicalError] = useState(null)
  const runKeyRef = useRef(null)
  const pendingRef = useRef(null)

  /** Load (or reload after upload/reset) the dataset summary. */
  const applySummary = useCallback((s) => {
    setSummary(s)
    setConfig((c) => ({ ...c, features: s.default_features }))
    setClinicalRun(null)
    runKeyRef.current = null
  }, [])

  const loadSummary = useCallback(async () => {
    try {
      setBackendError(null)
      applySummary(await api.summary())
    } catch (e) {
      setBackendError(errorMessage(e))
    }
  }, [applySummary])

  useEffect(() => { loadSummary() }, [loadSummary])

  /** The request body describing the current clinical model. */
  const runBody = useMemo(() => ({
    features: config.features, k: activeK, init_method: initMethod,
    scale: config.scale, clip_outliers: config.clip_outliers, seed: 42, n_init: 10,
  }), [config, activeK, initMethod])

  /** Fit the clinical model unless an identical one is already active. */
  const ensureClinicalRun = useCallback(async (force = false) => {
    if (!config.features.length) return null
    const key = JSON.stringify(runBody)
    if (!force && runKeyRef.current === key && clinicalRun) return clinicalRun
    if (pendingRef.current?.key === key) return pendingRef.current.promise
    setClinicalLoading(true)
    setClinicalError(null)
    const promise = api.run({ ...runBody, set_active: true })
      .then((res) => {
        runKeyRef.current = key
        setClinicalRun(res)
        return res
      })
      .catch((e) => { setClinicalError(errorMessage(e)); return null })
      .finally(() => { setClinicalLoading(false); pendingRef.current = null })
    pendingRef.current = { key, promise }
    return promise
  }, [runBody, clinicalRun, config.features.length])

  const value = {
    summary, backendError, loadSummary, applySummary,
    config, setConfig, activeK, setActiveK, initMethod, setInitMethod,
    activeTab, setActiveTab,
    clinicalRun, clinicalLoading, clinicalError, ensureClinicalRun, runBody,
  }
  return <AppContext.Provider value={value}>{children}</AppContext.Provider>
}

export const useApp = () => useContext(AppContext)
