/**
 * Plot.jsx — Minimal React wrapper around Plotly.js (plotly.js-dist-min).
 *
 * Plotly.react() diffs the new data/layout against the current figure, so updates
 * are fast. A ResizeObserver keeps the figure sized to its card. `revision`-free:
 * every render with new props simply calls Plotly.react again.
 */
import { useEffect, useRef } from 'react'
import Plotly from 'plotly.js-dist-min'

export default function Plot({ data, layout, config, className = '', style, onClick }) {
  const ref = useRef(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    Plotly.react(el, data, { autosize: true, ...layout }, {
      displaylogo: false, responsive: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
      ...config,
    })
    if (onClick) {
      el.removeAllListeners?.('plotly_click')
      el.on('plotly_click', onClick)
    }
  }, [data, layout, config, onClick])

  useEffect(() => {
    const el = ref.current
    const ro = new ResizeObserver(() => { if (el && el.data) Plotly.Plots.resize(el) })
    ro.observe(el)
    return () => { ro.disconnect(); Plotly.purge(el) }
  }, [])

  return <div ref={ref} className={className} style={{ width: '100%', ...style }} />
}
