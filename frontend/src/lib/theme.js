/**
 * theme.js — Shared colours and the dark Plotly layout used by every chart,
 * so all figures look consistent and stay readable in a 1080p screen recording.
 */

// Distinct, colour-blind-friendly cluster colours (used when no risk colour exists).
export const CLUSTER_COLORS = ['#06B6D4', '#F59E0B', '#F43F5E', '#14B8A6', '#A78BFA', '#60A5FA', '#F472B6', '#84CC16', '#FB923C', '#E879F9']

export const COLORS = {
  cyan: '#06B6D4', teal: '#14B8A6', amber: '#F59E0B', coral: '#F43F5E',
  text: '#E2E8F0', muted: '#94A3B8', grid: 'rgba(148,163,184,0.15)', line: 'rgba(148,163,184,0.35)',
}

/** Colour of cluster k: the clinical risk colour if profiles exist, otherwise the palette. */
export function clusterColor(k, profiles) {
  return profiles?.[k]?.color || CLUSTER_COLORS[k % CLUSTER_COLORS.length]
}

/** Base Plotly layout (transparent background, light text, subtle grid). */
export function darkLayout(extra = {}) {
  const axis = {
    gridcolor: COLORS.grid, zerolinecolor: COLORS.line, linecolor: COLORS.line,
    tickfont: { size: 13, color: COLORS.muted }, title: { font: { size: 14, color: COLORS.text } },
  }
  return {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, Segoe UI, sans-serif', color: COLORS.text, size: 14 },
    margin: { l: 60, r: 20, t: 30, b: 55 },
    hoverlabel: { bgcolor: '#0F172A', bordercolor: '#06B6D4', font: { size: 14, color: '#F8FAFC' } },
    legend: { font: { size: 13 }, bgcolor: 'rgba(0,0,0,0)' },
    ...extra,
    xaxis: { ...axis, ...(extra.xaxis || {}) },
    yaxis: { ...axis, ...(extra.yaxis || {}) },
  }
}

export const fmt = (v, d = 2) => (v === null || v === undefined || Number.isNaN(v) ? '—' : Number(v).toLocaleString(undefined, { maximumFractionDigits: d }))
