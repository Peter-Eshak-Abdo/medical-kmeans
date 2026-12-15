/**
 * Tailwind theme for the "Medical AI Command Center" look.
 * Colours from the spec: slate background #0F172A, glass cards #1E293B/80,
 * cyan #06B6D4, teal #14B8A6, amber #F59E0B, coral red #F43F5E.
 */
/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        base: '#0F172A',
        panel: '#1E293B',
        med: { cyan: '#06B6D4', teal: '#14B8A6', amber: '#F59E0B', coral: '#F43F5E' },
      },
      fontFamily: {
        sans: ['Inter', 'Segoe UI', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Consolas', 'monospace'],
      },
      boxShadow: { glow: '0 0 24px rgba(6,182,212,0.25)' },
      keyframes: {
        pulseStar: { '0%,100%': { transform: 'scale(1)', opacity: '1' }, '50%': { transform: 'scale(1.35)', opacity: '0.75' } },
      },
      animation: { pulseStar: 'pulseStar 1.4s ease-in-out infinite' },
    },
  },
  plugins: [],
}
