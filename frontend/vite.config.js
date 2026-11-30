// Vite configuration: React plugin, dev server on port 5173 (the origin allowed by the backend's CORS).
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true },
  build: {
    // Plotly is a large (~3.5 MB) library; we split it into its own cached chunk.
    chunkSizeWarningLimit: 5000,
    rollupOptions: { output: { manualChunks: { plotly: ['plotly.js-dist-min'] } } },
  },
})
