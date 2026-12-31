import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  devtools: {
    // Remove this `apply` property to enable devtools for build as well
    apply: 'serve',
  },
  plugins: [react()],
  build: {
    // two pages: the blade view (index.html) and the analytics page (analytics.html)
    rollupOptions: { input: { main: 'index.html', analytics: 'analytics.html' } },
  },
})
