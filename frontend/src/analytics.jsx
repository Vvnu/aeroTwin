import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import AnalyticsPanels from './components/AnalyticsPanels'

// Standalone analytics page (open /analytics.html). It needs the backend running, see the README.
createRoot(document.getElementById('root')).render(
  <StrictMode>
    <div className="analytics-page">
      <header className="analytics-top">
        <div>
          <h1>AeroTwin analytics</h1>
          <p>Alpha recovery, physics audit and sensors, from the backend</p>
        </div>
        <a href="/">Blade view</a>
      </header>
      <AnalyticsPanels />
    </div>
  </StrictMode>,
)
