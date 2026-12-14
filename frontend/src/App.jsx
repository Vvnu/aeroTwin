import { useState } from 'react'
import Blade3D from './components/Blade3D'

export default function App() {
  const [wireframe, setWireframe] = useState(false)
  const [resetKey, setResetKey] = useState(0)

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>AeroTwin</h1>
          <p>Digital twin dashboard for turbine blade heat prediction</p>
        </div>
        <div className="toolbar">
          <button onClick={() => setWireframe((w) => !w)}>
            {wireframe ? 'Solid view' : 'Wireframe'}
          </button>
          <button onClick={() => setResetKey((k) => k + 1)}>Reset view</button>
        </div>
      </header>
      <Blade3D wireframe={wireframe} resetKey={resetKey} />
    </div>
  )
}