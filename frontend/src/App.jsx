import { useEffect, useState } from 'react'
import Blade3D from './components/Blade3D'
import Legend from './components/Legend'

const VERTEX_COUNT = 1968 // 41 rings x 48 points, same as mesh_vertices.json

// Returns a message if the file has the wrong shape, otherwise null
function checkPredictions(data) {
  if (!data || !Array.isArray(data.times) || !Array.isArray(data.values)) {
    return 'predictions.json needs "times" and "values" lists'
  }
  if (data.values.length !== data.times.length) {
    return 'predictions.json: "values" needs one row per time'
  }
  if (data.values.some((row) => !Array.isArray(row) || row.length !== VERTEX_COUNT)) {
    return `predictions.json: each row needs ${VERTEX_COUNT} numbers, one per blade vertex`
  }
  return null
}

function valueRange(data) {
  if (Number.isFinite(data.min) && Number.isFinite(data.max)) {
    return { min: data.min, max: data.max }
  }
  let min = Infinity
  let max = -Infinity
  for (const row of data.values) {
    for (const v of row) {
      if (v < min) min = v
      if (v > max) max = v
    }
  }
  return { min, max }
}

export default function App() {
  const [wireframe, setWireframe] = useState(false)
  const [resetKey, setResetKey] = useState(0)
  const [timeIndex, setTimeIndex] = useState(0)
  const [predictions, setPredictions] = useState({ status: 'loading', data: null, error: '' })

  // Load the real predictions once, with loading and error states
  useEffect(() => {
    const controller = new AbortController()

    async function load() {
      try {
        const res = await fetch('/predictions.json', { signal: controller.signal })
        if (!res.ok) throw new Error(`predictions.json not found (HTTP ${res.status})`)
        let data
        try {
          data = await res.json()
        } catch {
          throw new Error('predictions.json is missing or is not valid JSON')
        }
        const problem = checkPredictions(data)
        if (problem) throw new Error(problem)
        setPredictions({ status: 'ready', data, error: '' })
      } catch (err) {
        if (err.name === 'AbortError') return
        setPredictions({ status: 'error', data: null, error: err.message })
      }
    }

    load()
    return () => controller.abort()
  }, [])

  const ready = predictions.status === 'ready'
  const range = ready ? valueRange(predictions.data) : { min: 0, max: 1 }
  const values = ready ? predictions.data.values[timeIndex] : null

  let message = 'Loading predictions...'
  if (ready) {
    message = `Real predictions loaded: ${predictions.data.times.length} time steps`
  } else if (predictions.status === 'error') {
    message = `${predictions.error}. The colours shown are a placeholder, not real predictions.`
  }

  return (
    <div className="app">
      <header className="app-header">
        <div>
          <h1>AeroTwin</h1>
          <p>Digital twin dashboard for turbine blade heat prediction</p>
        </div>
        <div className="toolbar">
          {ready && (
            <select
              aria-label="Time step"
              value={timeIndex}
              onChange={(e) => setTimeIndex(Number(e.target.value))}
            >
              {predictions.data.times.map((t, i) => (
                <option key={i} value={i}>{`t = ${Number(Number(t).toFixed(3))}`}</option>
              ))}
            </select>
          )}
          <button onClick={() => setWireframe((w) => !w)}>
            {wireframe ? 'Solid view' : 'Wireframe'}
          </button>
          <button onClick={() => setResetKey((k) => k + 1)}>Reset view</button>
        </div>
      </header>
      <div className="stage">
        <Blade3D
          wireframe={wireframe}
          resetKey={resetKey}
          values={values}
          min={range.min}
          max={range.max}
        />
        <Legend
          min={range.min}
          max={range.max}
          label={ready && predictions.data.unit ? `Temperature (${predictions.data.unit})` : 'Temperature'}
        />
        <div className={`status status-${predictions.status}`}>{message}</div>
      </div>
    </div>
  )
}