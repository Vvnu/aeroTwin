import { useEffect, useState } from 'react'
import Blade3D from './components/Blade3D'
import Legend from './components/Legend'

const VERTEX_COUNT = 1968 // 41 rings x 48 points, same as mesh_vertices.json

// Returns a message if the file has the wrong shape, otherwise null
function checkPredictions(data) {
  if (!data || !Array.isArray(data.times) || !Array.isArray(data.values)) {
    return 'predictions file needs "times" and "values" lists'
  }
  if (data.values.length !== data.times.length) {
    return 'predictions file: "values" needs one row per time'
  }
  if (data.values.some((row) => !Array.isArray(row) || row.length !== VERTEX_COUNT)) {
    return `predictions file: each row needs ${VERTEX_COUNT} numbers, one per blade vertex`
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

async function fetchPredictions(url, signal) {
  const res = await fetch(url, { signal })
  if (!res.ok) throw new Error(`${url} not found (HTTP ${res.status})`)
  let data
  try {
    data = await res.json()
  } catch {
    throw new Error(`${url} is missing or is not valid JSON`)
  }
  const problem = checkPredictions(data)
  if (problem) throw new Error(problem)
  return data
}

export default function App() {
  const [wireframe, setWireframe] = useState(false)
  const [resetKey, setResetKey] = useState(0)
  const [timeIndex, setTimeIndex] = useState(0)
  const [predictions, setPredictions] = useState({
    status: 'loading',
    data: null,
    source: '',
    error: '',
  })

  // Load predictions.json, or the demo file if the real one is not there yet
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller

    async function load() {
      try {
        const data = await fetchPredictions('/predictions.json', signal)
        setPredictions({ status: 'ready', data, source: 'real', error: '' })
      } catch (err) {
        if (err.name === 'AbortError') return
        try {
          const demo = await fetchPredictions('/predictions_demo.json', signal)
          setPredictions({ status: 'ready', data: demo, source: 'demo', error: '' })
        } catch (demoErr) {
          if (demoErr.name === 'AbortError') return
          setPredictions({ status: 'error', data: null, source: '', error: err.message })
        }
      }
    }

    load()
    return () => controller.abort()
  }, [])

  const ready = predictions.status === 'ready'
  const range = ready ? valueRange(predictions.data) : { min: 0, max: 1 }
  const values = ready ? predictions.data.values[timeIndex] : null

  let message = 'Loading predictions...'
  if (ready && predictions.source === 'demo') {
    message = `Showing demo data (${predictions.data.times.length} time steps). No real predictions.json yet.`
  } else if (ready) {
    message = `Predictions loaded: ${predictions.data.times.length} time steps`
  } else if (predictions.status === 'error') {
    message = `${predictions.error}. Showing a placeholder field instead.`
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
                <option key={i} value={i}>{`t = ${t} s`}</option>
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