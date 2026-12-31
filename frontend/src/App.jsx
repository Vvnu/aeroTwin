import { useEffect, useState } from 'react'
import Blade3D from './components/Blade3D'
import Legend from './components/Legend'
import SensorMarkers, { useSensorPositions } from './components/SensorMarkers'
import InfoPanel from './components/InfoPanel'

const VERTEX_COUNT = 1968 // 41 rings x 48 points, same as mesh_vertices.json
const WINDOW_SECONDS = 10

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
  const [showSensors, setShowSensors] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [loop, setLoop] = useState(true)
  const [showInfo, setShowInfo] = useState(false)

  const sensors = useSensorPositions()
  const [predictions, setPredictions] = useState({ status: 'loading', data: null, error: '' })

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
        setTimeIndex(0)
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
  const times = ready ? predictions.data.times : []
  const safeIndex = ready ? Math.min(timeIndex, Math.max(0, times.length - 1)) : 0
  const range = ready ? valueRange(predictions.data) : { min: 0, max: 1 }
  const values = ready ? predictions.data.values[safeIndex] : null

  const lastTime = ready ? times[times.length - 1] : 0
  const seconds = ready && lastTime > 0 ? (times[safeIndex] / lastTime) * WINDOW_SECONDS : 0

  useEffect(() => {
    if (!playing || times.length < 2) return
    const last = times.length - 1
    const delay = ((WINDOW_SECONDS / last) * 1000) / speed
    const timer = setTimeout(() => {
      if (safeIndex < last) setTimeIndex(safeIndex + 1)
      else if (loop) setTimeIndex(0)
      else setPlaying(false)
    }, delay)
    return () => clearTimeout(timer)
  }, [playing, speed, loop, safeIndex, times.length])

  const togglePlay = () => {
    if (!playing && safeIndex >= times.length - 1) {
      setTimeIndex(0)
      setPlaying(true)
      return
    }
    setPlaying((p) => !p)
  }

  let message = 'Loading predictions...'
  if (ready) {
    message = `Real predictions loaded: ${times.length} time steps`
  } else if (predictions.status === 'error') {
    message = `${predictions.error}. Placeholder colours active.`
  }
  if (sensors.status === 'error') message += ` Sensors: ${sensors.error}.`

  return (
    <div className="app">
      <header className="app-header">
        <div className="brand">
          <h1>AeroTwin</h1>
          <p>Turbine blade heat digital twin</p>
        </div>
        <div className="toolbar">
          <button className="pill-btn" onClick={() => setWireframe((w) => !w)}>
            {wireframe ? 'Solid view' : 'Wireframe'}
          </button>
          <button className="pill-btn" onClick={() => setResetKey((k) => k + 1)}>
            Reset view
          </button>
          <SensorMarkers state={sensors} show={showSensors} onToggle={setShowSensors} />
          <a className="pill-btn nav-link-btn" href="/analytics.html">Analytics</a>
          <button
            className={`pill-btn info-btn ${showInfo ? 'active' : ''}`}
            onClick={() => setShowInfo((o) => !o)}
            aria-label="Toggle project info"
          >
            i Info
          </button>
        </div>
      </header>

      <div className="stage">
        <Blade3D
          wireframe={wireframe}
          resetKey={resetKey}
          values={values}
          sensorPositions={sensors.positions}
          showSensors={showSensors}
          min={range.min}
          max={range.max}
        />

        <Legend
          min={range.min}
          max={range.max}
          label={ready && predictions.data.unit ? `Temperature (${predictions.data.unit})` : 'Temperature'}
        />

        {ready && (
          <div className="timebar">
            <div className="timebar-label">
              <span>Time</span>
              <strong>{seconds.toFixed(1)} s</strong>
            </div>
            <input
              type="range"
              aria-label="Time"
              min={0}
              max={times.length - 1}
              step={1}
              value={safeIndex}
              onChange={(e) => setTimeIndex(Number(e.target.value))}
            />
            <div className="timebar-ends">
              <span>0 s</span>
              <span>{WINDOW_SECONDS} s</span>
            </div>
            <div className="timebar-controls">
              <button className="pill-btn primary-btn" onClick={togglePlay}>
                {playing ? 'Pause' : 'Play'}
              </button>
              <select
                aria-label="Playback speed"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              >
                <option value={0.5}>0.5x</option>
                <option value={1}>1x</option>
                <option value={2}>2x</option>
              </select>
              <label className="loop-toggle">
                <input
                  type="checkbox"
                  checked={loop}
                  onChange={(e) => setLoop(e.target.checked)}
                />
                Loop
              </label>
            </div>
          </div>
        )}

        <div className={`status status-${predictions.status}`}>
          <span
            className={`dot ${
              predictions.status === 'ready'
                ? 'dot-green'
                : predictions.status === 'error'
                ? 'dot-red'
                : 'dot-neutral'
            }`}
          />
          {message}
        </div>

        <InfoPanel
          open={showInfo}
          onClose={() => setShowInfo(false)}
          ready={ready}
          predictions={predictions}
          sensors={sensors}
          timeIndex={safeIndex}
          seconds={seconds}
          windowSeconds={WINDOW_SECONDS}
          range={range}
          speed={speed}
          loop={loop}
          vertexCount={VERTEX_COUNT}
        />
      </div>
    </div>
  )
}
