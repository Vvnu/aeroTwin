import { useEffect, useState } from 'react'
import Blade3D from './components/Blade3D'
import Legend from './components/Legend'
import SensorMarkers, { useSensorPositions } from './components/SensorMarkers'
import InfoPanel from './components/InfoPanel'
import AlphaPanel from './components/AlphaPanel'
import { API_BASE } from './api'
import { SOURCES, loadBackendFrames } from './useFrames'
import './components/bladeExtras.css'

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
  const [source, setSource] = useState('pinn')
  const [backend, setBackend] = useState('unknown') // 'unknown' | 'up' | 'down'

  const sensors = useSensorPositions()
  const [predictions, setPredictions] = useState({ status: 'loading', data: null, error: '' })

  // Frames come from the backend (/api/frame). If the backend is not running, the saved
  // predictions.json is used instead, so the blade still works on its own.
  useEffect(() => {
    const controller = new AbortController()
    const { signal } = controller

    async function loadFile() {
      const res = await fetch('/predictions.json', { signal })
      if (!res.ok) throw new Error(`predictions.json not found (HTTP ${res.status})`)
      let data
      try {
        data = await res.json()
      } catch {
        throw new Error('predictions.json is missing or is not valid JSON')
      }
      const problem = checkPredictions(data)
      if (problem) throw new Error(problem)
      return { ...data, origin: 'file' }
    }

    async function load() {
      setPredictions((p) => ({ ...p, status: p.data ? 'ready' : 'loading' }))
      try {
        const data = await loadBackendFrames(source, signal)
        const problem = checkPredictions(data)
        if (problem) throw new Error(problem)
        setBackend('up')
        setPredictions({ status: 'ready', data, error: '' })
      } catch (err) {
        if (err.name === 'AbortError') return
        if (source !== 'pinn') {
          // the backend answered before, so this is a real error, not a missing backend
          setPredictions({ status: 'error', data: null, error: err.message })
          return
        }
        setBackend('down')
        try {
          const data = await loadFile()
          setTimeIndex(0)
          setPredictions({ status: 'ready', data, error: '' })
        } catch (fileErr) {
          if (fileErr.name === 'AbortError') return
          setPredictions({ status: 'error', data: null, error: fileErr.message })
        }
      }
    }
    load()
    return () => controller.abort()
  }, [source])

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

  let stats = null
  if (values && values.length) {
    let hi = -Infinity
    let lo = Infinity
    let sum = 0
    for (const v of values) {
      if (v > hi) hi = v
      if (v < lo) lo = v
      sum += v
    }
    stats = { hi, lo, mean: sum / values.length }
  }
  const sourceLabel = SOURCES.find((x) => x.id === source)?.label ?? source

  let message = 'Loading predictions...'
  if (ready && predictions.data.origin === 'backend') {
    message = `Live from the backend: ${sourceLabel}, ${times.length} time steps`
  } else if (ready) {
    message = `Backend not running, showing saved predictions.json (${times.length} time steps)`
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
          {backend === 'up' && (
            <select
              aria-label="Data source"
              value={source}
              onChange={(e) => setSource(e.target.value)}
            >
              {SOURCES.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.label}
                </option>
              ))}
            </select>
          )}
          <SensorMarkers state={sensors} show={showSensors} onToggle={setShowSensors} />
          <a className="pill-btn" href="/analytics.html">
            Analytics
          </a>
          {backend === 'up' && (
            <a className="pill-btn" href={`${API_BASE}/api/readings.csv`} download>
              Sensor CSV
            </a>
          )}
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

        {stats && (
          <div className="stats-card" aria-label="Statistics for the current frame">
            <div className="stats-title">This frame ({seconds.toFixed(1)} s)</div>
            <div className="stats-grid">
              <span>Hottest</span>
              <strong>{stats.hi.toFixed(3)}</strong>
              <span>Coolest</span>
              <strong>{stats.lo.toFixed(3)}</strong>
              <span>Mean</span>
              <strong>{stats.mean.toFixed(3)}</strong>
            </div>
          </div>
        )}

        <AlphaPanel />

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
