import { useEffect, useState } from 'react'
import Blade3D from './components/Blade3D'
import Legend from './components/Legend'
import SensorMarkers, { useSensorPositions } from './components/SensorMarkers'
import AlphaPanel from './components/AlphaPanel'

const VERTEX_COUNT = 1968 // 41 rings x 48 points, same as mesh_vertices.json
const WINDOW_SECONDS = 10 // the file's scaled time (0 to 1) is shown as a 10 second window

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
  const [showSensors, setShowSensors] = useState(true)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [loop, setLoop] = useState(true)
  const sensors = useSensorPositions()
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
  const times = ready ? predictions.data.times : []
  const range = ready ? valueRange(predictions.data) : { min: 0, max: 1 }
  const values = ready ? predictions.data.values[timeIndex] : null

  // Show the file's scaled time as seconds inside the 10 second window
  const lastTime = ready ? times[times.length - 1] : 0
  const seconds = ready && lastTime > 0 ? (times[timeIndex] / lastTime) * WINDOW_SECONDS : 0

  // Playback: each tick moves the slider one step. One step is one second of the
  // 10 second window at 1x speed. At the end it loops back to the start, or stops.
  useEffect(() => {
    if (!playing || times.length < 2) return
    const last = times.length - 1
    const delay = ((WINDOW_SECONDS / last) * 1000) / speed
    const timer = setTimeout(() => {
      if (timeIndex < last) setTimeIndex(timeIndex + 1)
      else if (loop) setTimeIndex(0)
      else setPlaying(false)
    }, delay)
    return () => clearTimeout(timer)
  }, [playing, speed, loop, timeIndex, times.length])

  const togglePlay = () => {
    if (!playing && timeIndex >= times.length - 1) setTimeIndex(0)
    setPlaying((p) => !p)
  }

  let message = 'Loading predictions...'
  if (ready) {
    message = `Real predictions loaded: ${times.length} time steps`
  } else if (predictions.status === 'error') {
    message = `${predictions.error}. The colours shown are a placeholder, not real predictions.`
  }
  if (sensors.status === 'error') message += ` Sensors: ${sensors.error}.`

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
          <SensorMarkers state={sensors} show={showSensors} onToggle={setShowSensors} />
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
        <AlphaPanel />
        {ready && (
          <div className="timebar">
            <div className="timebar-label">
              <span>Time</span>
              <span>{seconds.toFixed(1)} s</span>
            </div>
            <input
              type="range"
              aria-label="Time"
              min={0}
              max={times.length - 1}
              step={1}
              value={timeIndex}
              onChange={(e) => setTimeIndex(Number(e.target.value))}
            />
            <div className="timebar-ends">
              <span>0 s</span>
              <span>{WINDOW_SECONDS} s</span>
            </div>
            <div className="timebar-controls">
              <button onClick={togglePlay}>{playing ? 'Pause' : 'Play'}</button>
              <select
                aria-label="Playback speed"
                value={speed}
                onChange={(e) => setSpeed(Number(e.target.value))}
              >
                <option value={0.5}>0.5x</option>
                <option value={1}>1x</option>
                <option value={2}>2x</option>
              </select>
              <label>
                <input type="checkbox" checked={loop} onChange={(e) => setLoop(e.target.checked)} />
                Loop
              </label>
            </div>
          </div>
        )}
        <div className={`status status-${predictions.status}`}>{message}</div>
      </div>
    </div>
  )
}