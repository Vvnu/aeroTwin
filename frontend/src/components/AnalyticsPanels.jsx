import { useState } from 'react'
import { useApi } from '../api'
import './panels.css'
import AlphaHistoryPanel from './AlphaHistoryPanel'
import AuditPanel from './AuditPanel'
import SensorChart from './SensorChart'

// The analytics section: alpha recovery, physics audit and a sensor chart. It reads everything from the
// backend, so start that first (see the README). Mount it anywhere in the page: <AnalyticsPanels />.
// Pass sensorId and onSensorChange to control the selected sensor from outside (for example a click on a marker).
export default function AnalyticsPanels({ sensorId, onSensorChange }) {
  const sensors = useApi('/api/sensors')
  const [own, setOwn] = useState(0)
  const selected = sensorId ?? own
  const change = (id) => (onSensorChange ? onSensorChange(id) : setOwn(id))

  return (
    <div className="analytics">
      <div className="analytics-grid">
        <AlphaHistoryPanel />
        <AuditPanel />
      </div>
      <section className="panel">
        <div className="panel-row">
          <h2>Sensors: measured against the model</h2>
          <label className="select-label">
            Sensor
            <select value={selected} onChange={(e) => change(Number(e.target.value))} disabled={!sensors.data}>
              {(sensors.data?.sensors ?? [{ id: selected }]).map((s) => (
                <option key={s.id} value={s.id}>
                  {s.id}
                </option>
              ))}
            </select>
          </label>
        </div>
        <SensorChart sensorId={selected} />
        <p className="panel-note">The orange dots are noisy synthetic readings. The blue line is the trained model.</p>
      </section>
    </div>
  )
}
